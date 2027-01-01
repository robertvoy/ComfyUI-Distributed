"""
Network and API utilities for ComfyUI-Distributed.
"""
import asyncio
import json
import aiohttp
import re
import server
from aiohttp import web
from .logging import debug_log

from .request_guard import FETCH_HEADER, TOKEN_HEADER, TOKEN_PATH, needs_token
from .worker_policy import require_callback, require_current, require_transport, worker_origin

# Keep callbacks, provider credentials and direct-worker traffic in separate pools.
_sessions = {}


class PeerGuardError(ValueError):
    """An incompatible live worker must not be mistaken for an offline one."""


async def _peer_token(session, address):
    # Only use the destination's own token. The same session checks approval
    # and refuses redirects on this GET too. A fresh lookup avoids replaying
    # a streaming upload or dispatch when a peer has restarted.
    address = address.replace("wss://", "https://", 1).replace("ws://", "http://", 1)
    async with session.get(address + TOKEN_PATH, headers={FETCH_HEADER: "1"},
                           timeout=aiohttp.ClientTimeout(total=3), allow_redirects=False) as response:
        if response.status != 200 or response.content_type != "application/json":
            raise PeerGuardError("Distributed request token unavailable; upgrade both master and worker "
                                 "and check proxy access to /distributed/request-token.")
        raw = bytearray()
        async for chunk in response.content.iter_chunked(1024):
            raw.extend(chunk)
            if len(raw) > 1024:
                raise PeerGuardError("Oversized Distributed token response")
        try:
            data = json.loads(raw)
        except ValueError:
            raise PeerGuardError("Invalid Distributed token response") from None
        token = data.get("token") if isinstance(data, dict) else None
        if not isinstance(token, str) or not re.fullmatch(r"[a-f0-9]{64}", token):
            raise PeerGuardError("Invalid Distributed request token")
        return token


def _guard(purpose):
    trace = aiohttp.TraceConfig()

    def approved_address(url):
        if url.user is not None or url.password is not None:
            raise ValueError("Embedded credentials are not supported")
        address = str(url.origin())
        if purpose == "callback":
            require_callback(address)
        elif purpose == "provider":
            if address != "https://api.runpod.ai" or not url.path.startswith("/v2/"):
                raise ValueError("Unexpected provider destination")
        else:
            from .config import load_config
            require_transport(address, load_config())
        return address

    async def check(session, _ctx, params):
        url = params.url
        address = approved_address(url)
        if purpose in ("worker", "callback") and needs_token(params.method, url.path):
            token = await _peer_token(session, address)
            approved_address(url)  # owner can revoke while the GET is in flight
            params.headers[TOKEN_HEADER] = token

    async def reject_redirect(_session, _ctx, _params):
        raise ValueError("Distributed connections cannot follow redirects")

    trace.on_request_start.append(check)
    trace.on_request_redirect.append(reject_redirect)
    return trace


async def get_client_session(*, purpose="worker"):
    """Reuse connections, not authorization: re-check every HTTP/WS request."""
    asyncio.get_running_loop()
    session = _sessions.get(purpose)
    if session is None or session.closed:
        connector = aiohttp.TCPConnector(limit=100, limit_per_host=30)
        session = aiohttp.ClientSession(connector=connector, trace_configs=[_guard(purpose)],
                                        cookie_jar=aiohttp.DummyCookieJar(), trust_env=False)
        _sessions[purpose] = session
    return session


async def cleanup_client_session():
    sessions = list(_sessions.values())
    _sessions.clear()
    for session in sessions:
        if not session.closed:
            await session.close()


async def handle_api_error(request, error, status=500):
    """Standardized error response handler."""
    if isinstance(error, list):
        messages = [str(item) for item in error]
        debug_log(f"API Error [{status}]: {messages}")
        return web.json_response({"errors": messages}, status=status)

    message = str(error)
    debug_log(f"API Error [{status}]: {message}")
    return web.json_response({"error": message}, status=status)

def get_server_port():
    """Get the ComfyUI server port."""
    import server
    return server.PromptServer.instance.port

def get_server_loop():
    """Get the ComfyUI server event loop."""
    import server
    return server.PromptServer.instance.loop


def normalize_host(value):
    if value is None:
        return None
    if not isinstance(value, str):
        return value
    host = value.strip()
    if not host:
        return host
    host = re.sub(r"^https?://", "", host, flags=re.IGNORECASE)
    return host.split("/")[0]


def _split_host_and_port(host):
    if not host:
        return host, None

    if host.startswith("["):
        match = re.match(r"^(\[[^\]]+\])(?::(\d+))?$", host)
        if match:
            parsed_port = int(match.group(2)) if match.group(2) else None
            return match.group(1), parsed_port
        return host, None

    if host.count(":") == 1:
        candidate_host, candidate_port = host.rsplit(":", 1)
        if candidate_port.isdigit():
            return candidate_host, int(candidate_port)

    return host, None


def build_worker_url(worker, endpoint=""):
    """Construct the worker base URL with optional endpoint."""
    if worker.get("type") == "serverless":
        raise ValueError("Serverless workers have no ComfyUI worker URL")
    require_current(worker)
    return worker_origin(worker) + endpoint
    return f"{base}{endpoint}"


async def probe_worker(worker_url: str, timeout: float = 5.0, *, check_guard=False) -> dict | None:
    """Probe core queue status. At selection also verify support for guarded callbacks."""
    base_url = (worker_url or "").strip().rstrip("/")
    if not base_url:
        return None
    probe_url = base_url if base_url.endswith("/prompt") else f"{base_url}/prompt"
    session = await get_client_session()
    try:
        async with session.get(
            probe_url,
            timeout=aiohttp.ClientTimeout(total=float(timeout)),
        ) as response:
            if check_guard and response.status in (401, 403):
                raise PeerGuardError("Worker refused the HTTP probe. Check worker and proxy permissions.")
            if response.status != 200:
                debug_log(f"[Distributed] Worker probe non-200 status: {response.status} ({probe_url})")
                return None
            payload = await response.json()
            if isinstance(payload, dict):
                if check_guard:
                    await _peer_token(session, probe_url.removesuffix("/prompt"))
                return payload
            debug_log(f"[Distributed] Worker probe returned non-object JSON: {probe_url}")
            return None
    except PeerGuardError:
        raise
    except asyncio.TimeoutError:
        debug_log(f"[Distributed] Worker probe timed out: {probe_url}")
        return None
    except aiohttp.ClientConnectorError:
        debug_log(f"[Distributed] Worker unreachable: {probe_url}")
        return None
    except Exception as exc:
        debug_log(f"[Distributed] Worker probe error ({probe_url}): {exc}")
        return None


def build_master_url(config=None, prompt_server_instance=None):
    """Build the best public URL workers should use to reach the master."""
    if config is None:
        from .config import load_config
        config = load_config()

    prompt_server_instance = prompt_server_instance or server.PromptServer.instance
    master_cfg = (config or {}).get("master", {}) or {}
    configured_host = (master_cfg.get("host") or "").strip()
    runtime_port = getattr(prompt_server_instance, "port", 8188) or 8188

    def _needs_https(hostname):
        hostname = hostname.lower()
        https_domains = (
            ".proxy.runpod.net",
            ".ngrok-free.app",
            ".ngrok-free.dev",
            ".ngrok.io",
            ".trycloudflare.com",
            ".cloudflare.dev",
        )
        return any(hostname.endswith(suffix) for suffix in https_domains)

    if configured_host:
        if configured_host.startswith(("http://", "https://")):
            return configured_host.rstrip("/")

        host, explicit_port = _split_host_and_port(configured_host)
        port = explicit_port if explicit_port is not None else int(runtime_port)
        scheme = "https" if _needs_https(host) or port == 443 else "http"
        default_port_for_scheme = 443 if scheme == "https" else 80
        if explicit_port is None and scheme == "https" and _needs_https(host):
            port = default_port_for_scheme
        port_part = "" if port == default_port_for_scheme else f":{port}"
        return f"{scheme}://{host}{port_part}"

    address = getattr(prompt_server_instance, "address", "127.0.0.1") or "127.0.0.1"
    if address in ("0.0.0.0", "::"):
        address = "127.0.0.1"
    port = int(runtime_port)
    scheme = "https" if port == 443 else "http"
    default_port_for_scheme = 443 if scheme == "https" else 80
    port_part = "" if port == default_port_for_scheme else f":{port}"
    return f"{scheme}://{address}{port_part}"


def build_master_callback_url(worker, config=None, prompt_server_instance=None):
    """Build the callback URL a specific worker should use to reach the master."""
    prompt_server_instance = prompt_server_instance or server.PromptServer.instance

    worker_type = str((worker or {}).get("type") or "").strip().lower()
    worker_host = normalize_host((worker or {}).get("host"))
    local_hosts = {"", "localhost", "127.0.0.1", "::1", "[::1]", "0.0.0.0"}

    is_local_worker = worker_type == "local" or worker_host in local_hosts
    if is_local_worker:
        port = int(getattr(prompt_server_instance, "port", 8188) or 8188)
        scheme = "https" if port == 443 else "http"
        default_port_for_scheme = 443 if scheme == "https" else 80
        port_part = "" if port == default_port_for_scheme else f":{port}"
        return f"{scheme}://127.0.0.1{port_part}"

    address = build_master_url(config=config, prompt_server_instance=prompt_server_instance)
    require_callback(address, issuing=True)
    return address