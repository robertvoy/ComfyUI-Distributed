"""Cross-site request protection, not user authentication or worker approval."""
import hmac
import secrets

from aiohttp import web

from .worker_policy import origin

TOKEN_PATH = "/distributed/request-token"
TOKEN_HEADER = "X-Distributed-Token"
FETCH_HEADER = "X-Distributed-Request"


def needs_token(method, path):
    # PromptServer also registers each handler under /api. The worker socket
    # can enqueue work even though its HTTP handshake uses GET.
    path = path.removeprefix("/api")
    return path.startswith("/distributed/") and (
        method not in ("GET", "HEAD", "OPTIONS") or path == "/distributed/worker_ws"
    )


def same_origin(request):
    headers = request.headers
    sites = headers.getall("Sec-Fetch-Site", [])
    origins = headers.getall("Origin", [])
    hosts = headers.getall("Host", [])
    if sites not in ([], ["same-origin"]) or len(hosts) != 1 or len(origins) > 1:
        return False
    if not origins:
        # A same-origin GET or a non-browser client can omit Origin. Both
        # still need a non-simple header, including on the token endpoint.
        return True
    try:
        if "/" in hosts[0] or origins[0].endswith("/"):
            return False
        source = origin(origins[0])
        scheme = request.scheme
        # A TLS terminator can preserve the public Host while using HTTP
        # upstream. Require the browser's same-origin signal in this case;
        # don't take the expected origin from client-supplied proxy headers.
        if scheme == "http" and sites == ["same-origin"] and source.startswith("https://"):
            scheme = "https"
        return source == origin(f"{scheme}://{hosts[0]}")
    except ValueError:
        return False


def _deny(message, *, invalid_token=False):
    headers = {"Cache-Control": "no-store"}
    if invalid_token:
        # Only this pre-handler refusal permits one automatic browser retry.
        headers["X-Distributed-Guard"] = "invalid-token"
    return web.json_response({"error": message}, status=403, headers=headers)


def install_request_guard(prompt_server):
    """Install once at startup. Keep the token out of config, URLs and prompts."""
    token = secrets.token_hex(32)

    @prompt_server.routes.get(TOKEN_PATH)
    async def request_token(request):
        if not same_origin(request) or request.headers.getall(FETCH_HEADER, []) != ["1"]:
            return _deny("Use the ComfyUI origin and X-Distributed-Request: 1.")
        return web.json_response({"token": token}, headers={
            "Cache-Control": "no-store", "Cross-Origin-Resource-Policy": "same-origin",
            "X-Content-Type-Options": "nosniff",
        })

    @web.middleware
    async def guard(request, handler):
        # Match the registered route, not a caller's encoding of the URL.
        resource = request.match_info.route.resource
        if resource is not None and needs_token(request.method, resource.canonical):
            if not same_origin(request):
                return _deny("Open the Distributed panel on the same origin as ComfyUI.")
            values = request.headers.getall(TOKEN_HEADER, [])
            if len(values) != 1 or not values[0].isascii() or not hmac.compare_digest(values[0], token):
                return _deny("Refresh ComfyUI or obtain a new Distributed request token.", invalid_token=True)
        return await handler(request)

    prompt_server.app.middlewares.append(guard)
