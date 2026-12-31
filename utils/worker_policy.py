"""Machine-owned grants. This module never writes policy or reads authority from a prompt."""
import ipaddress
import json
import os
from pathlib import Path
import re
import stat
import sys
from urllib.parse import urlsplit


DEFAULT_PATH = Path.home() / ".config" / "comfyui-distributed" / "workers.json"
VRAM = {"default", "lowvram", "normalvram", "highvram", "novram"}
LOCAL_HOSTS = {"", "localhost", "127.0.0.1", "::1", "[::1]", "0.0.0.0"}


class WorkerPermissionError(ValueError):
    """The requested action is outside the current owner or pool permissions."""


def _boolean(value):
    if type(value) is not bool:
        raise ValueError("Expected a boolean setting")
    return value


def _integer(value, minimum=0):
    if isinstance(value, str) and value.isascii() and value.isdigit():
        value = int(value)
    if type(value) is not int or not minimum <= value <= 65535:
        raise ValueError("Invalid port or GPU index")
    return value


def _id(value):
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str) or not value or value.strip() != value or not value.isprintable():
        raise ValueError("Invalid worker ID")
    return value


def origin(value):
    """One HTTP(S) authority, never a path, credentials, query, or fragment."""
    if not isinstance(value, str) or re.search(r"[\s\\@?#%\x00-\x1f]", value):
        raise ValueError("Expected an exact HTTP(S) origin")
    url = urlsplit(value)
    host = url.hostname
    if not host or url.scheme not in ("http", "https") or url.path not in ("", "/") or url.netloc.endswith(":"):
        raise ValueError("Expected an exact HTTP(S) origin")
    if ":" in host:
        host = f"[{ipaddress.IPv6Address(host)}]"
    elif not re.fullmatch(r"[a-z0-9_-]+(?:\.[a-z0-9_-]+)*", host):
        raise ValueError("Invalid hostname")
    default = 443 if url.scheme == "https" else 80
    port = default if url.port is None else _integer(url.port, 1)
    return f"{url.scheme}://{host}" + (f":{port}" if port != default else "")


def worker_type(worker):
    host = worker.get("host") or ""
    if not isinstance(host, str):
        raise ValueError("Invalid host")
    return worker.get("type") or ("local" if host.lower() in LOCAL_HOSTS else "remote")


def worker_origin(worker):
    kind = worker_type(worker)
    port = _integer(worker.get("port", worker.get("listen_port", 8188)), 1)
    if kind == "local":
        return origin(f"http://127.0.0.1:{port}")
    if kind not in ("remote", "cloud"):
        raise ValueError("Not a direct worker")
    host = (worker.get("host") or "").strip()
    if host.startswith(("http://", "https://")):
        return origin(host)
    if host.count(":") > 1 and not host.startswith("["):
        host = f"[{host}]"
    scheme = "https" if kind == "cloud" or host.endswith(".proxy.runpod.net") or port == 443 else "http"
    return origin(f"{scheme}://{host}:{port}")


def launch_args(worker):
    """Translate a closed set of legacy tokens, never forward user-provided argv."""
    mode = worker.get("vram_mode", "default")
    lan = _boolean(worker.get("allow_lan", False))
    memory = _boolean(worker.get("disable_smart_memory", False))
    if not isinstance(mode, str) or mode not in VRAM:
        raise ValueError("Unknown VRAM mode")
    raw = worker.get("extra_args")
    if raw is not None and not isinstance(raw, str):
        raise ValueError("Invalid legacy launch settings")
    seen = set()
    for token in (raw or "").split():
        if token in seen:
            raise ValueError("Duplicate legacy setting")
        seen.add(token)
        if token == "--listen" and "allow_lan" not in worker:
            lan = True
        elif token == "--disable-smart-memory" and "disable_smart_memory" not in worker:
            memory = True
        elif token.startswith("--") and token[2:] in VRAM - {"default"} and mode == "default" and "vram_mode" not in worker:
            mode = token[2:]
        else:
            raise ValueError("Unsupported or conflicting legacy launch settings; review this worker")
    result = ["--listen", "0.0.0.0"] if lan else []
    if mode != "default":
        result.append("--" + mode)
    if memory:
        result.append("--disable-smart-memory")
    return result


def profile(worker):
    kind = worker_type(worker)
    target = dict(id=_id(worker.get("id")), type=kind)
    if kind == "local":
        target.update(port=_integer(worker.get("port", worker.get("listen_port", 8188)), 1),
                      cuda_device=_integer(worker.get("cuda_device", 0)),
                      allow_lan="--listen" in launch_args(worker), launch=True)
    elif kind == "serverless":
        endpoint = worker.get("endpoint_id")
        if not isinstance(endpoint, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", endpoint) or worker.get("provider", "runpod") != "runpod":
            raise ValueError("Invalid Runpod endpoint")
        target.update(endpoint_id=endpoint, paid=True)
    else:
        target.update(origin=worker_origin(worker))
    return target


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate policy field")
    return result


def _read():
    path = Path(os.environ.get("COMFYUI_DISTRIBUTED_POLICY", DEFAULT_PATH))
    if not path.is_absolute() or path.is_symlink():
        raise ValueError("Use an absolute, non-symlink policy file")
    path = path.resolve(strict=True)
    roots = [Path(__file__).resolve().parents[1]]
    folders = sys.modules.get("folder_paths")
    for kind in ("input", "output", "temp", "user"):
        getter = getattr(folders, f"get_{kind}_directory", None)
        if callable(getter):
            root = getter()
            if root:
                roots.append(Path(root).resolve())
    if any(path.is_relative_to(root) for root in roots):
        raise ValueError("Policy must be outside web-writable directories")
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > 1024 * 1024:
        raise ValueError("Invalid policy file")
    if os.name == "posix" and (info.st_uid not in (0, os.geteuid()) or info.st_mode & 0o022):
        raise ValueError("Check policy ownership and write permissions")
    doc = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(doc, dict) or set(doc) - {"workers", "version", "callbacks", "allow_tunnel"}:
        raise ValueError("Invalid policy schema")
    if type(doc.get("version")) is not int or doc["version"] != 1:
        raise ValueError("Invalid policy version")
    workers, callbacks = doc.get("workers", []), doc.get("callbacks", [])
    if not isinstance(workers, list) or not isinstance(callbacks, list):
        raise ValueError("Expected worker and callback lists")
    grants = {}
    for entry in workers:
        if not isinstance(entry, dict):
            raise ValueError("Invalid profile")
        wid = _id(entry.get("id"))
        kind = entry.get("type")
        if kind in ("remote", "cloud"):
            expected = dict(id=wid, type=kind, origin=origin(entry.get("origin")))
        else:
            expected = profile(entry)
            permission = "launch" if kind == "local" else "paid"
            expected[permission] = _boolean(entry.get(permission, False))
        if expected != entry or wid in grants:
            raise ValueError("Noncanonical or duplicate profile")
        grants[wid] = expected
    permitted = {origin(url) for url in callbacks}
    if len(permitted) != len(callbacks):
        raise ValueError("Duplicate callback")
    return grants, permitted, _boolean(doc.get("allow_tunnel", False))


def read_policy():
    try:
        return _read(), None
    except FileNotFoundError:
        error = "Install the reviewed workers.json on this machine."
    except (OSError, ValueError, TypeError, RuntimeError, RecursionError):
        error = "Check workers.json format, location and file permissions."
    return ({}, set(), False), error


def _match(worker, grants, *, launch=False, paid=True):
    target = profile(worker)
    grant = grants.get(target["id"], {})
    if "launch" in target and not launch:
        target["launch"] = grant.get("launch", False)
    if "paid" in target and not paid:
        target["paid"] = grant.get("paid", False)
    if target != grant or (launch and target["type"] != "local"):
        raise WorkerPermissionError(f"Worker {target['id']} needs owner approval in workers.json")
    return grant


def require_launch(worker):
    if os.environ.get("COMFYUI_IS_WORKER") == "1":
        raise WorkerPermissionError("Only the master may start managed workers")
    return _match(worker, read_policy()[0][0], launch=True)


def require_tunnel():
    if not read_policy()[0][2]:
        raise WorkerPermissionError("Public tunnel needs owner approval: allow_tunnel in workers.json")


def _index(config):
    index = {}
    for worker in config.get("workers", []):
        if not isinstance(worker, dict):
            raise ValueError("Invalid worker configuration")
        wid = _id(worker.get("id"))
        if wid in index:
            raise ValueError("Duplicate worker ID")
        index[wid] = worker
    return index


def select(config, ids):
    """Take an approved snapshot. Explicit requests are all-or-nothing."""
    if ids is not None and not ids:
        return dict(config, workers=[])
    index = _index(config)
    selected = set(map(_id, ids)) if ids is not None else None
    if selected is not None and selected - index.keys():
        raise ValueError("Unknown explicitly selected worker ID")
    grants = read_policy()[0][0]
    result = []
    for wid, worker in index.items():
        if selected is not None and wid not in selected:
            continue
        if worker.get("enabled") is not True:
            if selected is None:
                continue
            if worker.get("type") == "serverless":
                raise WorkerPermissionError(f"Serverless pool {wid} is disabled; enable it or remove it from the selection")
        try:
            grant = _match(worker, grants)
        except ValueError:
            if selected is not None:
                raise
            continue
        result.append(dict(worker, id=wid, type=grant["type"]))
    return dict(config, workers=result)


def authorize_pool(worker, *, paid, config=None):
    if config is None:
        from .config import load_config
        config = load_config()
    wid = worker.get("pool_id", worker["id"])
    current = _index(config).get(wid)
    if not current or current.get("type") != "serverless" or current.get("endpoint_id") != worker.get("endpoint_id"):
        raise ValueError("Serverless endpoint changed; review the current worker")
    if paid and current.get("enabled") is not True:
        raise WorkerPermissionError(f"Serverless pool {wid} is disabled")
    if paid and current.get("media_profile", "legacy-image-v1") != worker.get("media_profile", "legacy-image-v1"):
        raise ValueError("Serverless media profile changed")
    _match(current, read_policy()[0][0], paid=paid)


def require_current(worker):
    """Never follow an edited worker to its replacement destination."""
    from .config import load_config
    current = _index(load_config()).get(_id(worker.get("id")))
    if (not current or worker_type(current) != worker_type(worker)
            or worker_origin(current) != worker_origin(worker)):
        raise WorkerPermissionError("Worker destination changed; select it again")
    _match(current, read_policy()[0][0])


def require_transport(address, config):
    recipient = origin(address.replace("wss://", "https://", 1).replace("ws://", "http://", 1))
    grants = read_policy()[0][0]
    for worker in _index(config).values():
        try:
            if worker.get("type") != "serverless" and worker_origin(worker) == recipient:
                _match(worker, grants)
                return
        except ValueError:
            continue
    raise WorkerPermissionError("Worker destination needs current owner approval")


def require_callback(address, *, issuing=False):
    recipient = origin(address)
    if os.environ.get("COMFYUI_IS_WORKER") == "1" and recipient == os.environ.get("COMFYUI_DISTRIBUTED_PARENT"):
        return
    (_, callbacks, tunnel), _ = read_policy()
    if recipient in callbacks:
        return
    if issuing and tunnel:
        from .cloudflare import cloudflare_tunnel_manager
        status = cloudflare_tunnel_manager.get_status()
        if status.get("status") == "running" and recipient == status.get("public_url"):
            return
    raise WorkerPermissionError("Master return address needs owner approval in workers.json callbacks")


def review(config):
    """A non-authoritative, allowlisted preview. Never echo raw worker records."""
    (grants, callbacks, tunnel), error = read_policy()
    entries, proposed = [], []
    try:
        workers = _index(config)
    except ValueError:
        workers = {}
        error = "Check missing or duplicate worker IDs."
    for wid, worker in workers.items():
        row = dict(id=wid, state="review", approved=False, can_launch=False)
        entries.append(row)
        try:
            target = profile(worker)
            row["target"] = target.get("endpoint_id") or worker_origin(worker)
        except ValueError:
            continue
        for key in ("launch", "paid"):
            if key in target and wid in grants and key in grants[wid]:
                target[key] = grants[wid][key]
        proposed.append(target)
        try:
            grant = _match(worker, grants)
        except ValueError:
            row["state"] = "needs_approval"
        else:
            row.update(state="ready" if worker.get("enabled") is True else "off",
                       approved=True, can_launch=grant.get("launch", False))
    return dict(workers=entries, error=error, allow_tunnel=tunnel,
                example=dict(version=1, workers=proposed, callbacks=sorted(callbacks), allow_tunnel=tunnel))