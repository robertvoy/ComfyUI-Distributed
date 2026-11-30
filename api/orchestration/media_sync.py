import asyncio
import hashlib
import mimetypes
import os
import re

import aiohttp

from ...utils.logging import debug_log, log
from ...utils.network import build_worker_url, get_client_session
from ...utils.trace_logger import trace_debug, trace_info


LIKELY_FILENAME_RE = re.compile(
    r"\.(ckpt|safetensors|pt|pth|bin|yaml|json|png|jpg|jpeg|webp|gif|bmp|mp4|avi|mov|mkv|webm|"
    r"wav|mp3|flac|m4a|aac|ogg|opus|aiff|aif|wma|latent|txt|vae|lora|embedding)"
    r"(\s*\[\w+\])?$",
    re.IGNORECASE,
)
MEDIA_FILE_RE = re.compile(
    r"\.(png|jpg|jpeg|webp|gif|bmp|mp4|avi|mov|mkv|webm|wav|mp3|flac|m4a|aac|ogg|opus|aiff|aif|wma)(\s*\[\w+\])?$",
    re.IGNORECASE,
)


def _normalize_media_reference(value):
    """Normalize one media string value to a path-like reference or None."""
    if not isinstance(value, str):
        return None
    cleaned = re.sub(r"\s*\[\w+\]$", "", value).strip().replace("\\", "/")
    if MEDIA_FILE_RE.search(cleaned):
        # Output/temp annotations select a different master-side media root.
        # Preserve them through discovery/loading and as distinct rewrite keys.
        annotation = re.search(r"\s*\[(output|temp)\]$", value)
        if annotation:
            return f"{cleaned} [{annotation.group(1)}]"
        return cleaned
    return None


def convert_paths_for_platform(obj, target_separator):
    """Recursively normalize likely file paths for the worker platform separator."""
    if target_separator not in ("/", "\\"):
        return obj

    def _convert(value):
        if isinstance(value, str):
            if ("/" in value or "\\" in value) and LIKELY_FILENAME_RE.search(value):
                trimmed = value.strip()
                has_drive = bool(re.match(r"^[A-Za-z]:(\\\\|/)", trimmed))
                is_absolute = trimmed.startswith("/") or trimmed.startswith("\\\\")
                has_protocol = bool(re.match(r"^\w+://", trimmed))

                # URLs are not local paths and should never be separator-normalized.
                if has_protocol:
                    return trimmed

                # Keep relative media-style paths in forward-slash form (Comfy-style annotated paths).
                if not has_drive and not is_absolute and not has_protocol and MEDIA_FILE_RE.search(trimmed):
                    return re.sub(r"[\\]+", "/", trimmed)

                if target_separator == "\\":
                    return re.sub(r"[\\/]+", r"\\", trimmed)
                return re.sub(r"[\\/]+", "/", trimmed)
            return value
        if isinstance(value, list):
            return [_convert(item) for item in value]
        if isinstance(value, dict):
            return {key: _convert(item) for key, item in value.items()}
        return value

    return _convert(obj)


def _is_absolute_media_path(reference):
    """True for a normalized (forward-slash) absolute path: /x, //host/x or C:/x."""
    return reference.startswith("/") or bool(re.match(r"^[A-Za-z]:/", reference))


def _find_media_references(prompt_obj):
    """Find media file references in image/video/audio/file inputs used by worker prompts.

    Absolute paths are left out: ComfyUI's upload endpoint cannot place a file
    at an absolute path, and the worker's check_file only answers for its own
    input/output/temp folders. Such a path is passed to the worker unchanged,
    so it works when the worker has the file at the same path.
    """
    media_refs = set()
    for node in prompt_obj.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs", {})
        for key in ("image", "video", "audio", "file"):
            cleaned = _normalize_media_reference(inputs.get(key))
            if cleaned and not _is_absolute_media_path(cleaned):
                media_refs.add(cleaned)
    return sorted(media_refs)


def _rewrite_prompt_media_inputs(prompt_obj, worker_media_paths):
    """Rewrite media string inputs to worker-local uploaded paths."""
    if not isinstance(worker_media_paths, dict) or not worker_media_paths:
        return

    for node in prompt_obj.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        for key in ("image", "video", "audio", "file"):
            value = inputs.get(key)
            cleaned = _normalize_media_reference(value)
            if not cleaned:
                continue
            worker_path = worker_media_paths.get(cleaned)
            if worker_path:
                inputs[key] = worker_path


_HASH_CHUNK_BYTES = 1024 * 1024
_HASH_CACHE_LIMIT = 512
# full_path -> ((size, mtime_ns), md5). Media is re-synced to every remote
# worker on every run; without this each sync re-read and re-hashed the file.
_hash_cache = {}


def _md5_file_cached(full_path):
    """md5 of a file, recomputed only when its size or mtime changes."""
    stat = os.stat(full_path)
    key = (stat.st_size, stat.st_mtime_ns)
    cached = _hash_cache.get(full_path)
    if cached is not None and cached[0] == key:
        return cached[1]
    digest = hashlib.md5()
    with open(full_path, "rb") as f:
        for chunk in iter(lambda: f.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    if len(_hash_cache) >= _HASH_CACHE_LIMIT:
        _hash_cache.pop(next(iter(_hash_cache)), None)
    _hash_cache[full_path] = (key, value)
    return value


def _media_file_info_sync(filename):
    """Resolve a media reference to (full_path, md5, mime type) without reading it into memory."""
    import folder_paths

    full_path = folder_paths.get_annotated_filepath(filename)
    if not os.path.exists(full_path):
        raise FileNotFoundError(filename)

    file_hash = _md5_file_cached(full_path)
    mime_type = mimetypes.guess_type(full_path)[0]
    if not mime_type:
        ext = os.path.splitext(full_path)[1].lower()
        if ext in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
            mime_type = "video/mp4"
        else:
            mime_type = "image/png"
    return full_path, file_hash, mime_type


def _read_file_bytes_sync(full_path):
    with open(full_path, "rb") as f:
        return f.read()


def _load_media_file_sync(filename):
    """Load local media bytes and hash for worker upload sync."""
    full_path, file_hash, mime_type = _media_file_info_sync(filename)
    return _read_file_bytes_sync(full_path), file_hash, mime_type



async def fetch_worker_path_separator(worker, trace_execution_id=None):
    """Best-effort fetch of a worker's path separator from /distributed/system_info."""
    url = build_worker_url(worker, "/distributed/system_info")
    session = await get_client_session()
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as resp:
            if resp.status != 200:
                return None
            payload = await resp.json()
            separator = ((payload or {}).get("platform") or {}).get("path_separator")
            return separator if separator in ("/", "\\") else None
    except Exception as exc:
        if trace_execution_id:
            trace_debug(trace_execution_id, f"Failed to fetch worker system info ({worker.get('id')}): {exc}")
        else:
            debug_log(f"[Distributed] Failed to fetch worker system info ({worker.get('id')}): {exc}")
        return None


async def fetch_worker_has_node(worker, node_class, trace_execution_id=None):
    """Best-effort check that a worker has ``node_class`` registered.

    Uses ComfyUI's ``GET /object_info/{node_class}``, which returns ``{}`` for
    unknown classes. Any failure counts as "not available" so callers fall
    back to nodes every ComfyUI install has.
    """
    url = build_worker_url(worker, f"/object_info/{node_class}")
    session = await get_client_session()
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as resp:
            if resp.status != 200:
                return False
            payload = await resp.json()
            return isinstance(payload, dict) and node_class in payload
    except Exception as exc:
        message = f"Failed to probe node '{node_class}' on worker {worker.get('id')}: {exc}"
        if trace_execution_id:
            trace_debug(trace_execution_id, message)
        else:
            debug_log(f"[Distributed] {message}")
        return False


def _worker_media_target(filename, file_hash):
    """Worker-side input path a master media reference is checked/uploaded under."""
    normalized = filename.replace("\\", "/")
    annotation = re.search(r"\s*\[(output|temp)\]$", normalized)
    if annotation:
        # Worker uploads live under input/. Do not collide across master roots,
        # or overwrite a different reference with the same basename.
        basename = normalized[:annotation.start()].rstrip().rsplit("/", 1)[-1]
        normalized = f"distributed-media/{annotation.group(1)}/{file_hash}/{basename}"
    return normalized


async def _worker_has_media(worker, normalized, file_hash, trace_execution_id=None):
    """True when the worker already holds ``normalized`` with this hash; any failure means unknown."""
    check_url = build_worker_url(worker, "/distributed/check_file")
    try:
        session = await get_client_session()
        async with session.post(
            check_url,
            json={"filename": normalized, "hash": file_hash},
            # The worker hashes its copy; a large video needs more than a few seconds.
            timeout=aiohttp.ClientTimeout(total=60),
        ) as resp:
            if resp.status == 200:
                payload = await resp.json()
                return bool(payload.get("exists") and payload.get("hash_matches"))
    except Exception as exc:
        if trace_execution_id:
            trace_debug(trace_execution_id, f"Media check failed for '{normalized}' on worker {worker.get('id')}: {exc}")
        else:
            debug_log(f"[Distributed] Media check failed for '{normalized}' on worker {worker.get('id')}: {exc}")
    return False


async def _upload_media_to_worker(worker, filename, file_bytes, file_hash, mime_type, trace_execution_id=None,
                                  checked=False):
    """Upload one media file to worker iff missing or hash-mismatched.

    ``checked`` means the caller already asked the worker and it lacks the file.
    """
    session = await get_client_session()
    normalized = _worker_media_target(filename, file_hash)
    if not checked and await _worker_has_media(worker, normalized, file_hash, trace_execution_id):
        return False, normalized

    parts = normalized.split("/")
    clean_name = parts[-1]
    subfolder = "/".join(parts[:-1])

    form = aiohttp.FormData()
    form.add_field("image", file_bytes, filename=clean_name, content_type=mime_type)
    form.add_field("type", "input")
    form.add_field("subfolder", subfolder)
    form.add_field("overwrite", "true")

    upload_url = build_worker_url(worker, "/upload/image")
    # A fixed 30 s budget made large videos fail on every run over slower
    # links (tunnels). Allow at least ~1 MB/s on top of the base budget.
    upload_timeout = 30 + len(file_bytes) / 1_000_000
    async with session.post(
        upload_url,
        data=form,
        timeout=aiohttp.ClientTimeout(total=upload_timeout),
    ) as resp:
        resp.raise_for_status()
        try:
            payload = await resp.json()
        except Exception:
            payload = {}

    name = str((payload or {}).get("name") or clean_name).strip()
    subfolder = str((payload or {}).get("subfolder") or "").strip().replace("\\", "/").strip("/")
    worker_path = f"{subfolder}/{name}" if subfolder else name
    return True, worker_path


async def sync_worker_media(worker, prompt_obj, trace_execution_id=None):
    """Sync referenced media files from master to a remote worker before dispatch."""
    media_refs = _find_media_references(prompt_obj)
    if not media_refs:
        return

    loop = asyncio.get_running_loop()
    uploaded = 0
    skipped = 0
    missing = 0
    worker_media_paths = {}
    for filename in media_refs:
        try:
            full_path, file_hash, mime_type = await loop.run_in_executor(
                None, _media_file_info_sync, filename
            )
        except FileNotFoundError:
            missing += 1
            if trace_execution_id:
                trace_info(trace_execution_id, f"Media file '{filename}' not found on master; worker may fail to load it.")
            else:
                log(f"[Distributed] Media file '{filename}' not found on master; worker may fail to load it.")
            continue
        except Exception as exc:
            if trace_execution_id:
                trace_info(trace_execution_id, f"Failed to load media '{filename}' for worker sync: {exc}")
            else:
                log(f"[Distributed] Failed to load media '{filename}' for worker sync: {exc}")
            continue

        try:
            # Steady state: the worker already has this exact file, so the
            # master neither reads it into memory nor uploads it again.
            normalized = _worker_media_target(filename, file_hash)
            if await _worker_has_media(worker, normalized, file_hash, trace_execution_id):
                worker_media_paths[filename] = normalized
                skipped += 1
                continue
            file_bytes = await loop.run_in_executor(None, _read_file_bytes_sync, full_path)
            changed, worker_path = await _upload_media_to_worker(
                worker,
                filename,
                file_bytes,
                file_hash,
                mime_type,
                trace_execution_id=trace_execution_id,
                checked=True,
            )
            del file_bytes
            if worker_path:
                worker_media_paths[filename] = worker_path
            if changed:
                uploaded += 1
            else:
                skipped += 1
        except Exception as exc:
            if trace_execution_id:
                trace_info(trace_execution_id, f"Failed to upload media '{filename}' to worker {worker.get('id')}: {exc}")
            else:
                log(f"[Distributed] Failed to upload media '{filename}' to worker {worker.get('id')}: {exc}")

    _rewrite_prompt_media_inputs(prompt_obj, worker_media_paths)

    summary = (
        f"Media sync for worker {worker.get('id')}: "
        f"uploaded={uploaded}, skipped={skipped}, missing={missing}, referenced={len(media_refs)}"
    )
    if trace_execution_id:
        trace_debug(trace_execution_id, summary)
    else:
        debug_log(f"[Distributed] {summary}")
