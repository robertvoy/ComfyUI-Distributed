import asyncio
import hashlib
import mimetypes
import os
import re
import time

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
# A file whose timestamps are this recent may still be written within the
# same timestamp tick, so its hash is not cached (rehashed next time).
_HASH_RACY_WINDOW_NS = 2_000_000_000
# full_path -> (stat identity, md5). Media is re-synced to every remote
# worker on every run; without this each sync re-read and re-hashed the file.
_hash_cache = {}


def _stat_identity(stat):
    """Every stat field that changes when a file is replaced or rewritten.

    st_dev/st_ino change when the path is replaced by another file (os.replace,
    save-as-temp-then-rename). On POSIX st_ctime_ns is the inode change time and
    moves on any content write or utime, even when size and mtime are restored.
    On Windows st_ctime_ns is the creation time instead, so an in-place
    same-length rewrite with a restored mtime is not visible here: see
    _stat_tracks_content_changes.
    """
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _stat_tracks_content_changes():
    """True when an unchanged stat identity proves the file's bytes are unchanged.

    POSIX st_ctime is the inode change time and moves on every write or utime.
    On Windows (every Python version) st_ctime is the creation time and an
    in-place write keeps st_ino, so a same-length rewrite with a restored
    mtime leaves every stat field as it was: there a cached hash is never reused.
    Evaluated on every hash so tests can model either platform.
    """
    return os.name != "nt"


def _stat_is_settled(stat):
    newest = max(stat.st_mtime_ns, stat.st_ctime_ns)
    return time.time_ns() - newest > _HASH_RACY_WINDOW_NS


def _cached_md5(full_path, key):
    """The cached md5 for ``full_path`` if its stat identity is still ``key``, else None."""
    if not _stat_tracks_content_changes():
        return None
    cached = _hash_cache.get(full_path)
    if cached is not None and cached[0] == key:
        return cached[1]
    return None


def _remember_md5(full_path, key, after, value):
    """Cache only a hash that provably describes one stable version of the file.

    ``key`` is the stat identity before the read, ``after`` the stat after it.
    """
    if _stat_tracks_content_changes() and _stat_identity(after) == key and _stat_is_settled(after):
        if full_path not in _hash_cache and len(_hash_cache) >= _HASH_CACHE_LIMIT:
            _hash_cache.pop(next(iter(_hash_cache)), None)
        _hash_cache[full_path] = (key, value)
    else:
        _hash_cache.pop(full_path, None)


def _md5_file_cached(full_path):
    """md5 of a file, reused only while the file's stat identity is unchanged."""
    key = _stat_identity(os.stat(full_path))
    cached = _cached_md5(full_path, key)
    if cached is not None:
        return cached
    digest = hashlib.md5()
    with open(full_path, "rb") as f:
        for chunk in iter(lambda: f.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    _remember_md5(full_path, key, os.stat(full_path), value)
    return value


def _resolve_media_file(filename):
    """Resolve a media reference to (full_path, mime type); FileNotFoundError if absent."""
    import folder_paths

    from ...utils.media_paths import resolve_annotated_media_path

    full_path = resolve_annotated_media_path(filename, folder_paths)
    if not os.path.exists(full_path):
        raise FileNotFoundError(filename)

    mime_type = mimetypes.guess_type(full_path)[0]
    if not mime_type:
        ext = os.path.splitext(full_path)[1].lower()
        if ext in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
            mime_type = "video/mp4"
        else:
            mime_type = "image/png"
    return full_path, mime_type


def _hash_deadline_open(hash_deadline):
    """``hash_deadline`` is a ``time.monotonic()`` value (the clock asyncio's loop.time() uses).

    Checked when the job actually runs, so a job that waited in a busy
    executor does not start hashing after it.
    """
    return hash_deadline is None or time.monotonic() < hash_deadline


def _media_file_info_sync(filename, hash_deadline=None):
    """Resolve a media reference to (full_path, md5, mime type) without reading it into memory.

    Past ``hash_deadline`` the md5 is None and the caller hashes the bytes it
    reads for upload instead.
    """
    full_path, mime_type = _resolve_media_file(filename)
    file_hash = _md5_file_cached(full_path) if _hash_deadline_open(hash_deadline) else None
    return full_path, file_hash, mime_type


def _media_file_for_sync(filename, hash_deadline=None):
    """Resolve and hash a media reference for a worker sync, reading it at most once.

    Returns (full_path, md5, mime type, held). A cached hash costs no read and
    ``held`` is None. On a cache miss the whole file is read once, the md5 is
    of exactly those bytes, and ``held`` is (bytes, stat identity at the read,
    or None when the file changed during the read) so the caller can upload
    them without reading the file again. Past ``hash_deadline`` the md5 and
    ``held`` are None: the upload reads and hashes the file itself.
    """
    full_path, mime_type = _resolve_media_file(filename)
    if not _hash_deadline_open(hash_deadline):
        return full_path, None, mime_type, None
    key = _stat_identity(os.stat(full_path))
    cached = _cached_md5(full_path, key)
    if cached is not None:
        return full_path, cached, mime_type, None
    file_bytes = _read_file_bytes_sync(full_path)
    value = hashlib.md5(file_bytes).hexdigest()
    after = os.stat(full_path)
    _remember_md5(full_path, key, after, value)
    read_identity = key if _stat_identity(after) == key else None
    return full_path, value, mime_type, (file_bytes, read_identity)


def _stat_identity_sync(full_path):
    return _stat_identity(os.stat(full_path))


def _read_file_bytes_sync(full_path):
    with open(full_path, "rb") as f:
        return f.read()


def _read_file_bytes_and_hash_sync(full_path):
    """Read a file for upload and hash exactly the bytes that will be sent."""
    file_bytes = _read_file_bytes_sync(full_path)
    return file_bytes, hashlib.md5(file_bytes).hexdigest()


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


# The worker hashes its copy; a large uncached video needs more than a few seconds.
_CHECK_TIMEOUT_SECONDS = 60.0
# Callers bound the whole sync (check + upload). The checks may use at most
# this share of that budget, so a slow check always leaves time to upload.
_CHECK_BUDGET_SHARE = 0.5
# image_list/runtime.py wraps sync_worker_media in wait_for(..., timeout=60).
DEFAULT_SYNC_BUDGET_SECONDS = 60.0


async def _worker_has_media(worker, normalized, file_hash, trace_execution_id=None,
                            timeout=_CHECK_TIMEOUT_SECONDS):
    """True when the worker already holds ``normalized`` with this hash; any failure means unknown."""
    if timeout is None or timeout <= 0:
        return False
    check_url = build_worker_url(worker, "/distributed/check_file")

    async def _check():
        session = await get_client_session()
        async with session.post(
            check_url,
            json={"filename": normalized, "hash": file_hash},
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as resp:
            if resp.status == 200:
                payload = await resp.json()
                return bool(payload.get("exists") and payload.get("hash_matches"))
        return False

    try:
        # Enforce the bound here too, not only through the client timeout.
        return await asyncio.wait_for(_check(), timeout)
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


async def sync_worker_media(worker, prompt_obj, trace_execution_id=None, budget_seconds=None):
    """Sync referenced media files from master to a remote worker before dispatch.

    ``budget_seconds`` is the caller's timeout for this whole call. Worker
    checks run first and may use only part of it; files the worker lacks, or
    whose check did not answer in time, are then uploaded.
    """
    media_refs = _find_media_references(prompt_obj)
    if not media_refs:
        return

    loop = asyncio.get_running_loop()
    budget = DEFAULT_SYNC_BUDGET_SECONDS if budget_seconds is None else float(budget_seconds)
    check_deadline = loop.time() + max(0.0, budget) * _CHECK_BUDGET_SHARE
    uploaded = 0
    skipped = 0
    missing = 0
    worker_media_paths = {}
    to_upload = []

    async def _upload(filename, full_path, checked_hash, mime_type, file_bytes=None):
        """Upload one file the worker lacks.

        ``file_bytes`` are bytes already read whose md5 is ``checked_hash``;
        without them the file is read and hashed here. Either way the upload
        is named after the bytes actually sent.
        """
        nonlocal uploaded, skipped
        try:
            if file_bytes is not None:
                file_hash = checked_hash
            else:
                # The file may have changed since it was hashed for the check.
                file_bytes, file_hash = await loop.run_in_executor(None, _read_file_bytes_and_hash_sync, full_path)
                if checked_hash is not None and file_hash != checked_hash:
                    message = f"Media '{filename}' changed during worker sync; uploading its current content."
                    if trace_execution_id:
                        trace_debug(trace_execution_id, message)
                    else:
                        debug_log(f"[Distributed] {message}")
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

    for filename in media_refs:
        # Once the check share of the budget is spent, stop hashing for checks:
        # the upload hashes the bytes it sends anyway, so the remaining time
        # goes to uploads instead of to reading files twice.
        try:
            full_path, file_hash, mime_type, held = await loop.run_in_executor(
                None, _media_file_for_sync, filename, check_deadline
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

        if file_hash is None:
            to_upload.append((filename, full_path, None, mime_type))
            continue
        # Steady state: the worker already has this exact file, so the
        # master neither reads it into memory nor uploads it again.
        normalized = _worker_media_target(filename, file_hash)
        check_timeout = min(_CHECK_TIMEOUT_SECONDS, check_deadline - loop.time())
        if await _worker_has_media(worker, normalized, file_hash, trace_execution_id, timeout=check_timeout):
            held = None  # drop any bytes read for the hash
            worker_media_paths[filename] = normalized
            skipped += 1
            continue
        if held is None:
            # A cached hash: no bytes in hand, so read at upload time.
            to_upload.append((filename, full_path, file_hash, mime_type))
            continue
        # A cache miss read the whole file to hash it: upload those bytes now,
        # so a sync holds at most one file's bytes at a time and never reads
        # an unchanged file twice. The check clock is paused while this upload
        # runs, so a slow upload does not cost later files their check.
        upload_started = loop.time()
        file_bytes, read_identity = held
        held = None
        if read_identity is not None:
            try:
                current_identity = await loop.run_in_executor(None, _stat_identity_sync, full_path)
            except OSError:
                current_identity = None
            if current_identity != read_identity:
                read_identity = None
        if read_identity is None:
            # The file changed after (or during) the read: upload its current
            # content under the hash of those bytes instead.
            file_bytes = None
        await _upload(filename, full_path, file_hash, mime_type, file_bytes)
        file_bytes = None
        check_deadline += loop.time() - upload_started

    for filename, full_path, checked_hash, mime_type in to_upload:
        await _upload(filename, full_path, checked_hash, mime_type)

    _rewrite_prompt_media_inputs(prompt_obj, worker_media_paths)

    summary = (
        f"Media sync for worker {worker.get('id')}: "
        f"uploaded={uploaded}, skipped={skipped}, missing={missing}, referenced={len(media_refs)}"
    )
    if trace_execution_id:
        trace_debug(trace_execution_id, summary)
    else:
        debug_log(f"[Distributed] {summary}")
