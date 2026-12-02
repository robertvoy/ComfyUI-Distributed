import json
import asyncio
import io
import os
import base64
import binascii
import time

from aiohttp import web
import server
import torch
from PIL import Image

from ..utils.logging import debug_log
from ..utils.image import pil_to_tensor, ensure_contiguous
from ..utils.network import handle_api_error
from ..utils.constants import JOB_INIT_GRACE_PERIOD, MEMORY_CLEAR_DELAY
from ..utils import transfer_codec
try:
    from .queue_orchestration import ensure_distributed_state, orchestrate_distributed_execution
except ImportError:
    from .queue_orchestration import orchestrate_distributed_execution

    def ensure_distributed_state():
        return None
from .queue_request import parse_queue_request_payload

prompt_server = server.PromptServer.instance

# Worker result envelopes accepted by POST /distributed/job_complete:
#
# application/json (legacy, one frame per request):
#   { "job_id": str, "worker_id": str, "batch_idx": int, "image": <base64 PNG>, "is_last": bool,
#     "audio"?: {...} }
#
# multipart/form-data (compressed, many frames per request):
#   envelope: JSON { "job_id", "worker_id", "format", "start_index", "count", "width", "height",
#                    "is_last", "audio"?: {...} }
#   media:    one part per frame for still formats, or one video file for video formats
#   format "exact" adds envelope "descriptors" (one tensor-le-v1 descriptor per
#   frame) and sends one raw tensor part per frame; values are not quantized.


def _resolve_media_path(name):
    """Resolve a media name inside ComfyUI's input, output or temp folder.

    ``folder_paths.get_annotated_filepath`` only joins paths, so a name such as
    ``../../secret.png`` or an absolute path would otherwise reach any file on
    the machine. Apply the same containment check as ComfyUI's ``/view``.
    Newer ComfyUI (0.45+) runs its own check there and raises ValueError;
    both refusals are reported as PermissionError so the routes answer 403.
    """
    import folder_paths

    try:
        # realpath follows symlinks, so a link inside input/ that points
        # outside the roots is refused; the resolved path is what callers open.
        full_path = os.path.realpath(folder_paths.get_annotated_filepath(name))
    except ValueError:
        raise PermissionError("Path is outside ComfyUI's input, output and temp folders") from None
    roots = (
        folder_paths.get_input_directory(),
        folder_paths.get_output_directory(),
        folder_paths.get_temp_directory(),
    )
    for root in roots:
        root = os.path.realpath(root)
        try:
            if os.path.commonpath((root, full_path)) == root:
                return full_path
        except ValueError:
            continue  # Different drive on Windows.
    raise PermissionError("Path is outside ComfyUI's input, output and temp folders")


def _decode_image_sync(image_path):
    """Decode image/video file and compute hash in a threadpool worker."""
    import base64

    full_path = _resolve_media_path(image_path)
    if not os.path.exists(full_path):
        raise FileNotFoundError(image_path)

    file_hash = _md5_file_cached(full_path)

    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
    file_ext = os.path.splitext(full_path)[1].lower()

    if file_ext in video_extensions:
        with open(full_path, 'rb') as f:
            file_data = f.read()
        mime_types = {
            '.mp4': 'video/mp4',
            '.avi': 'video/x-msvideo',
            '.mov': 'video/quicktime',
            '.mkv': 'video/x-matroska',
            '.webm': 'video/webm'
        }
        mime_type = mime_types.get(file_ext, 'video/mp4')
        image_data = f"data:{mime_type};base64,{base64.b64encode(file_data).decode('utf-8')}"
    else:
        with Image.open(full_path) as img:
            if img.mode not in ('RGB', 'RGBA'):
                img = img.convert('RGB')
            buffer = io.BytesIO()
            img.save(buffer, format='PNG', compress_level=1)
            image_data = f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode('utf-8')}"

    return {
        "status": "success",
        "image_data": image_data,
        "hash": file_hash,
    }


_HASH_CHUNK_BYTES = 1024 * 1024
_HASH_CACHE_LIMIT = 512
# A file whose timestamps are this recent may still be written within the
# same timestamp tick (an upload landing now), so its hash is not cached.
_HASH_RACY_WINDOW_NS = 2_000_000_000
_hash_cache = {}  # full_path -> (stat identity, md5)


def _stat_identity(stat):
    """Every stat field that changes when a file is replaced or rewritten.

    st_dev/st_ino change when the path is replaced by another file. On POSIX
    st_ctime_ns is the inode change time and moves on any content write or
    utime. On Windows it is the creation time, so an in-place same-length
    rewrite with a restored mtime is not visible here: see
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


def _md5_file_cached(full_path):
    """md5 of a file, reused only while the file's stat identity is unchanged.

    The master checks every referenced media file on every run; re-hashing a
    large video each time (in 4 KiB reads) could outlast the check timeout
    and force a needless re-upload.
    """
    import hashlib

    trusted = _stat_tracks_content_changes()
    key = _stat_identity(os.stat(full_path))
    cached = _hash_cache.get(full_path)
    if trusted and cached is not None and cached[0] == key:
        return cached[1]
    digest = hashlib.md5()
    with open(full_path, 'rb') as f:
        for chunk in iter(lambda: f.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    after = os.stat(full_path)
    settled = time.time_ns() - max(after.st_mtime_ns, after.st_ctime_ns) > _HASH_RACY_WINDOW_NS
    # Cache only a hash that provably describes one stable version of the file.
    if trusted and _stat_identity(after) == key and settled:
        if full_path not in _hash_cache and len(_hash_cache) >= _HASH_CACHE_LIMIT:
            _hash_cache.pop(next(iter(_hash_cache)), None)
        _hash_cache[full_path] = (key, value)
    else:
        _hash_cache.pop(full_path, None)
    return value


def _check_file_sync(filename, expected_hash):
    """Check file presence and hash in a threadpool worker."""

    full_path = _resolve_media_path(filename)
    if not os.path.exists(full_path):
        return {
            "status": "success",
            "exists": False,
        }

    file_hash = _md5_file_cached(full_path)

    return {
        "status": "success",
        "exists": True,
        "hash_matches": file_hash == expected_hash,
    }


def _decode_canonical_png_tensor(image_payload):
    """Decode canonical base64 PNG payload into a contiguous IMAGE tensor."""
    if not isinstance(image_payload, str) or not image_payload.strip():
        raise ValueError("Field 'image' must be a non-empty base64 PNG string.")

    encoded = image_payload.strip()
    if encoded.startswith("data:"):
        header, sep, data_part = encoded.partition(",")
        if not sep:
            raise ValueError("Field 'image' data URL is malformed.")
        if not header.lower().startswith("data:image/png;base64"):
            raise ValueError("Field 'image' must be a PNG data URL when using data:* format.")
        encoded = data_part

    try:
        png_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Field 'image' is not valid base64 PNG data.") from exc

    if not png_bytes:
        raise ValueError("Field 'image' decoded to empty PNG data.")

    try:
        with Image.open(io.BytesIO(png_bytes)) as img:
            # PNG callbacks must retain alpha just like local IMAGE tensors.
            has_alpha = "A" in img.getbands() or "transparency" in img.info
            img = img.convert("RGBA" if has_alpha else "RGB")
            tensor = pil_to_tensor(img)
        return ensure_contiguous(tensor)
    except Exception as exc:
        raise ValueError(f"Failed to decode PNG image payload: {exc}") from exc


def _decode_audio_payload(audio_payload):
    """Decode canonical audio payload into an AUDIO dict."""
    from ..utils.audio_payload import decode_audio_payload

    return decode_audio_payload(audio_payload)


def _decode_legacy_completion_sync(image_payload, audio_payload):
    """Decode one legacy JSON completion (threadpool)."""
    tensor = _decode_canonical_png_tensor(image_payload) if image_payload is not None else None
    decoded_audio = _decode_audio_payload(audio_payload) if audio_payload is not None else None
    return tensor, decoded_audio


@server.PromptServer.instance.routes.post("/distributed/prepare_job")
async def prepare_job_endpoint(request):
    try:
        data = await request.json()
        multi_job_id = data.get('multi_job_id')
        if not multi_job_id:
            return await handle_api_error(request, "Missing multi_job_id", 400)

        ensure_distributed_state()
        if _job_was_cancelled(multi_job_id):
            # A cancelled load-balanced run's result queue is gone; a late
            # worker must not recreate it.
            return await handle_api_error(request, "job was cancelled", 410)
        async with prompt_server.distributed_jobs_lock:
            if multi_job_id not in prompt_server.distributed_pending_jobs:
                prompt_server.distributed_pending_jobs[multi_job_id] = asyncio.Queue()
        
        debug_log(f"Prepared queue for job {multi_job_id}")
        return web.json_response({"status": "success"})
    except Exception as e:
        return await handle_api_error(request, e)

@server.PromptServer.instance.routes.post("/distributed/clear_memory")
async def clear_memory_endpoint(request):
    debug_log("Received request to clear VRAM.")
    try:
        # Use ComfyUI's prompt server queue system like the /free endpoint does
        if hasattr(server.PromptServer.instance, 'prompt_queue'):
            server.PromptServer.instance.prompt_queue.set_flag("unload_models", True)
            server.PromptServer.instance.prompt_queue.set_flag("free_memory", True)
            debug_log("Set queue flags for memory clearing.")
        
        # Wait a bit for the queue to process
        await asyncio.sleep(MEMORY_CLEAR_DELAY)
        
        # Also do direct cleanup as backup, but with error handling
        import gc
        import comfy.model_management as mm
        
        try:
            mm.unload_all_models()
        except AttributeError as e:
            debug_log(f"Warning during model unload: {e}")
        
        try:
            mm.soft_empty_cache()
        except Exception as e:
            debug_log(f"Warning during cache clear: {e}")
        
        for _ in range(3):
            gc.collect()
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        
        debug_log("VRAM cleared successfully.")
        return web.json_response({"status": "success", "message": "GPU memory cleared."})
    except Exception as e:
        # Even if there's an error, try to do basic cleanup
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        debug_log(f"Partial VRAM clear completed with warning: {e}")
        return web.json_response({"status": "success", "message": "GPU memory cleared (with warnings)"})


@server.PromptServer.instance.routes.post("/distributed/queue")
async def distributed_queue_endpoint(request):
    """Queue a distributed workflow, mirroring the UI orchestration pipeline."""
    try:
        raw_payload = await request.json()
    except Exception as exc:
        return await handle_api_error(request, f"Invalid JSON payload: {exc}", 400)

    try:
        payload = parse_queue_request_payload(raw_payload)
    except ValueError as exc:
        return await handle_api_error(request, exc, 400)

    try:
        prompt_id, prompt_number, worker_count, node_errors = await orchestrate_distributed_execution(
            payload.prompt,
            payload.workflow_meta,
            payload.client_id,
            enabled_worker_ids=payload.enabled_worker_ids,
            delegate_master=payload.delegate_master,
            trace_execution_id=payload.trace_execution_id,
        )
        return web.json_response({
            "prompt_id": prompt_id,
            "number": prompt_number,
            "node_errors": node_errors,
            "worker_count": worker_count,
            "auto_prepare_supported": True,
        })
    except Exception as exc:
        return await handle_api_error(request, exc, 500)

@server.PromptServer.instance.routes.post("/distributed/load_image")
async def load_image_endpoint(request):
    """Load an image or video file and return it as base64 data with hash."""
    try:
        data = await request.json()
        image_path = data.get("image_path")
        
        if not image_path:
            return await handle_api_error(request, "Missing image_path", 400)
        loop = asyncio.get_running_loop()
        payload = await loop.run_in_executor(None, _decode_image_sync, image_path)
        return web.json_response(payload)
    except FileNotFoundError:
        return await handle_api_error(request, f"File not found: {image_path}", 404)
    except PermissionError as e:
        return await handle_api_error(request, e, 403)
    except Exception as e:
        return await handle_api_error(request, e, 500)

@server.PromptServer.instance.routes.post("/distributed/check_file")
async def check_file_endpoint(request):
    """Check if a file exists and matches the given hash."""
    try:
        data = await request.json()
        filename = data.get("filename")
        expected_hash = data.get("hash")
        
        if not filename or not expected_hash:
            return await handle_api_error(request, "Missing filename or hash", 400)
        loop = asyncio.get_running_loop()
        payload = await loop.run_in_executor(None, _check_file_sync, filename, expected_hash)
        return web.json_response(payload)

    except PermissionError as e:
        return await handle_api_error(request, e, 403)
    except Exception as e:
        return await handle_api_error(request, e, 500)


def _job_was_cancelled(multi_job_id):
    try:
        from .orchestration.load_balance_queue import get_load_balance_queue
        return get_load_balance_queue().is_cancelled_job(multi_job_id)
    except Exception:
        return False


def _notify_worker_result(multi_job_id):
    """A worker delivered a final result: its run can be collected and the worker re-probed."""
    try:
        from .orchestration.load_balance_queue import get_load_balance_queue
        queue = get_load_balance_queue()
        queue.result_delivered(multi_job_id)
        queue.wake()
    except Exception as exc:  # never fail a result delivery over the dispatcher
        debug_log(f"Load balance notify skipped: {exc}")


async def _enqueue_worker_items(multi_job_id, items):
    """Put decoded items on the job queue, waiting briefly for the master to create it.

    Returns the queue size after enqueueing, or None if the job never appeared.
    """
    deadline = time.monotonic() + float(JOB_INIT_GRACE_PERIOD)
    while True:
        async with prompt_server.distributed_jobs_lock:
            pending = prompt_server.distributed_pending_jobs.get(multi_job_id)
            if pending is not None:
                for item in items:
                    await pending.put(item)
                size = pending.qsize()
                if any(item.get("is_last") for item in items):
                    _notify_worker_result(multi_job_id)
                return size
        # A cancelled run's queue is gone for good; do not hold the request
        # (and its decoded tensors) for the whole grace period.
        if time.monotonic() > deadline or _job_was_cancelled(multi_job_id):
            return None
        await asyncio.sleep(0.05)


def _decode_compressed_chunk_sync(envelope, parts):
    """Decode a compressed chunk into per-frame IMAGE tensors (threadpool)."""
    if envelope.get("format") == transfer_codec.EXACT_FORMAT:
        return _decode_exact_chunk_sync(envelope, parts)
    frames = transfer_codec.decode_chunk(envelope, parts)
    return [
        ensure_contiguous(torch.from_numpy(transfer_codec.uint8_frame_to_tensor_array(frame)))
        for frame in frames
    ]


def _decode_exact_chunk_sync(envelope, parts):
    """Decode raw exact IMAGE frames, checking each against the envelope geometry."""
    from ..serverless_bridge import codec as bridge_codec
    count, width, height = envelope.get("count"), envelope.get("width"), envelope.get("height")
    for name, value in (("count", count), ("width", width), ("height", height)):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise transfer_codec.TransferCodecError(f"envelope.{name}: expected positive integer")
    descriptors = envelope.get("descriptors")
    if not isinstance(descriptors, list) or len(descriptors) != count or len(parts) != count:
        raise transfer_codec.TransferCodecError(
            f"exact chunk expected {count} descriptors and frames, got "
            f"{len(descriptors) if isinstance(descriptors, list) else 'no'} descriptors and {len(parts)} frames"
        )
    tensors = []
    for descriptor, payload in zip(descriptors, parts):
        if not isinstance(descriptor, dict) or descriptor.get("encoding") != "tensor-le-v1":
            raise transfer_codec.TransferCodecError("exact frames require tensor-le-v1 encoding")
        shape = descriptor.get("shape") if isinstance(descriptor, dict) else None
        if not isinstance(shape, list) or len(shape) != 4 or shape[:3] != [1, height, width]:
            raise transfer_codec.TransferCodecError(
                f"exact frame shape {shape} does not match the envelope's 1x{height}x{width} frames"
            )
        try:
            tensors.append(bridge_codec.decode_payload("IMAGE", descriptor, payload))
        except ValueError as exc:
            raise transfer_codec.TransferCodecError(f"exact frame: {exc}") from None
    return tensors


def _validate_compressed_envelope(envelope):
    errors = []
    if not isinstance(envelope, dict):
        return ["envelope: expected JSON object"]
    for key in ("job_id", "worker_id"):
        value = envelope.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{key}: expected non-empty string")
    start_index = envelope.get("start_index")
    if not isinstance(start_index, int) or isinstance(start_index, bool) or start_index < 0:
        errors.append("start_index: expected non-negative integer")
    if not isinstance(envelope.get("is_last"), bool):
        errors.append("is_last: expected boolean")
    try:
        if transfer_codec.normalize_format(envelope.get("format")) == transfer_codec.LEGACY_FORMAT:
            errors.append("format: legacy_png must be sent as JSON")
    except transfer_codec.TransferCodecError as exc:
        errors.append(f"format: {exc}")
    audio_payload = envelope.get("audio")
    if audio_payload is not None and not isinstance(audio_payload, dict):
        errors.append("audio: expected object when provided")
    return errors


async def _job_complete_compressed(request):
    try:
        form = await request.post()
    except Exception as exc:
        too_large = getattr(web, "HTTPRequestEntityTooLarge", None)
        if too_large is not None and isinstance(exc, too_large):
            return await handle_api_error(
                request, f"Request body exceeds the master's upload limit (--max-upload-size): {exc}", 413)
        return await handle_api_error(request, f"Invalid multipart payload: {exc}", 400)

    raw_envelope = form.get("envelope")
    if isinstance(raw_envelope, (bytes, bytearray)):
        raw_envelope = raw_envelope.decode("utf-8")
    elif hasattr(raw_envelope, "file"):
        raw_envelope = raw_envelope.file.read().decode("utf-8")
    try:
        envelope = json.loads(raw_envelope) if isinstance(raw_envelope, str) else None
    except ValueError as exc:
        return await handle_api_error(request, f"envelope: invalid JSON ({exc})", 400)
    if envelope is None:
        return await handle_api_error(request, "envelope: missing field", 400)

    errors = _validate_compressed_envelope(envelope)
    if errors:
        return await handle_api_error(request, errors, 400)

    parts = []
    for field in form.getall("media", []):
        if hasattr(field, "file"):
            parts.append(field.file.read())
        elif isinstance(field, (bytes, bytearray)):
            parts.append(bytes(field))
        else:
            return await handle_api_error(request, "media: expected binary file parts", 400)

    loop = asyncio.get_running_loop()
    try:
        tensors = await loop.run_in_executor(None, _decode_compressed_chunk_sync, envelope, parts)
        if envelope.get("audio") is not None:
            decoded_audio = await loop.run_in_executor(None, _decode_audio_payload, envelope["audio"])
        else:
            decoded_audio = None
    except ValueError as exc:
        return await handle_api_error(request, exc, 400)

    multi_job_id = envelope["job_id"].strip()
    worker_id = envelope["worker_id"].strip()
    start_index = envelope["start_index"]
    is_last = envelope["is_last"]
    last_pos = len(tensors) - 1
    items = [
        {
            "tensor": tensor,
            "worker_id": worker_id,
            "image_index": start_index + pos,
            "is_last": bool(is_last and pos == last_pos),
            "audio": decoded_audio if pos == last_pos else None,
            "format": envelope["format"],
        }
        for pos, tensor in enumerate(tensors)
    ]

    queue_size = await _enqueue_worker_items(multi_job_id, items)
    if queue_size is None:
        return await handle_api_error(request, "job not initialized", 404)

    debug_log(
        f"job_complete received {envelope['format']} chunk - job_id: {multi_job_id}, worker: {worker_id}, "
        f"frames: {start_index}..{start_index + len(items) - 1}, "
        f"bytes: {sum(len(p) for p in parts)}, is_last: {is_last}, queue_size: {queue_size}"
    )
    return web.json_response({"status": "success", "frames": len(items)})


@server.PromptServer.instance.routes.post("/distributed/job_complete")
async def job_complete_endpoint(request):
    content_type = str(getattr(request, "content_type", "") or "").lower()
    if content_type.startswith("multipart/"):
        try:
            return await _job_complete_compressed(request)
        except Exception as e:
            return await handle_api_error(request, e)

    try:
        data = await request.json()
    except Exception as exc:
        return await handle_api_error(request, f"Invalid JSON payload: {exc}", 400)

    if not isinstance(data, dict):
        return await handle_api_error(request, "Expected a JSON object body", 400)

    try:
        job_id = data.get("job_id")
        worker_id = data.get("worker_id")
        batch_idx = data.get("batch_idx")
        image_payload = data.get("image")
        audio_payload = data.get("audio")
        is_last = data.get("is_last")

        errors = []
        if not isinstance(job_id, str) or not job_id.strip():
            errors.append("job_id: expected non-empty string")
        if not isinstance(worker_id, str) or not worker_id.strip():
            errors.append("worker_id: expected non-empty string")
        if not isinstance(batch_idx, int) or batch_idx < 0:
            errors.append("batch_idx: expected non-negative integer")
        image_provided = image_payload is not None
        audio_provided = audio_payload is not None
        if not image_provided and not audio_provided:
            errors.append("expected at least one of image or audio")
        if image_provided and (not isinstance(image_payload, str) or not image_payload.strip()):
            errors.append("image: expected non-empty base64 PNG string")
        if audio_provided and not isinstance(audio_payload, dict):
            errors.append("audio: expected object when provided")
        if not isinstance(is_last, bool):
            errors.append("is_last: expected boolean")
        if errors:
            return await handle_api_error(request, errors, 400)

        try:
            # base64 + PNG decode of a full frame takes long enough to stall
            # every other request (including other workers' uploads) if it
            # runs on the server loop, as the multipart path already avoids.
            loop = asyncio.get_running_loop()
            tensor, decoded_audio = await loop.run_in_executor(
                None,
                _decode_legacy_completion_sync,
                image_payload if image_provided else None,
                audio_payload if audio_provided else None,
            )
        except ValueError as exc:
            return await handle_api_error(request, exc, 400)
        multi_job_id = job_id.strip()
        worker_id = worker_id.strip()

        queue_size = await _enqueue_worker_items(
            multi_job_id,
            [
                {
                    "tensor": tensor,
                    "worker_id": worker_id,
                    "image_index": int(batch_idx),
                    "is_last": is_last,
                    "audio": decoded_audio,
                    "format": transfer_codec.LEGACY_FORMAT,
                }
            ],
        )
        if queue_size is None:
            return await handle_api_error(request, "job not initialized", 404)

        debug_log(
            f"job_complete received canonical envelope - job_id: {multi_job_id}, "
            f"worker: {worker_id}, batch_idx: {batch_idx}, is_last: {is_last}, "
            f"queue_size: {queue_size}"
        )

        return web.json_response({"status": "success"})
    except Exception as e:
        return await handle_api_error(request, e)
