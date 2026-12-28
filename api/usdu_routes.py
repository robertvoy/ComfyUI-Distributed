import asyncio
import io
import time

from aiohttp import web
from PIL import Image
import server

from ..upscale.job_models import BaseJobState, ImageJobState, TileJobState
from ..upscale.job_store import MAX_PAYLOAD_SIZE, ensure_tile_jobs_initialized
from ..upscale.payload_parsers import _parse_tiles_from_form
from ..utils.logging import debug_log, log
from ..utils.network import handle_api_error


def _decode_full_image_sync(file_field):
    """Read and decode one submitted dynamic-mode image (threadpool)."""
    with Image.open(io.BytesIO(file_field.file.read())) as img:
        return img.convert("RGB")


@server.PromptServer.instance.routes.post("/distributed/heartbeat")
async def heartbeat_endpoint(request):
    try:
        data = await request.json()
        worker_id = data.get('worker_id')
        multi_job_id = data.get('multi_job_id')

        if not worker_id or not multi_job_id:
            return await handle_api_error(request, "Missing worker_id or multi_job_id", 400)

        prompt_server = ensure_tile_jobs_initialized()
        async with prompt_server.distributed_tile_jobs_lock:
            if multi_job_id in prompt_server.distributed_pending_tile_jobs:
                job_data = prompt_server.distributed_pending_tile_jobs[multi_job_id]
                if isinstance(job_data, BaseJobState):
                    job_data.worker_status[worker_id] = time.time()
                    debug_log(f"Heartbeat from worker {worker_id}")
                    return web.json_response({"status": "success"})
                return await handle_api_error(request, "Worker status tracking not available", 400)
            return await handle_api_error(request, "Job not found", 404)
    except Exception as e:
        return await handle_api_error(request, e, 500)


@server.PromptServer.instance.routes.post("/distributed/submit_tiles")
async def submit_tiles_endpoint(request):
    """Endpoint for workers to submit processed tiles in static mode."""
    try:
        content_length = request.headers.get('content-length')
        if content_length and int(content_length) > MAX_PAYLOAD_SIZE:
            return await handle_api_error(request, f"Payload too large: {content_length} bytes", 413)

        data = await request.post()
        multi_job_id = data.get('multi_job_id')
        worker_id = data.get('worker_id')
        is_last = data.get('is_last', 'False').lower() == 'true'

        if multi_job_id is None or worker_id is None:
            return await handle_api_error(request, "Missing multi_job_id or worker_id", 400)

        prompt_server = ensure_tile_jobs_initialized()

        batch_size = int(data.get('batch_size', 0))

        # Handle completion signal
        if batch_size == 0 and is_last:
            async with prompt_server.distributed_tile_jobs_lock:
                if multi_job_id in prompt_server.distributed_pending_tile_jobs:
                    job_data = prompt_server.distributed_pending_tile_jobs[multi_job_id]
                    if not isinstance(job_data, TileJobState):
                        return await handle_api_error(request, "Job not configured for tile submissions", 400)
                    await job_data.queue.put({
                        'worker_id': worker_id,
                        'is_last': True,
                        'tiles': [],
                    })
                    debug_log(f"Received completion signal from worker {worker_id}")
                    return web.json_response({"status": "success"})

        try:
            # PNG decode of a whole chunk of tiles must not block the server loop.
            tiles = await asyncio.get_running_loop().run_in_executor(None, _parse_tiles_from_form, data)
        except ValueError as e:
            return await handle_api_error(request, str(e), 400)

        # Submit tiles to queue
        async with prompt_server.distributed_tile_jobs_lock:
            if multi_job_id in prompt_server.distributed_pending_tile_jobs:
                job_data = prompt_server.distributed_pending_tile_jobs[multi_job_id]
                if not isinstance(job_data, TileJobState):
                    return await handle_api_error(request, "Job not configured for tile submissions", 400)

                q = job_data.queue
                if batch_size > 0 or len(tiles) > 0:
                    await q.put({
                        'worker_id': worker_id,
                        'tiles': tiles,
                        'is_last': is_last,
                    })
                    debug_log(f"Received {len(tiles)} tiles from worker {worker_id} (is_last={is_last})")
                else:
                    await q.put({
                        'worker_id': worker_id,
                        'is_last': True,
                        'tiles': [],
                    })

                return web.json_response({"status": "success"})
            return await handle_api_error(request, "Job not found", 404)
    except Exception as e:
        return await handle_api_error(request, e, 500)


@server.PromptServer.instance.routes.post("/distributed/submit_image")
async def submit_image_endpoint(request):
    """Endpoint for workers to submit processed images in dynamic mode."""
    try:
        content_length = request.headers.get('content-length')
        if content_length and int(content_length) > MAX_PAYLOAD_SIZE:
            return await handle_api_error(request, f"Payload too large: {content_length} bytes", 413)

        data = await request.post()
        multi_job_id = data.get('multi_job_id')
        worker_id = data.get('worker_id')
        is_last = data.get('is_last', 'False').lower() == 'true'

        if multi_job_id is None or worker_id is None:
            return await handle_api_error(request, "Missing multi_job_id or worker_id", 400)

        prompt_server = ensure_tile_jobs_initialized()

        # Handle image submission
        if 'full_image' in data and 'image_idx' in data:
            image_idx = int(data.get('image_idx'))
            # Full upscaled frames are large; decode them off the server loop.
            img = await asyncio.get_running_loop().run_in_executor(
                None, _decode_full_image_sync, data['full_image']
            )

            debug_log(f"Received full image {image_idx} from worker {worker_id}")

            async with prompt_server.distributed_tile_jobs_lock:
                if multi_job_id in prompt_server.distributed_pending_tile_jobs:
                    job_data = prompt_server.distributed_pending_tile_jobs[multi_job_id]
                    if not isinstance(job_data, ImageJobState):
                        return await handle_api_error(request, "Job not configured for image submissions", 400)
                    await job_data.queue.put({
                        'worker_id': worker_id,
                        'image_idx': image_idx,
                        'image': img,
                        'is_last': is_last,
                    })
                    return web.json_response({"status": "success"})

        # Handle completion signal (no image data)
        elif is_last:
            async with prompt_server.distributed_tile_jobs_lock:
                if multi_job_id in prompt_server.distributed_pending_tile_jobs:
                    job_data = prompt_server.distributed_pending_tile_jobs[multi_job_id]
                    if not isinstance(job_data, ImageJobState):
                        return await handle_api_error(request, "Job not configured for image submissions", 400)
                    await job_data.queue.put({
                        'worker_id': worker_id,
                        'is_last': True,
                    })
                    debug_log(f"Received completion signal from worker {worker_id}")
                    return web.json_response({"status": "success"})
        else:
            return await handle_api_error(request, "Missing image data or invalid request", 400)

        return await handle_api_error(request, "Job not found", 404)
    except Exception as e:
        return await handle_api_error(request, e, 500)


def _image_shape_mismatch(master_shape, data):
    """Describe how a worker's [batch, height, width] differs from the master's, or return None.

    Older workers send no ``image_shape`` and are not checked. An unusable one, such as
    the empty batch of an Image Batch Divider with too few frames, never matches.
    """
    if 'image_shape' not in data:
        return None
    worker_shape = data['image_shape']
    if (not isinstance(worker_shape, list) or len(worker_shape) != 3
            or not all(type(value) is int and value > 0 for value in worker_shape)):
        return f"its image shape (batch, height, width) is not usable: {worker_shape!r:.100}"
    if not master_shape or tuple(worker_shape) == master_shape:
        return None
    batch, height, width = worker_shape
    master_batch, master_height, master_width = master_shape
    return (
        f"its image is {width}x{height} (batch {batch}), "
        f"but the master's is {master_width}x{master_height} (batch {master_batch})"
    )


@server.PromptServer.instance.routes.post("/distributed/request_image")
async def request_image_endpoint(request):
    """Endpoint for workers to request tasks (images in dynamic mode, tiles in static mode)."""
    try:
        data = await request.json()
        worker_id = data.get('worker_id')
        multi_job_id = data.get('multi_job_id')

        if not worker_id or not multi_job_id:
            return await handle_api_error(request, "Missing worker_id or multi_job_id", 400)

        prompt_server = ensure_tile_jobs_initialized()
        async with prompt_server.distributed_tile_jobs_lock:
            if multi_job_id in prompt_server.distributed_pending_tile_jobs:
                job_data = prompt_server.distributed_pending_tile_jobs[multi_job_id]
                if not isinstance(job_data, BaseJobState):
                    return await handle_api_error(request, "Invalid job data structure", 500)

                mode = job_data.mode
                if isinstance(job_data, ImageJobState):
                    pending_queue = job_data.pending_images
                elif isinstance(job_data, TileJobState):
                    pending_queue = job_data.pending_tasks
                    # Tile ids and positions only match when both images have the same shape.
                    # A list input reuses the job id for every item, so a worker can ask for its next
                    # item while this one is still open. Once its shape differed it is not on this
                    # item any more: it gets no tiles until the master opens the job again.
                    mismatch = _image_shape_mismatch(job_data.image_shape, data)
                    if mismatch:
                        job_data.refused_workers.setdefault(worker_id, mismatch)
                    refused = job_data.refused_workers.get(worker_id)
                    if refused:
                        # Being one item ahead when no tile is left is not worth a message.
                        if not pending_queue.empty():
                            log(f"USDU Dist: Worker {worker_id} gets no tiles: {refused}")
                        job_data.worker_status.pop(worker_id, None)
                        return web.json_response({"tile_idx": None, "refused": refused})
                else:
                    return await handle_api_error(request, "Invalid job configuration", 400)

                try:
                    # Never wait here: requeues need this same lock to put tasks,
                    # so a timed wait only stalled heartbeats, tile submissions and
                    # the master's own drain for 100 ms per empty poll.
                    task_idx = pending_queue.get_nowait()
                    job_data.assigned_to_workers.setdefault(worker_id, []).append(task_idx)
                    job_data.worker_status[worker_id] = time.time()
                    remaining = pending_queue.qsize()

                    if mode == 'dynamic':
                        debug_log(f"UltimateSDUpscale API - Assigned image {task_idx} to worker {worker_id}")
                        return web.json_response({"image_idx": task_idx, "estimated_remaining": remaining})
                    debug_log(f"UltimateSDUpscale API - Assigned tile {task_idx} to worker {worker_id}")
                    return web.json_response({
                        "tile_idx": task_idx,
                        "estimated_remaining": remaining,
                        "batched_static": job_data.batched_static,
                    })
                except asyncio.QueueEmpty:
                    if mode == 'dynamic':
                        return web.json_response({"image_idx": None})
                    return web.json_response({"tile_idx": None})
            return await handle_api_error(request, "Job not found", 404)
    except Exception as e:
        return await handle_api_error(request, e, 500)


@server.PromptServer.instance.routes.get("/distributed/job_status")
async def job_status_endpoint(request):
    """Endpoint to check if a job is ready."""
    multi_job_id = request.query.get('multi_job_id')
    if not multi_job_id:
        return web.json_response({"ready": False})
    prompt_server = ensure_tile_jobs_initialized()
    async with prompt_server.distributed_tile_jobs_lock:
        job_data = prompt_server.distributed_pending_tile_jobs.get(multi_job_id)
        ready = bool(isinstance(job_data, BaseJobState) and job_data.queue is not None)
        return web.json_response({"ready": ready})
