import asyncio, io, json, time
import aiohttp
from PIL import Image
from ..utils.logging import debug_log, log
from ..utils.network import get_client_session
from ..utils.constants import TILE_SEND_TIMEOUT
from ..utils.usdu_managment import MAX_PAYLOAD_SIZE, _send_heartbeat_to_master
from ..utils.image import tensor_to_pil


def _encode_tiles_sync(processed_tiles):
    """PNG-encode processed tiles with their blend metadata (runs in an executor)."""
    encoded = []
    for tile_data in processed_tiles:
        img = tensor_to_pil(tile_data['tile'], 0)
        bio = io.BytesIO()
        # Keep compression low to balance speed and size; adjust if needed
        img.save(bio, format='PNG', compress_level=0)
        encoded.append({
            'bytes': bio.getvalue(),
            'meta': {
                'tile_idx': tile_data['tile_idx'],
                'x': tile_data['x'],
                'y': tile_data['y'],
                'extracted_width': tile_data['extracted_width'],
                'extracted_height': tile_data['extracted_height'],
                **({'batch_idx': tile_data['batch_idx']} if 'batch_idx' in tile_data else {}),
                **({'global_idx': tile_data['global_idx']} if 'global_idx' in tile_data else {}),
            }
        })
    return encoded


async def _post_form_with_retry(url, build_form, description, max_retries=5):
    """POST a multipart form, retrying with backoff.

    ``build_form`` is called once per attempt: aiohttp before 3.12 refuses to
    send a FormData twice ("Form data has been processed already"), so reusing
    one form made every retry fail without reaching the master.
    """
    retry_delay = 0.5
    for attempt in range(max_retries):
        try:
            session = await get_client_session(purpose="callback")
            async with session.post(url, data=build_form()) as response:
                response.raise_for_status()
                return
        except Exception as e:
            if attempt < max_retries - 1:
                debug_log(f"Retry {attempt + 1}/{max_retries} for {description} after error: {e}")
                await asyncio.sleep(retry_delay)
                retry_delay = min(retry_delay * 2, 5.0)
            else:
                log(f"UltimateSDUpscale Worker - Failed to send {description} after {max_retries} attempts: {e}")
                raise


class WorkerCommsMixin:
    async def _send_heartbeat_to_master(self, multi_job_id, master_url, worker_id):
        """Proxy heartbeat helper used by worker processing mixins."""
        await _send_heartbeat_to_master(multi_job_id, master_url, worker_id)

    async def send_tiles_batch_to_master(self, processed_tiles, multi_job_id, master_url, 
                                       padding, worker_id, is_final_flush=False):
        """Send all processed tiles to master, chunked if large."""
        if not processed_tiles:
            if is_final_flush:
                await self._send_tiles_completion_signal(multi_job_id, master_url, worker_id)
            return  # Early exit if empty

        total_tiles = len(processed_tiles)
        debug_log(f"Worker[{worker_id[:8]}] - Preparing to send {total_tiles} tiles (size-aware chunks)")

        # Prepare encoded images and sizes to enable size-aware chunking. This
        # coroutine runs on the server loop, so encode in the executor.
        encoded = await asyncio.get_running_loop().run_in_executor(None, _encode_tiles_sync, processed_tiles)

        # Size-aware chunking
        max_bytes = int(MAX_PAYLOAD_SIZE) - (1024 * 1024)  # 1MB headroom
        url = f"{master_url}/distributed/submit_tiles"
        i = 0
        chunk_index = 0
        while i < total_tiles:
            used = 0
            j = i
            while j < total_tiles:
                # Rough overhead for fields + JSON
                size = len(encoded[j]['bytes']) + 1024
                if used + size > max_bytes and j > i:
                    break
                used += size
                j += 1  # always at least one tile per chunk, even if oversized

            chunk = encoded[i:j]
            is_last = bool(is_final_flush and j >= total_tiles)

            def build_form(chunk=chunk, first=i, is_last=is_last):
                data = aiohttp.FormData()
                data.add_field('multi_job_id', multi_job_id)
                data.add_field('worker_id', str(worker_id))
                data.add_field('padding', str(padding))
                for offset, item in enumerate(chunk):
                    data.add_field(f'tile_{offset}', item['bytes'],
                                   filename=f'tile_{first + offset}.png', content_type='image/png')
                data.add_field('is_last', str(is_last))
                data.add_field('batch_size', str(len(chunk)))
                data.add_field('tiles_metadata', json.dumps([item['meta'] for item in chunk]),
                               content_type='application/json')
                return data

            await _post_form_with_retry(url, build_form, f"tile chunk {chunk_index}")
            debug_log(f"Worker[{worker_id[:8]}] - Sent chunk {chunk_index} ({len(chunk)} tiles, ~{used/1e6:.2f} MB)")
            chunk_index += 1
            i = j

    async def _send_tiles_completion_signal(self, multi_job_id, master_url, worker_id):
        """Send completion signal to master in static mode when no tiles are left."""
        data = aiohttp.FormData()
        data.add_field('multi_job_id', multi_job_id)
        data.add_field('worker_id', str(worker_id))
        data.add_field('is_last', 'true')
        data.add_field('batch_size', '0')

        session = await get_client_session(purpose="callback")
        url = f"{master_url}/distributed/submit_tiles"
        async with session.post(url, data=data) as response:
            response.raise_for_status()
            debug_log(f"Worker {worker_id} sent static completion signal")

    async def _request_work_item_from_master(
        self,
        multi_job_id,
        master_url,
        worker_id,
        endpoint="/distributed/request_image",
        image_shape=None,
    ):
        """Request one work item from master with retry/backoff and total timeout."""
        max_retries = 10
        retry_delay = 0.5
        start_time = time.monotonic()
        url = f"{master_url}{endpoint}"
        payload = {'worker_id': str(worker_id), 'multi_job_id': multi_job_id}
        if image_shape:
            payload['image_shape'] = list(image_shape)

        for attempt in range(max_retries):
            if time.monotonic() - start_time > 30:
                log(f"Total request timeout after 30s for worker {worker_id}")
                return None

            try:
                session = await get_client_session(purpose="callback")
                async with session.post(url, json=payload) as response:
                    if response.status == 200:
                        return await response.json()
                    if response.status == 404:
                        text = await response.text()
                        debug_log(f"Job not found (404), will retry: {text}")
                        await asyncio.sleep(1.0)
                    else:
                        text = await response.text()
                        debug_log(
                            f"Request work item failed ({response.status}) for worker {worker_id}: {text}"
                        )

            except Exception as exc:
                if attempt < max_retries - 1:
                    debug_log(f"Retry {attempt + 1}/{max_retries} after error: {exc}")
                    await asyncio.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, 5.0)
                else:
                    log(f"Failed to request work item after {max_retries} attempts: {exc}")
                    raise

        return None

    async def _request_image_from_master(self, multi_job_id, master_url, worker_id):
        """Request an image index to process from master in dynamic mode."""
        data = await self._request_work_item_from_master(multi_job_id, master_url, worker_id)
        if not data:
            return None, 0
        image_idx = data.get('image_idx')
        estimated_remaining = data.get('estimated_remaining', 0)
        return image_idx, estimated_remaining

    async def _request_tile_from_master(self, multi_job_id, master_url, worker_id, image_shape=None):
        """Request a tile index to process from master in static mode (reusing dynamic infrastructure).

        Returns (tile_idx, estimated_remaining, batched_static, refused).
        """
        data = await self._request_work_item_from_master(
            multi_job_id, master_url, worker_id, image_shape=image_shape
        )
        if not data:
            return None, 0, False, False
        refused = data.get('refused')
        if refused:
            log(f"USDU Dist Worker[{worker_id[:8]}]: Master gives this worker no tiles: {refused}")
        tile_idx = data.get('tile_idx')
        estimated_remaining = data.get('estimated_remaining', 0)
        batched_static = data.get('batched_static', False)
        return tile_idx, estimated_remaining, batched_static, bool(refused)

    async def _send_full_image_to_master(self, image_pil, image_idx, multi_job_id, 
                                        master_url, worker_id, is_last):
        """Send a processed full image back to master in dynamic mode."""
        # Serialize image to PNG
        byte_io = io.BytesIO()
        image_pil.save(byte_io, format='PNG', compress_level=0)
        png_bytes = byte_io.getvalue()

        def build_form():
            data = aiohttp.FormData()
            data.add_field('multi_job_id', multi_job_id)
            data.add_field('worker_id', str(worker_id))
            data.add_field('image_idx', str(image_idx))
            data.add_field('is_last', str(is_last))
            data.add_field('full_image', png_bytes, filename=f'image_{image_idx}.png',
                           content_type='image/png')
            return data

        await _post_form_with_retry(f"{master_url}/distributed/submit_image", build_form, f"image {image_idx}")
        debug_log(f"Successfully sent image {image_idx} to master")

    async def _send_worker_complete_signal(self, multi_job_id, master_url, worker_id):
        """Send completion signal to master in dynamic mode."""
        # Send a dummy request with is_last=True
        data = aiohttp.FormData()
        data.add_field('multi_job_id', multi_job_id)
        data.add_field('worker_id', str(worker_id))
        data.add_field('is_last', 'true')
        # No image data - just completion signal
        
        session = await get_client_session(purpose="callback")
        url = f"{master_url}/distributed/submit_image"
        
        async with session.post(url, data=data) as response:
            response.raise_for_status()
            debug_log(f"Worker {worker_id} sent completion signal")

    async def _check_job_status(self, multi_job_id, master_url):
        """Check if job is ready on the master."""
        try:
            session = await get_client_session(purpose="callback")
            url = f"{master_url}/distributed/job_status?multi_job_id={multi_job_id}"
            async with session.get(url) as response:
                if response.status == 200:
                    data = await response.json()
                    return data.get('ready', False)
                return False
        except Exception as e:
            debug_log(f"Job status check failed: {e}")
            return False

    async def _async_yield(self):
        """Simple async yield to allow event loop processing."""
        await asyncio.sleep(0)