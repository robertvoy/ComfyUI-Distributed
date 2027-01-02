"""Answer Runpod jobs: images with Runpod's own handler, video and audio with the media bridge.

The setup in handler.py installs this file as /handler.py, which Runpod's start script runs,
and keeps Runpod's original next to it as runpod_image_handler.py.
"""
import asyncio
import os
import signal
import sys
from pathlib import Path

import requests
import runpod

sys.path.insert(0, "/comfyui/custom_nodes")
import runpod_image_handler as images  # noqa: E402
from serverless_bridge.handler import MediaExecutionUncertain, execute_media_request  # noqa: E402

COMFY_URL = "http://127.0.0.1:8188"
COMFY = Path("/comfyui")
PID_FILE = Path("/tmp/comfyui.pid")
# Runpod's own execution timeout ends a job first.
TIMEOUT_SECONDS = 24 * 60 * 60
TOO_LARGE = ("The result is too large to send back. For video, set transfer_format to h264 on the Distributed Collector. "
             "If it already is, use fewer frames, a smaller size or a lower transfer_quality.")
# There is one ComfyUI process per container. A cancellation can retire it.
_slot = asyncio.Lock()
_stopped = False


def latest_history():
    """Return (prompt ID, entry) for ComfyUI's newest finished job."""
    try:
        history = requests.get(f"{COMFY_URL}/history", params={"max_items": 1}, timeout=10).json()
        return next(iter(history.items()), (None, {}))
    except (requests.RequestException, ValueError, AttributeError):
        return None, {}


def failure_reason(error, previous_id):
    """Explain a failed job in terms of the workflow."""
    if getattr(error, "detail", ""):
        return f"ComfyUI rejected the workflow. {error.detail}"
    if "JSON limit" in str(error) or "JSON byte limit" in str(error):
        return TOO_LARGE
    prompt_id, entry = latest_history()
    if prompt_id and prompt_id != previous_id:
        for name, detail in (entry.get("status") or {}).get("messages", []):
            if name == "execution_error":
                message = " ".join(str(detail.get("exception_message", "")).split())
                if detail.get("node_type") == "MediaExportV1" and "limit" in message:
                    return f"{TOO_LARGE} ({message})"
                return f"{detail.get('node_type')} (node {detail.get('node_id')}) failed: {message}"[:1000]
    return f"{type(error).__name__}: {error}"[:1000]


async def stop_comfyui():
    """Kill ComfyUI and wait until it is gone, so an unfinished job can't affect the next one."""
    global _stopped
    _stopped = True
    try:
        pid = int(PID_FILE.read_text())
        if pid <= 1:
            return
        os.kill(pid, signal.SIGKILL)
    except (OSError, ValueError):
        return
    for _ in range(100):
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except OSError:
            return
        if state in {"Z", "X"}:
            return
        await asyncio.sleep(0.1)


async def image_job(job):
    # The stock handler blocks in requests and ws.recv(). Keep the Runpod SDK's
    # stop listener runnable. Cancelling to_thread does NOT stop ComfyUI or the
    # thread, so never admit another job on that worker, even if it returns late.
    try:
        async with asyncio.timeout(TIMEOUT_SECONDS):
            result = await asyncio.to_thread(images.handler, job)
    except asyncio.CancelledError:
        result = {"error": "Image job cancelled."}
    except TimeoutError:
        result = {"error": "Image job timed out."}
    except Exception as error:
        result = {"error": f"Image handler failed ({type(error).__name__}). See the worker's log."}
    # Stock success (including partial output with warnings) follows a lookup
    # of this prompt's history. Its error replies don't carry that proof, and
    # may even hide a lost POST acknowledgement. Never guess from /queue.
    if isinstance(result, dict) and not result.get("error") and isinstance(result.get("images"), list):
        return result
    await stop_comfyui()
    if not isinstance(result, dict) or not result.get("error"):
        result = {"error": "Invalid response from the image handler."}
    return {**result, "refresh_worker": True}


async def handler(job):
    async with _slot:
        if _stopped:
            return {"error": "This worker is being replaced. Send the job again.", "refresh_worker": True}
        request = job.get("input")
        if not isinstance(request, dict) or "media" not in request:
            return await image_job(job)
        return await media_job(request)


async def media_job(request):
    if not await asyncio.to_thread(images.check_server, f"{COMFY_URL}/", images.COMFY_API_AVAILABLE_MAX_RETRIES,
                                   images.COMFY_API_AVAILABLE_INTERVAL_MS):
        await stop_comfyui()
        return {"error": "ComfyUI didn't start. See the worker's log.", "refresh_worker": True}
    previous_id, _ = await asyncio.to_thread(latest_history)
    try:
        return await execute_media_request(
            request, comfy_url=COMFY_URL, input_dir=COMFY / "input", temp_dir=COMFY / "temp",
            timeout_seconds=TIMEOUT_SECONDS)
    except MediaExecutionUncertain as error:
        # ComfyUI may still be running this job. Stop it, then have Runpod replace the worker.
        print(f"media: {error}", flush=True)
        reason = failure_reason(error.__cause__ or error, previous_id)
        await stop_comfyui()
        return {"error": f"{reason} (ComfyUI was still busy, so this worker is being replaced.)", "refresh_worker": True}
    except Exception as error:
        reason = failure_reason(error, previous_id)
        print(f"media: {reason}", flush=True)
        return {"error": reason}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
