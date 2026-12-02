"""A retried USDU upload can reach the master twice; completion must count distinct indices.

These tests drive the real ``submit_image`` / ``submit_tiles`` route handlers and the real
result collector, wired to the same job state, so a duplicate delivery goes through the
exact code the maintainer's lost-response case goes through.
"""
import asyncio
import importlib.util
import io
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PKG = "dist_dup_delivery_testpkg"


class _FakeResponse:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status = status


class _FakeRequest:
    def __init__(self, post_payload, headers=None):
        self._post_payload = post_payload
        self.headers = headers or {"content-length": "256"}

    async def post(self):
        return self._post_payload


class _Routes:
    def post(self, _path):
        return lambda fn: fn

    def get(self, _path):
        return lambda fn: fn


class _UploadField:
    def __init__(self, data):
        self.file = io.BytesIO(data)


def _png(color):
    buf = io.BytesIO()
    Image.new("RGB", (2, 2), color).save(buf, format="PNG")
    return buf.getvalue()


def _load(name, relpath, stubs):
    spec = importlib.util.spec_from_file_location(f"{PKG}.{name}", ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"{PKG}.{name}"] = module
    spec.loader.exec_module(module)
    return module


def _build():
    prompt_server = types.SimpleNamespace(
        distributed_tile_jobs_lock=asyncio.Lock(),
        distributed_pending_tile_jobs={},
    )
    stubs = {}

    def pkg(name):
        m = types.ModuleType(name)
        m.__path__ = []
        stubs[name] = m
        return m

    pkg(PKG)
    pkg(f"{PKG}.api")
    pkg(f"{PKG}.upscale")
    pkg(f"{PKG}.utils")

    aiohttp_mod = types.ModuleType("aiohttp")
    aiohttp_mod.web = types.SimpleNamespace(
        json_response=lambda payload, status=200: _FakeResponse(payload, status=status)
    )
    stubs["aiohttp"] = aiohttp_mod

    server_mod = types.ModuleType("server")
    server_mod.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=_Routes()))
    stubs["server"] = server_mod

    comfy_mod = types.ModuleType("comfy")
    mm = types.ModuleType("comfy.model_management")
    mm.processing_interrupted = lambda: False
    mm.InterruptProcessingException = type("InterruptProcessingException", (Exception,), {})
    comfy_mod.model_management = mm
    stubs["comfy"] = comfy_mod
    stubs["comfy.model_management"] = mm

    logging_mod = types.ModuleType(f"{PKG}.utils.logging")
    logging_mod.debug_log = lambda *a, **k: None
    logging_mod.log = lambda *a, **k: None
    stubs[f"{PKG}.utils.logging"] = logging_mod

    network_mod = types.ModuleType(f"{PKG}.utils.network")

    async def handle_api_error(_request, error, status=500):
        return _FakeResponse({"status": "error", "message": str(error)}, status=status)

    network_mod.handle_api_error = handle_api_error
    stubs[f"{PKG}.utils.network"] = network_mod

    constants_mod = types.ModuleType(f"{PKG}.utils.constants")
    constants_mod.DYNAMIC_MODE_MAX_POLL_TIMEOUT = 0.2
    constants_mod.HEARTBEAT_INTERVAL = 1000.0
    stubs[f"{PKG}.utils.constants"] = constants_mod

    config_mod = types.ModuleType(f"{PKG}.utils.config")
    config_mod.get_worker_timeout_seconds = lambda: 1
    stubs[f"{PKG}.utils.config"] = config_mod

    job_store_mod = types.ModuleType(f"{PKG}.upscale.job_store")
    job_store_mod.MAX_PAYLOAD_SIZE = 10 * 1024 * 1024
    job_store_mod.ensure_tile_jobs_initialized = lambda: prompt_server

    async def _mark_task_completed(*_a, **_k):
        return None

    job_store_mod._mark_task_completed = _mark_task_completed
    stubs[f"{PKG}.upscale.job_store"] = job_store_mod

    timeout_mod = types.ModuleType(f"{PKG}.upscale.job_timeout")

    async def _no_requeue(*_a, **_k):
        return 0

    timeout_mod._check_and_requeue_timed_out_workers = _no_requeue
    stubs[f"{PKG}.upscale.job_timeout"] = timeout_mod

    parsers_mod = types.ModuleType(f"{PKG}.upscale.payload_parsers")
    parsers_mod._parse_tiles_from_form = lambda data: list(data["_tiles"])
    stubs[f"{PKG}.upscale.payload_parsers"] = parsers_mod

    with patch.dict(sys.modules, stubs):
        job_models = _load("upscale.job_models", "upscale/job_models.py", stubs)
        sys.modules[f"{PKG}.upscale.job_models"] = job_models
        routes = _load("api.usdu_routes", "api/usdu_routes.py", stubs)
        collector = _load("upscale.result_collector", "upscale/result_collector.py", stubs)
    routes.web = aiohttp_mod.web
    return prompt_server, job_models, routes, collector


def _make_collector(collector_module):
    class Host(collector_module.ResultCollectorMixin):
        async def _check_and_requeue_timed_out_workers(self, *_a, **_k):
            return 0

    return Host()


def _image_form(job_id, idx, *, worker="worker-a", is_last=False):
    return {
        "multi_job_id": job_id,
        "worker_id": worker,
        "image_idx": str(idx),
        "full_image": _UploadField(_png((idx * 40, 0, 0))),
        "is_last": "true" if is_last else "false",
    }


def _pixel(img):
    return img.getpixel((0, 0))


class DuplicateDeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.prompt_server, self.models, self.routes, self.collector_mod = _build()
        self.host = _make_collector(self.collector_mod)

    async def _submit_image(self, job_id, idx, **kw):
        response = await self.routes.submit_image_endpoint(_FakeRequest(_image_form(job_id, idx, **kw)))
        self.assertEqual(response.status, 200)

    async def test_lost_response_frame_retry_still_returns_both_frames(self):
        job_id = "job-lost-response"
        job = self.models.ImageJobState(job_id)
        self.prompt_server.distributed_pending_tile_jobs[job_id] = job

        await self._submit_image(job_id, 0)  # accepted, response dropped
        await self._submit_image(job_id, 0)  # worker retries the same frame
        await self._submit_image(job_id, 1)
        await self._submit_image(job_id, 1, is_last=True)  # completion marker, never reached early

        result = await self.host._async_collect_results(
            job_id, 2, mode="dynamic", remaining_to_collect=2, batch_size=2
        )

        self.assertEqual(sorted(result), [0, 1])
        self.assertEqual(_pixel(result[1]), (40, 0, 0))

    async def test_duplicate_of_frame_collected_in_an_earlier_drain_is_not_counted(self):
        job_id = "job-earlier-drain"
        job = self.models.ImageJobState(job_id)
        earlier = Image.new("RGB", (2, 2), (0, 0, 0))
        job.completed_images[0] = earlier  # drained on a previous master loop pass
        self.prompt_server.distributed_pending_tile_jobs[job_id] = job

        await self._submit_image(job_id, 0)  # late duplicate of an already collected frame
        await self._submit_image(job_id, 1)

        result = await self.host._async_collect_results(
            job_id, 2, mode="dynamic", remaining_to_collect=1, batch_size=2
        )

        self.assertEqual(sorted(result), [0, 1])

    async def test_duplicate_frame_keeps_a_single_result(self):
        job_id = "job-idempotent"
        job = self.models.ImageJobState(job_id)
        self.prompt_server.distributed_pending_tile_jobs[job_id] = job

        await self._submit_image(job_id, 0)
        await self._submit_image(job_id, 0)
        await self._submit_image(job_id, 1, is_last=True)

        result = await self.host._async_collect_results(
            job_id, 1, mode="dynamic", remaining_to_collect=2, batch_size=2
        )

        self.assertEqual(len(result), 2)

    async def test_duplicate_tile_batch_is_harmless_in_static_mode(self):
        job_id = "job-static-dup"
        job = self.models.TileJobState(job_id)
        self.prompt_server.distributed_pending_tile_jobs[job_id] = job

        def tile(idx):
            return {
                "tile_idx": idx, "global_idx": idx, "batch_idx": 0, "x": 0, "y": 0,
                "extracted_width": 2, "extracted_height": 2, "padding": 0,
                "image": Image.new("RGB", (2, 2), (idx, 0, 0)),
            }

        for tiles, is_last in (([tile(0)], False), ([tile(0)], False), ([tile(1)], True)):
            response = await self.routes.submit_tiles_endpoint(_FakeRequest({
                "multi_job_id": job_id, "worker_id": "worker-a", "batch_size": str(len(tiles)),
                "is_last": "true" if is_last else "false", "_tiles": tiles,
            }))
            self.assertEqual(response.status, 200)

        result = await self.host._async_collect_results(job_id, 1, mode="static")

        self.assertEqual(sorted(result), [0, 1])


if __name__ == "__main__":
    unittest.main()
