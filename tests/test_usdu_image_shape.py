"""A worker whose image differs in size or batch count from the master's must get no tiles.

Tile ids and positions are only meaningful for one image shape, so its tiles would land in
the wrong place of the result. These tests use the real job store and ``request_image`` route.
"""
import asyncio
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PKG = "dist_usdu_image_shape_testpkg"


class _FakeResponse:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status = status


class _FakeRequest:
    def __init__(self, json_payload):
        self._json_payload = json_payload

    async def json(self):
        return self._json_payload


class _Routes:
    def post(self, _path):
        return lambda fn: fn

    def get(self, _path):
        return lambda fn: fn


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(f"{PKG}.{name}", ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _build(messages):
    stubs = {}

    def stub(name, **attributes):
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        stubs[name] = module

    async def handle_api_error(_request, error, status=500):
        return _FakeResponse({"status": "error", "message": str(error)}, status=status)

    for name in (PKG, f"{PKG}.api", f"{PKG}.upscale", f"{PKG}.utils"):
        stub(name, __path__=[])
    stub("aiohttp", web=types.SimpleNamespace(json_response=_FakeResponse))
    stub("server", PromptServer=types.SimpleNamespace(instance=types.SimpleNamespace(routes=_Routes())))
    stub(f"{PKG}.utils.logging", debug_log=lambda *_a, **_k: None, log=messages.append)
    stub(f"{PKG}.utils.network", handle_api_error=handle_api_error)
    stub(f"{PKG}.upscale.payload_parsers", _parse_tiles_from_form=lambda _data: [])

    with patch.dict(sys.modules, stubs):
        _load("upscale.job_models", "upscale/job_models.py")
        job_store = _load("upscale.job_store", "upscale/job_store.py")
        routes = _load("api.usdu_routes", "api/usdu_routes.py")
    return job_store, routes


class ImageShapeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.messages = []
        self.job_store, self.routes = _build(self.messages)

    async def _open_job(self, tiles=1, **kwargs):
        """Open a job for worker-a and worker-b and return its state."""
        jobs = self.job_store.ensure_tile_jobs_initialized().distributed_pending_tile_jobs
        jobs.clear()
        await self.job_store.init_static_job_batched("job-1", 5, tiles, ["worker-a", "worker-b"], **kwargs)
        return jobs["job-1"]

    async def _request_tile(self, worker_id="worker-a", **fields):
        response = await self.routes.request_image_endpoint(
            _FakeRequest({"worker_id": worker_id, "multi_job_id": "job-1", **fields})
        )
        self.assertEqual(response.status, 200)
        return response.payload

    async def test_worker_with_another_image_shape_gets_no_tile(self):
        cases = {
            "larger": ([5, 512, 768], "768x512 (batch 5)"),
            "smaller": ([5, 128, 192], "192x128 (batch 5)"),
            "swapped sides": ([5, 384, 256], "256x384 (batch 5)"),
            "batch count": ([1, 256, 384], "384x256 (batch 1)"),
        }
        for name, (shape, description) in cases.items():
            with self.subTest(name):
                self.messages.clear()
                job = await self._open_job(image_shape=(5, 256, 384))

                answer = await self._request_tile(image_shape=shape)

                reason = f"its image is {description}, but the master's is 384x256 (batch 5)"
                self.assertEqual(answer, {"tile_idx": None, "refused": reason})
                self.assertEqual(self.messages, [f"USDU Dist: Worker worker-a gets no tiles: {reason}"])
                self.assertEqual(job.pending_tasks.qsize(), 1)
                self.assertEqual(job.assigned_to_workers["worker-a"], [])
                self.assertEqual(list(job.worker_status), ["worker-b"])  # the master does not wait for it

                answer = await self._request_tile("worker-b", image_shape=[5, 256, 384])
                self.assertEqual(answer["tile_idx"], 0)

    async def test_missing_or_malformed_shape_is_not_checked(self):
        for shape in (None, [], "5x256x384", {"height": 1}, [1, 1], [1, 1, 1, 3], ["1", "1", "1"],
                      [1, 1, None], [1.5, 1, 1], [True, 1, 1], [0, 0, 0], [-1, 1, 1], [[1], 1, 1]):
            with self.subTest(shape=shape):
                await self._open_job(image_shape=(5, 256, 384))
                self.assertEqual((await self._request_tile(image_shape=shape))["tile_idx"], 0)

        await self._open_job(image_shape=(5, 256, 384))
        self.assertEqual((await self._request_tile())["tile_idx"], 0)  # an older worker
        await self._open_job()
        self.assertEqual((await self._request_tile(image_shape=[1, 1, 1]))["tile_idx"], 0)
        self.assertEqual(self.messages, [])

    async def test_empty_queue_is_not_a_refusal(self):
        # A list input reuses the job id for every item, so a worker can already ask for the next one.
        await self._open_job(tiles=0, image_shape=(5, 256, 384))

        self.assertEqual(await self._request_tile(image_shape=[1, 256, 384]), {"tile_idx": None})
        self.assertEqual(self.messages, [])


if __name__ == "__main__":
    unittest.main()
