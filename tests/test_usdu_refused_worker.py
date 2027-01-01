"""What a refused worker does next must not reach the master's image or fail the worker.

The master and worker loops, the job store and the routes are the real ones, over local
HTTP. Only ComfyUI and the sampler, which returns its input, are replaced.
"""
import asyncio
import importlib
import json
import os
import tempfile
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
PKG = "dist_usdu_refused_worker_testpkg"
JOB = "run_1"
WAIT = 20


class _Routes:
    def __getattr__(self, _method):
        return lambda *_args, **_kwargs: (lambda fn: fn)


def _load(loop):
    """Import the real modules with ComfyUI stubbed; ``loop`` plays the server's event loop."""
    model_management = types.SimpleNamespace(
        processing_interrupted=lambda: False,
        throw_exception_if_processing_interrupted=lambda: None,
        InterruptProcessingException=type("InterruptProcessingException", (Exception,), {}),
    )
    comfy = types.ModuleType("comfy")
    comfy.model_management = model_management
    comfy.samplers = types.SimpleNamespace(KSampler=types.SimpleNamespace(SAMPLERS=["euler"], SCHEDULERS=["normal"]))
    prompt_server = types.SimpleNamespace(routes=_Routes(), loop=loop)
    stubs = {
        "server": types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=prompt_server)),
        "execution": types.ModuleType("execution"),
        "comfy": comfy,
        "comfy.model_management": model_management,
        "comfy.samplers": comfy.samplers,
    }
    for name in ("", ".api", ".nodes", ".upscale", ".upscale.modes", ".utils"):
        package = types.ModuleType(PKG + name)
        package.__path__ = [str(ROOT.joinpath(*name.split(".")))]
        stubs[PKG + name] = package

    # Other test files leave stand-ins for aiohttp behind. Restore only what is replaced here:
    # torch and its extensions can not be imported twice.
    replaced = {name for name, module in sys.modules.items()
                if name.split(".")[0] == "aiohttp" and getattr(module, "__file__", None) is None} | set(stubs)
    saved = {name: sys.modules.pop(name) for name in replaced if name in sys.modules}
    sys.modules.update(stubs)
    try:
        modules = types.SimpleNamespace(
            web=importlib.import_module("aiohttp.web"),
            node=importlib.import_module(f"{PKG}.nodes.distributed_upscale").UltimateSDUpscaleDistributed,
            job_store=importlib.import_module(f"{PKG}.upscale.job_store"),
            routes=importlib.import_module(f"{PKG}.api.usdu_routes"),
            network=importlib.import_module(f"{PKG}.utils.network"),
            guard=importlib.import_module(f"{PKG}.utils.request_guard"),
            jobs=prompt_server.distributed_pending_tile_jobs,
        )
        importlib.import_module(f"{PKG}.utils.async_helpers").get_server_loop = lambda: loop
    finally:
        for name in [name for name in sys.modules if name in stubs or name.startswith(PKG)]:
            del sys.modules[name]
        sys.modules.update(saved)
    return modules


def _image(value, height=128, batch=1):
    return torch.full((batch, height, 128, 3), float(value))


class RefusedWorkerTests(unittest.TestCase):
    def setUp(self):
        self.loop = asyncio.new_event_loop()
        thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        thread.start()
        self.addCleanup(self.loop.close)
        self.addCleanup(thread.join, WAIT)
        self.addCleanup(self.loop.call_soon_threadsafe, self.loop.stop)
        self.modules = _load(self.loop)
        self.submitted = []  # (batch size, is_last) of every POST to submit_tiles
        self.after_request = None
        self.master_url = self._run(self._serve())
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        policy = Path(folder.name) / "workers.json"
        policy.touch(mode=0o600)
        policy.write_text(json.dumps({"version": 1, "callbacks": [self.master_url]}))
        policy_env = patch.dict(os.environ, COMFYUI_DISTRIBUTED_POLICY=str(policy))
        policy_env.start()
        self.addCleanup(policy_env.stop)
        self.addCleanup(lambda: self._run(self._stop()))

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(WAIT)

    async def _serve(self):
        web, routes = self.modules.web, self.modules.routes

        async def request_image(request):
            response = await routes.request_image_endpoint(request)
            if self.after_request:
                await self.after_request()
            return response

        async def submit_tiles(request):
            form = await request.post()
            self.submitted.append((int(form["batch_size"]), form["is_last"].lower() == "true"))
            return await routes.submit_tiles_endpoint(request)

        app = web.Application()
        server = types.SimpleNamespace(app=app, routes=web.RouteTableDef())
        self.modules.guard.install_request_guard(server)
        app.add_routes(server.routes)
        app.router.add_get("/distributed/job_status", routes.job_status_endpoint)
        app.router.add_post("/distributed/heartbeat", routes.heartbeat_endpoint)
        app.router.add_post("/distributed/request_image", request_image)
        app.router.add_post("/distributed/submit_tiles", submit_tiles)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        return f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"

    async def _stop(self):
        await self.modules.network.cleanup_client_session()
        await self.runner.cleanup()

    def _open_job(self, batch=1):
        self._run(self.modules.job_store.init_static_job_batched(JOB, batch, 4, ["w1"], image_shape=(batch, 128, 128)))
        return self.modules.jobs[JOB]

    @staticmethod
    def _take_every_tile(job):
        while not job.pending_tasks.empty():
            job.pending_tasks.get_nowait()

    def _upscale(self, image, worker_id="", on_tile=lambda: None):
        """Run the node as ``worker_id``, or as the master, and return its image."""
        class Node(self.modules.node):
            def process_tiles_batch(self, tile_batch, *_args, **_kwargs):
                on_tile()
                return tile_batch

        return Node().run(
            image, None, None, None, None, 1, 1, 1.0, "euler", "normal", 0.5, 64, 64, 8, 0, True, False,
            multi_job_id=JOB, is_worker=bool(worker_id), master_url=self.master_url,
            enabled_worker_ids=json.dumps(["w1"]), worker_id=worker_id,
        )[0]

    def _master_beside(self, image, worker):
        """The master's image when ``worker()`` runs while the master is busy with tile 0."""
        master_has_tile, worker_is_done, result = threading.Event(), threading.Event(), []

        def hold():
            master_has_tile.set()
            worker_is_done.wait(WAIT)

        master = threading.Thread(target=lambda: result.append(self._upscale(image, on_tile=hold)), daemon=True)
        master.start()
        try:
            self.assertTrue(master_has_tile.wait(WAIT))
            worker()
        finally:
            worker_is_done.set()
            master.join(WAIT)
        self.assertEqual(len(result), 1, "the master did not finish")
        return result[0]

    def test_next_list_item_does_not_reach_the_image_the_worker_was_refused_for(self):
        rendered = []

        def list_with_another_first_size():
            self._upscale(_image(0, height=136), "w1", lambda: rendered.append("first"))
            self._upscale(_image(1), "w1", lambda: rendered.append("second"))

        first = self._master_beside(_image(0), list_with_another_first_size)

        self.assertEqual(rendered, [])
        self.assertEqual(first.max().item(), 0.0)  # still black

        second = self._master_beside(_image(0), lambda: self._upscale(_image(1), "w1", lambda: rendered.append("fresh")))

        self.assertEqual(rendered, ["fresh"] * 3)  # the master opened the job again: the worker takes part
        self.assertEqual(second[0, 96:, 96:].min().item(), 1.0)

    def test_empty_batch_takes_no_tile_and_does_not_fail_the_worker(self):
        job = self._open_job()

        image = self._upscale(_image(1, batch=0), "w1", lambda: self.fail("rendered a tile"))

        self.assertEqual(tuple(image.shape), (0, 128, 128, 3))
        self.assertEqual(job.pending_tasks.qsize(), 4)
        self.assertEqual((job.assigned_to_workers, job.worker_status), ({"w1": []}, {}))

    def test_refusal_that_arrives_after_the_job_is_closed_ends_the_worker_normally(self):
        self.after_request = lambda: self.modules.job_store._cleanup_job(JOB)
        for tiles_left in (True, False):
            for image in (_image(1, height=136), _image(1, batch=0)):
                with self.subTest(tiles_left=tiles_left, shape=tuple(image.shape)):
                    job = self._open_job()
                    if not tiles_left:
                        self._take_every_tile(job)

                    self.assertIs(self._upscale(image, "w1"), image)

                    self.assertEqual(self.modules.jobs, {})
                    self.assertEqual(self.submitted, [])

    def test_worker_that_finds_no_tile_left_still_reports_that_it_is_done(self):
        self._take_every_tile(self._open_job())

        self._upscale(_image(1), "w1")

        self.assertEqual(self.submitted, [(0, True)])


if __name__ == "__main__":
    unittest.main()