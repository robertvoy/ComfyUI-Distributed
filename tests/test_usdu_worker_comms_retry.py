"""USDU worker uploads must survive a failed first attempt."""
import asyncio
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import aiohttp
import torch
from aiohttp import web

ROOT = Path(__file__).resolve().parents[1]
PKG = "dist_usdu_comms_testpkg"


def _load_worker_comms(session_holder):
    for name in list(sys.modules):
        if name == PKG or name.startswith(f"{PKG}."):
            del sys.modules[name]
    for name in (PKG, f"{PKG}.utils", f"{PKG}.upscale"):
        package = types.ModuleType(name)
        package.__path__ = []
        sys.modules[name] = package

    logging_module = types.ModuleType(f"{PKG}.utils.logging")
    logging_module.debug_log = lambda *_a, **_k: None
    logging_module.log = lambda *_a, **_k: None
    sys.modules[logging_module.__name__] = logging_module

    network = types.ModuleType(f"{PKG}.utils.network")

    async def get_client_session(**_options):
        return session_holder["session"]

    network.get_client_session = get_client_session
    sys.modules[network.__name__] = network

    constants = types.ModuleType(f"{PKG}.utils.constants")
    constants.TILE_SEND_TIMEOUT = 60.0
    sys.modules[constants.__name__] = constants

    usdu = types.ModuleType(f"{PKG}.utils.usdu_managment")
    usdu.MAX_PAYLOAD_SIZE = 50 * 1024 * 1024

    async def _send_heartbeat_to_master(*_args):
        return None

    usdu._send_heartbeat_to_master = _send_heartbeat_to_master
    sys.modules[usdu.__name__] = usdu

    image_spec = importlib.util.spec_from_file_location(f"{PKG}.utils.image", ROOT / "utils" / "image.py")
    image_module = importlib.util.module_from_spec(image_spec)
    sys.modules[image_spec.name] = image_module
    image_spec.loader.exec_module(image_module)

    spec = importlib.util.spec_from_file_location(f"{PKG}.upscale.worker_comms", ROOT / "upscale" / "worker_comms.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _single_use_form_call():
    """Emulate aiohttp < 3.12, which refuses to process one FormData twice."""
    original = aiohttp.FormData.__call__

    def strict_call(self):
        if getattr(self, "_test_processed", False):
            raise RuntimeError("Form data has been processed already")
        self._test_processed = True
        return original(self)

    return mock.patch.object(aiohttp.FormData, "__call__", strict_call)


class UsduUploadRetryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.received = []
        self.attempts = 0

        async def handler(request):
            self.attempts += 1
            form = await request.post()
            if self.attempts == 1:
                return web.Response(status=503)  # transient failure: must be retried
            # Upload temp files close when the handler returns: read them now.
            self.received.append({key: (value.file.read() if hasattr(value, "file") else value)
                                  for key, value in form.items()})
            return web.json_response({"status": "success"})

        self.work_requests = []

        async def work_handler(request):
            self.work_requests.append(await request.json())
            return web.json_response({"tile_idx": None, "refused": "its image is larger"})

        app = web.Application()
        app.router.add_post("/distributed/submit_tiles", handler)
        app.router.add_post("/distributed/submit_image", handler)
        app.router.add_post("/distributed/request_image", work_handler)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.master_url = f"http://127.0.0.1:{port}"
        self.session = aiohttp.ClientSession()
        self.module = _load_worker_comms({"session": self.session})
        self.comms = self.module.WorkerCommsMixin()
        self.sleep_patch = mock.patch.object(self.module.asyncio, "sleep", new=mock.AsyncMock())
        self.sleep_patch.start()

    async def asyncTearDown(self):
        self.sleep_patch.stop()
        await self.session.close()
        await self.runner.cleanup()

    async def test_tile_chunk_is_resent_after_a_failed_attempt(self):
        tiles = [
            {"tile": torch.full((1, 4, 4, 3), i / 4.0), "tile_idx": i, "x": i * 4, "y": 0,
             "extracted_width": 4, "extracted_height": 4, "batch_idx": 0, "global_idx": i}
            for i in range(3)
        ]
        with _single_use_form_call():
            await self.comms.send_tiles_batch_to_master(
                tiles, "job-1", self.master_url, 8, "worker-abc", is_final_flush=True
            )

        self.assertEqual(self.attempts, 2)
        self.assertEqual(len(self.received), 1)
        form = self.received[0]
        self.assertEqual(form["is_last"], "True")
        self.assertEqual(form["batch_size"], "3")
        metadata = json.loads(form["tiles_metadata"])
        self.assertEqual([meta["tile_idx"] for meta in metadata], [0, 1, 2])
        for offset in range(3):
            self.assertGreater(len(form[f"tile_{offset}"]), 0)

    async def test_full_image_is_resent_after_a_failed_attempt(self):
        from PIL import Image
        image = Image.new("RGB", (8, 8), (10, 20, 30))
        with _single_use_form_call():
            await self.comms._send_full_image_to_master(
                image, 3, "job-2", self.master_url, "worker-abc", True
            )

        self.assertEqual(self.attempts, 2)
        form = self.received[0]
        self.assertEqual(form["image_idx"], "3")
        self.assertGreater(len(form["full_image"]), 0)

    async def test_tile_request_sends_the_image_shape_and_logs_a_refusal(self):
        with mock.patch.object(self.module, "log") as log:
            answer = await self.comms._request_tile_from_master(
                "job-1", self.master_url, "worker-abc", image_shape=(5, 32, 64)
            )

        self.assertEqual(answer, (None, 0, False, True))
        self.assertEqual(self.work_requests, [
            {"worker_id": "worker-abc", "multi_job_id": "job-1", "image_shape": [5, 32, 64]}
        ])
        log.assert_called_once()
        self.assertIn("its image is larger", log.call_args.args[0])


if __name__ == "__main__":
    unittest.main()