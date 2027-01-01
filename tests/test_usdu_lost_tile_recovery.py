"""Static USDU must finish when a tile assignment never reaches its worker.

The master hands a tile id out in /distributed/request_image. If that response is
lost, the worker retries, gets another tile and later reports is_last; the lost
tile then belongs to nobody. The master has to process it itself instead of
waiting forever.
"""
import importlib.util
import json
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

_spec = importlib.util.spec_from_file_location(
    "usdu_harness_lost_tile", Path(__file__).parent / "helpers" / "usdu_harness.py"
)
usdu_harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(usdu_harness)

WAIT = 15


def _tile_at(x):
    """The 32 px wide tile whose crop, with 8 px of padding, starts at ``x``."""
    return (x + 8) // 32


class LostTileTests(unittest.TestCase):
    def setUp(self):
        self.h = usdu_harness.load("nodes.distributed_upscale", "upscale.modes.static", "upscale.job_store",
                                   "upscale.job_timeout", "api.usdu_routes")
        self.addCleanup(self.h.close)
        self.static = self.h["upscale.modes.static"]
        self.jobs = self.h.prompt_server.distributed_pending_tile_jobs
        processed = self.processed = []  # every tile the master renders

        class Node(self.h["nodes.distributed_upscale"].UltimateSDUpscaleDistributed):
            def process_tiles_batch(self, tile_batch, *_args, **_kwargs):
                processed.append(_tile_at(_args[-2][0]))  # left edge of the region
                return torch.ones_like(tile_batch)

        self.node_class = Node
        self.node = Node()
        self.blended, real_blend = [], self.node.blend_tile

        def blend(canvas, tile, x, y, *args, **kwargs):
            self.blended.append((canvas.info["batch"], _tile_at(x)))
            result = real_blend(canvas, tile, x, y, *args, **kwargs)
            result.info["batch"] = canvas.info["batch"]
            return result

        self.node.blend_tile = blend

    def _run_master(self, worker, batch=1, tiles=4, job_id="job"):
        """Upscale a black strip of 32 px tiles to white; ``worker(job)`` acts as soon as the job is open."""
        real_init, real_to_pil = self.static.init_static_job_batched, self.static.tensor_to_pil
        canvases = iter(range(batch))

        async def init_then_worker_acts(multi_job_id, *args, **kwargs):
            await real_init(multi_job_id, *args, **kwargs)
            worker(self.jobs[multi_job_id])

        def to_pil(tensor, index=0):
            image = real_to_pil(tensor, index)
            if image.size == (32 * tiles, 32):
                image.info["batch"] = next(canvases)
            return image

        def master():
            return self.node._process_master_static_sync(
                torch.zeros(batch, 32, 32 * tiles, 3), None, None, None, None, 1, 1, 1.0, "euler", "normal", 0.5,
                32, 32, 8, 0, True, False, job_id, ["w1", "w2"],
                self.node.calculate_tiles(32 * tiles, 32, 32, 32), tiles,
            )[0]

        with patch.object(self.static, "init_static_job_batched", init_then_worker_acts), \
                patch.object(self.static, "tensor_to_pil", to_pil):
            result = self._finishes(master)
        self.assertEqual(self.jobs, {})
        return result

    def _finishes(self, run):
        outcome = {}

        def target():
            try:
                outcome["result"] = run()
            except BaseException as exc:  # noqa: BLE001 - reported below
                outcome["error"] = exc

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        thread.join(WAIT)
        if thread.is_alive():
            self.h.model_management.interrupted["value"] = True  # let the stuck loop exit
            thread.join(10)
            self.fail("master never finished: the lost tile was waited for forever")
        if "error" in outcome:
            raise outcome["error"]
        return outcome["result"]

    @staticmethod
    def _take(job, worker_id, count):
        for _ in range(count):
            job.assigned_to_workers[worker_id].append(job.pending_tasks.get_nowait())

    def _deliver(self, job, worker_id, tile_ids, is_last=True, frames=(0,), tiles=4):
        job.queue.put_nowait({"worker_id": worker_id, "is_last": is_last, "tiles": [{
            "image": Image.new("RGB", (48, 32), (255,) * 3), "tile_idx": tile, "global_idx": b * tiles + tile,
            "batch_idx": b, "x": max(0, 32 * tile - 8), "y": 0, "extracted_width": 48, "extracted_height": 32,
            "padding": 8} for tile in tile_ids for b in frames]})

    def _later(self, seconds, callback, *args, **kwargs):
        loop = self.h.loop
        loop.call_soon_threadsafe(lambda: loop.call_later(seconds, lambda: callback(*args, **kwargs)))

    def _assert_complete(self, result, rendered, batch=1):
        """All white, and every tile was blended into every image once."""
        self.assertEqual(result.min().item(), 1.0)
        self.assertEqual(sorted(self.processed), rendered)
        self.assertEqual(sorted(self.blended), [(b, tile) for b in range(batch) for tile in range(4)])

    def test_master_renders_a_tile_whose_assignment_was_lost(self):
        for batch in (1, 5):
            with self.subTest(batch=batch):
                self.processed.clear()
                self.blended.clear()

                def worker(job):
                    self._take(job, "w1", 2)  # the reply for tile 0 never arrives
                    self._deliver(job, "w1", [1], frames=range(batch))
                    self._deliver(job, "w2", [])

                self._assert_complete(self._run_master(worker, batch), [0, 2, 3], batch)

    def test_every_lost_tile_is_rendered_once(self):
        def worker(job):
            self._take(job, "w1", 4)
            self._deliver(job, "w1", [])
            self._deliver(job, "w2", [])

        self._assert_complete(self._run_master(worker), [0, 1, 2, 3])

    def test_a_tile_is_not_taken_from_a_worker_that_is_still_rendering(self):
        def worker(job):
            self._take(job, "w1", 1)  # lost
            self._take(job, "w2", 2)
            self._deliver(job, "w1", [])
            self._later(1.5, self._deliver, job, "w2", [1, 2])

        self._assert_complete(self._run_master(worker), [0, 3])

    def test_results_that_are_not_drained_yet_are_not_rendered_again(self):
        real_count, calls = self.static._get_completed_count, []

        async def count(job_id):
            completed = await real_count(job_id)
            calls.append(completed)
            if len(calls) == 1:  # the results arrive right after the master drained the queue
                job = self.jobs[job_id]
                self._deliver(job, "w1", [1])
                job.worker_status.clear()  # w1 was refused for the next item of its list
            return completed

        def worker(job):
            self._take(job, "w1", 2)  # tile 0 is lost
            self._deliver(job, "w2", [])

        with patch.object(self.static, "_get_completed_count", count):
            self._assert_complete(self._run_master(worker), [0, 2, 3])

    def test_a_tile_delivered_for_part_of_the_batch_is_blended_once(self):
        def worker(job):
            self._take(job, "w1", 1)
            self._deliver(job, "w1", [0], frames=(0, 2))
            self._deliver(job, "w2", [])

        self._assert_complete(self._run_master(worker, batch=5), [0, 1, 2, 3], batch=5)

    def test_a_tile_rendered_with_missing_frames_is_rendered_once(self):
        def process(tile_batch, *args, **_kwargs):
            self.processed.append(_tile_at(args[-2][0]))
            return torch.ones_like(tile_batch[:1])  # fewer images than it was given

        self.node.process_tiles_batch = process

        def worker(job):
            self._deliver(job, "w1", [])
            self._deliver(job, "w2", [])

        self._run_master(worker, batch=5)
        self.assertEqual(sorted(self.processed), [0, 1, 2, 3])

    def _ask_for_work(self, worker_id, job_id="job"):
        async def body():
            return {"worker_id": worker_id, "multi_job_id": job_id}
        response = self.h.run(self.h["api.usdu_routes"].request_image_endpoint(types.SimpleNamespace(json=body)))
        return json.loads(response.text)["tile_idx"]

    def test_a_timed_out_worker_that_comes_back_gets_no_tile_the_master_renders(self):
        self.static.HEARTBEAT_INTERVAL = 0.1
        self.h["upscale.job_timeout"].load_config = lambda: {
            "settings": {"worker_timeout_seconds": 1}, "workers": []}  # nothing to probe: it really times out
        real_process, asked = self.node.process_tiles_batch, []

        def process(*args, **kwargs):
            if len(self.processed) == 2:  # the first tile rendered after the time-out
                asked.append(self._ask_for_work("w1"))
            return real_process(*args, **kwargs)

        self.node.process_tiles_batch = process

        def worker(job):
            self._take(job, "w1", 2)
            self._deliver(job, "w2", [])

        self._assert_complete(self._run_master(worker), [0, 1, 2, 3])
        self.assertEqual(asked, [None])

    def test_real_worker_loop_with_a_lost_reply_on_a_list_of_images(self):
        test, lost, worker_is_done = self, [], threading.Event()
        images = [torch.full((5, 64, 64, 3), value) for value in (0.0, 1.0)]  # two list items, one job id

        class Same(self.node_class):
            def process_tiles_batch(self, tile_batch, *_args, **_kwargs):
                return tile_batch

        class Master(Same):
            def process_tiles_batch(self, tile_batch, *_args, **_kwargs):
                worker_is_done.wait(WAIT)
                return tile_batch

        class Worker(Same):
            async def _request_tile_from_master(self, job_id, _url, worker_id, image_shape=None):
                async def body():
                    return {"worker_id": worker_id, "multi_job_id": job_id, "image_shape": list(image_shape)}
                request = types.SimpleNamespace(json=body)
                data = json.loads((await test.h["api.usdu_routes"].request_image_endpoint(request)).text)
                if not lost:
                    lost.append(data["tile_idx"])  # this reply is dropped, so the worker asks again
                    data = json.loads((await test.h["api.usdu_routes"].request_image_endpoint(request)).text)
                return data.get("tile_idx"), 0, True, False

            async def _check_job_status(self, job_id, _url):
                return job_id in test.jobs

            async def _send_heartbeat_to_master(self, *_args):
                pass

            async def send_tiles_batch_to_master(self, tiles, job_id, _url, _padding, worker_id, is_final_flush=False):
                if job_id in test.jobs:
                    test.jobs[job_id].queue.put_nowait({"worker_id": worker_id, "is_last": is_final_flush, "tiles": [
                        {**tile, "image": test.static.tensor_to_pil(tile["tile"], 0)} for tile in tiles]})

        def run(node, image, **role):
            return node.run(image, None, None, None, None, 1, 1, 1.0, "euler", "normal", 0.5, 32, 32, 8, 2,
                            True, False, multi_job_id="job", enabled_worker_ids='["w1"]', **role)[0]

        def worker():
            try:
                for image in images:
                    run(Worker(), image, is_worker=True, master_url="http://master", worker_id="w1")
            finally:
                worker_is_done.set()

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        results = self._finishes(lambda: [run(Master(), image) for image in images])
        thread.join(WAIT)
        self.assertIsNotNone(lost[0])
        for image, result in zip(images, results):
            self.assertTrue(torch.equal(result, image))


if __name__ == "__main__":
    unittest.main()
