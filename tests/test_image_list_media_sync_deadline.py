"""A slow /check_file must not use up the image-list media sync budget.

Runs the real image-list runtime and the real media_sync module on one
accelerated event loop: loop time runs SCALE times faster than wall time and
the selector waits are scaled to match, so the runtime's 60 s outer timeout
and media_sync's own deadlines are tested as written, in a fraction of a second.
"""
import asyncio
import hashlib
import importlib.util
import selectors
import sys
import time
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

import test_image_list_runtime_boundaries as boundaries

ROOT = Path(__file__).resolve().parents[1]
SCALE = 200.0  # 60 loop-seconds pass in 0.3 wall-clock seconds


class _ScaledSelector:
    def __init__(self, inner, scale):
        self._inner, self._scale = inner, scale

    def select(self, timeout=None):
        if timeout is not None and timeout > 0:
            timeout = timeout / self._scale
        return self._inner.select(timeout)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class AcceleratedLoop(asyncio.SelectorEventLoop):
    def __init__(self, scale):
        super().__init__(selectors.DefaultSelector())
        self._scale = scale
        self._t0 = time.monotonic()
        self._selector = _ScaledSelector(self._selector, scale)

    def time(self):
        return self._t0 + (time.monotonic() - self._t0) * self._scale


class _Response(boundaries.Response):
    pass


class _SlowCheck:
    """Like aiohttp: the request runs until its client timeout, then raises."""

    def __init__(self, timeout):
        self.timeout = timeout

    async def __aenter__(self):
        await asyncio.sleep(self.timeout)
        raise asyncio.TimeoutError("check_file exceeded its client timeout")

    async def __aexit__(self, *_args):
        return None


class _Form:
    def __init__(self):
        self.fields = {}

    def add_field(self, name, value, filename=None, **kwargs):
        self.fields[name] = value
        if filename is not None:
            self.fields["filename"] = filename


class ImageListMediaSyncDeadlineTest(unittest.TestCase):
    def test_upload_happens_inside_the_image_list_budget_when_check_is_slow(self):
        with asyncio.Runner(loop_factory=lambda: AcceleratedLoop(SCALE)) as runner:
            runner.run(self._scenario())

    async def _scenario(self):
        import tempfile

        harness = boundaries.RuntimeBoundaryTests("test_remote_worker_uses_topology_callback_helper")
        await harness.asyncSetUp()
        try:
            await self._run(harness, tempfile)
        finally:
            # The harness registers this as its only cleanup; doCleanups() of an
            # IsolatedAsyncioTestCase needs that class's own runner, so undo it here.
            harness.patch_modules.stop()

    async def _run(self, harness, tempfile):
        loop = asyncio.get_running_loop()
        name = "_image_list_boundaries.api.orchestration.media_sync"
        spec = importlib.util.spec_from_file_location(name, ROOT / "api/orchestration/media_sync.py")
        media = importlib.util.module_from_spec(spec)
        sys.modules["_image_list_boundaries.utils.logging"].debug_log = harness.logs.append
        sys.modules["_image_list_boundaries.utils.trace_logger"] = types.SimpleNamespace(
            trace_debug=lambda *args: None, trace_info=lambda *args: None)
        sys.modules["_image_list_boundaries.utils"].__path__ = [str(ROOT / "utils")]
        sys.modules[name] = media
        spec.loader.exec_module(media)
        media.fetch_worker_path_separator = AsyncMock(return_value="/")
        media.aiohttp = types.SimpleNamespace(FormData=_Form, ClientTimeout=lambda **kw: kw)

        events = []
        real_sync = media.sync_worker_media

        async def timed_sync(*args, **kwargs):
            events.append(("sync-start", loop.time()))
            return await real_sync(*args, **kwargs)

        media.sync_worker_media = timed_sync

        def post(url, *, json=None, data=None, timeout=None, **kwargs):
            total = (timeout or {}).get("total")
            if url.endswith("/check_file"):
                events.append(("check", loop.time(), total))
                # The worker is hashing a large file: slower than any timeout.
                return _SlowCheck(total)
            events.append(("upload", loop.time()))
            return _Response({"name": data.fields["filename"], "subfolder": data.fields["subfolder"]})

        media.get_client_session = AsyncMock(return_value=types.SimpleNamespace(post=post))

        with tempfile.TemporaryDirectory(prefix="image-list-deadline-") as directory:
            root = Path(directory)
            source = root / "output" / "shared" / "ref.png"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"reference image")

            def resolve(filename):
                if filename.endswith(" [output]"):
                    return str(root / "output" / filename[:-len(" [output]")])
                return str(root / "input" / filename)

            sys.modules["folder_paths"] = types.SimpleNamespace(
                get_annotated_filepath=resolve, get_input_directory=lambda: str(root / "input"),
                get_output_directory=lambda: str(root / "output"), get_temp_directory=lambda: str(root / "temp"))
            try:
                try:
                    await harness.rt.run_image_list_job(harness.create(1))
                except Exception as exc:  # A timed-out sync fails the item.
                    events.append(("job-error", repr(exc)))
            finally:
                sys.modules.pop("folder_paths", None)

        starts = [e[1] for e in events if e[0] == "sync-start"]
        uploads = [e[1] for e in events if e[0] == "upload"]
        self.assertTrue(starts, events)
        self.assertTrue(uploads, f"no upload request before the image-list deadline: {events}")
        self.assertLess(uploads[0] - starts[0], 60.0, events)
        digest = hashlib.md5(b"reference image").hexdigest()
        self.assertEqual([p["7"]["inputs"]["image"] for p, _ in harness.prompts],
                         [f"distributed-media/output/{digest}/ref.png"])


if __name__ == "__main__":
    unittest.main()