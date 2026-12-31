"""A cold media file is read from disk once per sync, and that read is uploaded.

Regression for the upstream review: with a 1 s caller deadline, 0.64 s per
local read and a worker that answers at once, the sync must get the upload
through with one disk read (hash and upload from the same bytes), not read
the file a second time and run out of time before contacting the worker.
"""
import asyncio
import builtins
import hashlib
import importlib.util
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

_TESTS_DIR = Path(__file__).resolve().parents[1]

READ_SECONDS = 0.64
CALLER_DEADLINE_SECONDS = 1.0


def _load_media_sync():
    spec = importlib.util.spec_from_file_location(
        "dist_ms_single_read_helper", _TESTS_DIR / "api" / "test_media_sync.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper._load_media_sync_module()


def _md5(data):
    return hashlib.md5(data).hexdigest()


class _Response:
    def __init__(self, data, status=200):
        self.data, self.status = data, status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def json(self):
        return self.data

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")


class _Form:
    def __init__(self):
        self.fields = {}

    def add_field(self, name, value, filename=None, **kwargs):
        self.fields[name] = value
        if filename is not None:
            self.fields["filename"] = filename


class SingleReadUploadTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.ms = _load_media_sync()
        self.tmp = tempfile.TemporaryDirectory(prefix="media-single-read-")
        self.root = Path(self.tmp.name)
        self.source = self.root / "clip.mp4"
        self.data = b"cold video bytes " * 64
        self.source.write_bytes(self.data)
        root = self.root
        self.modules_patch = patch.dict(sys.modules, {
            "folder_paths": types.SimpleNamespace(
                get_annotated_filepath=lambda name: str(root / name),
                get_input_directory=lambda: str(root),
                get_output_directory=lambda: str(root),
                get_temp_directory=lambda: str(root))})
        self.modules_patch.start()
        self.ms._hash_cache.clear()
        self.reads = []
        self.checks, self.uploads = [], []

    async def asyncTearDown(self):
        self.modules_patch.stop()
        self.ms._hash_cache.clear()
        self.tmp.cleanup()

    def _slow_open(self, seconds):
        reads = self.reads

        def _open(path, mode="r", *args, **kwargs):
            if "r" in mode and "b" in mode:
                reads.append(os.path.basename(str(path)))
                time.sleep(seconds)  # a cold local read of a large file
            return builtins.open(path, mode, *args, **kwargs)
        return _open

    def _post(self, url, *, json=None, data=None, **kwargs):
        if url.endswith("/check_file"):
            self.checks.append(dict(json))
            return _Response({"exists": False})  # the worker answers at once: missing
        self.uploads.append((data.fields["subfolder"], data.fields["filename"], data.fields["image"]))
        return _Response({"name": data.fields["filename"], "subfolder": data.fields["subfolder"]})

    def _patches(self, read_seconds):
        return (
            patch.object(self.ms, "open", self._slow_open(read_seconds), create=True),
            patch.object(self.ms, "get_client_session",
                         AsyncMock(return_value=types.SimpleNamespace(post=self._post))),
            patch.object(self.ms, "aiohttp", types.SimpleNamespace(FormData=_Form, ClientTimeout=lambda **kw: kw)),
        )

    async def test_cold_file_is_uploaded_inside_a_short_deadline_with_one_read(self):
        prompt = {"1": {"inputs": {"video": "clip.mp4"}}}
        p_open, p_session, p_aiohttp = self._patches(READ_SECONDS)
        with p_open, p_session, p_aiohttp:
            # The caller bounds the whole sync, as image_list/runtime.py does.
            # The 0.64 s read outlasts the 0.5 s check share, so no check is
            # sent: the bytes from that one read go straight to upload. The
            # check-then-upload path is covered by the ample-budget test below.
            await asyncio.wait_for(
                self.ms.sync_worker_media({"id": "w1"}, prompt, budget_seconds=CALLER_DEADLINE_SECONDS),
                CALLER_DEADLINE_SECONDS,
            )
        self.assertEqual(self.reads, ["clip.mp4"], "the file must be read from disk exactly once")
        self.assertEqual(len(self.uploads), 1)
        self.assertEqual(self.uploads[0][2], self.data)
        self.assertEqual(prompt["1"]["inputs"]["video"], "clip.mp4")

    async def test_checked_cold_file_uploads_the_bytes_it_hashed(self):
        # Fast disk, ample budget: the worker is asked with the hash of the one
        # read, says it lacks the file, and gets those same bytes.
        prompt = {"1": {"inputs": {"image": "clip.mp4 [output]"}}}
        root = self.root
        sys.modules["folder_paths"].get_annotated_filepath = (
            lambda name: str(root / name.replace(" [output]", "")))
        p_open, p_session, p_aiohttp = self._patches(0.0)
        with p_open, p_session, p_aiohttp:
            await self.ms.sync_worker_media({"id": "w1"}, prompt, budget_seconds=30.0)
        digest = _md5(self.data)
        self.assertEqual(self.reads, ["clip.mp4"], "the file must be read from disk exactly once")
        self.assertEqual([c["hash"] for c in self.checks], [digest])
        self.assertEqual(self.uploads, [(f"distributed-media/output/{digest}", "clip.mp4", self.data)])
        self.assertEqual(prompt["1"]["inputs"]["image"], f"distributed-media/output/{digest}/clip.mp4")

    async def test_slow_inline_upload_does_not_cost_later_files_their_check(self):
        # The first file is cold and the worker lacks it: its upload runs inline
        # and takes longer than the whole check share. The second file is one
        # the worker already has: it must still be checked and skipped, not
        # re-uploaded because the upload used up the check clock.
        held = self.root / "held.png"
        held_bytes = b"already on the worker"
        held.write_bytes(held_bytes)
        root = self.root
        sys.modules["folder_paths"].get_annotated_filepath = (
            lambda name: str(root / name.replace(" [output]", "")))
        held_digest = _md5(held_bytes)

        class _SlowUpload(_Response):
            async def __aenter__(self):
                await asyncio.sleep(1.5)  # longer than the 1 s check share
                return self

        def post(url, *, json=None, data=None, **kwargs):
            if url.endswith("/check_file"):
                self.checks.append(dict(json))
                has = json["filename"].endswith("/held.png")
                return _Response({"exists": has, "hash_matches": has})
            self.uploads.append(data.fields["filename"])
            return _SlowUpload({"name": data.fields["filename"], "subfolder": data.fields["subfolder"]})

        prompt = {
            "1": {"inputs": {"image": "clip.mp4 [output]"}},
            "2": {"inputs": {"image": "held.png [output]"}},
        }
        with patch.object(self.ms, "get_client_session",
                          AsyncMock(return_value=types.SimpleNamespace(post=post))), \
             patch.object(self.ms, "aiohttp",
                          types.SimpleNamespace(FormData=_Form, ClientTimeout=lambda **kw: kw)):
            await self.ms.sync_worker_media({"id": "w1"}, prompt, budget_seconds=2.0)

        self.assertEqual([c["filename"].rsplit("/", 1)[-1] for c in self.checks], ["clip.mp4", "held.png"])
        self.assertEqual(self.uploads, ["clip.mp4"], "the file the worker has must not be re-uploaded")
        self.assertEqual(prompt["2"]["inputs"]["image"], f"distributed-media/output/{held_digest}/held.png")


if __name__ == "__main__":
    unittest.main()
