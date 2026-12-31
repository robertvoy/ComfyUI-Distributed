"""Worker media sync must enforce approved ComfyUI roots before reading bytes."""

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

_TESTS_DIR = Path(__file__).resolve().parents[1]


def _load_media_sync():
    helper_path = _TESTS_DIR / "api" / "test_media_sync.py"
    spec = importlib.util.spec_from_file_location("dist_ms_containment_helper", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper._load_media_sync_module()


class _FolderPaths:
    """Older ComfyUI join-only resolver; containment is enforced by our code."""

    def __init__(self, root):
        self.root = Path(root)
        for kind in ("input", "output", "temp"):
            (self.root / kind).mkdir(parents=True)

    def get_input_directory(self):
        return str(self.root / "input")

    def get_output_directory(self):
        return str(self.root / "output")

    def get_temp_directory(self):
        return str(self.root / "temp")

    def get_annotated_filepath(self, name):
        value = name.replace("\\", "/")
        base = self.root / "input"
        for kind in ("input", "output", "temp"):
            suffix = f" [{kind}]"
            if value.endswith(suffix):
                base = self.root / kind
                value = value[: -len(suffix)]
                break
        return os.path.join(str(base), value)


class MediaSyncContainmentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.ms = _load_media_sync()
        self.tmp = tempfile.TemporaryDirectory(prefix="media-containment-")
        self.root = Path(self.tmp.name)
        self.paths = _FolderPaths(self.root)
        self.outside = self.root / "outside"
        self.outside.mkdir()
        self.secret = self.outside / "secret.png"
        self.secret.write_bytes(b"secret bytes outside approved roots")
        self.modules_patch = patch.dict(sys.modules, {"folder_paths": self.paths})
        self.modules_patch.start()
        self.ms._hash_cache.clear()

    async def asyncTearDown(self):
        self.modules_patch.stop()
        self.ms._hash_cache.clear()
        self.tmp.cleanup()

    def _symlink_or_skip(self, target, link):
        try:
            os.symlink(target, link)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"symlinks unavailable: {exc}")

    async def test_read_helpers_reject_outside_paths_before_hash_or_bytes(self):
        for name in ("../outside/secret.png", str(self.secret)):
            with self.subTest(name=name):
                with patch.object(self.ms, "_md5_file_cached", side_effect=AssertionError("hashed")), \
                     patch.object(self.ms, "_read_file_bytes_sync", side_effect=AssertionError("read")):
                    with self.assertRaises(PermissionError):
                        self.ms._media_file_info_sync(name)
                    with self.assertRaises(PermissionError):
                        self.ms._media_file_for_sync(name)
                    with self.assertRaises(PermissionError):
                        self.ms._load_media_file_sync(name)

    async def test_cached_hash_outside_roots_is_not_served(self):
        with patch.object(self.ms, "_HASH_RACY_WINDOW_NS", -1), \
             patch.object(self.ms, "_stat_tracks_content_changes", lambda: True):
            digest = self.ms._md5_file_cached(str(self.secret))
        self.assertEqual(self.ms._hash_cache[str(self.secret)][1], digest)
        with patch.object(self.ms, "open", side_effect=AssertionError("file was read"), create=True):
            with self.assertRaises(PermissionError):
                self.ms._media_file_info_sync(str(self.secret))
            with self.assertRaises(PermissionError):
                self.ms._media_file_for_sync(str(self.secret))
            with self.assertRaises(PermissionError):
                self.ms._load_media_file_sync(str(self.secret))

    async def test_symlink_escape_is_rejected_before_read(self):
        self._symlink_or_skip(self.secret, self.paths.root / "input" / "link.png")
        with patch.object(self.ms, "_md5_file_cached", side_effect=AssertionError("hashed")), \
             patch.object(self.ms, "_read_file_bytes_sync", side_effect=AssertionError("read")):
            with self.assertRaises(PermissionError):
                self.ms._media_file_info_sync("link.png")
            with self.assertRaises(PermissionError):
                self.ms._media_file_for_sync("link.png")
            with self.assertRaises(PermissionError):
                self.ms._load_media_file_sync("link.png")

    async def test_worker_sync_refuses_symlink_escape_without_read_upload_or_rewrite(self):
        self._symlink_or_skip(self.secret, self.paths.root / "input" / "link.png")
        prompt = {"1": {"inputs": {"image": "link.png"}}}
        upload = AsyncMock()
        has_media = AsyncMock()
        trace = []
        with patch.object(self.ms, "_read_file_bytes_sync", wraps=self.ms._read_file_bytes_sync) as read_bytes, \
             patch.object(self.ms, "_upload_media_to_worker", upload), \
             patch.object(self.ms, "_worker_has_media", has_media), \
             patch.object(self.ms, "trace_info", lambda *args: trace.append(args)):
            await self.ms.sync_worker_media({"id": "w1"}, prompt, trace_execution_id="trace-1")
        read_bytes.assert_not_called()
        upload.assert_not_awaited()
        has_media.assert_not_awaited()
        self.assertEqual(prompt["1"]["inputs"]["image"], "link.png")
        self.assertTrue(any("link.png" in str(call) for call in trace), trace)

    async def test_worker_sync_allows_symlink_to_another_approved_root(self):
        target = self.paths.root / "output" / "real.png"
        target.write_bytes(b"approved output bytes")
        self._symlink_or_skip(target, self.paths.root / "input" / "link.png")
        prompt = {"1": {"inputs": {"image": "link.png"}}}
        upload = AsyncMock(return_value=(True, "uploaded/link.png"))
        with patch.object(self.ms, "_read_file_bytes_sync", wraps=self.ms._read_file_bytes_sync) as read_bytes, \
             patch.object(self.ms, "_upload_media_to_worker", upload), \
             patch.object(self.ms, "_worker_has_media", AsyncMock(return_value=False)):
            await self.ms.sync_worker_media({"id": "w1"}, prompt)
        read_bytes.assert_called_once_with(os.path.realpath(target))
        upload.assert_awaited_once()
        self.assertEqual(upload.await_args.args[2], b"approved output bytes")
        self.assertEqual(prompt["1"]["inputs"]["image"], "uploaded/link.png")


if __name__ == "__main__":
    unittest.main()
