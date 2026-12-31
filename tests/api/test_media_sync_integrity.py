"""A cached media hash must describe the bytes a worker actually uses.

Regressions for the upstream review of the media hash cache:
- a file replaced (os.replace) or rewritten in place with the same length and
  a restored mtime must be re-hashed, on the master and in the worker's
  check_file;
- when the source changes between the worker check and the upload read, the
  upload and the rewritten prompt must use the hash of the bytes sent.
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

RED = b"BM" + b"\x00\x00\xff" * 40   # same length, different content
BLUE = b"BM" + b"\xff\x00\x00" * 40


def _load_from(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _md5(data):
    return hashlib.md5(data).hexdigest()


def _load_media_sync():
    helper = _load_from(_TESTS_DIR / "api" / "test_media_sync.py", "dist_ms_integrity_helper")
    return helper._load_media_sync_module()


def _load_job_routes():
    real_aiohttp = sys.modules.get("aiohttp")
    helper = _load_from(_TESTS_DIR / "api" / "test_distributed_queue.py", "dist_jr_integrity_helper")
    module = helper._load_job_routes_module()
    _register_media_paths("dist_api_queue_testpkg")
    if real_aiohttp is not None:
        sys.modules["aiohttp"] = real_aiohttp
    return module


def _register_media_paths(package_name):
    path = _TESTS_DIR.parent / "utils" / "media_paths.py"
    name = f"{package_name}.utils.media_paths"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    package = sys.modules.get(f"{package_name}.utils")
    if package is not None:
        package.media_paths = module
    return module


def _counting_open(counter):
    def _open(path, mode="r", *args, **kwargs):
        if "b" in mode and "r" in mode:
            counter.append(str(path))
        return builtins.open(path, mode, *args, **kwargs)
    return _open


def _replace_same_length(path, data):
    """Swap in a new file with the same length and the old mtime."""
    st = os.stat(path)
    tmp = path + ".tmp"
    with builtins.open(tmp, "wb") as f:
        f.write(data)
    os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
    os.replace(tmp, path)
    after = os.stat(path)
    assert (after.st_size, after.st_mtime_ns) == (st.st_size, st.st_mtime_ns)


def _rewrite_in_place_same_length(path, data):
    """Overwrite the same inode with same-length bytes, then restore the mtime."""
    st = os.stat(path)
    with builtins.open(path, "r+b") as f:
        f.write(data)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    after = os.stat(path)
    assert (after.st_size, after.st_mtime_ns) == (st.st_size, st.st_mtime_ns)


class _CacheCases:
    """Shared cases; subclasses supply hash_of(path) and the module to patch."""

    module = None

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="media-integrity-")
        self.root = Path(self.tmp.name)
        self.path = str(self.root / "pic.bmp")
        with builtins.open(self.path, "wb") as f:
            f.write(RED)
        self.module._hash_cache.clear()
        self.opens = []
        self.real_stat_tracks_content_changes = self.module._stat_tracks_content_changes
        # The cache key is tested as on a platform whose stat tracks content
        # changes (POSIX); on Windows the cache is never reused at all.
        self.patches = [
            patch.object(self.module, "open", _counting_open(self.opens), create=True),
            patch.object(self.module, "_stat_tracks_content_changes", lambda: True),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.module._hash_cache.clear()
        self.tmp.cleanup()

    def _hash_twice_then_assert_cached(self):
        # These cache-key cases do not depend on the host's timestamp resolution.
        with patch.object(self.module, "_HASH_RACY_WINDOW_NS", -1):
            self.assertEqual(self.hash_of(self.path), _md5(RED))
            self.assertEqual(self.hash_of(self.path), _md5(RED))
        self.assertEqual(len(self.opens), 1, "an unchanged file must be served from the cache")

    def test_unchanged_file_is_hashed_once(self):
        self._hash_twice_then_assert_cached()

    def test_replaced_file_with_same_length_and_mtime_is_rehashed(self):
        self._hash_twice_then_assert_cached()
        _replace_same_length(self.path, BLUE)
        self.assertEqual(self.hash_of(self.path), _md5(BLUE))

    def test_in_place_rewrite_with_same_length_and_mtime_is_rehashed(self):
        with patch.object(self.module, "_stat_tracks_content_changes", self.real_stat_tracks_content_changes):
            tracks = self.module._stat_tracks_content_changes()
            self.assertEqual(tracks, os.name != "nt")
            if tracks:
                # Warm a genuinely settled file. With the guard disabled, a
                # same-tick rewrite can share the original ctime on POSIX.
                stat = os.stat(self.path)
                settled_at = max(stat.st_mtime_ns, stat.st_ctime_ns) + self.module._HASH_RACY_WINDOW_NS + 1
                remaining_ns = settled_at - time.time_ns()
                if remaining_ns > 0:
                    time.sleep(remaining_ns / 1_000_000_000)
            self.assertEqual(self.hash_of(self.path), _md5(RED))
            self.assertEqual(self.hash_of(self.path), _md5(RED))
            self.assertEqual(len(self.opens), 1 if tracks else 2)
            _rewrite_in_place_same_length(self.path, BLUE)
            self.assertEqual(self.hash_of(self.path), _md5(BLUE))

    def test_recently_modified_file_is_not_cached(self):
        # With the default guard, a file written just now may still be
        # changing within one timestamp tick: hash it again next time.
        self.hash_of(self.path)
        self.hash_of(self.path)
        self.assertEqual(len(self.opens), 2)


class MasterHashCacheIntegrityTests(_CacheCases, unittest.TestCase):
    module = _load_media_sync()

    def hash_of(self, path):
        return self.module._md5_file_cached(path)


class WorkerCheckFileIntegrityTests(_CacheCases, unittest.TestCase):
    module = _load_job_routes()

    def setUp(self):
        super().setUp()
        root = str(self.root)
        self.folder_paths = types.SimpleNamespace(
            get_annotated_filepath=lambda name: os.path.join(root, name),
            get_input_directory=lambda: root,
            get_output_directory=lambda: root,
            get_temp_directory=lambda: root,
        )
        p = patch.dict(sys.modules, {"folder_paths": self.folder_paths})
        p.start()
        self.patches.append(p)

    def hash_of(self, path):
        # Go through the route's own sync helper: answer "matches?" for both colours.
        name = os.path.basename(path)
        for data in (RED, BLUE):
            result = self.module._check_file_sync(name, _md5(data))
            self.assertTrue(result["exists"])
            if result["hash_matches"]:
                return _md5(data)
        return None


# ---------------------------------------------------------------------------
# Case 2: the source changes between the worker check and the upload read.

class _Form:
    def __init__(self):
        self.fields = {}

    def add_field(self, name, value, **kwargs):
        self.fields[name] = value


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


class CheckThenUploadRaceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.ms = _load_media_sync()
        self.tmp = tempfile.TemporaryDirectory(prefix="media-race-")
        self.root = Path(self.tmp.name)
        for kind in ("input", "output", "temp"):
            (self.root / kind).mkdir(parents=True, exist_ok=True)
        (self.root / "output" / "shared").mkdir(parents=True, exist_ok=True)
        self.source = self.root / "output" / "shared" / "ref.png"
        self.source.write_bytes(b"old frame bytes")
        root = self.root

        def resolve(name):
            if name.endswith(" [output]"):
                return str(root / "output" / name[:-len(" [output]")])
            return str(root / "input" / name)

        self.modules_patch = patch.dict(sys.modules, {
            "folder_paths": types.SimpleNamespace(
                get_annotated_filepath=resolve,
                get_input_directory=lambda: str(root / "input"),
                get_output_directory=lambda: str(root / "output"),
                get_temp_directory=lambda: str(root / "temp"))})
        self.modules_patch.start()
        self.ms._hash_cache.clear()

    async def asyncTearDown(self):
        self.modules_patch.stop()
        self.tmp.cleanup()

    async def test_upload_and_prompt_use_hash_of_bytes_sent(self):
        new_bytes = b"NEW frame bytes, longer than before"
        checks, uploads = [], []
        worker_files = {}

        def post(url, *, json=None, data=None, **kwargs):
            if url.endswith("/check_file"):
                checks.append(dict(json))
                # The user saves a new frame while the master waits on the worker.
                self.source.write_bytes(new_bytes)
                return _Response({"exists": False})
            sent = data.fields["image"]
            path = f"{data.fields['subfolder']}/{data.fields['filename']}"
            worker_files[path] = sent
            uploads.append(path)
            return _Response({"name": data.fields["filename"], "subfolder": data.fields["subfolder"]})

        class Form(_Form):
            def add_field(self, name, value, filename=None, **kwargs):
                super().add_field(name, value)
                if filename is not None:
                    self.fields["filename"] = filename

        prompt = {"1": {"inputs": {"image": "shared/ref.png [output]"}}}
        with patch.object(self.ms, "get_client_session", AsyncMock(return_value=types.SimpleNamespace(post=post))), \
             patch.object(self.ms, "aiohttp", types.SimpleNamespace(FormData=Form, ClientTimeout=lambda **kw: kw)):
            await self.ms.sync_worker_media({"id": "w1"}, prompt)

        self.assertEqual(checks[0]["hash"], _md5(b"old frame bytes"))
        self.assertEqual(len(uploads), 1)
        final_path = prompt["1"]["inputs"]["image"]
        # The prompt references the uploaded file, and that file's path names
        # the hash of the bytes the worker received.
        self.assertIn(final_path, worker_files)
        self.assertEqual(worker_files[final_path], new_bytes)
        self.assertEqual(final_path, f"distributed-media/output/{_md5(new_bytes)}/ref.png")

    async def test_files_after_the_check_budget_are_uploaded_without_a_check_hash(self):
        # A slow check on the first file spends the check share of the budget;
        # the second file must then go straight to upload: not hashed for a
        # check (that time belongs to the upload) and not checked. Each file
        # is read from disk once: the first for its check hash (and that read
        # is uploaded), the second only for its upload.
        second = self.root / "output" / "shared" / "second.png"
        second.write_bytes(b"second file bytes")
        checks, uploads = [], []
        opens = []
        hashed = []
        real_for_sync = self.ms._media_file_for_sync

        def recording_for_sync(filename, hash_deadline=None):
            result = real_for_sync(filename, hash_deadline)
            if result[1] is not None:
                hashed.append(os.path.basename(result[0]))
            return result

        class _SlowResponse(_Response):
            async def __aenter__(self):
                await asyncio.sleep(5.0)  # longer than the whole check share (1 s)
                return self

        def post(url, *, json=None, data=None, **kwargs):
            if url.endswith("/check_file"):
                checks.append(json["filename"])
                return _SlowResponse({"exists": True, "hash_matches": True})
            uploads.append(data.fields["filename"])
            return _Response({"name": data.fields["filename"], "subfolder": data.fields["subfolder"]})

        class Form(_Form):
            def add_field(self, name, value, filename=None, **kwargs):
                super().add_field(name, value)
                if filename is not None:
                    self.fields["filename"] = filename

        prompt = {
            "1": {"inputs": {"image": "shared/ref.png [output]"}},
            "2": {"inputs": {"image": "shared/second.png [output]"}},
        }
        with patch.object(self.ms, "get_client_session", AsyncMock(return_value=types.SimpleNamespace(post=post))), \
             patch.object(self.ms, "aiohttp", types.SimpleNamespace(FormData=Form, ClientTimeout=lambda **kw: kw)), \
             patch.object(self.ms, "open", _counting_open(opens), create=True), \
             patch.object(self.ms, "_media_file_for_sync", recording_for_sync):
            await self.ms.sync_worker_media({"id": "w1"}, prompt, budget_seconds=2.0)

        self.assertEqual(len(checks), 1, "only the first file is checked")
        self.assertEqual(hashed, ["ref.png"], "the second file is not hashed for a check")
        self.assertEqual(sorted(os.path.basename(p) for p in opens), ["ref.png", "second.png"],
                         "each file is read once; the second is not hashed for a check")
        self.assertEqual(sorted(uploads), ["ref.png", "second.png"])
        self.assertEqual(prompt["2"]["inputs"]["image"],
                         f"distributed-media/output/{_md5(b'second file bytes')}/second.png")


if __name__ == "__main__":
    unittest.main()
