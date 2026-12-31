"""Windows stat semantics must not let a hash cache serve a stale hash.

On Windows (Python 3.12) st_ctime is the creation time, not the inode change
time, and an in-place write keeps st_ino. A file rewritten in place with
same-length bytes and its mtime restored then has the same stat identity as
before. Both the master's and the worker's hash caches must rehash in that
case. These tests model Windows semantics on any OS: the module's ``os.stat``
pins st_ctime_ns and st_ino to their first values, and the platform check
reports that stat cannot track content changes.
"""
import builtins
import hashlib
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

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
    helper = _load_from(_TESTS_DIR / "api" / "test_media_sync.py", "dist_ms_winsem_helper")
    return helper._load_media_sync_module()


def _load_job_routes():
    real_aiohttp = sys.modules.get("aiohttp")
    helper = _load_from(_TESTS_DIR / "api" / "test_distributed_queue.py", "dist_jr_winsem_helper")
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


class _WindowsLikeOs:
    """The real ``os`` module, except ``stat`` reports Windows-like identity.

    st_ctime_ns is the creation time on Windows, so it stays at its first
    value; an in-place write keeps the file index (st_ino) too.
    """

    name = "nt"

    def __init__(self):
        self._first = {}

    def stat(self, path, *args, **kwargs):
        real = os.stat(path, *args, **kwargs)
        ctime_ns, ino = self._first.setdefault(os.fspath(path), (real.st_ctime_ns, real.st_ino))
        return types.SimpleNamespace(
            st_dev=real.st_dev, st_ino=ino, st_size=real.st_size, st_mode=real.st_mode,
            st_atime_ns=real.st_atime_ns, st_mtime_ns=real.st_mtime_ns, st_ctime_ns=ctime_ns,
            st_atime=real.st_atime, st_mtime=real.st_mtime, st_ctime=ctime_ns / 1e9,
        )

    def __getattr__(self, name):
        return getattr(os, name)


def _rewrite_in_place_same_length(path, data):
    """Overwrite the same file with same-length bytes, then restore the mtime."""
    st = os.stat(path)
    with builtins.open(path, "r+b") as f:
        f.write(data)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    after = os.stat(path)
    assert (after.st_size, after.st_mtime_ns) == (st.st_size, st.st_mtime_ns)


class _WindowsInPlaceRewriteCases:
    module = None

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="media-winsem-")
        self.root = Path(self.tmp.name)
        self.path = str(self.root / "pic.bmp")
        with builtins.open(self.path, "wb") as f:
            f.write(RED)
        self.module._hash_cache.clear()
        self.fake_os = _WindowsLikeOs()
        # Windows: st_ctime is the creation time, so stat cannot see the rewrite.
        self.predicate_patch = patch.object(
            self.module, "_stat_tracks_content_changes", lambda: False, create=True)
        self.patches = [
            patch.object(self.module, "os", self.fake_os),
            self.predicate_patch,
            # Treat the fixture as settled so the warm hash is cacheable.
            patch.object(self.module, "_HASH_RACY_WINDOW_NS", -1, create=True),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.module._hash_cache.clear()
        self.tmp.cleanup()

    def test_in_place_rewrite_with_restored_mtime_returns_the_new_hash(self):
        self.assertEqual(self.hash_of(self.path), _md5(RED))
        before = self.fake_os.stat(self.path)
        _rewrite_in_place_same_length(self.path, BLUE)
        after = self.fake_os.stat(self.path)
        # The modelled metadata cannot tell the two versions apart.
        self.assertEqual(
            (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns),
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
        )
        self.assertEqual(self.hash_of(self.path), _md5(BLUE))

    def test_platform_check_reports_windows_from_os_name(self):
        # Unpatched predicate, read through the module's (Windows-like) os.
        self.predicate_patch.stop()
        self.patches.remove(self.predicate_patch)
        self.assertFalse(self.module._stat_tracks_content_changes())
        self.assertEqual(self.hash_of(self.path), _md5(RED))
        _rewrite_in_place_same_length(self.path, BLUE)
        self.assertEqual(self.hash_of(self.path), _md5(BLUE))


class MasterWindowsSemanticsTests(_WindowsInPlaceRewriteCases, unittest.TestCase):
    module = _load_media_sync()

    def hash_of(self, path):
        return self.module._md5_file_cached(path)


class WorkerWindowsSemanticsTests(_WindowsInPlaceRewriteCases, unittest.TestCase):
    module = _load_job_routes()

    def setUp(self):
        super().setUp()
        root = str(self.root)
        folder_paths = types.SimpleNamespace(
            get_annotated_filepath=lambda name: os.path.join(root, name),
            get_input_directory=lambda: root,
            get_output_directory=lambda: root,
            get_temp_directory=lambda: root,
        )
        p = patch.dict(sys.modules, {"folder_paths": folder_paths})
        p.start()
        self.patches.append(p)

    def hash_of(self, path):
        # Through the route's own helper: which colour does the worker say matches?
        name = os.path.basename(path)
        matches = []
        for data in (RED, BLUE):
            result = self.module._check_file_sync(name, _md5(data))
            self.assertTrue(result["exists"])
            if result["hash_matches"]:
                matches.append(_md5(data))
        self.assertEqual(len(matches), 1, matches)
        return matches[0]


if __name__ == "__main__":
    unittest.main()
