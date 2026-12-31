"""Offline tests for pinned, integrity-checked cloudflared acquisition."""

import hashlib
import importlib
import io
import os
import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE = "dist_binary_testpkg"


def _load_binary_module():
    prefix = _PACKAGE + "."
    for name in list(sys.modules):
        if name == _PACKAGE or name.startswith(prefix):
            del sys.modules[name]
    package = types.ModuleType(_PACKAGE)
    package.__path__ = [str(_REPO_ROOT)]
    sys.modules[_PACKAGE] = package
    utils = types.ModuleType(_PACKAGE + ".utils")
    utils.__path__ = [str(_REPO_ROOT / "utils")]
    sys.modules[utils.__name__] = utils
    cloudflare = types.ModuleType(_PACKAGE + ".utils.cloudflare")
    cloudflare.__path__ = [str(_REPO_ROOT / "utils" / "cloudflare")]
    sys.modules[cloudflare.__name__] = cloudflare
    return importlib.import_module(_PACKAGE + ".utils.cloudflare.binary")


binary_module = _load_binary_module()


class _FakeResponse:
    def __init__(self, payload):
        self._buffer = io.BytesIO(payload)

    def read(self, size=-1):
        return self._buffer.read(size)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self._buffer.close()
        return False


class CloudflareBinaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="cloudflare-binary-test-")
        self.addCleanup(self.tmp.cleanup)
        self.bin_dir = os.path.join(self.tmp.name, "bin")

        env_patch = patch.dict(os.environ, {}, clear=False)
        env_patch.start()
        self.addCleanup(env_patch.stop)
        os.environ.pop("CLOUDFLARED_PATH", None)

        dir_patch = patch.object(
            binary_module, "_get_cloudflared_dir", return_value=self.bin_dir
        )
        dir_patch.start()
        self.addCleanup(dir_patch.stop)

        self._set_platform("Linux", "x86_64")
        self.payloads = {
            ("linux", "amd64"): b"fake-linux-amd64-cloudflared",
            ("linux", "arm64"): b"fake-linux-arm64-cloudflared",
            ("windows", "amd64"): b"fake-windows-amd64-cloudflared",
        }
        self.asset_by_key = {
            ("linux", "amd64"): "cloudflared-linux-amd64",
            ("linux", "arm64"): "cloudflared-linux-arm64",
            ("windows", "amd64"): "cloudflared-windows-amd64.exe",
        }
        self.expected_path = os.path.join(self.bin_dir, "cloudflared")

    def _set_platform(self, system, machine):
        for attr, value in (("system", system), ("machine", machine)):
            patcher = patch.object(binary_module.platform, attr, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _patch_digests(self):
        manifest = {}
        for key, asset in self.asset_by_key.items():
            manifest[key] = (asset, hashlib.sha256(self.payloads[key]).hexdigest())
        patcher = patch.dict(binary_module._PINNED_ASSETS, manifest, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _fake_urlopen(self, payload):
        calls = []

        def urlopen(url, timeout=None):
            calls.append((url, timeout))
            return _FakeResponse(payload)

        return urlopen, calls

    def _write_managed(self, path, payload, mode=0o700):
        os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(payload)
        os.chmod(path, mode)

    def test_pinned_release_assets_and_digests(self):
        self.assertEqual(binary_module.PINNED_CLOUDFLARED_VERSION, "2026.12.2")
        self.assertEqual(
            binary_module._PINNED_ASSETS,
            {
                ("linux", "amd64"): (
                    "cloudflared-linux-amd64",
                    "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2",
                ),
                ("linux", "arm64"): (
                    "cloudflared-linux-arm64",
                    "4dcab96c353485a9b7f3919c2762f2875560553469460c821a696b6f16e2d947",
                ),
                ("windows", "amd64"): (
                    "cloudflared-windows-amd64.exe",
                    "6957105acaf646bd45a85f651057bde93738a7124dc41d6324f8abfe530a7264",
                ),
            },
        )

    def test_operator_path_absolute_regular_executable_is_used(self):
        operator_path = os.path.join(self.tmp.name, "cloudflared-custom")
        with open(operator_path, "wb") as handle:
            handle.write(b"operator binary")
        os.chmod(operator_path, 0o755)
        os.environ["CLOUDFLARED_PATH"] = operator_path

        with patch.object(
            binary_module.request,
            "urlopen",
            side_effect=AssertionError("download must not happen"),
        ) as urlopen:
            self.assertEqual(binary_module.ensure_binary(), operator_path)
        urlopen.assert_not_called()
        self.assertFalse(os.path.exists(self.bin_dir))

    def test_invalid_operator_paths_fail_without_fallback(self):
        missing = os.path.join(self.tmp.name, "missing-cloudflared")
        directory = os.path.join(self.tmp.name, "cloudflared-dir")
        os.mkdir(directory)
        non_executable = os.path.join(self.tmp.name, "cloudflared-noexec")
        with open(non_executable, "wb") as handle:
            handle.write(b"binary")
        os.chmod(non_executable, 0o644)
        symlink = os.path.join(self.tmp.name, "cloudflared-link")
        executable = os.path.join(self.tmp.name, "cloudflared-exec")
        with open(executable, "wb") as handle:
            handle.write(b"binary")
        os.chmod(executable, 0o755)
        try:
            os.symlink(executable, symlink)
        except (OSError, NotImplementedError):
            symlink = None

        cases = {
            "relative": "cloudflared",
            "missing": missing,
            "directory": directory,
            "non-executable": non_executable,
        }
        if symlink is not None:
            cases["symlink"] = symlink

        for label, value in cases.items():
            with self.subTest(label=label):
                os.environ["CLOUDFLARED_PATH"] = value
                with patch.object(
                    binary_module.request,
                    "urlopen",
                    side_effect=AssertionError("download must not happen"),
                ) as urlopen, patch.object(
                    binary_module.shutil,
                    "which",
                    side_effect=AssertionError("PATH lookup must not happen"),
                ) as which:
                    with self.assertRaises(RuntimeError) as caught:
                        binary_module.ensure_binary()
                urlopen.assert_not_called()
                which.assert_not_called()
                message = str(caught.exception)
                self.assertIn("CLOUDFLARED_PATH", message)
                self.assertIn("Install cloudflared 2026.12.2 manually", message)
                self.assertFalse(os.path.exists(self.bin_dir))

    def test_no_path_fallback_when_managed_download_fails(self):
        fake_path_bin = os.path.join(self.tmp.name, "fake-path-bin")
        os.mkdir(fake_path_bin)
        path_binary = os.path.join(fake_path_bin, "cloudflared")
        with open(path_binary, "wb") as handle:
            handle.write(b"unverified PATH binary")
        os.chmod(path_binary, 0o755)
        self._patch_digests()
        os.environ["PATH"] = fake_path_bin

        def failing_urlopen(url, timeout=None):
            raise binary_module.urlerror.URLError("offline")

        with patch.object(binary_module.request, "urlopen", side_effect=failing_urlopen):
            with self.assertRaises(RuntimeError) as caught:
                binary_module.ensure_binary()
        self.assertIn("Failed to download cloudflared 2026.12.2", str(caught.exception))
        self.assertFalse(os.path.exists(self.expected_path))

    def test_unsupported_platforms_fail_with_manual_install_instructions(self):
        for system, machine in (
            ("Darwin", "arm64"),
            ("Darwin", "x86_64"),
            ("Linux", "riscv64"),
            ("Windows", "ARM64"),
        ):
            with self.subTest(system=system, machine=machine):
                with patch.object(binary_module.platform, "system", return_value=system),                         patch.object(binary_module.platform, "machine", return_value=machine),                         patch.object(
                            binary_module.request,
                            "urlopen",
                            side_effect=AssertionError("download must not happen"),
                        ) as urlopen:
                    with self.assertRaises(RuntimeError) as caught:
                        binary_module.ensure_binary()
                urlopen.assert_not_called()
                message = str(caught.exception)
                self.assertIn("not supported", message)
                self.assertIn("2026.12.2", message)
                self.assertIn("CLOUDFLARED_PATH", message)
                self.assertIn("manually", message)
                self.assertFalse(os.path.exists(self.bin_dir))

    @unittest.skipIf(os.name == "nt", "POSIX file modes/symlinks")
    def test_managed_downloads_pinned_urls_and_installs_privately(self):
        self._patch_digests()
        cases = (
            ("Linux", "x86_64", ("linux", "amd64"), "cloudflared"),
            ("Linux", "aarch64", ("linux", "arm64"), "cloudflared"),
            ("Windows", "AMD64", ("windows", "amd64"), "cloudflared.exe"),
        )
        for system, machine, key, filename in cases:
            with self.subTest(key=key):
                bin_dir = os.path.join(self.tmp.name, f"bin-{key[0]}-{key[1]}")
                expected_path = os.path.join(bin_dir, filename)
                payload = self.payloads[key]
                urlopen, calls = self._fake_urlopen(payload)
                with patch.object(binary_module.platform, "system", return_value=system),                         patch.object(binary_module.platform, "machine", return_value=machine),                         patch.object(binary_module, "_get_cloudflared_dir", return_value=bin_dir),                         patch.object(binary_module.request, "urlopen", side_effect=urlopen):
                    result = binary_module.ensure_binary()

                self.assertEqual(result, expected_path)
                self.assertEqual(stat.S_IMODE(os.lstat(bin_dir).st_mode), 0o700)
                self.assertEqual(stat.S_IMODE(os.lstat(expected_path).st_mode), 0o700)
                with open(expected_path, "rb") as handle:
                    self.assertEqual(handle.read(), payload)
                self.assertEqual(os.listdir(bin_dir), [filename])
                self.assertEqual(len(calls), 1)
                url, timeout = calls[0]
                self.assertEqual(
                    url,
                    "https://github.com/cloudflare/cloudflared/releases/download/"
                    f"2026.12.2/{self.asset_by_key[key]}",
                )
                self.assertEqual(timeout, 30)

    @unittest.skipIf(os.name == "nt", "POSIX file modes")
    def test_cached_binary_is_reverified_on_every_launch(self):
        self._patch_digests()
        self._write_managed(self.expected_path, self.payloads[("linux", "amd64")], mode=0o755)
        with patch.object(
            binary_module.request,
            "urlopen",
            side_effect=AssertionError("download must not happen"),
        ) as urlopen:
            self.assertEqual(binary_module.ensure_binary(), self.expected_path)
            self.assertEqual(binary_module.ensure_binary(), self.expected_path)
            urlopen.assert_not_called()
        self.assertEqual(stat.S_IMODE(os.lstat(self.expected_path).st_mode), 0o700)

        with open(self.expected_path, "wb") as handle:
            handle.write(b"tampered cached bytes")
        with patch.object(
            binary_module.request,
            "urlopen",
            side_effect=AssertionError("download must not happen"),
        ) as urlopen:
            with self.assertRaises(RuntimeError) as caught:
                binary_module.ensure_binary()
        urlopen.assert_not_called()
        message = str(caught.exception)
        self.assertIn("SHA-256 mismatch", message)
        self.assertIn("CLOUDFLARED_PATH", message)

    @unittest.skipIf(os.name == "nt", "POSIX symlinks")
    def test_cached_symlink_and_symlinked_directory_are_rejected(self):
        self._patch_digests()
        real_path = os.path.join(self.tmp.name, "real-cloudflared")
        self._write_managed(real_path, self.payloads[("linux", "amd64")], mode=0o700)
        os.makedirs(self.bin_dir, mode=0o700)
        os.symlink(real_path, self.expected_path)
        with patch.object(
            binary_module.request,
            "urlopen",
            side_effect=AssertionError("download must not happen"),
        ) as urlopen:
            with self.assertRaises(RuntimeError) as caught:
                binary_module.ensure_binary()
        urlopen.assert_not_called()
        self.assertIn("symlink", str(caught.exception))
        self.assertIn("CLOUDFLARED_PATH", str(caught.exception))

        symlink_dir = os.path.join(self.tmp.name, "bin-link")
        os.symlink(self.bin_dir, symlink_dir)
        with patch.object(binary_module, "_get_cloudflared_dir", return_value=symlink_dir),                 patch.object(
                    binary_module.request,
                    "urlopen",
                    side_effect=AssertionError("download must not happen"),
                ) as urlopen:
            with self.assertRaises(RuntimeError) as caught:
                binary_module.ensure_binary()
        urlopen.assert_not_called()
        self.assertIn("must not be a symlink", str(caught.exception))

    def test_bad_download_digest_is_rejected_and_staged_file_removed(self):
        self._patch_digests()
        urlopen, calls = self._fake_urlopen(b"malicious or corrupted bytes")
        with patch.object(binary_module.request, "urlopen", side_effect=urlopen):
            with self.assertRaises(RuntimeError) as caught:
                binary_module.ensure_binary()
        self.assertEqual(len(calls), 1)
        self.assertIn("SHA-256 mismatch", str(caught.exception))
        self.assertIn("CLOUDFLARED_PATH", str(caught.exception))
        self.assertFalse(os.path.exists(self.expected_path))
        self.assertEqual(os.listdir(self.bin_dir), [])

    def test_download_network_error_cleans_up_staging(self):
        self._patch_digests()

        def offline(url, timeout=None):
            raise binary_module.urlerror.URLError("no network")

        with patch.object(binary_module.request, "urlopen", side_effect=offline):
            with self.assertRaises(RuntimeError) as caught:
                binary_module.ensure_binary()
        self.assertIn("Failed to download cloudflared 2026.12.2", str(caught.exception))
        self.assertFalse(os.path.exists(self.expected_path))
        self.assertEqual(os.listdir(self.bin_dir), [])

    def test_download_failure_does_not_replace_existing_bad_file_on_direct_download(self):
        self._patch_digests()
        self._write_managed(self.expected_path, b"old bytes", mode=0o600)
        urlopen, _ = self._fake_urlopen(b"still wrong bytes")
        with patch.object(binary_module.request, "urlopen", side_effect=urlopen):
            with self.assertRaises(RuntimeError):
                binary_module._download_cloudflared()
        with open(self.expected_path, "rb") as handle:
            self.assertEqual(handle.read(), b"old bytes")
        self.assertEqual(os.listdir(self.bin_dir), ["cloudflared"])


if __name__ == "__main__":
    unittest.main()
