"""Shared resolved-folder containment for ComfyUI media references."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils.media_paths import (
    OUTSIDE_MEDIA_ROOTS_MESSAGE,
    MediaRootsUnavailable,
    is_within_media_roots,
    resolve_annotated_media_path,
    resolved_media_roots,
)


class _FolderPaths:
    """Older ComfyUI's join-only path resolver (no containment of its own)."""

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


class ResolvedMediaRootsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="media-paths-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.paths = _FolderPaths(self.root)

    def test_returns_only_the_three_approved_roots_resolved(self):
        roots = resolved_media_roots(self.paths)
        self.assertEqual(set(roots), {"input", "output", "temp"})
        for kind, root in roots.items():
            self.assertEqual(root, os.path.realpath(self.paths.root / kind))

    def test_missing_getter_is_unavailable_not_widened(self):
        incomplete = type("Incomplete", (), {
            "get_input_directory": staticmethod(self.paths.get_input_directory),
            "get_output_directory": staticmethod(self.paths.get_output_directory),
        })()
        with self.assertRaises(MediaRootsUnavailable):
            resolved_media_roots(incomplete)

    def test_strict_requires_the_media_root_to_exist(self):
        missing = type("Missing", (), {
            "get_input_directory": staticmethod(self.paths.get_input_directory),
            "get_output_directory": staticmethod(self.paths.get_output_directory),
            "get_temp_directory": staticmethod(lambda: str(self.root / "absent")),
        })()
        self.assertIn("temp", resolved_media_roots(missing, strict=False))
        with self.assertRaises(MediaRootsUnavailable):
            resolved_media_roots(missing, strict=True)


class ResolveAnnotatedMediaPathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="media-paths-resolve-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.paths = _FolderPaths(self.root)
        self.outside = self.root / "outside"
        self.outside.mkdir()
        self.secret = self.outside / "secret.png"
        self.secret.write_bytes(b"secret")

    def _symlink_or_skip(self, target, link):
        try:
            os.symlink(target, link)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"symlinks unavailable: {exc}")

    def test_resolves_each_root_annotation(self):
        for kind in ("input", "output", "temp"):
            source = self.root / kind / "frame.png"
            source.write_bytes(b"frame")
            resolved = resolve_annotated_media_path("frame.png [{}]".format(kind), self.paths)
            self.assertEqual(resolved, os.path.realpath(source))

    def test_refuses_parent_traversal_when_folder_paths_only_joins(self):
        with self.assertRaises(PermissionError) as ctx:
            resolve_annotated_media_path("../outside/secret.png", self.paths)
        self.assertEqual(str(ctx.exception), OUTSIDE_MEDIA_ROOTS_MESSAGE)

    def test_refuses_absolute_path_outside_roots(self):
        with self.assertRaises(PermissionError):
            resolve_annotated_media_path(str(self.secret), self.paths)

    def test_refuses_comfyui_own_value_error_as_permission_error(self):
        def refuse(_name):
            raise ValueError("Invalid file path")

        self.paths.get_annotated_filepath = refuse
        with self.assertRaises(PermissionError):
            resolve_annotated_media_path("frame.png", self.paths)

    def test_refuses_symlink_inside_root_pointing_outside(self):
        self._symlink_or_skip(self.secret, self.root / "input" / "link.png")
        with self.assertRaises(PermissionError):
            resolve_annotated_media_path("link.png", self.paths)

    def test_allows_symlink_inside_root_pointing_to_another_approved_root(self):
        target = self.root / "output" / "real.png"
        target.write_bytes(b"real")
        self._symlink_or_skip(target, self.root / "input" / "link.png")
        resolved = resolve_annotated_media_path("link.png", self.paths)
        self.assertEqual(resolved, os.path.realpath(target))

    def test_does_not_treat_prefix_sibling_as_inside_root(self):
        sibling = self.root / "input-secret" / "secret.png"
        sibling.parent.mkdir()
        sibling.write_bytes(b"secret")
        self.assertFalse(is_within_media_roots(sibling, resolved_media_roots(self.paths)))

    def test_different_drive_commonpath_error_is_not_inside(self):
        roots = resolved_media_roots(self.paths)
        with patch("utils.media_paths.os.path.commonpath", side_effect=ValueError("different drive")):
            self.assertFalse(is_within_media_roots(self.root / "input" / "frame.png", roots))

    def test_missing_resolver_fails_closed(self):
        broken = type("Broken", (), {
            "get_input_directory": staticmethod(self.paths.get_input_directory),
            "get_output_directory": staticmethod(self.paths.get_output_directory),
            "get_temp_directory": staticmethod(self.paths.get_temp_directory),
        })()
        with self.assertRaises(PermissionError):
            resolve_annotated_media_path("frame.png", broken)


if __name__ == "__main__":
    unittest.main()
