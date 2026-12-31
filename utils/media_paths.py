"""Shared resolved-folder containment for ComfyUI media references.

ComfyUI exposes exactly three media roots: input, output and temp. Every
local-media read in this extension must resolve the reference through
``folder_paths`` and then require the real path (after following symlinks) to
remain beneath one of those resolved roots.
"""

import os


MEDIA_ROOT_NAMES = ("input", "output", "temp")
OUTSIDE_MEDIA_ROOTS_MESSAGE = "Path is outside ComfyUI's input, output and temp folders"


class MediaRootsUnavailable(RuntimeError):
    """One of ComfyUI's approved media directories could not be resolved."""


def resolved_media_roots(folder_paths, *, strict=False):
    """Return ``{kind: resolved_root}`` for ComfyUI's approved media folders.

    Only the input, output and temp getters are consulted; other ComfyUI
    folders (models, previews, user directories, ...) never become allowed
    roots. ``strict`` additionally requires each root to exist, preserving the
    serverless transport's previous ``Path.resolve(strict=True)`` behaviour.
    """
    roots = {}
    for kind in MEDIA_ROOT_NAMES:
        getter = getattr(folder_paths, f"get_{kind}_directory", None)
        if not callable(getter):
            raise MediaRootsUnavailable(f"ComfyUI {kind} directory is unavailable")
        try:
            raw_root = getter()
            if not isinstance(raw_root, (str, os.PathLike)):
                raise TypeError("media root must be path-like")
            raw_root = os.fspath(raw_root)
            if not raw_root:
                raise ValueError("media root is empty")
            root = os.path.realpath(raw_root)
            if strict and not os.path.exists(root):
                raise OSError("media root does not exist")
        except Exception:
            raise MediaRootsUnavailable(f"ComfyUI {kind} directory is unavailable") from None
        roots[kind] = root
    return roots


def _is_within(root, candidate):
    try:
        common = os.path.commonpath(
            (os.path.normcase(root), os.path.normcase(candidate))
        )
    except ValueError:
        return False  # Different drive on Windows.
    return common == os.path.normcase(root)


def is_within_media_roots(path, roots):
    """True when real path ``path`` is equal to or beneath an approved root."""
    candidate = os.path.realpath(os.fspath(path))
    root_values = roots.values() if isinstance(roots, dict) else roots
    for root in root_values:
        if _is_within(os.path.realpath(os.fspath(root)), candidate):
            return True
    return False


def resolve_annotated_media_path(filename, folder_paths=None):
    """Resolve one annotated media reference inside ComfyUI's approved roots.

    ``folder_paths.get_annotated_filepath`` selects input/output/temp from the
    reference's annotation. The resulting path is realpath-resolved so a
    symlink inside an approved root that points outside it is refused. Any
    refusal (including ComfyUI's own ``ValueError`` containment error) is
    reported as ``PermissionError``.
    """
    if folder_paths is None:
        import folder_paths
    try:
        roots = resolved_media_roots(folder_paths)
    except MediaRootsUnavailable:
        raise PermissionError(OUTSIDE_MEDIA_ROOTS_MESSAGE) from None

    resolver = getattr(folder_paths, "get_annotated_filepath", None)
    if not callable(resolver):
        raise PermissionError(OUTSIDE_MEDIA_ROOTS_MESSAGE)
    try:
        joined = resolver(filename)
        candidate = os.fspath(joined)
    except (ValueError, TypeError):
        raise PermissionError(OUTSIDE_MEDIA_ROOTS_MESSAGE) from None

    full_path = os.path.realpath(candidate)
    if not is_within_media_roots(full_path, roots):
        raise PermissionError(OUTSIDE_MEDIA_ROOTS_MESSAGE)
    return full_path
