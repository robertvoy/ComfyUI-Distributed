"""Pinned, integrity-checked Cloudflare binary acquisition helpers."""

import hashlib
import hmac
import os
import platform
import shutil
import stat
import tempfile
from urllib import error as urlerror
from urllib import request

from ..logging import debug_log


# Pinned release and trusted SHA-256 digests from the GitHub release asset
# metadata (``gh api repos/cloudflare/cloudflared/releases/tags/2026.12.2``).
PINNED_CLOUDFLARED_VERSION = "2026.12.2"
_PINNED_ASSETS = {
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
}

_MANUAL_INSTALL_HINT = (
    f"Install cloudflared {PINNED_CLOUDFLARED_VERSION} manually from "
    f"https://github.com/cloudflare/cloudflared/releases/tag/"
    f"{PINNED_CLOUDFLARED_VERSION} and set CLOUDFLARED_PATH to the absolute "
    "path of the regular executable file."
)


def _manual_error(message):
    return RuntimeError(f"{message} {_MANUAL_INSTALL_HINT}")


def _get_project_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(__file__)))


def _get_cloudflared_dir():
    return os.path.join(_get_project_root(), "bin")


def _platform_key():
    system = platform.system().lower()
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64", "x64"):
        machine = "amd64"
    elif machine in ("arm64", "aarch64"):
        machine = "arm64"
    return system, machine


def _get_platform_asset():
    key = _platform_key()
    asset = _PINNED_ASSETS.get(key)
    if asset is None:
        system, machine = key
        raise _manual_error(
            f"Managed cloudflared {PINNED_CLOUDFLARED_VERSION} downloads are not "
            f"supported on platform {system}/{machine}."
        )
    return asset


def _get_platform_binary_name():
    return _get_platform_asset()[0]


def _get_binary_path(bin_dir=None):
    bin_dir = bin_dir or _get_cloudflared_dir()
    binary_name = "cloudflared.exe" if platform.system().lower() == "windows" else "cloudflared"
    return os.path.join(bin_dir, binary_name)


def _validate_operator_binary(env_path):
    if not os.path.isabs(env_path):
        raise _manual_error(
            f"CLOUDFLARED_PATH must be an absolute path to a regular executable "
            f"file; got {env_path!r}."
        )
    try:
        st = os.lstat(env_path)
    except OSError as exc:
        raise _manual_error(
            f"CLOUDFLARED_PATH {env_path!r} is not an accessible file: {exc}."
        ) from exc
    if stat.S_ISLNK(st.st_mode):
        raise _manual_error(
            f"CLOUDFLARED_PATH {env_path!r} must be a regular executable file, "
            "not a symlink."
        )
    if not stat.S_ISREG(st.st_mode):
        raise _manual_error(
            f"CLOUDFLARED_PATH {env_path!r} must be a regular executable file."
        )
    if not os.access(env_path, os.X_OK):
        raise _manual_error(
            f"CLOUDFLARED_PATH {env_path!r} is not executable."
        )
    return env_path


def _prepare_private_dir(bin_dir, create):
    try:
        exists = os.path.lexists(bin_dir)
        if exists:
            st = os.lstat(bin_dir)
            if stat.S_ISLNK(st.st_mode):
                raise _manual_error(
                    f"Managed cloudflared directory {bin_dir!r} must not be a symlink."
                )
            if not stat.S_ISDIR(st.st_mode):
                raise _manual_error(
                    f"Managed cloudflared directory {bin_dir!r} is not a directory."
                )
        elif create:
            os.makedirs(bin_dir, mode=0o700, exist_ok=False)
        else:
            return False
        if os.name != "nt":
            os.chmod(bin_dir, 0o700)
        return True
    except RuntimeError:
        raise
    except OSError as exc:
        raise _manual_error(
            f"Cannot prepare private managed cloudflared directory {bin_dir!r}: {exc}."
        ) from exc


def _verify_file_digest(path, expected_digest, description):
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise _manual_error(f"Cannot open {description} {path!r}: {exc}.") from exc
    try:
        with os.fdopen(fd, "rb") as handle:
            st = os.fstat(handle.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise _manual_error(
                    f"{description.capitalize()} {path!r} is not a regular file."
                )
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except RuntimeError:
        raise
    except OSError as exc:
        raise _manual_error(f"Cannot read {description} {path!r}: {exc}.") from exc

    actual = digest.hexdigest()
    if not hmac.compare_digest(actual, expected_digest):
        raise _manual_error(
            f"SHA-256 mismatch for {description} {path!r}: expected "
            f"{expected_digest}, got {actual}. Refusing to use unverified bytes."
        )


def _make_private_executable(path):
    if os.name != "nt":
        try:
            os.chmod(path, 0o700)
        except OSError as exc:
            raise _manual_error(
                f"Cannot make managed cloudflared executable {path!r}: {exc}."
            ) from exc


def _validate_managed_binary(path, expected_digest):
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise _manual_error(
            f"Cannot inspect cached managed cloudflared {path!r}: {exc}."
        ) from exc
    if stat.S_ISLNK(st.st_mode):
        raise _manual_error(
            f"Cached managed cloudflared {path!r} must not be a symlink."
        )
    if not stat.S_ISREG(st.st_mode):
        raise _manual_error(
            f"Cached managed cloudflared {path!r} must be a regular file."
        )
    _verify_file_digest(path, expected_digest, "cached managed cloudflared")
    _make_private_executable(path)


def _fsync_directory(path):
    if os.name == "nt":
        return
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _download_cloudflared():
    asset, expected_digest = _get_platform_asset()
    bin_dir = _get_cloudflared_dir()
    target_path = _get_binary_path(bin_dir)
    _prepare_private_dir(bin_dir, create=True)

    # Refuse to replace a symlink at the destination even if called directly.
    try:
        existing = os.lstat(target_path)
    except FileNotFoundError:
        existing = None
    except OSError as exc:
        raise _manual_error(
            f"Cannot inspect managed cloudflared destination {target_path!r}: {exc}."
        ) from exc
    if existing is not None and stat.S_ISLNK(existing.st_mode):
        raise _manual_error(
            f"Managed cloudflared destination {target_path!r} must not be a symlink."
        )

    url = (
        f"https://github.com/cloudflare/cloudflared/releases/download/"
        f"{PINNED_CLOUDFLARED_VERSION}/{asset}"
    )
    debug_log(f"Downloading cloudflared {PINNED_CLOUDFLARED_VERSION} from {url}")

    fd, tmp_path = tempfile.mkstemp(prefix=".cloudflared-", suffix=".tmp", dir=bin_dir)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        else:
            os.chmod(tmp_path, 0o600)
        try:
            response = request.urlopen(url, timeout=30)
        except Exception:
            os.close(fd)
            fd = -1
            raise
        with response as resp:
            with os.fdopen(fd, "wb") as out:
                fd = -1
                shutil.copyfileobj(resp, out)
                out.flush()
                os.fsync(out.fileno())

        _verify_file_digest(tmp_path, expected_digest, "downloaded cloudflared")
        _make_private_executable(tmp_path)
        os.replace(tmp_path, target_path)
        tmp_path = None
        _fsync_directory(bin_dir)
    except RuntimeError:
        raise
    except (urlerror.URLError, OSError) as exc:
        raise _manual_error(
            f"Failed to download cloudflared {PINNED_CLOUDFLARED_VERSION} for "
            f"{asset}: {exc}."
        ) from exc
    finally:
        if fd != -1:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    debug_log(f"Installed verified cloudflared to {target_path}")
    return target_path


def _ensure_managed_binary():
    _, expected_digest = _get_platform_asset()
    bin_dir = _get_cloudflared_dir()
    target_path = _get_binary_path(bin_dir)
    _prepare_private_dir(bin_dir, create=False)

    try:
        os.lstat(target_path)
    except FileNotFoundError:
        return _download_cloudflared()
    except OSError as exc:
        raise _manual_error(
            f"Cannot inspect cached managed cloudflared {target_path!r}: {exc}."
        ) from exc

    _validate_managed_binary(target_path, expected_digest)
    return target_path


def ensure_binary() -> str:
    """Return a usable cloudflared binary path, downloading a verified copy if needed.

    ``CLOUDFLARED_PATH`` is honored only when it names an absolute regular
    executable file. There is no implicit PATH lookup or unverified fallback.
    """
    env_path = os.environ.get("CLOUDFLARED_PATH")
    if env_path:
        return _validate_operator_binary(env_path)
    return _ensure_managed_binary()
