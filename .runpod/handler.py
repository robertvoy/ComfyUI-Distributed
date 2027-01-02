"""Prepare a Runpod worker for one ComfyUI workflow, then start it.

What to install comes only from the endpoint's own settings, never from a job:

  CUSTOM_NODES     https://github.com/OWNER/PACK@COMMIT, separated by spaces
  MODELS           FOLDER/FILE=https://...#sha256=CHECKSUM, separated by spaces (checksum optional)
  COMFYUI_VERSION  match your own ComfyUI, for example v0.50.0 (the default)
  HF_TOKEN         only for private or gated Hugging Face models

With a network volume, models are downloaded once and kept there. If setup fails, every
job returns the reason, so the worker doesn't keep restarting and adding to the bill.
"""
import hashlib
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import unquote, urlsplit

COMFY = Path("/comfyui")
VOLUME = Path("/runpod-volume")
START = "/start.sh"
# The version in the Dockerfile. Runpod's base image has an older one that can't receive videos.
DEFAULT_COMFYUI_VERSION = "v0.50.0"
REPOSITORY = Path(__file__).resolve().parents[1]
HANDLER = Path("/handler.py")
IMAGE_HANDLER = Path("/runpod_image_handler.py")
# Connections time out after 60 seconds, so a download this quiet has stopped.
STOPPED_AFTER_SECONDS = 10 * 60


class SetupError(Exception):
    """A problem the endpoint's owner can fix. The message is safe to return to a job."""


def parse_nodes(text):
    """Return [(name, url, ref)]."""
    nodes = []
    for item in text.split():
        match = re.fullmatch(r"(https://github\.com/[\w.-]+/([\w.-]+?)(?:\.git)?)@([\w./-]+)", item)
        if not match or match[2] in {".", ".."} or match[3].startswith("-"):
            raise SetupError(f"CUSTOM_NODES: '{item}' should look like https://github.com/OWNER/PACK@COMMIT")
        nodes.append((match[2], match[1], match[3]))
    return nodes


def parse_models(text):
    """Return [(path inside models/, url, sha256 or None)]."""
    models = []
    for item in text.split():
        target, _, source = item.partition("=")
        target = unquote(target)
        url, _, checksum = source.partition("#sha256=")
        parts = target.split("/")
        if len(parts) < 2 or any(part in {"", ".", ".."} for part in parts) or "\\" in target:
            raise SetupError(f"MODELS: '{target}' should be FOLDER/FILE, such as checkpoints/model.safetensors")
        if urlsplit(url).scheme != "https":
            raise SetupError(f"MODELS: {target} needs an https:// link")
        if checksum and not re.fullmatch(r"[0-9a-fA-F]{64}", checksum):
            raise SetupError(f"MODELS: the checksum for {target} should be 64 characters")
        models.append((target, url, checksum.lower() or None))
    return models


def run(what, *command, cwd=None):
    print(f"setup: {what}", flush=True)
    result = subprocess.run(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        print(result.stdout, flush=True)
        raise SetupError(f"{what} failed: {' '.join(result.stdout.split())[-600:]}")


def install_requirements(what, folder):
    """Install into ComfyUI's Python, without letting a pack replace the image's PyTorch."""
    requirements = folder / "requirements.txt"
    if not requirements.is_file():
        return
    from importlib.metadata import PackageNotFoundError, version
    pins = []
    for name in ("torch", "torchvision", "torchaudio"):
        try:
            pins.append(f"{name}=={version(name)}")
        except PackageNotFoundError:
            pass
    constraints = Path("/tmp/setup-constraints.txt")
    constraints.write_text("\n".join(pins) + "\n")
    run(f"Installing requirements for {what}", "uv", "pip", "install", "--python", sys.executable,
        "--constraint", str(constraints), "-r", str(requirements))


def checkout(folder, url, ref):
    run(f"Downloading {folder.name} at {ref}", "git", "-C", str(folder), "fetch", "-q", "--depth", "1", url, ref)
    run(f"Opening {folder.name}", "git", "-C", str(folder), "checkout", "-q", "--force", "FETCH_HEAD")


def set_comfyui_version(version):
    if not re.fullmatch(r"v?\d+\.\d+\.\d+", version):
        raise SetupError("COMFYUI_VERSION should look like v0.50.0")
    version = "v" + version.lstrip("v")
    if f'"{version[1:]}"' in (COMFY / "comfyui_version.py").read_text():
        return
    checkout(COMFY, "https://github.com/Comfy-Org/ComfyUI.git", f"refs/tags/{version}")
    install_requirements("ComfyUI", COMFY)


def install_node(name, url, ref):
    folder = COMFY / "custom_nodes" / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    run(f"Preparing {name}", "git", "init", "-q", str(folder))
    checkout(folder, url, ref)
    if (folder / ".gitmodules").is_file():
        run(f"Downloading {name} submodules", "git", "-C", str(folder), "submodule", "update", "-q", "--init",
            "--recursive", "--depth", "1")
    install_requirements(name, folder)
    if (folder / "install.py").is_file():
        run(f"Running {name}'s install.py", sys.executable, "install.py", cwd=folder)


class SameHostAuth(urllib.request.HTTPRedirectHandler):
    """Never forward the Hugging Face token to another host, such as its download CDN."""

    def redirect_request(self, request, *args):
        redirected = super().redirect_request(request, *args)
        if redirected and urlsplit(redirected.full_url).netloc != urlsplit(request.full_url).netloc:
            redirected.remove_header("Authorization")
        return redirected


def model_store():
    return VOLUME / "comfyui-distributed" / "models" if VOLUME.is_dir() else COMFY / "downloaded-models"


@contextmanager
def model_lock(directory, *, wait=True):
    """One writer per cache key. Never unlink a lock inode while peers may be waiting.

    Shared storage must support POSIX file locking. Closing the descriptor
    releases ownership even if a worker dies in the middle of a download.
    """
    if not directory.is_relative_to(VOLUME):
        yield True  # Container-local setup has no other writers.
        return
    import fcntl
    locks = directory.parent / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / directory.name).open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if wait:
                raise
            yield False
            return
        except OSError as error:
            raise SetupError("Can't lock the model cache. Use a network volume with file locking.") from error
        yield True


def remove_stopped_downloads():
    """Only remove old partials if no writer owns the cache key."""
    for partial in model_store().glob("*/*.partial"):
        try:
            if time.time() - partial.stat().st_mtime > STOPPED_AFTER_SECONDS:
                with model_lock(partial.parent, wait=False) as acquired:
                    if acquired:
                        partial.unlink()
        except OSError:
            pass  # Another worker finished or removed it.


def fetch_model(path, target, url, checksum):
    """Publish only complete, verified downloads. Caller holds the writer lock."""
    partial = path.with_name(f"{uuid.uuid4().hex}.partial")
    request = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-Distributed"})
    token = os.environ.get("HF_TOKEN", "").strip()
    if token and urlsplit(url).netloc == "huggingface.co":
        request.add_header("Authorization", f"Bearer {token}")
    digest = hashlib.sha256()
    try:
        with urllib.request.build_opener(SameHostAuth).open(request, timeout=60) as response:
            expected, size = response.headers.get("Content-Length"), 0
            with partial.open("wb") as file:
                while chunk := response.read(8 << 20):
                    file.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
        if expected and size != int(expected):
            raise SetupError(f"The download of {target} was cut short")
        if checksum and digest.hexdigest() != checksum:
            raise SetupError(f"{target} doesn't match its checksum")
        os.replace(partial, path)
    except urllib.error.HTTPError as error:
        hint = " Check the link, or add HF_TOKEN if it's private or gated." if error.code in (401, 403, 404) else ""
        raise SetupError(f"Couldn't download {target}: HTTP {error.code}.{hint}") from None
    except OSError as error:
        raise SetupError(f"Couldn't download {target}: {error.strerror or type(error).__name__}") from None
    finally:
        partial.unlink(missing_ok=True)


def verified(path, checksum):
    if not checksum:
        return True
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == checksum


def ensure_model(path, target, url, checksum):
    # Waiters verify the completed file in parallel, not serially under the lock.
    if not path.is_file():
        with model_lock(path.parent):
            if not path.is_file():
                print(f"setup: Downloading {target}", flush=True)
                fetch_model(path, target, url, checksum)
                return
    if verified(path, checksum):
        print(f"setup: {target} is already downloaded", flush=True)
        return
    with model_lock(path.parent):
        # A peer may already have repaired it while we waited.
        if not path.is_file() or not verified(path, checksum):
            print(f"setup: Replacing {target} after checksum mismatch", flush=True)
            fetch_model(path, target, url, checksum)


def download(target, url, checksum):
    """Cache by checksum or source URL, then link only this endpoint's model."""
    key = checksum or "link-" + hashlib.sha256(url.encode()).hexdigest()
    path = model_store() / key / Path(target).name
    path.parent.mkdir(parents=True, exist_ok=True)
    ensure_model(path, target, url, checksum)
    link = COMFY / "models" / target
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(path)


def install_media_support():
    """Let the worker return video frames and audio as well as Runpod's image results."""
    shutil.copytree(REPOSITORY / "serverless_bridge", COMFY / "custom_nodes" / "serverless_bridge", dirs_exist_ok=True)
    if not IMAGE_HANDLER.exists():
        HANDLER.rename(IMAGE_HANDLER)
    shutil.copyfile(REPOSITORY / ".runpod" / "worker.py", HANDLER)


def prepare(settings):
    # Check every setting first, so a typo fails before any download.
    nodes = parse_nodes(settings.get("CUSTOM_NODES", ""))
    models = parse_models(settings.get("MODELS", ""))
    set_comfyui_version(settings.get("COMFYUI_VERSION", "").strip() or DEFAULT_COMFYUI_VERSION)
    for node in nodes:
        install_node(*node)
    remove_stopped_downloads()
    for model in models:
        download(*model)
    install_media_support()


def main():
    # Let an unfinished download clean up when Runpod stops the worker.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        prepare(os.environ)
    except SetupError as error:
        message = f"Worker setup failed. {error}"
    except Exception as error:  # Still answer jobs instead of restarting forever.
        message = f"Worker setup failed unexpectedly ({type(error).__name__}). See the worker's log."
        print(f"setup: {error!r}", flush=True)
    else:
        print("setup: Ready", flush=True)
        os.execv(START, [START])
    print(f"setup: {message}", flush=True)
    import runpod
    runpod.serverless.start({"handler": lambda job: {"error": message}})


if __name__ == "__main__":
    main()
