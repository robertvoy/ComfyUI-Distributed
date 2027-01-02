"""The Runpod Hub template in .runpod/."""
import hashlib
import importlib.util
import io
import json
import os
import sys
import threading
import time
import types
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1] / ".runpod"
_spec = importlib.util.spec_from_file_location("runpod_template_handler", _ROOT / "handler.py")
setup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(setup)

SHA = hashlib.sha256(b"weights").hexdigest()


def test_nodes_need_a_github_address_and_a_version():
    assert setup.parse_nodes(" https://github.com/a/Pack.git@abc123\nhttps://github.com/b/Two@v1.0 ") == [
        ("Pack", "https://github.com/a/Pack.git", "abc123"), ("Two", "https://github.com/b/Two", "v1.0")]
    for bad in ("https://github.com/a/Pack", "https://example.com/a/Pack@v1", "https://github.com/a/..@v1",
                "https://github.com/a/Pack@--upload-pack=x", "Pack@v1"):
        with pytest.raises(setup.SetupError, match="CUSTOM_NODES"):
            setup.parse_nodes(bad)


def test_models_stay_inside_the_models_folder():
    assert setup.parse_models(f"loras/My%20LoRA.safetensors=https://x.test/a?b=c#sha256={SHA.upper()}") == [
        ("loras/My LoRA.safetensors", "https://x.test/a?b=c", SHA)]
    for bad in ("model.safetensors=https://x.test/a", "../a/b=https://x.test/a", "/a/b=https://x.test/a",
                "a/%2e%2e/b=https://x.test/a", "a/b=http://x.test/a", "a/b", "a/b=https://x.test/a#sha256=123"):
        with pytest.raises(setup.SetupError, match="MODELS"):
            setup.parse_models(bad)


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "COMFY", tmp_path / "comfyui")
    monkeypatch.setattr(setup, "VOLUME", tmp_path / "volume")
    requests = []

    class Response(io.BytesIO):
        headers = {"Content-Length": "7"}

    class Opener:
        def open(self, request, timeout):
            requests.append(request)
            return Response(b"weights")

    monkeypatch.setattr(setup.urllib.request, "build_opener", lambda *_: Opener())
    return tmp_path, requests


def test_volume_models_are_downloaded_once_and_linked(worker):
    root, requests = worker
    (root / "volume").mkdir()
    for _ in range(2):
        setup.download("vae/a.pt", "https://x.test/a", SHA)
    link = root / "comfyui/models/vae/a.pt"
    assert link.is_symlink() and link.read_bytes() == b"weights" and len(requests) == 1
    assert (root / "volume") in link.resolve().parents


def test_a_changed_link_is_never_mistaken_for_the_old_model(worker):
    root, requests = worker
    (root / "volume").mkdir()
    link = root / "comfyui/models/loras/a.pt"
    setup.download("loras/a.pt", "https://x.test/download?id=AAA", None)
    first = link.resolve()
    setup.download("loras/a.pt", "https://x.test/download?id=BBB", None)
    assert len(requests) == 2 and link.resolve() != first and first.is_file()


def test_endpoints_sharing_a_volume_keep_their_own_models(worker, monkeypatch):
    root, _ = worker
    (root / "volume").mkdir()
    setup.download("vae/a.pt", "https://x.test/a", SHA)
    first = (root / "comfyui/models/vae/a.pt").resolve()
    monkeypatch.setattr(setup, "COMFY", root / "second")
    setup.download("vae/a.pt", "https://x.test/b", None)
    assert (root / "second/models/vae/a.pt").resolve() != first
    assert (root / "comfyui/models/vae/a.pt").resolve() == first


def test_only_stopped_downloads_are_removed(worker):
    root, _ = worker
    folder = root / "volume/comfyui-distributed/models/key"
    folder.mkdir(parents=True)
    for name, age in (("old.partial", setup.STOPPED_AFTER_SECONDS + 60), ("live.partial", 0), ("model.pt", 10**6)):
        (folder / name).write_bytes(b"x")
        os.utime(folder / name, (time.time() - age,) * 2)
    with setup.model_lock(folder):
        setup.remove_stopped_downloads()
        assert (folder / "old.partial").exists()  # old, but still owned by a writer
    setup.remove_stopped_downloads()
    assert {path.name for path in folder.iterdir()} == {"live.partial", "model.pt"}


def test_a_bad_download_is_never_used(worker):
    root, _ = worker
    with pytest.raises(setup.SetupError, match="checksum"):
        setup.download("vae/a.pt", "https://x.test/a", "0" * 64)
    assert not [path for path in (root / "comfyui").rglob("*") if path.is_file() or path.is_symlink()]


def test_the_hugging_face_token_only_goes_to_hugging_face(worker, monkeypatch):
    _, requests = worker
    monkeypatch.setenv("HF_TOKEN", "secret")
    setup.download("vae/a.pt", "https://huggingface.co/a", None)
    setup.download("vae/b.pt", "https://huggingface.co.evil.test/b", None)
    assert [request.get_header("Authorization") for request in requests] == ["Bearer secret", None]
    moved = setup.SameHostAuth().redirect_request(requests[0], None, 302, "Found", {}, "https://cdn.test/a")
    assert moved.get_header("Authorization") is None


def test_download_errors_do_not_reveal_the_link(worker, monkeypatch):
    def fail(*_args, **_kwargs):
        raise urllib.error.HTTPError("https://x.test/a?token=secret", 403, "no", {}, None)
    monkeypatch.setattr(setup.urllib.request, "build_opener", lambda *_: type("O", (), {"open": fail})())
    with pytest.raises(setup.SetupError) as error:
        setup.download("vae/a.pt", "https://x.test/a?token=secret", None)
    assert "HTTP 403" in str(error.value) and "secret" not in str(error.value)


def test_hub_settings_match_the_handler():
    config = json.loads((_ROOT / "hub.json").read_text())["config"]
    keys = {item["key"] for item in config["env"]}
    source = (_ROOT / "handler.py").read_text()
    assert all(f'"{key}"' in source for key in keys - {"RUNPOD_INIT_TIMEOUT"})  # Runpod reads that one.
    assert f"git checkout -q {setup.DEFAULT_COMFYUI_VERSION} " in (_ROOT / "Dockerfile").read_text()
    for preset in config["presets"]:
        assert set(preset["defaults"]) <= keys
        assert setup.parse_models(preset["defaults"]["MODELS"])[0][2]
        setup.parse_nodes(preset["defaults"]["CUSTOM_NODES"])
    assert json.loads((_ROOT / "tests.json").read_text())["tests"]


def test_bad_settings_answer_each_job_without_requesting_a_restart(monkeypatch):
    config = {}
    sdk = types.SimpleNamespace(serverless=types.SimpleNamespace(start=config.update))
    monkeypatch.setitem(sys.modules, "runpod", sdk)
    monkeypatch.setattr(setup.signal, "signal", lambda *_: None)
    monkeypatch.setenv("MODELS", "typo")
    monkeypatch.delenv("CUSTOM_NODES", raising=False)
    setup.main()
    for job_id in ("a", "b"):
        result = config["handler"]({"id": job_id})
        assert "MODELS" in result["error"] and not result.get("refresh_worker")


def test_corrupt_cache_is_replaced_before_linking(worker, monkeypatch):
    root, requests = worker
    (root / "volume").mkdir()
    setup.download("vae/a.pt", "https://x.test/a", SHA)
    cached = (root / "comfyui/models/vae/a.pt").resolve()
    cached.write_bytes(b"corrupt")  # same size
    monkeypatch.setattr(setup, "COMFY", root / "next")
    setup.download("vae/a.pt", "https://x.test/a", SHA)
    assert (root / "next/models/vae/a.pt").read_bytes() == b"weights"
    assert len(requests) == 2


@pytest.mark.skipif(os.name != "posix", reason="The Runpod worker runs on Linux")
def test_simultaneous_cold_starts_download_once(worker, monkeypatch):
    root, requests = worker
    (root / "volume").mkdir()
    # Separate worker-local links, shared cache key and file name.
    barrier = threading.Barrier(3, timeout=5)
    original = setup.model_lock

    def contend(directory):
        barrier.wait()  # all workers have observed a cache miss
        return original(directory)

    def start(index):
        setup.download(f"vae/{index}/a.pt", "https://x.test/a", SHA)
        return (root / f"comfyui/models/vae/{index}/a.pt").read_bytes()

    monkeypatch.setattr(setup, "model_lock", contend)
    with ThreadPoolExecutor(3) as pool:
        assert list(pool.map(start, range(3))) == [b"weights"] * 3
    assert len(requests) == 1
