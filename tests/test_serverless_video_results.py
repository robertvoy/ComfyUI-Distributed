"""Video-sized Collector results from Serverless, and the template's media worker."""
import asyncio
import importlib
import importlib.util
import sys
import threading
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "serverless_video_results_bridge"
_package = types.ModuleType(PACKAGE)
_package.__path__ = [str(ROOT / "serverless_bridge")]
sys.modules[PACKAGE] = _package
images = importlib.import_module(PACKAGE + ".image_codec")
contract = importlib.import_module(PACKAGE + ".contract")
bridge = importlib.import_module(PACKAGE + ".handler")

CLIP = [121, 720, 1280, 3]


def moving(count=48, height=64, width=96):
    ramp = torch.linspace(0, 1, count).reshape(count, 1, 1, 1)
    return ramp.expand(count, height, width, 3).clone()


def test_a_normal_clip_fits_only_with_the_larger_budget():
    with pytest.raises(ValueError, match="limit"):
        images._encode_preflight(CLIP, 4, "h264", images.MAX_PAYLOAD_BYTES)
    images._encode_preflight(CLIP, 4, "h264", images.MAX_DECODED_BYTES, 1)
    assert not images.can_encode_image(CLIP, 4, "h264")  # Other transports keep their limits.


def test_larger_budget_is_still_bounded():
    for shape in ([images.MAX_VIDEO_FRAMES + 1, 64, 64, 3], [960, 1080, 1920, 3]):
        with pytest.raises(ValueError, match="limit"):
            images._encode_preflight(shape, 4, "h264", images.MAX_DECODED_BYTES, 1)
    with pytest.raises(ValueError, match="limit"):
        images._encode_preflight([241, 64, 64, 3], 4, "png", images.MAX_DECODED_BYTES, 1)
    # One packet holding many frames must be budgeted as such.
    with pytest.raises(ValueError, match="limit"):
        images._shape_budget([1, 4096, 4096, 3], "h264", images.MAX_DECODED_BYTES, packet_frames=100)
    assert images._decoded_limit(1 << 60, 1) == images.MAX_DECODED_BYTES


def test_clip_longer_than_the_still_limit_round_trips_in_order():
    value = moving(300)
    descriptor, payload = images.encode_image(value, transfer_format="h264", transfer_quality=90,
                                              max_decoded_bytes=images.MAX_DECODED_BYTES)
    with pytest.raises(ValueError, match="limit"):
        images.decode_image(descriptor, payload)
    result = images.decode_image(descriptor, payload, max_decoded_bytes=images.MAX_DECODED_BYTES)
    assert result.shape == value.shape
    assert (result.mean(dim=(1, 2, 3)) - value.mean(dim=(1, 2, 3))).abs().max() < 0.03


@pytest.mark.parametrize("fmt", ["h264", "av1"])
def test_the_documented_length_works_in_every_kind_of_codec(fmt):
    value = moving(images.MAX_VIDEO_FRAMES)
    budget = {"max_decoded_bytes": images.MAX_DECODED_BYTES}
    encoded = images.encode_image(value, transfer_format=fmt, **budget)
    assert images.decode_image(*encoded, **budget).shape == value.shape


def response(count):
    binding = {"binding_id": "b", "collector_id": "c", "job_id": "j", "participant_id": "p", "node_id": "n",
               "socket": "images", "kind": "IMAGE"}
    artifacts = []
    for index in range(count):
        descriptor, payload = images.encode_image(moving(4), transfer_format="h264")
        artifacts.append(contract.artifact_from_payload(f"a{index}", "IMAGE", descriptor, payload))
    return binding, {
        "version": contract.VERSION, "profile": contract.PROFILE, "request_id": "r",
        "bindings": [dict(binding, count=count)], "artifacts": artifacts,
        "items": [{"binding_id": "b", "item_index": i, "artifact_id": f"a{i}"} for i in range(count)]}


def test_the_decoded_budget_is_shared_by_the_whole_job():
    size = moving(4).numel() * 4
    scratch = 18 * 64 * 128 * 16
    binding, result = response(2)
    decode = lambda: asyncio.run(contract.decode_response(result, request_id="r", bindings=[binding]))
    assert len(decode()["b"]) == 2
    with patch.object(contract, "MAX_DECODED_BYTES", size + scratch + size // 2):
        with pytest.raises(ValueError, match="limit"):
            decode()


def test_rejected_workflows_are_explained_without_changing_the_generic_message():
    detail = bridge._rejection({"error": {"message": "Prompt outputs failed validation"}, "node_errors": {
        "3": {"class_type": "Loader", "errors": [{"message": "Value not in list", "details": "name: 'a.pt'"}]}}})
    assert detail == "Loader (node 3): Value not in list: name: 'a.pt'"
    assert bridge._rejection({"error": {"message": "Missing node"}}) == "Missing node"
    assert bridge._rejection({"error": "text", "node_errors": []}) == ""
    assert "Loader" not in str(bridge._HTTPError(400, detail))


@pytest.fixture
def worker(monkeypatch):
    stock = types.ModuleType("runpod_image_handler")
    stock.handler = lambda job: {"images": ["stock"]}
    stock.check_server = lambda *_: True
    stock.COMFY_API_AVAILABLE_MAX_RETRIES = stock.COMFY_API_AVAILABLE_INTERVAL_MS = 1
    package = types.ModuleType("serverless_bridge")
    package.__path__ = []
    for name, module in (("runpod", types.ModuleType("runpod")), ("runpod_image_handler", stock),
                         ("serverless_bridge", package), ("serverless_bridge.handler", bridge)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("runpod_template_worker", ROOT / ".runpod" / "worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "latest_history", lambda: ("old", {}))
    return module


def run(worker, job_input, outcome=None):
    async def execute(*_args, **_kwargs):
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome
    with patch.object(worker, "execute_media_request", execute):
        return asyncio.run(worker.handler({"id": "1", "input": job_input}))


def test_only_media_jobs_use_the_bridge(worker):
    assert run(worker, {"workflow": {}}, {"media": 1}) == {"images": ["stock"]}
    assert run(worker, {"workflow": {}, "media": {}}, {"media": 1}) == {"media": 1}


def test_failures_say_what_to_fix(worker, monkeypatch):
    assert "Loader" in run(worker, {"media": {}}, bridge._HTTPError(400, "Loader (node 3): bad"))["error"]
    too_large = ValueError("Media response exceeds inline JSON limit; a publisher is required")
    assert "h264" in run(worker, {"media": {}}, too_large)["error"]
    histories = iter([("old", {}), ("new", {"status": {"messages": [
        ["execution_error", {"node_type": "KSampler", "node_id": "3", "exception_message": "out of\nmemory"}]]}})])
    monkeypatch.setattr(worker, "latest_history", lambda: next(histories))
    assert run(worker, {"media": {}}, RuntimeError("failed"))["error"] == "KSampler (node 3) failed: out of memory"
    histories = iter([("old", {}), ("new", {"status": {"messages": [
        ["execution_error", {"node_type": "MediaExportV1", "node_id": "serverless:media:1",
                             "exception_message": "Tensor payload exceeds byte limit"}]]}})])
    error = run(worker, {"media": {}}, RuntimeError("failed"))["error"]
    assert "fewer frames" in error and "serverless:media" not in error


def test_an_unfinished_job_stops_the_worker(worker, monkeypatch):
    stopped = []
    monkeypatch.setattr(worker.os, "kill", lambda pid, _signal: stopped.append(pid))
    monkeypatch.setattr(worker, "PID_FILE", types.SimpleNamespace(read_text=lambda: "999999999"))
    error = bridge.MediaExecutionUncertain("unconfirmed")
    error.__cause__ = bridge._HTTPError(400, "Loader (node 3): bad")
    result = run(worker, {"media": {}}, error)
    assert result["refresh_worker"] and "Loader" in result["error"] and stopped == [999999999]
    assert run(worker, {"workflow": {}})["refresh_worker"]  # Nothing else runs here.


def test_image_connection_loss_quarantines_both_profiles(worker, monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "PID_FILE", tmp_path / "missing-pid")
    calls = []

    def disconnected(job):
        calls.append(job)
        return {"error": "WebSocket communication error: disconnected"}

    monkeypatch.setattr(worker.images, "handler", disconnected)
    result = run(worker, {"workflow": {}})
    assert result["refresh_worker"] and "disconnected" in result["error"]
    assert run(worker, {"workflow": {}})["refresh_worker"]
    assert run(worker, {"media": {}})["refresh_worker"]
    assert len(calls) == 1


@pytest.mark.parametrize("cause", ["cancel", "timeout"])
def test_blocked_image_job_can_be_stopped(worker, monkeypatch, tmp_path, cause):
    entered, release = threading.Event(), threading.Event()
    stopped = []
    pid = tmp_path / "comfyui.pid"
    pid.write_text("999999999")
    monkeypatch.setattr(worker, "PID_FILE", pid)
    monkeypatch.setattr(worker.os, "kill", lambda pid, sig: stopped.append(pid))
    monkeypatch.setattr(worker, "TIMEOUT_SECONDS", 0.2 if cause == "timeout" else 5)

    def blocked(job):
        entered.set()
        release.wait(2)
        return {"images": ["late"]}

    async def check():
        job = {"id": "1", "input": {"workflow": {}}}
        task = asyncio.create_task(worker.handler(job))
        try:
            assert await asyncio.to_thread(entered.wait, 1)
            assert not task.done()
            waiting = asyncio.create_task(worker.handler(job))
            await asyncio.sleep(0)
            assert not waiting.done()
            if cause == "cancel":
                task.cancel()
            result = await asyncio.wait_for(task, 1)
            assert result["refresh_worker"] and "images" not in result
            assert stopped == [999999999]
            assert (await asyncio.wait_for(waiting, 1))["refresh_worker"]
        finally:
            release.set()

    monkeypatch.setattr(worker.images, "handler", blocked)
    asyncio.run(check())
