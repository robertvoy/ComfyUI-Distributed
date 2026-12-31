"""Review follow-ups: PNG input fallback, -0.0 identity, WebP opaque alpha, probe cap."""
import asyncio
import sys
import unittest
from unittest.mock import AsyncMock

import numpy as np
import pytest
import torch

from image_list import runtime as rt
from utils import transfer_codec
from test_load_balance_orchestration import DeferredLoadBalanceTests as _Base

# Reuse only the fixture setup; the class itself is dropped so its tests are not collected here.
_shared_setup, _shared_run = _Base.asyncSetUp, _Base._run
del _Base
from test_serverless_integration import PKG


# 1. PNG fallback -----------------------------------------------------------

@pytest.mark.parametrize("image_format", ["png", None])
def test_full_hd_rgb_frame_round_trips_with_capability_on_and_off(image_format):
    image = torch.zeros(1, 1080, 1920, 3, dtype=torch.float32)
    item = {"image": image, "mask": None, "values": {}, "index": 0}
    decoded = rt.decode_item(rt.encode_item(item, image_format))
    assert decoded["image"].shape == image.shape
    assert torch.equal(decoded["image"], image)


def test_small_exact_image_still_uses_png():
    image = torch.zeros(1, 8, 8, 3, dtype=torch.float32)
    encoded = rt._encode_input_image(image, "png")
    assert encoded["encoding"] == "image-transfer-v1"


def test_can_encode_image_mirrors_codec_limits():
    from serverless_bridge import image_codec
    LIMIT = rt.MAX_PAYLOAD_BYTES  # the sender's 50 MiB cap, below the codec's own default
    assert image_codec.can_encode_image([1, 8, 8, 3], 4, "png", LIMIT)
    assert not image_codec.can_encode_image([1, 1080, 1920, 3], 4, "png", LIMIT)
    assert not image_codec.can_encode_image([1, 9000, 8, 3], 4, "png", LIMIT)


def test_can_encode_image_exact_applies_encode_payload_checks():
    from serverless_bridge import image_codec
    LIMIT = rt.MAX_PAYLOAD_BYTES
    small = torch.zeros(1, 8, 8, 3, dtype=torch.float32)
    assert image_codec.can_encode_image(list(small.shape), 4, "exact", LIMIT)
    image_codec.encode_image(small, transfer_format="exact", max_bytes=LIMIT)
    # 192 MiB of float32 is over the 50 MiB limit; 2 channels is not an IMAGE.
    for shape in ([1, 4000, 4000, 3], [1, 8, 8, 2]):
        assert not image_codec.can_encode_image(shape, 4, "exact", LIMIT)
        with pytest.raises(ValueError):
            image_codec.encode_image(torch.zeros(*shape, dtype=torch.float32),
                                     transfer_format="exact", max_bytes=LIMIT)


# 2. -0.0 ---------------------------------------------------------------------

def test_negative_zero_is_not_uint8_exact_and_keeps_its_bits():
    image = torch.zeros(1, 4, 4, 3, dtype=torch.float32)
    image[0, 0, 0, 0] = -0.0
    assert rt.is_uint8_exact(torch.zeros(1, 4, 4, 3, dtype=torch.float32))
    assert not rt.is_uint8_exact(image)
    item = {"image": image, "mask": None, "values": {}, "index": 0}
    decoded = rt.decode_item(rt.encode_item(item, "png"))["image"]
    assert torch.equal(decoded.view(torch.int32), image.view(torch.int32))


# 3. WebP opaque alpha ----------------------------------------------------------

def _roundtrip(frames, fmt="webp"):
    chunks = list(transfer_codec.encode_chunks(frames, fmt, 90, 10_000_000))
    out = []
    for chunk in chunks:
        parts = chunk.pop("parts")
        out.extend(transfer_codec.decode_chunk(chunk, parts))
    return chunks, out


def test_opaque_rgba_webp_stays_rgba():
    frames = np.full((2, 8, 8, 4), 200, dtype=np.uint8)
    frames[..., 3] = 255
    chunks, out = _roundtrip(frames)
    assert chunks[0]["channels"] == 4
    assert all(f.shape == (8, 8, 4) and (f[..., 3] == 255).all() for f in out)


def test_rgb_webp_stays_rgb_and_old_envelopes_decode_as_before():
    frames = np.full((1, 8, 8, 3), 100, dtype=np.uint8)
    chunks, out = _roundtrip(frames)
    assert chunks[0]["channels"] == 3
    assert out[0].shape == (8, 8, 3)
    chunk = list(transfer_codec.encode_chunks(frames, "webp", 90, 10_000_000))[0]
    parts = chunk.pop("parts")
    chunk.pop("channels")
    assert transfer_codec.decode_chunk(chunk, parts)[0].shape == (8, 8, 3)


def test_opaque_rgba_without_channels_decodes_rgb_like_older_senders():
    frames = np.full((1, 8, 8, 4), 200, dtype=np.uint8)
    frames[..., 3] = 255
    chunk = list(transfer_codec.encode_chunks(frames, "webp", 90, 10_000_000))[0]
    parts = chunk.pop("parts")
    chunk.pop("channels")
    assert transfer_codec.decode_chunk(chunk, parts)[0].shape == (8, 8, 3)


def test_invalid_channels_are_rejected():
    frames = np.full((1, 8, 8, 3), 100, dtype=np.uint8)
    chunk = list(transfer_codec.encode_chunks(frames, "webp", 90, 10_000_000))[0]
    parts = chunk.pop("parts")
    chunk["channels"] = 7
    with pytest.raises(transfer_codec.TransferCodecError):
        transfer_codec.decode_chunk(chunk, parts)


# 4. Probe cap --------------------------------------------------------------------

class ProbeCapTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = _shared_setup
    _run = _shared_run

    async def test_waiting_run_probes_busy_workers_within_the_configured_cap(self):
        self.settings["websocket_orchestration"] = True
        self.settings["worker_probe_concurrency"] = 1
        workers = [{"id": f"w{i}", "name": f"W{i}", "type": "local", "port": 8190 + i, "enabled": True}
                   for i in range(3)]
        self.q.load_execution_config = lambda _ids: {"workers": workers, "settings": self.settings}
        state = {"now": 0, "peak": 0}

        async def ws_check(worker):
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
            await asyncio.sleep(0.01)
            state["now"] -= 1
            return True

        sys.modules[PKG + ".api.orchestration.dispatch"].worker_ws_is_active = ws_check
        self.select_idle_worker.return_value = (None, 1)  # everyone busy: run waits
        await self._run()
        self.assertEqual(state["peak"], 1)
