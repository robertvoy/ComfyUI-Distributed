import importlib.util
import io
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image


def _load_codec():
    path = Path(__file__).resolve().parents[1] / "utils" / "transfer_codec.py"
    spec = importlib.util.spec_from_file_location("dist_transfer_codec_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["dist_transfer_codec_test"] = module
    spec.loader.exec_module(module)
    return module


tc = _load_codec()


def _smooth_frames(count=4, height=67, width=91):
    """Smooth moving gradient, closer to generated content than random noise."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    frames = []
    for i in range(count):
        r = 0.5 + 0.5 * np.sin((xx + 3 * i) / 13.0)
        g = 0.5 + 0.5 * np.cos((yy - 2 * i) / 11.0)
        b = (xx + yy + 5 * i) / (width + height + 5 * count)
        frames.append(np.stack([r, g, b], axis=-1))
    return torch.from_numpy(np.stack(frames)).float()


def _legacy_master_tensor(frame_tensor):
    """What the unmodified pipeline delivered: tensor_to_pil -> PNG -> pil_to_tensor."""
    img = Image.fromarray((255 * frame_tensor.numpy()).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=0)
    with Image.open(io.BytesIO(buf.getvalue())) as decoded:
        return np.array(decoded.convert("RGB")).astype(np.float32) / 255.0


def _round_trip(frames_u8, fmt, quality=90, max_chunk_bytes=10**9):
    out = []
    chunks = list(tc.encode_chunks(frames_u8, fmt, quality, max_chunk_bytes))
    for chunk in chunks:
        envelope = {k: v for k, v in chunk.items() if k != "parts"}
        out.extend(tc.decode_chunk(envelope, chunk["parts"]))
    return chunks, out


def _psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


@pytest.mark.parametrize("fmt", ["png", "ffv1"])
def test_lossless_formats_reproduce_legacy_master_tensors_exactly(fmt):
    images = _smooth_frames()
    frames = tc.tensor_batch_to_uint8(images)
    _, decoded = _round_trip(frames, fmt)

    assert len(decoded) == images.shape[0]
    for i, frame in enumerate(decoded):
        got = tc.uint8_frame_to_tensor_array(frame)[0]
        assert np.array_equal(got, _legacy_master_tensor(images[i]))


@pytest.mark.parametrize("fmt", ["jpeg", "webp", "h264", "h265", "av1"])
def test_lossy_formats_round_trip_odd_sizes_with_reasonable_quality(fmt):
    if fmt in tc.VIDEO_FORMATS and not tc.video_codec_available(fmt):
        pytest.skip(f"{fmt} encoder not available in this PyAV build")
    frames = tc.tensor_batch_to_uint8(_smooth_frames())
    _, decoded = _round_trip(frames, fmt, quality=90)

    assert len(decoded) == frames.shape[0]
    for i, frame in enumerate(decoded):
        assert frame.shape == frames[i].shape
        assert frame.dtype == np.uint8
        assert _psnr(frame, frames[i]) > 30


@pytest.mark.parametrize("height, width", [(64, 64), (128, 64), (40, 40)])
def test_h265_gives_the_same_result_every_time_for_narrow_images(height, width):
    # x265 mishandled images exactly one 64px block wide: frames came back with random errors.
    if not tc.video_codec_available("h265"):
        pytest.skip("h265 encoder not available")
    frames = np.random.default_rng(0).integers(100, 156, (12, height, width, 3), dtype=np.uint8)
    first, *others = [_round_trip(frames, "h265")[1] for _ in range(8)]
    assert all(np.array_equal(first, other) for other in others)


def test_h265_handles_frames_smaller_than_ctu():
    if not tc.video_codec_available("h265"):
        pytest.skip("h265 encoder not available")
    frames = tc.tensor_batch_to_uint8(_smooth_frames(count=3, height=17, width=23))
    _, decoded = _round_trip(frames, "h265")
    assert [f.shape for f in decoded] == [(17, 23, 3)] * 3


def test_image_formats_split_chunks_by_byte_cap_and_keep_order():
    frames = tc.tensor_batch_to_uint8(_smooth_frames(count=5))
    one = len(tc.encode_image_frame(frames[0], "png", 90))
    chunks, decoded = _round_trip(frames, "png", max_chunk_bytes=one * 2 + 1)

    assert len(chunks) >= 3
    assert [c["start_index"] for c in chunks] == sorted(c["start_index"] for c in chunks)
    assert sum(c["count"] for c in chunks) == 5
    assert all(len(c["parts"]) == c["count"] for c in chunks)
    assert np.array_equal(np.stack(decoded), frames)


@pytest.mark.parametrize("count", [1, 2])
def test_short_h265_stream_with_a_late_dts_is_muxed(count):
    # libx265 leaves the DTS of one- and two-frame streams uninitialised; force a bad one.
    if not tc.video_codec_available("h265"):
        pytest.skip("h265 encoder not available")
    frames = tc.tensor_batch_to_uint8(_smooth_frames(count=count, height=64, width=64))
    writer = tc._VideoChunkWriter("h265", 90, 64, 64)
    stream = writer.stream

    def encode(*args):
        packets = stream.encode(*args)
        for packet in packets:
            packet.dts = packet.pts + 1
        return packets

    writer.stream = types.SimpleNamespace(encode=encode)
    for frame in frames:
        writer.add(frame)
    assert len(list(tc.decode_video(writer.close(), 64, 64, count))) == count


def test_video_formats_split_chunks_by_frame_cap(monkeypatch):
    monkeypatch.setattr(tc, "MAX_VIDEO_CHUNK_FRAMES", 2)
    frames = tc.tensor_batch_to_uint8(_smooth_frames(count=5))
    chunks, decoded = _round_trip(frames, "ffv1")

    assert [(c["start_index"], c["count"]) for c in chunks] == [(0, 2), (2, 2), (4, 1)]
    assert all(len(c["parts"]) == 1 for c in chunks)
    assert np.array_equal(np.stack(decoded), frames)


def test_tensor_batch_to_uint8_clips_and_normalizes_channels():
    rgba = torch.tensor([[[[1.5, -0.2, 0.5, 0.3]]]])
    assert tc.tensor_batch_to_uint8(rgba).tolist() == [[[[255, 0, 127]]]]

    gray = torch.full((1, 2, 2, 1), 0.5)
    out = tc.tensor_batch_to_uint8(gray)
    assert out.shape == (1, 2, 2, 3)
    assert (out == 127).all()


def test_quality_to_crf_mapping():
    assert tc.quality_to_crf(100, 51) == 0
    assert tc.quality_to_crf(90, 51) == 13
    assert tc.quality_to_crf(80, 51) == 19
    assert tc.quality_to_crf(90, 63) == 16
    assert tc.quality_to_crf(1, 51) == 51
    assert tc.quality_to_crf("bogus", 51) == tc.quality_to_crf(tc.DEFAULT_TRANSFER_QUALITY, 51)


def test_normalize_format_rejects_unknown_values():
    assert tc.normalize_format(" H264 ") == "h264"
    assert tc.normalize_format(" EXACT ") == "exact"
    assert tc.normalize_format(None) == tc.DEFAULT_TRANSFER_FORMAT
    with pytest.raises(tc.TransferCodecError):
        tc.normalize_format("gif")


def test_decode_chunk_validates_envelope_against_payload():
    frames = tc.tensor_batch_to_uint8(_smooth_frames(count=2))
    chunk = next(tc.encode_chunks(frames, "png", 90, 10**9))
    envelope = {k: v for k, v in chunk.items() if k != "parts"}

    with pytest.raises(tc.TransferCodecError, match="image parts"):
        tc.decode_chunk({**envelope, "count": 3}, chunk["parts"])
    with pytest.raises(tc.TransferCodecError, match="expected"):
        tc.decode_chunk({**envelope, "width": 10}, chunk["parts"])
    with pytest.raises(tc.TransferCodecError, match="count"):
        tc.decode_chunk({**envelope, "count": 0}, chunk["parts"])
    with pytest.raises(tc.TransferCodecError):
        tc.decode_chunk(envelope, [b"not an image", b"nope"])

    video = next(tc.encode_chunks(frames, "ffv1", 90, 10**9))
    video_env = {k: v for k, v in video.items() if k != "parts"}
    with pytest.raises(tc.TransferCodecError, match="frames"):
        tc.decode_chunk({**video_env, "count": 5}, video["parts"])


def test_exact_is_appended_without_changing_saved_format_defaults():
    assert tc.TRANSFER_FORMATS == (
        "legacy_png", "png", "ffv1", "jpeg", "webp", "h264", "h265", "av1", "exact",
    )
    assert tc.DEFAULT_TRANSFER_FORMAT == "legacy_png"
    assert tc.EXACT_FORMAT not in tc.IMAGE_FORMATS + tc.VIDEO_FORMATS


def test_exact_does_not_enter_uint8_chunk_codec():
    frames = tc.tensor_batch_to_uint8(_smooth_frames(count=1))
    with pytest.raises(tc.TransferCodecError, match="exact"):
        list(tc.encode_chunks(frames, "exact", 90, 10**9))
    with pytest.raises(tc.TransferCodecError, match="exact"):
        tc.decode_chunk({"format": "exact", "count": 1, "width": 91, "height": 67}, [b"raw tensor"])


def test_legacy_format_is_not_chunk_encoded():
    frames = tc.tensor_batch_to_uint8(_smooth_frames(count=1))
    with pytest.raises(tc.TransferCodecError):
        list(tc.encode_chunks(frames, "legacy_png", 90, 10**9))


# --------------------------------------------------------------------------- #
# Size bounds on finalized payloads
# --------------------------------------------------------------------------- #

def _noise_frames(count=30, height=360, width=640, seed=97):
    """High-entropy frames: worst case for every codec, and enough encoder
    lookahead that pre-flush buffer sizes badly underestimate final sizes."""
    return np.random.default_rng(seed).integers(0, 256, size=(count, height, width, 3), dtype=np.uint8)


@pytest.mark.parametrize("fmt", ["h264", "ffv1"])
def test_video_chunks_are_bounded_after_encoder_flush(fmt):
    frames = _noise_frames()
    limit = 1024 * 1024
    # Sanity: one unconstrained encode of this batch is far above the limit,
    # so the bound below is actually being enforced.
    unbounded = next(tc.encode_chunks(frames, fmt, 90, 10**12))
    assert len(unbounded["parts"][0]) > 3 * limit

    chunks = list(tc.encode_chunks(frames, fmt, 90, limit))

    assert all(len(c["parts"]) == 1 and len(c["parts"][0]) <= limit for c in chunks)
    assert [c["start_index"] for c in chunks] == list(np.cumsum([0] + [c["count"] for c in chunks[:-1]]))
    assert sum(c["count"] for c in chunks) == len(frames)
    decoded = [f for c in chunks for f in tc.decode_chunk(c, c["parts"])]
    assert len(decoded) == len(frames)
    if fmt == "ffv1":
        assert np.array_equal(np.stack(decoded), frames)


def test_single_video_frame_may_exceed_chunk_target_up_to_frame_limit():
    frames = _noise_frames(count=3)
    one_frame = len(next(tc.encode_chunks(frames[:1], "ffv1", 90, 10**12))["parts"][0])

    chunks = list(tc.encode_chunks(frames, "ffv1", 90, one_frame // 2, one_frame * 2))

    assert [c["count"] for c in chunks] == [1, 1, 1]
    assert all(one_frame // 2 < len(c["parts"][0]) <= one_frame * 2 for c in chunks)


@pytest.mark.parametrize("fmt", ["ffv1", "h264", "png"])
def test_frame_that_cannot_fit_alone_raises(fmt):
    frames = _noise_frames(count=2)
    with pytest.raises(tc.FrameTooLargeError, match="request limit"):
        list(tc.encode_chunks(frames, fmt, 90, 64 * 1024, 64 * 1024))


def test_still_chunks_are_bounded():
    frames = _noise_frames(count=10)
    limit = 1024 * 1024
    chunks = list(tc.encode_chunks(frames, "jpeg", 90, limit))
    assert all(sum(len(p) for p in c["parts"]) <= limit for c in chunks)
    assert sum(c["count"] for c in chunks) == 10


# --- alpha -------------------------------------------------------------------

def _rgba_batch(count=2, height=9, width=11):
    rng = np.random.default_rng(7)
    return torch.from_numpy(rng.integers(0, 256, (count, height, width, 4)).astype(np.float32) / 255.0)


@pytest.mark.parametrize("fmt", ["png", "webp"])
def test_alpha_formats_round_trip_rgba(fmt):
    batch = _rgba_batch()
    frames = tc.tensor_batch_to_uint8(batch, keep_alpha=fmt in tc.ALPHA_FORMATS)
    assert frames.shape[-1] == 4
    chunks = list(tc.encode_chunks(frames, fmt, 100, 10_000_000))
    decoded = []
    for chunk in chunks:
        parts = chunk.pop("parts")
        decoded += tc.decode_chunk(chunk, parts)
    assert all(frame.shape[-1] == 4 for frame in decoded)
    if fmt == "png":  # lossless: alpha survives bit-exactly, matching legacy_png
        np.testing.assert_array_equal(np.stack(decoded), frames)
    else:
        assert np.stack(decoded)[..., 3].std() > 10  # alpha is present, not flattened


def test_rgb_only_formats_drop_alpha_as_before():
    batch = _rgba_batch()
    assert "jpeg" not in tc.ALPHA_FORMATS and "h264" not in tc.ALPHA_FORMATS
    assert tc.tensor_batch_to_uint8(batch, keep_alpha=False).shape[-1] == 3
    assert tc.tensor_batch_to_uint8(batch).shape[-1] == 3  # default unchanged


def test_opaque_png_still_decodes_as_rgb():
    frames = tc.tensor_batch_to_uint8(_smooth_frames(1), keep_alpha=True)
    assert frames.shape[-1] == 3
    chunk = next(tc.encode_chunks(frames, "png", 100, 10_000_000))
    assert tc.decode_chunk(chunk, chunk.pop("parts"))[0].shape[-1] == 3
