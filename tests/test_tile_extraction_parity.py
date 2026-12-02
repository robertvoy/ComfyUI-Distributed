"""Crop-first tile extraction must match the full-canvas tensor path exactly."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PKG = "dist_tile_parity_testpkg"


def _load_tile_ops():
    saved = {name: sys.modules.get(name) for name in ("comfy", "comfy.samplers", "comfy.model_management")}
    for name in list(sys.modules):
        if name == PKG or name.startswith(f"{PKG}."):
            del sys.modules[name]
    for name in (PKG, f"{PKG}.utils", f"{PKG}.upscale"):
        package = types.ModuleType(name)
        package.__path__ = []
        sys.modules[name] = package
    comfy = types.ModuleType("comfy")
    comfy.samplers = types.ModuleType("comfy.samplers")
    comfy.model_management = types.ModuleType("comfy.model_management")
    sys.modules.update({"comfy": comfy, "comfy.samplers": comfy.samplers,
                        "comfy.model_management": comfy.model_management})

    def stub(name, **attrs):
        module = types.ModuleType(f"{PKG}.{name}")
        module.__dict__.update(attrs)
        sys.modules[module.__name__] = module

    def real(name, relative):
        spec = importlib.util.spec_from_file_location(f"{PKG}.{name}", ROOT / relative)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

    stub("utils.logging", debug_log=lambda *_a, **_k: None, log=lambda *_a, **_k: None)
    stub("utils.crop_model_patch", crop_model_cond=lambda *a, **k: None)
    stub("upscale.conditioning", clone_conditioning=lambda c, **k: c)
    real("utils.image", "utils/image.py")
    real("utils.usdu_utils", "utils/usdu_utils.py")
    real("upscale.tile_ops", "upscale/tile_ops.py")
    module = sys.modules[f"{PKG}.upscale.tile_ops"]
    for name, value in saved.items():
        if value is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = value
    return module


tile_ops = _load_tile_ops()


class _Tiles(tile_ops.TileOpsMixin):
    pass


class TileExtractionParityTests(unittest.TestCase):
    def _canvases(self, width, height, channels=3, batch=2):
        rng = np.random.default_rng(width * 31 + height)
        mode = {3: "RGB", 4: "RGBA"}[channels]
        return [Image.fromarray(rng.integers(0, 256, (height, width, channels), dtype=np.uint8), mode)
                for _ in range(batch)]

    def _assert_parity(self, canvases, tile_w, tile_h, padding, force_uniform):
        ops = _Tiles()
        width, height = canvases[0].size
        tensor_batch = torch.cat([tile_ops.pil_to_tensor(img) for img in canvases], dim=0)
        for x, y in ops.calculate_tiles(width, height, tile_w, tile_h, force_uniform):
            expected = ops.extract_batch_tile_with_padding(tensor_batch, x, y, tile_w, tile_h, padding, force_uniform)
            actual = ops.extract_batch_tile_from_images(canvases, x, y, tile_w, tile_h, padding, force_uniform)
            self.assertEqual(actual[1:], expected[1:], f"crop box differs at tile ({x}, {y})")
            self.assertTrue(torch.equal(actual[0], expected[0]), f"tile pixels differ at ({x}, {y})")

    def test_uniform_tiles_match_including_edges(self):
        self._assert_parity(self._canvases(200, 136), 64, 48, 16, True)

    def test_non_uniform_tiles_match_including_edges(self):
        self._assert_parity(self._canvases(203, 97), 64, 64, 24, False)

    def test_rgba_canvases_match(self):
        self._assert_parity(self._canvases(96, 80, channels=4, batch=1), 48, 40, 8, True)


if __name__ == "__main__":
    unittest.main()
