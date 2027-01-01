"""Conditioning and tiles must line up when a tile's crop is resized, for any VAE scale."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

_spec = importlib.util.spec_from_file_location(
    "usdu_harness_conditioning", Path(__file__).parent / "helpers" / "usdu_harness.py"
)
usdu_harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(usdu_harness)

EMB = torch.zeros(1, 1, 8)


class _VAE:
    def __init__(self, scale):
        self.scale = scale

    def spacial_compression_encode(self):
        return self.scale


class TileConditioningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = usdu_harness.load("nodes.distributed_upscale", "utils.usdu_utils")
        cls.usdu = cls.h["utils.usdu_utils"]
        cls.node = cls.h["nodes.distributed_upscale"].UltimateSDUpscaleDistributed()

    @classmethod
    def tearDownClass(cls):
        cls.h.close()

    def _crop(self, cond_dict, canvas, tile_xy, tile, padding=32):
        x1, y1, x2, y2, w, h = self.node._batch_tile_crop_region(*canvas, *tile_xy, tile, tile, padding, True)
        return self.usdu.crop_cond([[EMB, cond_dict]], (x1, y1, x2, y2), canvas, canvas, (w, h))[0][1]

    # -- areas -------------------------------------------------------------------------

    def test_area_is_scaled_with_a_shrunk_tile(self):
        # Tile at x=1024: crop 992..1568 (576 px) shrunk to 544 px, a 68 wide latent.
        for start in (1536, 1544, 1560):
            area = (256, (2048 - start) // 8, 0, start // 8)
            h, w, y, x = self._crop({"area": area}, (2048, 2048), (1024, 0), 512)["area"]
            self.assertEqual(x, int((start - 992) * 544 / 576 / 8))
            self.assertEqual((h, y, x + w), (68, 0, 68))

    def test_area_reaches_the_edge_of_a_shrunk_tile(self):
        # The right half of the canvas covers the tile from 32 px on, with no gap at the end.
        area = self._crop({"area": (256, 128, 0, 128)}, (2048, 2048), (1024, 0), 512)["area"]
        self.assertEqual(area, (68, 65, 0, 3))

    def test_area_is_scaled_with_an_enlarged_tile(self):
        # A 512x512 image is one 1056x1056 tile; its right half stays the right half.
        area = self._crop({"area": (64, 32, 0, 32)}, (512, 512), (0, 0), 1024)["area"]
        self.assertEqual(area, (132, 66, 0, 66))

    def test_gligen_box_is_scaled_with_the_tile(self):
        gligen = ("position", None, [("emb", 64, 32, 0, 32)])
        cropped = self._crop({"gligen": gligen}, (512, 512), (0, 0), 1024)["gligen"]
        self.assertEqual(cropped[2], [("emb", 132, 66, 0, 66)])

    # -- masks -------------------------------------------------------------------------

    def test_mask_is_stretched_like_the_tile_image(self):
        canvas = (1536, 640)  # smaller than the tile in one dimension, so the crop is stretched
        mask = torch.zeros(1, 640, 1536)
        mask[:, 64:128, 300:700] = 1
        image = mask[..., None].repeat(1, 1, 1, 3)
        tile = self.node.extract_batch_tile_with_padding(image, 0, 0, 1024, 1024, 32, True)[0]
        cropped = self._crop({"mask": mask}, canvas, (0, 0), 1024)["mask"]
        self.assertTrue(torch.equal(cropped, tile[..., 0]))

    # -- VAE scale ---------------------------------------------------------------------

    def _process(self, tile, vae, conditioning, region, canvas, single=False):
        """Run a tile with a VAE that centre-crops to its scale, as ComfyUI's does; the sampler does nothing."""
        seen = {}

        def encode(_vae, pixels):
            scale = vae.scale
            _, h, w, _ = pixels.shape
            top, left = (h % scale) // 2, (w % scale) // 2
            seen["pixels"] = pixels
            return ({"samples": pixels[:, top:top + h // scale * scale, left:left + w // scale * scale]},)

        def sampler(_model, _seed, _steps, _cfg, _name, _scheduler, positive, _negative, latent, denoise=1.0):
            seen["positive"] = positive[0][1]
            return (latent,)

        nodes = types.SimpleNamespace(
            common_ksampler=sampler,
            VAEEncode=lambda: types.SimpleNamespace(encode=encode),
            VAEDecode=lambda: types.SimpleNamespace(decode=lambda _vae, latent: (latent["samples"],)),
        )
        settings = (types.SimpleNamespace(), conditioning, conditioning, vae, 1, 1, 1.0, "euler", "normal", 0.5, False)
        with patch.dict(sys.modules, {"nodes": nodes}):
            if single:
                seen["out"] = self.node.process_tile(tile, *settings, 0, region, canvas)
            else:
                seen["out"] = self.node.process_tiles_batch(tile, *settings, region, canvas)
        return seen

    def test_area_has_the_scale_of_the_tile_latent(self):
        cond = [[EMB, {"area": (256, 128, 0, 128)}]]  # right half of the image
        expected = {512: (34, 2, 0, 32), 1024: (34, 33, 0, 1), 1536: (34, 34, 0, 0)}
        for tile_x, area in expected.items():
            x1, y1, x2, y2, w, h = self.node._batch_tile_crop_region(2048, 2048, tile_x, 0, 512, 512, 32, True)
            for single in (False, True):
                seen = self._process(torch.rand(1, h, w, 3), _VAE(16), cond, (x1, y1, x2, y2), (2048, 2048), single)
                self.assertEqual(seen["positive"]["area"], area, (tile_x, single))

    def test_reference_latent_has_the_scale_of_the_tile_latent(self):
        for scale in (8, 16, 32):
            reference = torch.rand(1, 4, 1024 // scale, 1024 // scale)
            cond = [[EMB, {"reference_latents": [reference]}]]
            for single in (False, True):
                seen = self._process(torch.rand(1, 512, 512, 3), _VAE(scale), cond, (512, 0, 1024, 512),
                                     (1024, 1024), single)
                expected = reference[:, :, :512 // scale, 512 // scale:]
                self.assertTrue(torch.equal(seen["positive"]["reference_latents"][0], expected), (scale, single))

    def test_reference_crop_smaller_than_a_latent_pixel(self):
        reference = torch.rand(1, 4, 62, 62)
        cond = [[EMB, {"reference_latents": [reference]}]]
        for region in ((992, 0, 1000, 8), (984, 8, 992, 16)):
            seen = self._process(torch.rand(1, 8, 8, 3), _VAE(16), cond, region, (1000, 1000))
            self.assertTrue(torch.equal(seen["positive"]["reference_latents"][0], reference[:, :, :1, 61:]))

    def test_a_tile_that_does_not_fit_the_vae_is_enlarged_not_cropped(self):
        tile = torch.zeros(2, 552, 552, 3)
        tile[:, :, :4] = 1  # only on the left edge, which a crop would remove
        mask = torch.rand(1, 1024, 1024)
        for single in (False, True):
            seen = self._process(tile[:1] if single else tile, _VAE(16), [[EMB, {"mask": mask}]], (0, 0, 592, 592),
                                 (1024, 1024), single)
            self.assertEqual(tuple(seen["out"].shape), (1 if single else 2, 560, 560, 3))
            self.assertEqual(tuple(seen["positive"]["mask"].shape), (1, 560, 560))
            self.assertGreater(seen["out"][:, :, 0].min().item(), 0.9)


if __name__ == "__main__":
    unittest.main()
