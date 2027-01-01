"""Area conditioning that ComfyUI accepts must not crash a USDU tile."""
import importlib.util
import unittest
from pathlib import Path

import torch

_spec = importlib.util.spec_from_file_location(
    "dist_area_usdu_utils", Path(__file__).resolve().parents[1] / "utils" / "usdu_utils.py"
)
usdu_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(usdu_utils)

CANVAS = (2048, 1024)  # (width, height)
TILE = (544, 544)
EMB = torch.zeros(1, 77, 768)


def _crop(cond_dict, region):
    return usdu_utils.crop_cond([[EMB, cond_dict]], region, CANVAS, CANVAS, TILE)[0][1]


class AreaConditioningTests(unittest.TestCase):
    def test_percentage_area_matches_the_same_area_in_latent_units(self):
        # ConditioningSetAreaPercentage: ("percentage", height, width, y, x) of the whole image.
        percentage = {"area": ("percentage", 0.5, 0.25, 0.0, 0.5), "strength": 0.8, "set_area_to_bounds": False}
        # The same box in ConditioningSetArea units (pixels // 8): 512x512 at x=1024, y=0.
        absolute = {"area": (64, 64, 0, 128), "strength": 0.8, "set_area_to_bounds": False}
        for region in ((992, 0, 1536, 544), (1200, 300, 1744, 844), (0, 0, 544, 544)):
            self.assertEqual(_crop(dict(percentage), region), _crop(dict(absolute), region), region)

    def test_percentage_area_inside_a_tile_is_cropped(self):
        cropped = _crop({"area": ("percentage", 0.5, 0.25, 0.0, 0.5), "strength": 1.0}, (992, 0, 1536, 544))
        self.assertEqual(cropped["area"], (64, 64, 0, 4))
        self.assertEqual(cropped["strength"], 1.0)

    def test_area_without_strength_outside_the_tile(self):
        # ComfyUI treats a missing strength as 1.0; it is not required next to an area.
        cropped = _crop({"area": (8, 8, 0, 0)}, (1024, 512, 1568, 1024))
        self.assertNotIn("area", cropped)
        self.assertNotIn("strength", cropped)


if __name__ == "__main__":
    unittest.main()
