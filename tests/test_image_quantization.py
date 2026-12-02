"""Float -> uint8 quantization used by legacy PNG transfer and USDU tiles."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load(relative_path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


image_utils = _load("utils/image.py", "dist_quant_image_utils")
usdu_utils = _load("utils/usdu_utils.py", "dist_quant_usdu_utils")
transfer_codec = _load("utils/transfer_codec.py", "dist_quant_transfer_codec")


class TensorToPilQuantizationTests(unittest.TestCase):
    def _overshoot_tensor(self):
        values = torch.tensor([1.004, 1.2, 5.0, -0.01, -0.2, 0.5], dtype=torch.float32)
        return values.view(1, 1, 6, 1).expand(1, 1, 6, 3).contiguous()

    def test_out_of_range_values_saturate_instead_of_wrapping(self):
        for helper in (image_utils.tensor_to_pil, usdu_utils.tensor_to_pil):
            with self.subTest(helper=helper.__module__):
                pixels = np.asarray(helper(self._overshoot_tensor(), 0))[0, :, 0]
                # Previously 1.004 -> 0 (black) and -0.01 -> 254 (white).
                self.assertEqual(pixels.tolist(), [255, 255, 255, 0, 0, 127])

    def test_in_range_values_round_trip_bit_exactly(self):
        levels = torch.arange(256, dtype=torch.float32) / 255.0
        batch = levels.view(1, 16, 16, 1).expand(1, 16, 16, 3).contiguous()
        for helper in (image_utils.tensor_to_pil, usdu_utils.tensor_to_pil):
            with self.subTest(helper=helper.__module__):
                pixels = np.asarray(helper(batch, 0))[..., 0].reshape(-1)
                self.assertEqual(pixels.tolist(), list(range(256)))

    def test_legacy_and_compressed_quantization_agree(self):
        # Lossless compressed formats must reproduce the legacy transfer exactly.
        batch = torch.rand(2, 8, 8, 3) * 1.4 - 0.2
        legacy = np.stack([np.asarray(image_utils.tensor_to_pil(batch, i)) for i in range(2)])
        compressed = transfer_codec.tensor_batch_to_uint8(batch)
        np.testing.assert_array_equal(legacy, compressed)


if __name__ == "__main__":
    unittest.main()
