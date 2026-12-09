import unittest

import cv2
import numpy as np

from augmentation_policy import label_bucket, visible_fraction
from augmentation_generate import generate_version


class AugmentationPolicyTests(unittest.TestCase):
    def test_full_card_trains(self):
        quad = np.float32([[100, 100], [200, 100], [200, 250], [100, 250]])
        mask = np.zeros((720, 960), np.uint8)
        self.assertEqual(label_bucket(quad, mask), "train")
        self.assertGreaterEqual(visible_fraction(quad, mask), 0.99)

    def test_heavy_occlusion_fp_bucket(self):
        quad = np.float32([[100, 100], [200, 100], [200, 250], [100, 250]])
        mask = np.zeros((720, 960), np.uint8)
        cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
        self.assertEqual(label_bucket(quad, mask), "fp_eval")


class AugmentationGenerateSmoke(unittest.TestCase):
    def test_v1_structure_without_catalog(self):
        try:
            generate_version("v1", np_temp := _tmp_dir(), count=2, backgrounds=None)
        except ValueError as exc:
            self.assertIn("images directory", str(exc).lower())


def _tmp_dir():
    import tempfile
    from pathlib import Path

    return Path(tempfile.mkdtemp())


if __name__ == "__main__":
    unittest.main()