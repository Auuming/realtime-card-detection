import unittest

import cv2
import numpy as np

from card_frame_color import RECTIFIED_SIZE, SIDE_INSET, STRIP_ROWS, expected_frame_family, observe_frame_color


def card_with_frame(upper, lower=None):
    w, h = RECTIFIED_SIZE
    # Red sleeve and unrelated blue art surround the sampled print-frame strips.
    image = np.full((h, w, 3), (0, 240, 185), np.uint8)
    image[:, 9:-9] = (105, 190, 140)
    start, end = SIDE_INSET
    for y0, y1 in STRIP_ROWS:
        shade = lower if lower is not None and y0 > h // 2 else upper
        image[y0:y1, start:end] = shade
        image[y0:y1, -end:-start] = shade
    return cv2.cvtColor(image, cv2.COLOR_HSV2BGR)


class FrameColorTests(unittest.TestCase):
    def test_reference_family_centers_and_rotation(self):
        examples = {
            "normal": (19, 156, 194), "effect": (10, 188, 182), "spell": (86, 230, 148),
            "trap": (162, 200, 170), "fusion": (145, 138, 154), "link": (104, 206, 152),
            "ritual": (109, 143, 186), "synchro": (20, 4, 226), "xyz": (76, 39, 45),
        }
        for family, hsv in examples.items():
            with self.subTest(family=family):
                card = card_with_frame(hsv)
                observed = observe_frame_color(card)
                self.assertEqual(observed.family, family)
                self.assertEqual(observed, observe_frame_color(cv2.rotate(card, cv2.ROTATE_180)))

    def test_mixed_color_abstains(self):
        card = card_with_frame((10, 188, 182), (86, 230, 148))
        self.assertIsNone(observe_frame_color(card).family)

    def test_glare_covering_one_half_abstains(self):
        card = card_with_frame((0, 0, 255), (86, 230, 148))
        self.assertIsNone(observe_frame_color(card).family)

    def test_close_normal_and_effect_abstain(self):
        card = card_with_frame((15, 172, 188))
        self.assertIsNone(observe_frame_color(card).family)

    def test_invalid_images_abstain(self):
        for image in (None, np.empty((0, 0, 3)), np.zeros((100, 100)), np.zeros((20, 20, 3), np.uint8)):
            with self.subTest(image_type=type(image)):
                self.assertIsNone(observe_frame_color(image).family)

    def test_metadata_abstains_on_mixed_or_unknown_types(self):
        self.assertEqual(expected_frame_family("Ritual Effect Monster"), "ritual")
        self.assertEqual(expected_frame_family("XYZ Monster"), "xyz")
        for value in ("Synchro Pendulum Effect Monster", "Trap Monster", "Monster", "Skill Card", None):
            with self.subTest(value=value):
                self.assertIsNone(expected_frame_family(value))


if __name__ == "__main__":
    unittest.main()
