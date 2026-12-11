"""Unit tests for card_frame_color (synthetic strips, mapping, abstain paths)."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from card_frame_color import (
    FRAME_FAMILIES,
    RECTIFIED_SIZE,
    STRIP_ROIS,
    calibrate_from_catalog,
    expected_frame_family,
    observe_frame_color,
    reset_calibration,
)


def bgr_from_hsv(h: float, s: float, v: float) -> tuple[int, int, int]:
    patch = np.uint8([[[h, s, v]]])
    b, g, r = cv2.cvtColor(patch, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


class ExpectedFamilyTests(unittest.TestCase):
    def test_known_monster_and_spell_trap_mappings(self):
        self.assertEqual(expected_frame_family("Normal Monster"), "normal")
        self.assertEqual(expected_frame_family("Effect Monster"), "effect")
        self.assertEqual(expected_frame_family("Spell Card"), "spell")
        self.assertEqual(expected_frame_family("Trap Card"), "trap")
        self.assertEqual(expected_frame_family("Fusion Monster"), "fusion")
        self.assertEqual(expected_frame_family("Synchro Monster"), "synchro")
        self.assertEqual(expected_frame_family("XYZ Monster"), "xyz")
        self.assertEqual(expected_frame_family("Link Monster"), "link")
        self.assertEqual(expected_frame_family("Ritual Monster"), "ritual")

    def test_pendulum_and_unknown_abstain(self):
        self.assertIsNone(expected_frame_family("Pendulum Effect Monster"))
        self.assertIsNone(expected_frame_family("Skill Card"))
        self.assertIsNone(expected_frame_family(""))
        self.assertIsNone(expected_frame_family(None))


class SyntheticCardTests(unittest.TestCase):
    def setUp(self):
        reset_calibration()

    def _synthetic_card(self, frame_hsv: tuple[float, float, float]) -> np.ndarray:
        width, height = RECTIFIED_SIZE
        card = np.full((height, width, 3), (48, 48, 48), dtype=np.uint8)
        color = bgr_from_hsv(*frame_hsv)
        for _name, x0, y0, x1, y1 in STRIP_ROIS:
            xs, xe = int(width * x0), int(width * x1)
            ys, ye = int(height * y0), int(height * y1)
            card[ys:ye, xs:xe] = color
        return card

    def test_spell_frame_agrees(self):
        obs = observe_frame_color(self._synthetic_card((52, 155, 165)))
        self.assertEqual(obs.family, "spell")
        self.assertGreater(obs.confidence, 0.5)
        self.assertTrue(obs.reason.startswith("agreed:"))

    def test_trap_frame_agrees(self):
        obs = observe_frame_color(self._synthetic_card((158, 120, 175)))
        self.assertEqual(obs.family, "trap")

    def test_xyz_low_value_frame(self):
        obs = observe_frame_color(self._synthetic_card((0, 40, 45)))
        self.assertEqual(obs.family, "xyz")

    def test_mixed_strips_abstain(self):
        width, height = RECTIFIED_SIZE
        card = np.full((height, width, 3), (48, 48, 48), dtype=np.uint8)
        spell = bgr_from_hsv(52, 155, 165)
        trap = bgr_from_hsv(158, 120, 175)
        for index, (_name, x0, y0, x1, y1) in enumerate(STRIP_ROIS):
            xs, xe = int(width * x0), int(width * x1)
            ys, ye = int(height * y0), int(height * y1)
            card[ys:ye, xs:xe] = spell if index % 2 == 0 else trap
        obs = observe_frame_color(card)
        self.assertIsNone(obs.family)
        self.assertIn(obs.reason, ("mixed_frames", "near_tie"))

    def test_glare_strip_abstains_when_coverage_low(self):
        width, height = RECTIFIED_SIZE
        card = self._synthetic_card((52, 155, 165))
        for _name, x0, y0, x1, y1 in STRIP_ROIS[:4]:
            xs, xe = int(width * x0), int(width * x1)
            ys, ye = int(height * y0), int(height * y1)
            card[ys:ye, xs:xe] = (255, 255, 255)
        obs = observe_frame_color(card)
        self.assertIsNone(obs.family)
        self.assertIn("insufficient_strips", obs.reason)

    def test_empty_image(self):
        obs = observe_frame_color(np.zeros((0, 0, 3), dtype=np.uint8))
        self.assertEqual((obs.family, obs.confidence, obs.reason), (None, 0.0, "empty_image"))


class CalibrationTests(unittest.TestCase):
    def tearDown(self):
        reset_calibration()

    def test_calibration_report_without_catalog(self):
        with TemporaryDirectory() as directory:
            report = calibrate_from_catalog(directory)
        self.assertFalse(report["calibrated"])
        self.assertEqual(report["samples_per_family"], {family: 0 for family in FRAME_FAMILIES})

    def test_calibration_collects_samples(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            images = root / "images"
            images.mkdir()
            rows = []
            for card_id, family in enumerate(("spell", "trap"), start=1):
                hsv = (52, 155, 165) if family == "spell" else (158, 120, 175)
                image = np.full((352, 252, 3), bgr_from_hsv(*hsv), dtype=np.uint8)
                cv2.imwrite(str(images / f"{card_id}.jpg"), image)
                rows.append({
                    "card_id": card_id,
                    "type": "Spell Card" if family == "spell" else "Trap Card",
                    "image_path": f"images/{card_id}.jpg",
                })
            (root / "catalog.json").write_text(json.dumps(rows), encoding="utf-8")
            report = calibrate_from_catalog(root)
        self.assertGreater(report["samples_per_family"]["spell"], 0)
        self.assertGreater(report["samples_per_family"]["trap"], 0)


if __name__ == "__main__":
    unittest.main()