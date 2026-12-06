"""Exercise the headless check on a tiny offline catalog and decoded video."""
import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from verify_ygo import catalog_smoke, inspect_video
from ygo_catalog import parse_card
from ygo_recognition import YgoRecognizer


class HeadlessChecks(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "images").mkdir()
        self.image = np.zeros((352, 252, 3), np.uint8)
        self.image[:176] = (0, 0, 255)
        self.image[176:] = (255, 0, 0)
        second = np.full_like(self.image, (0, 255, 0))
        cards = []
        for card_id, image in enumerate([self.image, second], 1):
            card = parse_card({"id": card_id, "name": f"Card {card_id}", "type": "Monster"})
            card.image_path = f"images/{card_id}.png"
            cards.append(asdict(card))
            self.assertTrue(cv2.imwrite(str(self.root / card.image_path), image))
        (self.root / "catalog.json").write_text(json.dumps(cards))
        self.recognizer = YgoRecognizer(str(self.root), "color_hist", min_score=.9)
        self.recognizer.build_index()

    def test_catalog_smoke_counts_variants_and_rejects_negatives(self):
        report = catalog_smoke(self.recognizer, 2)
        self.assertEqual((report["cases"], report["matched"]), (8, 8))
        self.assertEqual(report["negative_false_accepts"], 0)
        self.assertFalse(report["independent_accuracy"])
        with self.assertRaises(ValueError):
            catalog_smoke(self.recognizer, 0)

    def test_video_samples_actual_frames_and_handles_empty_field(self):
        video = self.root / "fixture.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 480))
        self.assertTrue(writer.isOpened())
        try:
            for i in range(4):
                frame = np.full((480, 640, 3), 40, np.uint8)
                if i < 2:
                    frame[60:412, 190:442] = self.image
                    cv2.rectangle(frame, (190, 60), (441, 411), (255, 255, 255), 3)
                writer.write(frame)
        finally:
            writer.release()
        report = inspect_video(self.recognizer, video, self.root, every_seconds=.2, max_frames=2)
        self.assertEqual([row["frame"] for row in report["results"]], [0, 2])
        self.assertIn(1, [card["card_id"] for card in report["results"][0]["cards"]])
        self.assertEqual(report["results"][1]["cards"], [])
        self.assertTrue((self.root / "frame_000000.jpg").is_file())
        self.assertFalse(report["independent_accuracy"])

    def test_video_invalid_parameters_and_missing_source_fail(self):
        with self.assertRaises(ValueError):
            inspect_video(self.recognizer, self.root / "missing.mp4", self.root)
        with self.assertRaises(ValueError):
            inspect_video(self.recognizer, self.root / "missing.mp4", self.root, every_seconds=0)


if __name__ == "__main__":
    unittest.main()
