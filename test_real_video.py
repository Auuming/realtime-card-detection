"""Regression checks for labeled evaluation and the opt-in matching experiment."""
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from evaluate_real_video import accepted_nms, score_boxes
from calibrate_real_video import calibrate
from prepare_video_training import prepare
from vision import propose_cards
from ygo_catalog import parse_card
from ygo_recognition import YgoRecognizer, artwork_gradients


class LabeledScoringTests(unittest.TestCase):
    def test_calibration_does_not_consume_cross_recording_crops(self):
        positive = {'expected_card_id': 1, 'candidates': [{'card_id': 1, 'score': .5}, {'card_id': 2, 'score': .3}]}
        negative = {'candidates': [{'card_id': 2, 'score': .2}, {'card_id': 1, 'score': .19}]}
        report = {'backbone': 'gradient_art', 'results': [
            {'split': 'development', 'oracle': [positive], 'negatives': [negative]},
            {'split': 'cross_recording', 'oracle': [], 'negatives': [{'candidates': [{'card_id': 1, 'score': 1.0}]}]}
        ]}
        result = calibrate(report)
        self.assertEqual((result['development_correct'], result['min_score']), (1, .5))
        self.assertEqual(result['development_negative_crops'], 1)

    def test_training_export_never_opens_cross_recording_video(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / 'development.avi'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 64))
            self.assertTrue(writer.isOpened())
            for _ in range(2):
                writer.write(np.full((64, 64, 3), 60, np.uint8))
            writer.release()
            def label(source, frame, split):
                return {'source': source, 'frame': frame, 'split': split, 'region': [0, 0, 64, 64],
                        'cards': [{'polygon': [[10, 10], [30, 10], [30, 50], [10, 50]]}]}
            manifest = {'sources': {'dev': {'file': 'development.avi'}, 'cross': {'file': 'missing.avi'}},
                        'frames': [label('dev', 0, 'development'), label('dev', 1, 'development'),
                                   label('cross', 0, 'cross_recording')]}
            prepare(manifest, root, root / 'prepared')
            provenance = json.loads((root / 'prepared/provenance.json').read_text())
            self.assertEqual({row['source'] for row in provenance['sources']}, {'dev'})
            self.assertTrue((root / 'prepared/labels/train/dev_000000.txt').is_file())
            self.assertTrue((root / 'prepared/labels/val/dev_000001.txt').is_file())

    def test_duplicate_predictions_and_ignored_regions(self):
        report = score_boxes([[0, 0, 100, 100], [0, 0, 100, 100], [200, 200, 300, 300]],
                             [[0, 0, 100, 100], [400, 400, 500, 500]], [[190, 190, 310, 310]])
        self.assertEqual((report['tp'], report['fp'], report['fn'], report['ignored_predictions']), (1, 1, 1, 1))

    def test_target_matching_takes_precedence_over_ignore(self):
        report = score_boxes([[0, 0, 100, 100]], [[0, 0, 100, 100]], [[0, 0, 100, 100]])
        self.assertEqual((report['tp'], report['fn']), (1, 0))

    def test_acceptance_nms_prefers_stronger_match_but_keeps_separate_cards(self):
        def row(box, score, card_id=1):
            return {'box': box, 'card_id': card_id, 'candidates': [{'score': score}]}
        rows = [row([0, 0, 100, 100], .4), row([0, 0, 100, 100], .8),
                row([200, 0, 300, 100], .7), row([400, 0, 500, 100], .9, None)]
        result = accepted_nms(rows)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]['candidates'][0]['score'], .8)


class GradientAndMarginTests(unittest.TestCase):
    def test_gradient_features_handle_brightness_and_blank(self):
        image = np.full((352, 252, 3), 30, np.uint8)
        cv2.circle(image, (125, 150), 55, (90, 90, 90), -1)
        first = artwork_gradients(image)
        bright = artwork_gradients(cv2.add(image, np.full_like(image, 40)))
        np.testing.assert_allclose(first, bright, atol=1e-5)
        self.assertEqual(float(np.linalg.norm(artwork_gradients(np.zeros_like(image)))), 0)

    def test_margin_uses_distinct_identities_and_can_reject_high_scores(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cards = [asdict(parse_card({'id': i, 'name': str(i), 'type': 'Monster'})) for i in [1, 2]]
            (root / 'catalog.json').write_text(json.dumps(cards))
            # Two reference rows for identity 1 must not compete with each other.
            (root / 'index_gradient_art_ids.json').write_text('[1,1,2]')
            np.save(root / 'index_gradient_art.npy', np.array([[.9, .43589], [.895, .44606], [.89, .45596]], np.float32))
            recognizer = YgoRecognizer(directory, 'gradient_art', min_score=.8, min_margin=.05)
            with patch.object(recognizer, '_embed', return_value=np.array([1, 0], np.float32)):
                crop = np.zeros((8, 8, 3), np.uint8)
                self.assertEqual([c.card_id for c in recognizer.rank_candidates(crop)], [1, 2])
                self.assertIsNone(recognizer.recognize(crop))
                recognizer.min_margin = .005
                self.assertEqual(recognizer.recognize(crop).card_id, 1)

    def test_invalid_thresholds_are_rejected(self):
        with self.assertRaises(ValueError):
            YgoRecognizer(min_margin=-.1)
        with self.assertRaises(ValueError):
            YgoRecognizer(min_score=float('nan'))

    def test_stale_index_cannot_fall_through_to_a_different_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            card = asdict(parse_card({'id': 1, 'name': 'Known', 'type': 'Monster'}))
            (root / 'catalog.json').write_text(json.dumps([card]))
            (root / 'index_gradient_art_ids.json').write_text('[99,1]')
            np.save(root / 'index_gradient_art.npy', np.eye(2, dtype=np.float32))
            self.assertFalse(YgoRecognizer(directory, 'gradient_art').is_ready())

    def test_blank_proposal_frame_and_invalid_configuration(self):
        self.assertEqual(propose_cards(np.zeros((480, 640, 3), np.uint8)), [])
        with self.assertRaises(ValueError):
            propose_cards(np.zeros((480, 640, 3), np.uint8), max_area_fraction=0)


if __name__ == '__main__':
    unittest.main()
