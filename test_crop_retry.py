"""Unit tests for the optional draw2 crop-retry experiment."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from draw2_recognition import Draw2HybridRecognizer
from ygo_catalog import parse_card
from ygo_recognition import YgoRecognitionResult


class CropRetryFixture:
    def setUp(self):
        self.r = object.__new__(Draw2HybridRecognizer)
        self.r.cards = {i: parse_card({'id': i, 'name': str(i), 'type': 'Monster'}) for i in (1, 2)}
        self.r.is_ready = lambda: True
        self.r.classifier_min_score = .5
        self.r.classifier_min_margin = .2
        self.r.crop_retry = True
        self.r.retry_reference_dir = None
        self.r.gradient = Mock()
        self.r.gradient.accept_candidates.return_value = None
        self.r.gradient.min_score = .35
        self.r.gradient.min_margin = .08
        self.r._classify = Mock()
        self.crop = np.zeros((352, 252, 3), np.uint8)

    def gradient_hit(self, card_id, score):
        details = self.r.cards[card_id]
        return YgoRecognitionResult(card_id, str(card_id), score, details, 'gradient_art')


class CropRetryTests(CropRetryFixture, unittest.TestCase):
    def test_strong_neural_bypasses_crop_retry(self):
        self.r._classify = Mock(return_value=[(1, .92), (2, .01)])
        self.r.gradient.rank_vectors.return_value = [self.gradient_hit(2, .25)]
        hit = self.r.accept_candidates(self.r.rank_candidates(self.crop))
        self.assertEqual(hit.source, 'draw2_classifier')
        self.assertEqual(self.r._classify.call_count, 1)

    def test_crop_retry_success_without_reference_uses_weaker_vit_score(self):
        self.r.gradient.rank_vectors.return_value = [
            self.gradient_hit(2, .26),
            self.gradient_hit(1, .24),
        ]
        self.r._classify = Mock(side_effect=[
            [(1, .03), (2, .01)],
            [(1, .55), (2, .1)],
            [(1, .62), (2, .05)],
        ])
        results = self.r.rank_candidates(self.crop)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].source, 'draw2_crop_retry')
        self.assertEqual(results[0].card_id, 1)
        self.assertAlmostEqual(results[0].score, .55)
        self.assertIsNotNone(self.r.accept_candidates(results))

    def test_low_gradient_wrong_top_still_retries_on_inner_views(self):
        self.r.gradient.rank_vectors.return_value = [self.gradient_hit(2, .26), self.gradient_hit(1, .24)]
        self.r._classify = Mock(side_effect=[
            [(1, .04), (2, .01)],
            [(1, .58), (2, .1)],
            [(1, .57), (2, .05)],
        ])
        results = self.r.rank_candidates(self.crop)
        self.assertEqual(results[0].source, 'draw2_crop_retry')
        self.assertEqual(results[0].card_id, 1)

    def test_orb_veto_falls_back_with_neural_corroboration(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / '1.jpg'
            cv2.imwrite(str(path), self.crop)
            self.r.retry_reference_dir = Path(folder)
            self.r.gradient.rank_vectors.return_value = [
                self.gradient_hit(1, .30),
                self.gradient_hit(2, .28),
            ]
            self.r._classify = Mock(side_effect=[
                [(1, .04), (2, .01)],
                [(1, .58), (2, .1)],
                [(1, .57), (2, .05)],
            ])
            with patch('draw2_recognition.verify_artwork_geometry', return_value=None):
                results = self.r.rank_candidates(self.crop)
            self.assertEqual(results[0].source, 'gradient_art')
            self.assertEqual(results[0].card_id, 1)
            self.assertTrue(results[0].neural_corroborated)

    def test_disagreeing_inner_views_stay_on_gradient(self):
        self.r.gradient.rank_vectors.return_value = [self.gradient_hit(2, .26), self.gradient_hit(1, .24)]
        self.r._classify = Mock(side_effect=[
            [(1, .04), (2, .01)],
            [(1, .55), (2, .1)],
            [(2, .6), (1, .05)],
        ])
        results = self.r.rank_candidates(self.crop)
        self.assertEqual(results[0].source, 'gradient_art')
        self.assertFalse(results[0].neural_corroborated)

    def test_no_reference_requires_full_crop_neural_match(self):
        self.r.gradient.rank_vectors.return_value = [self.gradient_hit(2, .26)]
        self.r._classify = Mock(side_effect=[
            [(1, .04), (2, .01)],
            [(1, .55), (2, .1)],
            [(1, .6), (2, .05)],
        ])
        results = self.r.rank_candidates(self.crop)
        self.assertEqual(results[0].source, 'draw2_crop_retry')

        self.r._classify.side_effect = [
            [(2, .04), (1, .01)],
            [(1, .55), (2, .1)],
            [(1, .6), (2, .05)],
        ]
        results = self.r.rank_candidates(self.crop)
        self.assertEqual(results[0].source, 'gradient_art')

    def test_accepted_gradient_bypass_skips_crop_retry(self):
        accepted = self.gradient_hit(1, .42)
        self.r.gradient.accept_candidates.return_value = accepted
        self.r.gradient.rank_vectors.return_value = [accepted, self.gradient_hit(2, .30)]
        self.r._classify = Mock(side_effect=[
            [(2, .005), (1, .004)],
            [(2, .55), (1, .1)],
        ])
        results = self.r.rank_candidates(self.crop)
        self.assertEqual(results[0].source, 'gradient_art')
        self.assertEqual(self.r._classify.call_count, 2)

    def test_retry_reuses_legacy_twelve_percent_view(self):
        self.r.gradient.rank_vectors.return_value = [
            self.gradient_hit(2, .36), self.gradient_hit(1, .34)
        ]
        self.r._classify.side_effect = [
            [(1, .20), (2, .01)],
            [(1, .58), (2, .10)],
            [(1, .57), (2, .05)],
        ]
        hit = self.r.recognize(self.crop)
        self.assertEqual((hit.card_id, hit.source), (1, 'draw2_crop_retry'))
        self.assertEqual(self.r._classify.call_count, 3)

    def test_high_score_with_small_inner_margin_is_rejected(self):
        self.r.gradient.rank_vectors.return_value = [self.gradient_hit(2, .26)]
        self.r._classify.side_effect = [
            [(1, .20), (2, .01)],
            [(1, .58), (2, .10)],
            [(1, .57), (2, .44)],
        ]
        self.assertIsNone(self.r.recognize(self.crop))

    def test_experiment_disabled_keeps_baseline_ranking(self):
        self.r.crop_retry = False
        self.r.gradient.rank_vectors.return_value = [self.gradient_hit(2, .26)]
        self.r._classify = Mock(return_value=[(1, .04), (2, .01)])
        results = self.r.rank_candidates(self.crop)
        self.assertEqual(results[0].source, 'gradient_art')
        self.assertEqual(self.r._classify.call_count, 1)

    def test_retry_reference_dir_not_used_by_legacy_geometry(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / '1.jpg'
            rng = np.random.default_rng(2)
            cv2.imwrite(str(path), rng.integers(0, 256, self.crop.shape, np.uint8))
            self.r.retry_reference_dir = Path(folder)
            self.r.gradient.rank_vectors.return_value = [self.gradient_hit(2, .26)]
            self.r._classify = Mock(return_value=[(1, .03), (2, .005)])
            with patch('draw2_recognition.verify_artwork_geometry', return_value=.75) as verify:
                with patch.object(self.r, '_metadata_reference', return_value=None):
                    results = self.r.rank_candidates(self.crop)
            verify.assert_not_called()
            self.assertEqual(results[0].source, 'gradient_art')

    def test_retry_reference_dir_used_for_orb_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / '1.jpg'
            cv2.imwrite(str(path), np.random.default_rng(1).integers(0, 256, self.crop.shape, np.uint8))
            self.r.retry_reference_dir = Path(folder)
            self.r.gradient.rank_vectors.return_value = [self.gradient_hit(2, .26)]
            self.r._classify = Mock(side_effect=[
                [(1, .04), (2, .01)],
                [(1, .58), (2, .1)],
                [(1, .57), (2, .05)],
            ])
            with patch('draw2_recognition.verify_artwork_geometry', return_value=.7):
                results = self.r.rank_candidates(self.crop)
            self.assertEqual(results[0].source, 'draw2_crop_retry')

    def test_full_crop_agreement_sets_neural_corroborated_on_fallback(self):
        self.r.gradient.rank_vectors.return_value = [self.gradient_hit(1, .30), self.gradient_hit(2, .28)]
        self.r._classify = Mock(side_effect=[
            [(1, .04), (2, .01)],
            [(2, .55), (1, .1)],
            [(2, .6), (1, .05)],
        ])
        results = self.r.rank_candidates(self.crop)
        self.assertEqual(results[0].source, 'gradient_art')
        self.assertTrue(results[0].neural_corroborated)


if __name__ == '__main__':
    unittest.main()