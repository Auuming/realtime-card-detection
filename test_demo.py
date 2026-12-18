"""Safety and integration regressions for the real-footage demo path."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch
import cv2
import numpy as np
from app import App, UNKNOWN_CARD
from draw2_recognition import Draw2HybridRecognizer, verify_artwork_geometry
from evaluate_real_video import describe
from field_tracking import remap_results, validate_field_region
from vision import detect_cards
from ygo_catalog import parse_card
from ygo_recognition import YgoRecognitionResult


class DemoGeometryTests(unittest.TestCase):
    def test_oriented_detector_preserves_rotation_and_rejects_overlay(self):
        card = cv2.boxPoints(((100, 120), (60, 90), 27))
        overlay = cv2.boxPoints(((250, 250), (390, 390), 0))
        tensor = Mock(); tensor.cpu.return_value.numpy.return_value = np.stack([card, overlay])
        model = Mock(); model.predict.return_value = [SimpleNamespace(obb=SimpleNamespace(xyxyxyxy=tensor))]
        result = detect_cards(np.zeros((500, 500, 3), np.uint8), model, .25, .15, 1280)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(cv2.contourArea(result[0]), cv2.contourArea(card), places=2)
        self.assertEqual(model.predict.call_args.kwargs['imgsz'], 1280)
        self.assertTrue(any(abs(float(p[0]) - round(float(p[0]))) > .01 for p in result[0]))

    def test_artwork_geometry_rejects_background_and_shared_frame(self):
        rng = np.random.default_rng(4)
        reference = rng.integers(0, 256, (352, 252, 3), dtype=np.uint8)
        reference = cv2.GaussianBlur(reference, (3, 3), .6)
        self.assertIsNotNone(verify_artwork_geometry(cv2.rotate(reference, cv2.ROTATE_180), reference))
        unrelated = rng.integers(0, 256, reference.shape, dtype=np.uint8)
        self.assertIsNone(verify_artwork_geometry(unrelated, reference))
        shared_frame = reference.copy(); shared_frame[35:280, 10:242] = 80
        self.assertIsNone(verify_artwork_geometry(shared_frame, reference))

    def test_results_follow_boxes_and_clear_replaced_card(self):
        rng = np.random.default_rng(3)
        frame = rng.integers(0, 256, (400, 600, 3), dtype=np.uint8)
        boxes = [np.float32([[20,20],[200,20],[200,300],[20,300]]),
                 np.float32([[350,20],[530,20],[530,300],[350,300]])]
        self.assertEqual(remap_results(frame, boxes, ['first','second'], frame, boxes[::-1]), ['second','first'])
        replacement = frame.copy(); replacement[20:301,20:201] = rng.integers(0,256,(281,181,3),dtype=np.uint8)
        self.assertEqual(remap_results(frame, boxes, ['first','second'], replacement, boxes), [None,'second'])
        self.assertEqual(remap_results(None, [], [], frame, boxes), [None,None])

    def test_invalid_field_region_cannot_silently_hide_cards(self):
        for region in [[0,0,2,1], [.5,0,.2,1], [0,0,1,float('nan')]]:
            with self.assertRaises(ValueError): validate_field_region(region)


class FieldScanStatusTests(unittest.TestCase):
    def _scan_app(self, recognizer):
        app = SimpleNamespace(ygo_recognizer=recognizer)
        app.recognize_field_crop = lambda crop: App.recognize_field_crop(app, crop)
        return app

    def _card(self, card_id=1, score=0.9):
        details = parse_card({'id': card_id, 'name': f'Card {card_id}', 'type': 'Monster'})
        return YgoRecognitionResult(card_id, details.name, score, details, 'dinov2')

    def test_accepted_candidate_is_not_low_confidence(self):
        frame = np.zeros((300, 400, 3), dtype=np.uint8)
        boxes = [cv2.boxPoints(((100, 120), (75, 110), 0))]
        first, second = self._card(1, 0.9), self._card(2, 0.5)
        recognizer = Mock()
        recognizer.rank_candidates.return_value = [first, second]
        recognizer.accept_candidates.return_value = first
        _, _, _, outcomes, errors = App.run_field_scan(self._scan_app(recognizer), frame, boxes, 1)
        self.assertEqual(errors, [])
        self.assertFalse(outcomes[0].low_confidence)

    def test_rejected_named_candidate_is_tentative_low_confidence(self):
        frame = np.zeros((300, 400, 3), dtype=np.uint8)
        boxes = [cv2.boxPoints(((100, 120), (75, 110), 0))]
        first, second = self._card(3, 0.4), self._card(4, 0.39)
        recognizer = Mock()
        recognizer.rank_candidates.return_value = [first, second]
        recognizer.accept_candidates.return_value = None
        _, _, _, outcomes, errors = App.run_field_scan(self._scan_app(recognizer), frame, boxes, 1)
        self.assertEqual(errors, [])
        self.assertTrue(outcomes[0].low_confidence)
        self.assertEqual(outcomes[0].card_id, 3)
        recognizer.rank_candidates.assert_called_once()
        self.assertEqual(recognizer.rank_candidates.call_args.args[1], 2)

    def test_weak_gradient_policy_hides_only_uncorroborated_near_ties(self):
        first = replace(self._card(1, .26), source='gradient_art')
        second = replace(self._card(2, .255), source='gradient_art')
        recognizer = Mock(min_score=.35)
        recognizer.accept_candidates.return_value = None
        app = self._scan_app(recognizer)
        app.hide_weak_gradient = True
        crop = np.zeros((100, 100, 3), np.uint8)
        recognizer.rank_candidates.return_value = [first, second]
        self.assertIs(app.recognize_field_crop(crop), UNKNOWN_CARD)
        for candidates in (
            [replace(first, neural_corroborated=True), second],
            [first, replace(second, score=.20)],
            [replace(first, score=.36), replace(second, score=.35)],
            [replace(first, source='dinov2'), second],
            [first],
        ):
            with self.subTest(candidates=candidates):
                recognizer.rank_candidates.return_value = candidates
                self.assertTrue(app.recognize_field_crop(crop).low_confidence)
        recognizer.rank_candidates.return_value = [first, second]
        recognizer.accept_candidates.return_value = first
        self.assertIs(app.recognize_field_crop(crop), first)

    def test_empty_guarded_rank_stays_unknown(self):
        frame = np.zeros((300, 400, 3), dtype=np.uint8)
        boxes = [cv2.boxPoints(((100, 120), (75, 110), 0))]
        recognizer = Mock()
        recognizer.rank_candidates.return_value = []
        _, _, _, outcomes, errors = App.run_field_scan(self._scan_app(recognizer), frame, boxes, 1)
        self.assertEqual(outcomes, [UNKNOWN_CARD])
        self.assertEqual(errors, [])
        recognizer.accept_candidates.assert_not_called()

    def test_completed_unknown_survives_remap_and_error_is_pending(self):
        rng = np.random.default_rng(42)
        frame = rng.integers(0, 256, (300, 400, 3), dtype=np.uint8)
        boxes = [cv2.boxPoints(((x, 120), (75, 110), 0)) for x in (100, 275)]
        recognizer = Mock()
        recognizer.rank_candidates.side_effect = [[], RuntimeError('camera crop error')]
        _, _, _, outcomes, errors = App.run_field_scan(self._scan_app(recognizer), frame, boxes, 1)
        self.assertEqual(outcomes, [UNKNOWN_CARD, None])
        self.assertEqual(errors, ['camera crop error'])
        self.assertEqual(remap_results(frame, boxes, outcomes, frame, boxes[::-1]),
                         [None, UNKNOWN_CARD])
        self.assertEqual(remap_results(frame, boxes, outcomes, frame, [boxes[1]]), [None])


class HybridFixture:

    def setUp(self):
        self.r = object.__new__(Draw2HybridRecognizer)
        self.r.cards = {i: parse_card({'id':i,'name':str(i),'type':'Monster'}) for i in [1,2]}
        self.r.is_ready = lambda: True
        self.r.crop_retry = False
        self.r.classifier_min_score=.5; self.r.classifier_min_margin=.2
        self.r.gradient=Mock(); self.r.gradient.accept_candidates.return_value=None
        self.r.gradient.rank_vectors.return_value=[self.result(2,.25),self.result(1,.24)]
        self.crop=np.zeros((352,252,3),np.uint8)
    def result(self, id, score):
        return YgoRecognitionResult(id,str(id),score,self.r.cards[id],'gradient_art')


class HybridGuardTests(HybridFixture, unittest.TestCase):
    def test_unknown_global_winner_is_not_replaced_by_catalog_runner_up(self):
        self.r._classify=lambda *_:[(999,.9),(1,.02)]
        self.assertEqual(self.r.rank_candidates(self.crop),[])
    def test_strong_disagreement_rejects_confident_neural_label(self):
        self.r._classify=lambda *_:[(1,.9),(2,.02)]
        self.r.gradient.accept_candidates.return_value=self.result(2,.7)
        self.assertEqual(self.r.rank_candidates(self.crop),[])
    def test_weak_neural_candidate_without_reference_cannot_self_confirm(self):
        self.r._classify=lambda *_:[(1,.10),(2,.002)]
        results=self.r.rank_candidates(self.crop)
        self.assertEqual(results[0].card_id,2)
        self.assertEqual(results[0].source,'gradient_art')


class CropConsensusTests(HybridFixture, unittest.TestCase):
    def test_two_views_must_agree_with_artwork_hypothesis(self):
        self.r.gradient.rank_vectors.return_value=[self.result(1,.42),self.result(2,.41)]
        self.r._classify=Mock(side_effect=[[(2,.005),(1,.004)],[(1,.24),(2,.01)],[(1,.07),(2,.003)]])
        hit=self.r.accept_candidates(self.r.rank_candidates(self.crop))
        self.assertEqual((hit.card_id,hit.source),(1,'draw2_consensus'))
    def test_disagreeing_second_view_does_not_confirm_weak_score(self):
        self.r.gradient.rank_vectors.return_value=[self.result(1,.42),self.result(2,.41)]
        self.r._classify=Mock(side_effect=[[(2,.005),(1,.004)],[(1,.24),(2,.01)],[(2,.07),(1,.003)]])
        results=self.r.rank_candidates(self.crop)
        self.assertEqual(results[0].source,'gradient_art')


class FrameColorDiagnosticsTests(HybridFixture, unittest.TestCase):
    def test_conflict_is_recorded_without_altering_acceptance(self):
        self.r.cards[1] = parse_card({"id": 1, "name": "Spell", "type": "Spell Card"})
        self.r._classify = lambda *_: [(1, .9), (2, .02)]
        baseline = describe(self.r, self.crop)
        observed = SimpleNamespace(family="fusion", confidence=.8, reason="classified")
        with patch("card_frame_color.observe_frame_color", return_value=observed) as observe:
            report = describe(self.r, self.crop, frame_color=True)
            observe.assert_called_once()
        diagnostic = report.pop("frame_color")
        self.assertEqual(report, baseline)
        self.assertEqual(report["card_id"], 1)
        self.assertEqual(diagnostic["observed_family"], "fusion")
        self.assertEqual(diagnostic["confidence"], .8)
        self.assertEqual(
            [item["comparison"] for item in diagnostic["candidates"]],
            ["conflict", "abstain"],
        )


if __name__ == '__main__': unittest.main()
