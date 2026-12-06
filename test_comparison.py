"""Verify ablation isolation, matched inputs, and honest rejection metrics."""
import unittest
from unittest.mock import Mock, patch
import numpy as np
from draw2_recognition import Draw2HybridRecognizer
from test_demo import HybridFixture
from compare_baselines import pixel_hash, run_comparison, score_predictions


class VariantIsolationTests(HybridFixture, unittest.TestCase):
    def test_classifier_cannot_use_artwork_veto_or_fallback(self):
        self.r.variant='classifier'
        self.r._classify=Mock(return_value=[(1,.9),(2,.01)])
        self.r.gradient.accept_candidates.return_value=self.result(2,.9)
        self.assertEqual(self.r.rank_candidates(self.crop)[0].card_id,1)
        self.r.gradient.rank_vectors.assert_not_called()
        self.r._classify.return_value=[(1,.1),(2,.01)]
        self.assertEqual(self.r.rank_candidates(self.crop),[])

    def test_artwork_variant_never_calls_crop_consensus_or_geometry(self):
        self.r.variant='artwork'
        self.r._classify=Mock(return_value=[(1,.1),(2,.01)])
        self.r.gradient.rank_vectors.return_value=[self.result(1,.45),self.result(2,.30)]
        with patch('draw2_recognition.verify_artwork_geometry') as geo:
            self.assertEqual(self.r.rank_candidates(self.crop)[0].source,'gradient_art')
            geo.assert_not_called()
        self.r._classify.assert_called_once()

    def test_geometry_addition_is_isolated_from_consensus(self):
        self.r.variant='geometry'
        self.r.cards[1].image_path='reference.jpg'
        self.r._classify=Mock(return_value=[(1,.1),(2,.01)])
        self.r.gradient.rank_vectors.return_value=[self.result(2,.45),self.result(1,.30)]
        with patch('draw2_recognition.cv2.imread',return_value=self.crop), patch('draw2_recognition.verify_artwork_geometry',return_value=.9):
            self.assertEqual(self.r.rank_candidates(self.crop)[0].source,'draw2_geometry')
        self.r._classify.assert_called_once()

    def test_bad_variant_is_rejected_before_asset_setup(self):
        with self.assertRaises(ValueError): Draw2HybridRecognizer(variant='unsupported')


class ComparisonProtocolTests(unittest.TestCase):
    def test_every_variant_receives_identical_pixels_and_rejection_is_not_a_correct_id(self):
        image=np.zeros((10,10,3),np.uint8)
        case={'id':'one','kind':'oracle','image':image,'pixel_sha256':pixel_hash(image)}
        r=Mock();r.rank_candidates.return_value=[];r.accept_candidates.return_value=None
        report=run_comparison([], [case], r, repeats=2)
        self.assertEqual(report['repeat_prediction_disagreements'],[])
        for result in report['variants'].values():
            self.assertIsNone(result['case_predictions']['one']['card_id'])
            self.assertEqual(len(result['case_latency_ms']['one']),2)

    def test_wrong_accept_reject_and_unverified_identity_are_separate(self):
        polygons=[[[0,0],[10,0],[10,20],[0,20]],[[30,0],[40,0],[40,20],[30,20]],[[60,0],[70,0],[70,20],[60,20]]]
        label={'source':'s','frame':0,'split':'development','ignore':[],
               'cards':[{'polygon':polygons[0],'card_id':1},{'polygon':polygons[1],'card_id':2},{'polygon':polygons[2],'card_id':None}]}
        frame={'label':label,'polygons':polygons,'case_ids':{'detected':['a','b','c'],'oracle':['o1','o2'],'negative':['n']},
               'localization':{'tp':3,'fp':0,'fn':0}}
        def pred(id):return {'card_id':id,'candidates':[{'score':.9}] if id is not None else [],'method':'mock'}
        result=score_predictions([frame],{'a':pred(99),'b':pred(None),'c':pred(123),'o1':pred(99),'o2':pred(None),'n':pred(None)})
        self.assertEqual(result['overall']['known_targets'],2)
        self.assertEqual(result['overall']['end_to_end_wrong_accepted_id'],1)
        self.assertEqual(result['overall']['known_unknown_or_missed'],1)
        self.assertEqual(result['overall']['end_to_end_correct_id'],0)
        self.assertEqual(result['overall']['negative_false_accepts'],0)


class AdditionalProtocolGuards(unittest.TestCase):
    def test_input_mutation_invalidates_comparison(self):
        image=np.zeros((8,8,3),np.uint8)
        c={'id':'a','kind':'oracle','image':image,'pixel_sha256':pixel_hash(image)}
        r=Mock()
        def mutate(im,top_k):
            im[0,0,0]+=1
            return []
        r.rank_candidates.side_effect=mutate;r.accept_candidates.return_value=None
        with self.assertRaisesRegex(RuntimeError,'mutated'):
            run_comparison([], [c], r, repeats=1)

    def test_common_support_excludes_unsupported_id_from_both_main_and_oracle_denominator(self):
        poly=[[[0,0],[10,0],[10,20],[0,20]],[[30,0],[40,0],[40,20],[30,20]]]
        label={'source':'s','frame':0,'split':'development','ignore':[],
               'cards':[{'polygon':poly[0],'card_id':1},{'polygon':poly[1],'card_id':2}]}
        f={'label':label,'polygons':poly,'case_ids':{'detected':['a','b'],'oracle':['x','y'],'negative':[]},'localization':{'tp':2,'fp':0,'fn':0}}
        reject={'card_id':None,'candidates':[],'method':None}
        result=score_predictions([f],{k:reject for k in ['a','b','x','y']},identity_support={1})
        self.assertEqual(result['overall']['known_targets'],1)
        self.assertEqual(result['overall']['oracle_crops'],1)
        self.assertEqual(result['overall']['known_unknown_or_missed'],1)
        self.assertEqual(list(result['per_identity']),['1'])

if __name__=='__main__':unittest.main()
