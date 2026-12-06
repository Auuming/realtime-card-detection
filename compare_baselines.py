"""Controlled cumulative ablation: one detector/crop set, four recognition variants.

No training or threshold selection occurs here. Previously tuned demo footage is
reported as development; nearby temporal-check frames are not independent data.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import cv2
import numpy as np

from draw2_recognition import COMPARISON_VARIANTS, Draw2HybridRecognizer
from evaluate_real_video import bounds, score_boxes, accepted_nms, summarize
from verify_ygo import file_sha256
from vision import detect_cards, warp

VARIANT_LABELS = {
    'classifier': 'B0: DRAW2 classifier',
    'artwork': 'B1: B0 + artwork fallback/veto',
    'geometry': 'B2: B1 + ORB geometry',
    'full': 'B3: B2 + crop consensus',
}


def pixel_hash(image):
    return hashlib.sha256(str((image.shape, str(image.dtype))).encode() + image.tobytes()).hexdigest()


def prepare_cases(manifest, videos_dir, model, output, detector_size=1920):
    frames, cases = [], []
    captures = {}
    warmed = False
    try:
        for label in manifest['frames']:
            source = label['source']
            if source not in captures:
                captures[source] = cv2.VideoCapture(str(videos_dir / manifest['sources'][source]['file']))
            cap = captures[source]
            cap.set(cv2.CAP_PROP_POS_FRAMES, label['frame'])
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'Cannot decode {source}:{label["frame"]}')
            if not warmed:
                detect_cards(image, model, confidence=.25, image_size=detector_size, max_area_fraction=.15)
                warmed = True
            started = time.perf_counter()
            polygons = detect_cards(image, model, confidence=.25, image_size=detector_size, max_area_fraction=.15)
            detector_ms = (time.perf_counter() - started) * 1000
            x1, y1, x2, y2 = label['region']
            polygons = [p for p in polygons if x1 <= p.mean(0)[0] <= x2 and y1 <= p.mean(0)[1] <= y2]
            localization = score_boxes([bounds(p) for p in polygons], [bounds(c['polygon']) for c in label['cards']], label['ignore'])
            frame = {'label': label, 'polygons': [p.tolist() for p in polygons], 'case_ids': defaultdict(list),
                     'localization': localization, 'detector_ms': detector_ms}
            def add(kind, index, crop, expected=None, polygon=None):
                uid = f'{source}_{label["frame"]:06d}_{kind}_{index:02d}'
                path = output / 'cases' / f'{uid}.png'
                if crop.size == 0 or not cv2.imwrite(str(path), crop):
                    raise ValueError(f'Cannot save clean case {uid}')
                cases.append({'id': uid, 'frame_index': len(frames), 'kind': kind,
                              'source': source, 'frame': label['frame'], 'split': label['split'],
                              'expected_card_id': expected, 'polygon': polygon, 'image': crop,
                              'pixel_sha256': pixel_hash(crop), 'path': f'cases/{uid}.png'})
                frame['case_ids'][kind].append(uid)
            for i, poly in enumerate(polygons):
                add('detected', i, warp(image, poly), polygon=poly.tolist())
            for i, card in enumerate(label['cards']):
                if card['card_id'] is not None:
                    add('oracle', i, warp(image, card['polygon']), card['card_id'])
            for i, box in enumerate(label.get('negative_regions', [])):
                a, b, c, d = box
                add('negative', i, image[b:d, a:c].copy())
            frames.append(frame)
    finally:
        for cap in captures.values(): cap.release()
    return frames, cases


def infer(recognizer, image):
    candidates = recognizer.rank_candidates(image, 3)
    accepted = recognizer.accept_candidates(candidates)
    return {'card_id': accepted.card_id if accepted else None,
            'method': accepted.source if accepted else None,
            'candidates': [{'card_id': c.card_id, 'name': c.name, 'score': c.score} for c in candidates]}


def score_predictions(frames, predictions, identity_support=None):
    rows, identities = [], defaultdict(lambda: Counter())
    for frame in frames:
        label = frame['label']
        detected = [{'box': bounds(p), 'polygon': p, **predictions[uid]}
                    for p, uid in zip(frame['polygons'], frame['case_ids']['detected'])]
        accepted = accepted_nms(detected)
        matches = score_boxes([p['box'] for p in accepted], [bounds(c['polygon']) for c in label['cards']], label['ignore'])
        matched = {ti: accepted[pi]['card_id'] for pi, ti in matches['matches']}
        correct = wrong = 0
        for ti, card in enumerate(label['cards']):
            expected = card['card_id']
            if expected is None or (identity_support is not None and expected not in identity_support): continue
            actual = matched.get(ti)
            identities[expected]['targets'] += 1
            if actual == expected:
                correct += 1; identities[expected]['correct'] += 1
            elif actual is None:
                identities[expected]['unknown_or_missed'] += 1
            else:
                wrong += 1; identities[expected]['wrong'] += 1
        oracle = [{**predictions[uid], 'expected_card_id': expected}
                  for uid, expected in zip(frame['case_ids']['oracle'],
                                           [c['card_id'] for c in label['cards'] if c['card_id'] is not None])
                  if identity_support is None or expected in identity_support]
        negatives = [predictions[uid] for uid in frame['case_ids']['negative']]
        rows.append({'source': label['source'], 'frame': label['frame'], 'split': label['split'],
                     'localization': frame['localization'], 'accepted_localization': matches,
                     'known_targets': sum(c['card_id'] is not None and (identity_support is None or c['card_id'] in identity_support) for c in label['cards']),
                     'correct_accepted_id': correct, 'wrong_accepted_id': wrong,
                     'oracle': oracle, 'negatives': negatives, 'predictions': detected, 'accepted': accepted})
    overall = summarize(rows)
    overall['known_unknown_or_missed'] = overall['known_targets'] - overall['end_to_end_correct_id'] - overall['end_to_end_wrong_accepted_id']
    overall['identity_macro_recall'] = float(np.mean([c['correct'] / c['targets'] for c in identities.values()])) if identities else None
    return {'overall': overall,
            'splits': {split: summarize([r for r in rows if r['split'] == split]) for split in dict.fromkeys(r['split'] for r in rows)},
            'per_identity': {str(k): dict(v) for k, v in sorted(identities.items())}, 'frames': rows}


def latency_stats(values):
    return {'samples': len(values), 'median_ms': float(np.median(values)), 'p95_ms': float(np.percentile(values, 95))} if values else None


def run_comparison(frames, cases, recognizer, repeats=3, seed=20261207, shared_support=None):
    if repeats < 1: raise ValueError('repeats must be positive')
    if not cases: raise ValueError('No evaluation crops')
    original = {c['id']: c['pixel_sha256'] for c in cases}
    predictions, times = {}, {v: defaultdict(list) for v in COMPARISON_VARIANTS}
    disagreements = []
    # One model/session is shared, but no query predictions are cached or reused.
    for variant in COMPARISON_VARIANTS:
        recognizer.variant = variant
        for case in cases[:2]: infer(recognizer, case['image'])
    rng = np.random.default_rng(seed)
    for repeat in range(repeats):
        order = rng.permutation(len(cases))
        variants = COMPARISON_VARIANTS[repeat % 4:] + COMPARISON_VARIANTS[:repeat % 4]
        for variant in variants:
            recognizer.variant = variant
            current = {}
            for index in order:
                case = cases[int(index)]
                cv2.setRNGSeed((seed + int(index)) % 2147483647)
                start = time.perf_counter()
                current[case['id']] = infer(recognizer, case['image'])
                times[variant][case['id']].append((time.perf_counter() - start) * 1000)
            if repeat == 0:
                predictions[variant] = current
            else:
                for uid, result in current.items():
                    prior = predictions[variant][uid]
                    if (result['card_id'], result['method']) != (prior['card_id'], prior['method']):
                        disagreements.append({'variant': variant, 'repeat': repeat + 1, 'case': uid,
                                              'first': prior['card_id'], 'now': result['card_id']})
            if any(pixel_hash(c['image']) != original[c['id']] for c in cases):
                raise RuntimeError('A recognizer mutated shared input pixels; comparison invalid')
            print(f'Completed {variant}: repeat {repeat+1}/{repeats}, {len(cases)} identical queries', flush=True)
    results = {}
    for variant in COMPARISON_VARIANTS:
        result = score_predictions(frames, predictions[variant])
        if shared_support is not None:
            common = score_predictions(frames, predictions[variant], shared_support)
            result['shared_classifier_support'] = {k:v for k,v in common.items() if k!='frames'}
        result['label'] = VARIANT_LABELS[variant]
        result['latency'] = {kind: latency_stats([ms for c in cases if c['kind'] == kind for ms in times[variant][c['id']]])
                             for kind in ['detected', 'oracle', 'negative']}
        result['case_predictions'] = predictions[variant]
        result['case_latency_ms'] = {uid: values for uid, values in times[variant].items()}
        results[variant] = result
    return {'variants': results, 'repeat_prediction_disagreements': disagreements}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--labels', type=Path, default=Path('validation/demo_validation_labels.json'))
    p.add_argument('--videos-dir', type=Path, required=True)
    p.add_argument('--data-dir', type=Path, default=Path('data/ygo-demo'))
    p.add_argument('--model-dir', type=Path, default=Path('data/draw2'))
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=3)
    args = p.parse_args()
    if args.repeats < 1: p.error('--repeats must be positive')
    if (args.output_dir / 'report.json').exists(): p.error('Use a fresh output directory to preserve earlier results')
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    manifest = json.loads(args.labels.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'cases').mkdir(exist_ok=True)
    recognizer = Draw2HybridRecognizer(args.data_dir, args.model_dir)
    if not recognizer.is_ready(): p.error('Prepare the demo assets first')
    known_ids = {c['card_id'] for f in manifest['frames'] for c in f['cards'] if c['card_id'] is not None}
    labels = json.loads(recognizer.labels_path.read_text())
    supported = {int(name.rsplit('-', 1)[1]) for name in labels.values()}
    if not known_ids <= recognizer.cards.keys():
        p.error('Some verified targets have no local metadata')
    model = YOLO(str(args.model_dir / 'ygo_yolo.pt'))
    frames, cases = prepare_cases(manifest, args.videos_dir, model, args.output_dir)
    print(f'Prepared {len(frames)} frames, {len(cases)} immutable queries: {dict(Counter(c["kind"] for c in cases))}', flush=True)
    result = run_comparison(frames, cases, recognizer, args.repeats, shared_support=known_ids & supported)
    result.update(schema_version=1, created_at_utc=datetime.now(timezone.utc).isoformat(),
                  protocol={'variants': VARIANT_LABELS, 'repeats': args.repeats, 'seed': 20261207,
                            'shared_detector': {'size':1920, 'confidence':.25, 'max_card_area_fraction':.15},
                            'shared_neural_gate': {'score':.5, 'margin':.2},
                            'shared_artwork_gate': {'score':.35, 'margin':.08},
                            'threshold_selection': 'Frozen from prior demo development; none selected by this comparison',
                            'accuracy_repetition': 'First-repeat predictions only; repetitions measure timing/determinism, not additional accuracy samples',
                            'timing': 'Serial CPU recognition, two warmup queries per variant, three rotated variant orders; detector measured once separately; excludes decode/render',
                            'dataset_limit': manifest['split_policy'], 'independent_test':False},
                  dataset={'frames':len(frames), 'queries':dict(Counter(c['kind'] for c in cases)),
                           'known_identity_observations':sum(c['kind']=='oracle' for c in cases),
                           'unique_known_identities':len(known_ids),
                           'classifier_supported_known_ids':sorted(known_ids & supported),
                           'outside_classifier_vocabulary':sorted(known_ids - supported),
                           'coverage_note':'Report both all targets and the common classifier-supported subset; artwork can extend coverage beyond the fixed neural vocabulary.',
                           'known_identities_with_reference_images':sum(i in recognizer.gradient._card_ids for i in known_ids),
                           'identity_unverified_targets':sum(c['card_id'] is None for f in manifest['frames'] for c in f['cards']),
                           'sources':manifest['sources']},
                  cases=[{k:v for k,v in c.items() if k!='image'} for c in cases],
                  detector_latency=latency_stats([f['detector_ms'] for f in frames]),
                  runtime={'python':platform.python_version(),'platform':platform.platform(),
                           'packages':{n:importlib.metadata.version(n) for n in ['numpy','opencv-python','torch','onnxruntime','ultralytics']},
                           'torch_threads':torch.get_num_threads(),'opencv_threads':cv2.getNumThreads(), 'onnx_threads':2},
                  hashes={'labels':file_sha256(args.labels),'detector':file_sha256(args.model_dir/'ygo_yolo.pt'),
                          'classifier':file_sha256(recognizer.model_path),'classifier_labels':file_sha256(recognizer.labels_path),
                          'catalog':file_sha256(args.data_dir/'catalog.json'),'index':file_sha256(args.data_dir/'index_gradient_art.npy'),
                          'index_ids':file_sha256(args.data_dir/'index_gradient_art_ids.json'),
                          'implementation':{name:file_sha256(Path(__file__).parent/name) for name in ['compare_baselines.py','draw2_recognition.py','vision.py','ygo_recognition.py','evaluate_real_video.py']},
                          'videos':{k:file_sha256(args.videos_dir/v['file']) for k,v in manifest['sources'].items()}})
    (args.output_dir/'report.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v['overall'] for k,v in result['variants'].items()},indent=2))

if __name__ == '__main__': main()
