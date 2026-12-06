"""Select experimental recognition thresholds using development crops only."""
import argparse
import json
from pathlib import Path

from verify_ygo import file_sha256


def calibrate(report):
    rows = [row for row in report['results'] if row['split'] == 'development']
    positives = [crop for row in rows for crop in row['oracle']]
    negatives = [crop for row in rows for crop in row['negatives']]
    if not positives or not negatives:
        raise ValueError('Development positives and negatives are both required')

    def accepted(crop, score, margin):
        candidates = crop['candidates']
        if not candidates or candidates[0]['score'] < score:
            return None
        if len(candidates) > 1 and candidates[0]['score'] - candidates[1]['score'] < margin:
            return None
        return candidates[0]['card_id']

    best = None
    for score in [value / 100 for value in range(20, 101)]:
        for margin in [value / 100 for value in range(16)]:
            predictions = [accepted(crop, score, margin) for crop in positives]
            correct = sum(prediction == crop['expected_card_id'] for prediction, crop in zip(predictions, positives))
            wrong = sum(prediction is not None and prediction != crop['expected_card_id']
                        for prediction, crop in zip(predictions, positives))
            false_accepts = sum(accepted(crop, score, margin) is not None for crop in negatives)
            if wrong or false_accepts:
                continue
            key = (correct, score, margin)
            if best is None or key > best[0]:
                best = (key, {'min_score': score, 'min_margin': margin,
                              'development_correct': correct, 'development_known_crops': len(positives),
                              'development_negative_crops': len(negatives),
                              'development_wrong_accepts': wrong, 'development_negative_false_accepts': false_accepts})
    if best is None:
        raise ValueError('No candidate satisfies zero observed development false accepts')
    return {**best[1], 'backbone': report['backbone'], 'source_split': 'development',
            'objective': 'Maximize correct known IDs subject to zero observed wrong/background accepts; prefer stricter thresholds on ties',
            'warning': 'Tiny manually labeled development sample; no population error guarantee or blind final test'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = calibrate(json.loads(args.report.read_text('utf-8')))
    result['report_sha256'] = file_sha256(args.report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
