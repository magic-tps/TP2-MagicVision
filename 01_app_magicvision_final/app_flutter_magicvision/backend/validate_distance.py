"""Evaluate known distances without choosing an arbitrary same-class object."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from depth_cli import add_model_arguments, load_client, predict_jpeg


def evaluate_rows(rows, predict, image_root):
    output, cache = [], {}
    for row in rows:
        true = float(row['true_distance_m'])
        if not math.isfinite(true) or true <= 0:
            raise ValueError('true_distance_m must be finite and positive')
        path = (image_root / row['image']).resolve()
        name = row['class_name'].strip()
        predicted, status = None, 'ok'
        try:
            if path not in cache:
                cache[path] = predict(path.read_bytes())['detections']
            matches = [d for d in cache[path] if d['label'] == name]
            if not matches:
                status = 'no_matching_detection'
            elif len(matches) != 1:
                status = 'ambiguous_multiple_objects'
            else:
                predicted = matches[0]['distance_m']
                if predicted is None:
                    status = 'invalid_depth'
        except OSError:
            status = 'unreadable_image'
        # Model/HTTP errors deliberately propagate instead of hiding a broken run.
        error = abs(predicted - true) if predicted is not None else None
        output.append({'image': row['image'], 'true_distance_m': true,
                       'predicted_distance_m': predicted, 'absolute_error_m': error,
                       'percentage_error': 100 * error / true if error is not None else None,
                       'class_name': name, 'status': status})
    errors = [r['absolute_error_m'] for r in output if r['absolute_error_m'] is not None]
    metrics = {'rows': len(output), 'evaluated': len(errors), 'excluded': len(output) - len(errors),
               'coverage': len(errors) / len(output) if output else None,
               'MAE_m': statistics.mean(errors) if errors else None,
               'RMSE_m': math.sqrt(statistics.mean(e * e for e in errors)) if errors else None,
               'median_absolute_error_m': statistics.median(errors) if errors else None}
    return output, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--image-root', type=Path, help='Defaults to CSV directory')
    parser.add_argument('--output', type=Path, default=Path('distance_results.csv'))
    args = parser.parse_args()
    if args.output.resolve() == args.csv.resolve():
        parser.error('Output must not overwrite the input CSV')
    with args.csv.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'image', 'true_distance_m', 'class_name'} <= set(reader.fieldnames or []):
            parser.error('CSV requires image,true_distance_m,class_name')
        rows = list(reader)
    client = load_client(args)
    output, metrics = evaluate_rows(rows, lambda data: predict_jpeg(client, data),
                                    args.image_root or args.csv.parent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['image', 'true_distance_m', 'predicted_distance_m',
                                'absolute_error_m', 'percentage_error', 'class_name', 'status'])
        writer.writeheader()
        writer.writerows(output)
    args.output.with_suffix('.metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
