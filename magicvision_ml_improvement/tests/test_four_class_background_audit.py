import sys
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import four_class_background_audit as audit
from four_class_background_audit import known_background_counts, summarize_counts


class BackgroundAuditTests(unittest.TestCase):
    def test_unknown_predictions_are_excluded_and_eight_pixel_rule_is_explicit(self):
        truth = np.array([[0] * 8 + [255] * 8], dtype=np.uint8)
        predicted = np.array([[1] * 8 + [2] * 8], dtype=np.uint8)
        counts = known_background_counts(predicted, truth)
        self.assertEqual(counts['fp_pixels'], {'person': 8, 'trash_can': 0, 'stairs': 0, 'door': 0})
        self.assertTrue(counts['photo_with_at_least_8_known_fp_pixels'])
        summary = summarize_counts([counts])
        self.assertEqual(summary['known_background_pixels'], 8)
        self.assertEqual(summary['unknown_pixels_excluded'], 8)
        self.assertEqual(summary['classes']['person']['photo_fp_rate'], 1.0)
        self.assertEqual(summary['classes']['trash_can']['false_positive_pixels'], 0)
        self.assertNotIn('precision', summary)
        with self.assertRaises(ValueError):
            known_background_counts(np.array([[1]]), np.array([[1]]))

    def test_audit_requires_completed_training_and_unchanged_frozen_hash(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / 'run/weights/best.pt'
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b'synthetic file; never loaded as a model')
            data_manifest = root / 'data/manifest.jsonl'
            data_manifest.parent.mkdir()
            data_manifest.write_text('synthetic manifest\n', encoding='utf-8')
            dump = lambda path, value: path.write_text(json.dumps(value), encoding='utf-8')
            dump(data_manifest.parent / 'preparation.json', {'manifest_sha256': audit.sha256(data_manifest)})
            result = root / 'run/result.json'
            dump(result, {'state': 'completed', 'best_checkpoint_sha256': audit.sha256(weights)})
            finalization = root / 'evaluation'
            finalization.mkdir()
            calibration = finalization / 'internal577_calibration.json'
            dump(calibration, {'images': 577})
            frozen_path = finalization / 'frozen_thresholds.json'
            thresholds = {name: .5 for name in audit.CLASS_NAMES}
            frozen = {'frozen_at': '2026-11-19T10:00:00+00:00', 'checkpoint_sha256': audit.sha256(weights),
                      'class_names': list(audit.CLASS_NAMES), 'output_channels': 4, 'activation': 'sigmoid',
                      'background': 'implicit', 'selection_split': 'val', 'selection_images': 577,
                      'benchmark580_used_to_select_thresholds': False, 'test_used_to_select_thresholds': False,
                      'source_policy_sha256': audit.POLICY_SHA, 'data_manifest_sha256': audit.sha256(data_manifest),
                      'thresholds': thresholds, 'calibration_report_sha256': audit.sha256(calibration)}
            dump(frozen_path, frozen)
            dump(finalization / 'summary.json', {'state': 'completed', 'checkpoint_sha256': audit.sha256(weights),
                 'frozen_thresholds_sha256': audit.sha256(frozen_path), 'selected_thresholds': thresholds})
            with patch.object(audit, 'DATA_MANIFEST', data_manifest):
                parsed, provenance = audit.verify_frozen_candidate(weights, frozen_path)
                self.assertEqual(parsed, thresholds)
                self.assertEqual(provenance['checkpoint_sha256'], audit.sha256(weights))
                dump(result, {'state': 'running', 'best_checkpoint_sha256': audit.sha256(weights)})
                with self.assertRaisesRegex(ValueError, 'Training must be complete'):
                    audit.verify_frozen_candidate(weights, frozen_path)
                dump(result, {'state': 'completed', 'best_checkpoint_sha256': audit.sha256(weights)})
                frozen['thresholds'] = {**thresholds, 'door': .9}
                dump(frozen_path, frozen)
                with self.assertRaisesRegex(ValueError, 'completed finalization summary'):
                    audit.verify_frozen_candidate(weights, frozen_path)


if __name__ == '__main__':
    unittest.main()
