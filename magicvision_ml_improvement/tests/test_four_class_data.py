"""Source-only supervision and partition tests for the four-channel dataset."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import four_class_data as data


class FourClassDataTests(unittest.TestCase):
    def test_merges_only_approved_ade_labels_and_preserves_unknown(self):
        source = np.array([[0, 12, 138, 53, 59, 14, 58, 149, 255]], dtype=np.uint8)
        expected = np.array([[0, 1, 2, 3, 3, 4, 4, 0, 255]], dtype=np.uint8)
        np.testing.assert_array_equal(data.remap_ade150_priority4(source), expected)
        with self.assertRaises(ValueError):
            data.remap_ade150_priority4(np.array([[150]], dtype=np.uint8))

    def test_background_supervises_all_four_outputs_unknown_supervises_none(self):
        mask = np.array([[0, 1, 2, 3, 4, 255]], dtype=np.uint8)
        target, valid = data.mask_to_sigmoid_targets(mask)
        self.assertEqual(target.shape, (4, 1, 6))
        np.testing.assert_array_equal(target[:, 0, 0], np.zeros(4))
        np.testing.assert_array_equal(valid[:, 0, 0], np.ones(4))
        np.testing.assert_array_equal(target[:, 0, 1:5], np.eye(4))
        np.testing.assert_array_equal(target[:, 0, 5], np.zeros(4))
        np.testing.assert_array_equal(valid[:, 0, 5], np.zeros(4))
        self.assertEqual(target.dtype, np.float32)
        # A fifth object ID cannot silently become a fifth channel.
        with self.assertRaises(ValueError):
            data.mask_to_sigmoid_targets(np.array([[5]], dtype=np.uint8))

    def record(self, name='one', split='train', pixel='one'):
        return {'id': name, 'split': split, 'source': 'ADE20K_original',
                'source_split': 'training' if split == 'train' else 'validation',
                'annotation_origin': 'public_original_human_mask',
                'source_archive_sha256': data.ADE_SHA,
                'partial_supervision': False, 'pixel_sha256': pixel}

    def test_letterbox_uses_unknown_padding_and_keeps_image_mask_coordinates(self):
        mask = np.array([[1, 4, 255], [1, 0, 2]], dtype=np.uint8)
        rgb = np.repeat(mask[:, :, None], 3, axis=2)
        image, mapped = data.letterbox_rgb_mask(rgb, mask, 6)
        self.assertEqual(image.shape, (6, 6, 3))
        self.assertEqual(mapped.shape, (6, 6))
        np.testing.assert_array_equal(mapped[0], np.full(6, 255))
        np.testing.assert_array_equal(mapped[-1], np.full(6, 255))
        np.testing.assert_array_equal(image[0], np.full((6, 3), 114))
        np.testing.assert_array_equal(mapped[1:5:2, ::2], mask)
        _, valid = data.mask_to_sigmoid_targets(mapped)
        self.assertEqual(float(valid[:, 0].sum()), 0.0)

    def test_compact_dataset_batch_keeps_uint8_mask_and_four_channel_contract(self):
        import torch
        with TemporaryDirectory() as tmp:
            image_path, mask_path = Path(tmp) / 'image.png', Path(tmp) / 'mask.png'
            Image.fromarray(np.full((2, 3, 3), 200, dtype=np.uint8)).save(image_path)
            Image.fromarray(np.array([[0, 1, 2], [3, 4, 255]], dtype=np.uint8)).save(mask_path)
            record = {'id': 'fixture', 'image': str(image_path), 'mask': str(mask_path)}
            sample = data.FourClassSegmentationDataset([record], image_size=6, include_dense_targets=False)[0]
            self.assertEqual(set(sample), {'image', 'mask', 'id'})
            self.assertEqual(sample['image'].dtype, torch.float32)
            self.assertEqual(sample['mask'].dtype, torch.uint8)
            self.assertEqual(sample['image'].shape, (3, 6, 6))
            self.assertTrue(torch.all(sample['mask'][0] == 255))
            dense = data.FourClassSegmentationDataset([record], image_size=6)[0]
            self.assertEqual(dense['target'].shape, (4, 6, 6))
            self.assertEqual(dense['valid'].shape, (4, 6, 6))

    def test_source_gate_rejects_auto_labels_and_partition_leakage(self):
        with patch.object(data, 'EXPECTED_COUNTS', {'train': 1, 'val': 1}):
            train = self.record()
            val = self.record('two', 'val', 'two')
            data.validate_source_records([train, val])
            with self.assertRaises(ValueError):
                data.validate_source_records([{**train, 'annotation_origin': 'model_proposal'}, val])
            with self.assertRaises(ValueError):
                data.validate_source_records([{**train, 'source_split': 'validation'}, val])
            with self.assertRaises(ValueError):
                data.validate_source_records([train, {**val, 'pixel_sha256': 'one'}])
            with self.assertRaises(ValueError):
                data.validate_source_records([train])


if __name__ == '__main__':
    unittest.main()
