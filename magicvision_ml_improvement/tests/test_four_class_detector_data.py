import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from four_class_detector_data import label_text, lvis_coverage, manual_oid_box
from four_class_detector_sources import iter_archive_array


class FourClassDetectorDataTests(unittest.TestCase):
    def test_missing_lvis_class_is_unknown_and_explicit_negative_is_known(self):
        image = {'not_exhaustive_category_ids': [], 'neg_category_ids': [23]}
        self.assertTrue(lvis_coverage(image, [], 23))
        self.assertFalse(lvis_coverage(image, [], 793))
        positive = [{'category_id': 793, 'bbox': [1, 2, 3, 4]}]
        self.assertTrue(lvis_coverage(image, positive, 793))
        self.assertFalse(lvis_coverage({**image, 'not_exhaustive_category_ids': [793]}, positive, 793))
        self.assertFalse(lvis_coverage({**image, 'neg_category_ids': [23, 793]}, positive, 793))

    def test_openimages_requires_manual_individual_real_boxes(self):
        original = {'Source': 'xclick', 'Confidence': '1', 'IsGroupOf': '0', 'IsDepiction': '0',
                    'XMin': '.1', 'YMin': '.2', 'XMax': '.5', 'YMax': '.8'}
        self.assertTrue(manual_oid_box(original))
        for override in ({'Source': 'activemil'}, {'IsGroupOf': '1'}, {'IsDepiction': '1'},
                         {'Confidence': '.9'}, {'XMax': '1.1'}):
            self.assertFalse(manual_oid_box({**original, **override}))

    def test_yolo_conversion_keeps_original_box_and_forbids_unknown_class_target(self):
        row = {'width': 100, 'height': 200, 'exhaustive_classes': [3],
               'boxes': [{'class_id': 3, 'bbox_xyxy': [10, 20, 50, 100]}]}
        self.assertEqual(label_text(row), '3 0.3 0.3 0.4 0.4\n')
        with self.assertRaises(ValueError):
            label_text({**row, 'exhaustive_classes': [0]})

    def test_large_lvis_json_array_is_streamed_without_losing_polygons(self):
        records = [{'id': 1, 'segmentation': [[1, 2, 3, 4]], 'description': 'x' * (1024 * 1024)},
                   {'id': 2, 'bbox': [1.2, 3.4, 5.6, 7.8]}]
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / 'source.zip'
            with zipfile.ZipFile(archive, 'w') as zipped:
                zipped.writestr('original.json', json.dumps({'info': {}, 'annotations': records, 'categories': []}))
            self.assertEqual(list(iter_archive_array(archive, 'annotations')), records)


if __name__ == '__main__':
    unittest.main()
