"""Real PC model/runtime tests; Android and Flutter verification are separate."""
import ast
import json
from pathlib import Path
import unittest

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageOps
import torch
from ultralytics import YOLO

from export_validate import APP, postprocess, sha256, tensor_for_image, compare_rows, flutter_class_names


class LocalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((APP / 'assets/models/model_config.json').read_text())
        cls.labels = (APP / 'assets/models/labels.txt').read_text().splitlines()
        cls.path = APP / 'assets/models/best.onnx'
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        cls.session = ort.InferenceSession(str(cls.path), options, providers=['CPUExecutionProvider'])

    def test_model_exists_hash_and_session_contract(self):
        self.assertTrue(self.path.is_file())
        self.assertEqual(sha256(self.path), self.config['onnx_sha256'])
        self.assertEqual(self.path.stat().st_size, self.config['onnx_size_bytes'])
        self.assertEqual(self.session.get_inputs()[0].shape, [1, 3, 640, 640])
        self.assertEqual(self.session.get_outputs()[0].shape, [1, 300, 6])
        self.assertEqual(self.session.get_inputs()[0].type, 'tensor(float)')
        self.assertEqual(self.session.get_providers(), ['CPUExecutionProvider'])

    def test_checkpoint_unchanged_and_real_labels(self):
        source = APP / self.config['source_checkpoint']
        self.assertEqual(sha256(source), self.config['source_sha256'])
        master = YOLO(str(source))
        self.assertEqual(list(master.names.values()), self.labels)
        self.assertEqual(len(self.labels), self.config['num_classes'])
        self.assertEqual(len(self.labels), 22)
        self.assertEqual(self.labels, flutter_class_names())
        self.assertEqual(self.labels[-1], 'fire_extinguisher')
        self.assertEqual(self.config['taxonomy'], 'magicvision-campus22-v1')
        self.assertEqual(self.config['source_sha256'],
                         'd4ed426f5fd9f6e33556ace5378e9211871a5bad8e92d0606a136d72ca567f1a')
        self.assertIn('campus22_yolo26m_20260924T095615105578Z', self.config['source_checkpoint'])
        self.assertEqual(master.model.yaml['scale'], 'm')
        self.assertEqual(self.labels, self.config['labels'])
        graph_names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map['names'])
        self.assertEqual(list(graph_names.values()), self.labels)

    def test_fp32_graph_no_quantization_or_nms(self):
        graph = onnx.load(str(self.path))
        onnx.checker.check_model(graph)
        self.assertFalse(any(node.op_type in {'NonMaxSuppression', 'QuantizeLinear', 'DequantizeLinear',
                                             'ConvInteger', 'QLinearConv'} for node in graph.graph.node))
        self.assertFalse(any(t.data_type in {onnx.TensorProto.FLOAT16, onnx.TensorProto.INT8,
                                            onnx.TensorProto.UINT8} for t in graph.graph.initializer))
        self.assertFalse(self.config['output']['requires_nms'])

    def test_preprocessing_dimensions_rgb_nchw_normalized_finite(self):
        rgb = np.zeros((360, 640, 3), dtype=np.uint8)
        rgb[:, :, 0] = 255
        tensor = tensor_for_image(rgb)
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertTrue(np.isfinite(tensor).all())
        self.assertEqual(float(tensor.min()), 0)
        self.assertEqual(float(tensor.max()), 1)
        self.assertAlmostEqual(float(tensor[0, 0, 0, 0]), 114/255, places=6)
        self.assertEqual(float(tensor[0, 0, 140, 0]), 1)
        self.assertEqual(float(tensor[0, 2, 140, 0]), 0)

    def test_exif_orientation_before_tensor(self):
        image = Image.new('RGB', (20, 10))
        image.getexif()[274] = 6
        oriented = ImageOps.exif_transpose(image)
        self.assertEqual(oriented.size, (10, 20))
        self.assertEqual(tensor_for_image(np.asarray(oriented)).shape, (1, 3, 640, 640))

    def test_output_validation_and_letterbox_removal(self):
        data = np.zeros((1, 300, 6), dtype=np.float32)
        data[0, 0] = [160, 140, 480, 500, .9, 6]
        data[0, 1] = [100, 200, 200, 300, .2, 0]
        data[0, 2] = [0, 0, 20, 20, np.nan, 0]
        data[0, 3] = [0, 0, 20, 20, .8, 22]
        data[0, 4] = [500, 500, 100, 100, .9, 0]
        rows = postprocess(data, 640, 360, num_classes=len(self.labels))
        self.assertEqual(len(rows), 1)
        np.testing.assert_allclose(rows[0, :4], [160, 0, 480, 360])
        self.assertEqual(int(rows[0, 5]), 6)
        self.assertEqual(self.labels[6], 'pothole')

    def test_nms_free_overlapping_rows_are_preserved(self):
        data = np.zeros((1, 300, 6), dtype=np.float32)
        data[0, :2] = [[10, 10, 100, 100, .9, 0], [11, 11, 101, 101, .8, 0]]
        self.assertEqual(len(postprocess(data, 640, 640, num_classes=len(self.labels))), 2)

    def test_all_22_class_ids_survive_postprocessing_without_remapping(self):
        data = np.zeros((1, 300, 6), dtype=np.float32)
        for class_id in range(22):
            data[0, class_id] = [10, 150, 100, 250, .9, class_id]
        rows = postprocess(data, 640, 360, num_classes=len(self.labels))
        self.assertEqual(rows[:, 5].astype(int).tolist(), list(range(22)))
        self.assertEqual([self.labels[int(row[5])] for row in rows], flutter_class_names())

    def test_invalid_class_ids_and_dimensions_are_rejected(self):
        data = np.zeros((1, 300, 6), dtype=np.float32)
        for index, class_id in enumerate([-1, .5, 22, np.inf, np.nan]):
            data[0, index] = [10, 150, 100, 250, .9, class_id]
        self.assertEqual(len(postprocess(data, 640, 360, num_classes=22)), 0)
        for width, height, count in [(0, 360, 22), (640, -1, 22), (640, 360, 0)]:
            with self.assertRaises(ValueError):
                postprocess(data, width, height, num_classes=count)

    def test_corrupt_missing_model_and_wrong_tensor_fail(self):
        with self.assertRaises(Exception):
            ort.InferenceSession(b'corrupt ONNX', providers=['CPUExecutionProvider'])
        with self.assertRaises(Exception):
            ort.InferenceSession(str(APP / 'assets/models/missing.onnx'), providers=['CPUExecutionProvider'])
        with self.assertRaises(Exception):
            self.session.run(None, {'images': np.zeros((1, 3, 32, 32), dtype=np.float32)})
        with self.assertRaises(ValueError):
            postprocess(np.zeros((1, 14, 8400)), 640, 480, num_classes=len(self.labels))

    def test_real_image_session_and_comparison_report(self):
        artifacts = APP / 'tools/local_inference/artifacts'
        image = np.asarray(Image.open(artifacts / 'validation_image.jpg').convert('RGB'))
        output = self.session.run(['output0'], {'images': tensor_for_image(image)})[0]
        self.assertTrue(np.isfinite(output).all())
        rows = postprocess(output, image.shape[1], image.shape[0], num_classes=len(self.labels))
        self.assertGreater(len(rows), 0)
        self.assertTrue(all(0 <= row[5] < len(self.labels) for row in rows))
        self.assertTrue(any(row[5] >= 10 for row in rows))
        fixture = json.loads((artifacts / 'validation_fixture.json').read_text())
        self.assertEqual(sha256(artifacts / 'validation_image.jpg'), fixture['image_sha256'])
        self.assertTrue(compare_rows(np.asarray(fixture['onnx']), rows)['passed'])
        saved_output = np.fromfile(artifacts / 'validation_output.bin', dtype='<f4').reshape(1, 300, 6)
        self.assertTrue(compare_rows(rows, postprocess(saved_output, image.shape[1], image.shape[0],
                                                     num_classes=len(self.labels)))['passed'])
        report = json.loads((artifacts / 'validation.json').read_text())
        self.assertTrue(report['passed'])
        self.assertTrue(report['original_unchanged'])
        self.assertEqual(report['config'], self.config)
        self.assertGreaterEqual(len(report['images']), 40)
        coverage = report['class_coverage']
        self.assertEqual([item['label'] for item in coverage], self.labels)
        self.assertEqual([item['class_id'] for item in coverage], list(range(22)))
        self.assertTrue(all(item['sample_annotated_images'] > 0 for item in coverage[:21]))
        self.assertEqual(coverage[21]['available_annotations'], 0)
        self.assertEqual(coverage[21]['matched_detections'], 0)
        self.assertTrue(any(item['matched_detections'] > 0 for item in coverage[10:]))
        for item in report['images']:
            self.assertTrue(compare_rows(np.asarray(item['pytorch']), np.asarray(item['onnx']))['passed'])

    def test_historical_10_class_checkpoint_is_also_unchanged(self):
        historical = APP / 'runs/detect/modelo_final_yolo26m_80e_640_b8/weights/best.pt'
        self.assertEqual(sha256(historical),
                         '704361e5746e23160b95976d342484d250a7931fabbbe798dd1d4e48d269367f')


if __name__ == '__main__':
    unittest.main(verbosity=2)
