"""Desktop ORT-only smoke tests using a tiny synthetic constant ONNX model."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import four_class_predict as predict


def toy_model(path, activation='sigmoid'):
    logits = np.full((1, 4, 4, 4), -5, dtype=np.float32)
    logits[:, 0] = np.log(.6 / .4)
    logits[:, 3] = np.log(.9 / .1)
    graph = helper.make_graph(
        [helper.make_node('Constant', [], ['four_class_logits'], value=numpy_helper.from_array(logits))],
        'synthetic_inspection_test',
        [helper.make_tensor_value_info('rgb_nchw_0_1', TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info('four_class_logits', TensorProto.FLOAT, [1, 4, 4, 4])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=8)
    helper.set_model_props(model, {
        'task': 'semantic_segmentation', 'class_names': json.dumps(list(predict.CLASS_NAMES)),
        'output_channels': '4', 'activation': activation, 'background': 'implicit',
        'input_spec': predict.INPUT_SPEC, 'output_spec': predict.OUTPUT_SPEC,
        'mask_encoding': json.dumps(predict.MASK_ENCODING)})
    onnx.save(model, str(path))


class FourClassPredictTests(unittest.TestCase):
    def test_cpu_inspection_uses_accepted_class_thresholds_and_never_clobbers(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            model, image = tmp / 'toy.onnx', tmp / 'image.png'
            toy_model(model)
            Image.fromarray(np.full((19, 31, 3), [20, 40, 60], dtype=np.uint8)).save(image)
            threshold_path = tmp / 'thresholds.json'
            thresholds = {'person': .5, 'trash_can': .5, 'stairs': .5, 'door': .95}
            threshold_path.write_text(json.dumps({'per_class_proposal': {'thresholds': thresholds}}), encoding='utf-8')
            result = predict.predict(model, image, tmp / 'inspection', thresholds=threshold_path)
            self.assertEqual(result['execution_providers'], ['CPUExecutionProvider'])
            self.assertFalse(result['training_allowed'])
            self.assertFalse(result['human_approved'])
            self.assertEqual(result['predicted_pixels']['person'], 19 * 31)
            with Image.open(result['mask']) as mask:
                values = np.array(mask)
                self.assertEqual(values.dtype, np.uint8)
                self.assertEqual(values.shape, (19, 31))
                self.assertTrue(np.all(values == 1))
            self.assertEqual(result['mask_sha256'], predict.sha256(result['mask']))
            inspection_bytes = (tmp / 'inspection/inspection.json').read_bytes()
            with self.assertRaises(FileExistsError):
                predict.predict(model, image, tmp / 'inspection')
            self.assertEqual((tmp / 'inspection/inspection.json').read_bytes(), inspection_bytes)
            # The larger accepted score wins when the default .5 threshold admits door.
            uniform = predict.predict(model, image, tmp / 'uniform')
            self.assertEqual(uniform['predicted_pixels']['door'], 19 * 31)

    def test_legacy_metadata_and_invalid_thresholds_are_rejected(self):
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / 'legacy.onnx'
            toy_model(model, activation='softmax')
            with self.assertRaisesRegex(ValueError, 'exactly four raw sigmoid'):
                predict.load_cpu_session(model)
        for value in (-.1, 1.1, float('nan'), True, {'person': .5}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                predict.parse_thresholds(value)


if __name__ == '__main__':
    unittest.main()
