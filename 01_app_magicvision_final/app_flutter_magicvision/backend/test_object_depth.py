"""ROI math and existing API contract, using synthetic depths only."""
import io
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent / 'sagemaker'))
sys.path.insert(0, str(Path(__file__).parent))
import object_depth
import serve
from object_depth import estimate_object_distance, estimate_distance_for_class
from api import create_app
from test_api import Runtime
from test_async_api import setup, submit
from validate_distance import evaluate_rows


def test_roi_is_lower_central_and_uses_median():
    values = np.full((100, 100), 80.)
    values[60:90, 35:65] = 2.
    values[75, 50] = 149.  # Center pixel alone would give the wrong answer.
    assert estimate_object_distance(values, [0, 0, 100, 100]) == 2.
    assert estimate_distance_for_class('stairs', values, [0, 0, 100, 100]) == 2.


@pytest.mark.parametrize('bbox,expected', [([10, 10, 80, 90], 3), ([-50, -50, 100, 100], 3),
    ([-100, 0, -20, 100], None), ([100, 0, 200, 100], None), ([20, 30, 20, 40], None),
    ([30, 30, 20, 40], None), ([0, 0, float('nan'), 40], None)])
def test_bbox_boundaries(bbox, expected):
    assert estimate_object_distance(np.full((100, 100), 3.), bbox) == expected


@pytest.mark.parametrize('invalid', [np.nan, np.inf, -np.inf, 0, -1, 151])
def test_invalid_pixels_are_ignored(invalid):
    values = np.full((100, 100), 4.)
    values[60:70, 35:65] = invalid
    assert estimate_object_distance(values, [0, 0, 100, 100]) == 4.
    values[:] = invalid
    assert estimate_object_distance(values, [0, 0, 100, 100]) is None


class Detector:
    def __init__(self, empty=False):
        self.images = []
        self.empty = empty

    def predict(self, image, **kwargs):
        assert kwargs['nms'] is False  # Preserve the YOLO26 inference head across versions.
        self.images.append(image)
        box = SimpleNamespace(xyxyn=np.array([[.1, .2, .9, .9]]), conf=[.91], cls=[0])
        return [SimpleNamespace(boxes=[] if self.empty else [box])]


class Depth:
    def __init__(self, invalid=False):
        self.images = []
        self.invalid = invalid

    def estimate(self, image):
        self.images.append(image)
        return np.full((image.height, image.width), np.nan if self.invalid else 2.)


def invoke(depth=None, empty=False, exif=False):
    detector = Detector(empty)
    client = serve.create_app(detector, ['person'],
        {'imgsz': 640, 'confidence': .3, 'iou': .65, 'max_det': 100}, 'cpu', object_depth=depth).test_client()
    data = io.BytesIO()
    orientation = Image.Exif()
    if exif:
        orientation[274] = 6
    Image.new('RGB', (100, 80)).save(data, 'JPEG', exif=orientation)
    response = client.post('/invocations', data=data.getvalue(), content_type='image/jpeg')
    assert response.status_code == 200
    return detector, client, data.getvalue(), response.json


@pytest.mark.parametrize('invalid', [False, True])
def test_same_image_once_and_valid_or_null_distance(invalid):
    depth = Depth(invalid)
    detector, client, data, body = invoke(depth, exif=True)
    assert detector.images[0] is depth.images[0]
    assert (body['image_width'], body['image_height']) == (80, 100)
    assert body['detections'][0]['distance_m'] == (None if invalid else 2.)
    assert set(body['inference']) == {'detector_ms', 'depth_ms', 'fusion_ms', 'total_ms'}
    assert body['detections'][0]['bbox'] == {'left': .1, 'top': .2, 'right': .9, 'bottom': .9}
    client.post('/invocations', data=data, content_type='image/jpeg')
    assert len(detector.images) == len(depth.images) == 2
    public = TestClient(create_app(Runtime(body), 'test')).post('/v1/inference',
        files={'image': ('frame.jpg', data, 'image/jpeg')})
    assert public.status_code == 200
    assert public.json()['detections'] == body['detections']
    assert public.json()['inference'] == body['inference']


def test_no_detections_still_runs_depth_once():
    depth = Depth()
    _, _, _, body = invoke(depth, empty=True)
    assert body['detections'] == [] and len(depth.images) == 1


def test_disabled_preserves_exact_response_fields(monkeypatch, tmp_path):
    monkeypatch.setenv('ENABLE_DEPTH', 'false')
    monkeypatch.setenv('DEPTH_MODEL', 'does-not-exist.pt')
    monkeypatch.setattr(object_depth, 'ObjectDepthEstimator', lambda *a: pytest.fail('Depth must not load'))
    assert object_depth.load_optional_depth('cpu', tmp_path) is None
    _, _, data, body = invoke()
    assert set(body) == {'processing_time_ms', 'image_width', 'image_height', 'detections'}
    assert set(body['detections'][0]) == {'class_id', 'label', 'confidence', 'bbox'}
    public = TestClient(create_app(Runtime(body), 'test')).post('/v1/inference',
        files={'image': ('frame.jpg', data, 'image/jpeg')}).json()
    assert set(public) == set(body) | {'request_id', 'model_version'}
    assert set(public['detections'][0]) == set(body['detections'][0])


def test_missing_weights_fail_before_import_or_download(tmp_path):
    with pytest.raises(FileNotFoundError, match='Package it locally'):
        object_depth.ObjectDepthEstimator(tmp_path / 'yolo26s-depth.pt', 'cpu')


def test_environment_selection_and_invalid_flag(monkeypatch, tmp_path):
    monkeypatch.setenv('ENABLE_DEPTH', 'true')
    monkeypatch.setenv('DEPTH_MODEL', 'yolo26m-depth.pt')
    monkeypatch.setattr(object_depth, 'ObjectDepthEstimator', lambda *a: a)
    assert object_depth.load_optional_depth('cpu', tmp_path) == (tmp_path / 'yolo26m-depth.pt', 'cpu')
    monkeypatch.setenv('ENABLE_DEPTH', 'tru')
    with pytest.raises(ValueError, match='ENABLE_DEPTH'):
        object_depth.load_optional_depth('cpu', tmp_path)


def test_startup_loads_each_model_once_not_per_request(monkeypatch, tmp_path):
    detector, depth = Detector(), Depth()
    depth.path = tmp_path / 'yolo26s-depth.pt'
    loads = []
    monkeypatch.setenv('ENABLE_DETECTION_DEPTH', 'false')
    monkeypatch.setenv('MODEL_PATH', str(tmp_path / 'best.pt'))
    def load_detector():
        loads.append('detector')
        return detector, ['person'], {'imgsz': 640, 'confidence': .3, 'iou': .65, 'max_det': 100}, 'cpu'
    def load_depth(*args):
        loads.append('depth')
        return depth
    monkeypatch.setattr(serve, 'load_model', load_detector)
    monkeypatch.setattr(object_depth, 'load_optional_depth', load_depth)
    client = serve.initialize_app().test_client()
    data = io.BytesIO()
    Image.new('RGB', (100, 80)).save(data, 'JPEG')
    for _ in range(2):
        assert client.post('/invocations', data=data.getvalue(), content_type='image/jpeg').status_code == 200
    assert loads == ['detector', 'depth']
    assert len(detector.images) == len(depth.images) == 2


def test_campus22_flag_keeps_legacy_v1_path_separate(monkeypatch, tmp_path):
    import detection_depth
    monkeypatch.setenv('ENABLE_DEPTH', 'false')
    monkeypatch.setenv('ENABLE_DETECTION_DEPTH', 'true')
    monkeypatch.setenv('DEPTH_MODEL_PATH', str(tmp_path / 'campus-depth.pt'))
    monkeypatch.delenv('DEPTH_CALIBRATION_PATH', raising=False)
    monkeypatch.setattr(serve, 'load_model', lambda: (Detector(), ['person'],
        {'imgsz': 640, 'confidence': .3, 'iou': .65, 'max_det': 100}, 'cpu'))
    monkeypatch.setattr(detection_depth, 'UltralyticsDepthEstimator', lambda *a, **k: object())
    monkeypatch.setattr(detection_depth, 'DetectionDepthPipeline', lambda *a, **k: object())
    client = serve.initialize_app().test_client()
    data = io.BytesIO()
    Image.new('RGB', (100, 80)).save(data, 'JPEG')
    response = client.post('/invocations', data=data.getvalue(), content_type='image/jpeg')
    assert response.status_code == 200
    assert 'inference' not in response.json
    assert 'distance_m' not in response.json['detections'][0]


@pytest.mark.parametrize('invalid', [False, True])
def test_async_poll_preserves_depth_fields(setup, invalid):
    client, jobs, runtime, s3, now = setup
    ticket, stored, reply = submit(setup)
    body = {'processing_time_ms': 10, 'image_width': 640, 'image_height': 480,
            'detections': [{'class_id': 0, 'label': 'person', 'confidence': .9,
                'bbox': {'left': .1, 'top': .2, 'right': .9, 'bottom': .9},
                'distance_m': None if invalid else 2.}],
            'inference': dict(detector_ms=4, depth_ms=4, fusion_ms=1, total_ms=10)}
    runtime.complete(reply, body)
    result = client.get('/v1/inference/' + ticket['job_id'])
    assert result.status_code == 200
    assert result.json()['detections'] == body['detections']
    assert result.json()['inference'] == body['inference']


def test_csv_errors_coverage_ambiguity_and_image_cache(tmp_path):
    (tmp_path / 'one.jpg').write_bytes(b'fixture')
    rows = [{'image': 'one.jpg', 'true_distance_m': '2', 'class_name': c}
            for c in ['person', 'stairs', 'obstacle', 'door']]
    calls = []
    def predict(data):
        calls.append(data)
        return {'detections': [{'label': 'person', 'distance_m': 3},
            {'label': 'stairs', 'distance_m': 1}, {'label': 'stairs', 'distance_m': 2},
            {'label': 'obstacle', 'distance_m': None}]}
    output, metrics = evaluate_rows(rows, predict, tmp_path)
    assert len(calls) == 1
    assert [r['status'] for r in output] == ['ok', 'ambiguous_multiple_objects', 'invalid_depth', 'no_matching_detection']
    assert output[0]['percentage_error'] == 50
    assert metrics == {'rows': 4, 'evaluated': 1, 'excluded': 3, 'coverage': .25,
                       'MAE_m': 1., 'RMSE_m': 1., 'median_absolute_error_m': 1.}
