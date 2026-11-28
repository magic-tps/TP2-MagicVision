"""Shared local entry point: run the real JPEG serving path without AWS."""
import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'sagemaker'))


def add_model_arguments(parser):
    parser.add_argument('--model', default='yolo26s-depth.pt', help='Local name in model-dir or absolute path')
    parser.add_argument('--model-dir', type=Path, default=HERE / 'artifacts/depth-model')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')


def load_client(args):
    os.environ['MODEL_PATH'] = str(args.model_dir.resolve() / 'best.pt')
    os.environ['MODEL_DEVICE'] = args.device
    os.environ['ENABLE_DEPTH'] = 'true'
    os.environ['ENABLE_DETECTION_DEPTH'] = 'false'
    os.environ['DEPTH_MODEL'] = args.model
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    from serve import initialize_app
    return initialize_app().test_client()


def predict_jpeg(client, data):
    response = client.post('/invocations', data=data, content_type='image/jpeg')
    if response.status_code != 200:
        raise RuntimeError(f'Inference HTTP {response.status_code}: {response.get_json()}')
    return response.get_json()


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('Expected a positive integer')
    return number
