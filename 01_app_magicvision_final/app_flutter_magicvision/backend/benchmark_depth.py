"""Sequential local latency after warm-up; no AWS cold start or network time."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
from depth_cli import HERE, add_model_arguments, load_client, positive_integer, predict_jpeg


def summary(values):
    return {'median_ms': statistics.median(values), 'mean_ms': statistics.mean(values),
            'p95_ms': float(np.percentile(values, 95))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument('--image', type=Path, default=HERE / 'artifacts/aws/test.jpg')
    parser.add_argument('--warmup', type=positive_integer, default=3)
    parser.add_argument('--iterations', type=positive_integer, default=20)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--gpu-utilization', action='store_true', help='Sample nvidia-smi between requests; diagnostic only')
    args = parser.parse_args()
    data = args.image.read_bytes()
    client = load_client(args)
    import torch
    import ultralytics
    device = client.get('/ping').json['device']
    for _ in range(args.warmup):
        predict_jpeg(client, data)
    if device == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    samples, request_ms, utilization = [], [], []
    for _ in range(args.iterations):
        start = time.perf_counter()
        result = predict_jpeg(client, data)
        request_ms.append((time.perf_counter() - start) * 1000)
        samples.append(result['inference'])
        if args.gpu_utilization and device == 'cuda':
            try:
                query = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=utilization.gpu',
                                        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5, check=True)
                utilization.append(float(query.stdout.strip()))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
    total = [s['total_ms'] for s in samples]
    depth_path = Path(args.model)
    if not depth_path.is_absolute():
        depth_path = args.model_dir / depth_path
    with depth_path.open('rb') as stream:
        depth_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    report = {'scope': 'local sequential JPEG serving, warm-up excluded; not AWS/T4 unless run there',
              'model': args.model, 'device': device, 'torch': torch.__version__,
              'cuda_runtime': torch.version.cuda, 'ultralytics': ultralytics.__version__,
              'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else None,
              'image': str(args.image), 'image_sha256': hashlib.sha256(data).hexdigest(),
              'detector_sha256': result.get('model_version'),
              'depth_sha256': depth_sha,
              'warmup_iterations': args.warmup, 'measured_iterations': args.iterations,
              'timings': {k: summary([s[k] for s in samples]) for k in samples[0]},
              'local_request': summary(request_ms), 'approx_fps': 1000 / statistics.mean(total),
              'peak_allocated_vram_mib': torch.cuda.max_memory_allocated() / 2**20 if device == 'cuda' else None,
              'peak_reserved_vram_mib': torch.cuda.max_memory_reserved() / 2**20 if device == 'cuda' else None,
              'gpu_utilization_samples_percent': utilization,
              'samples': samples}
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
