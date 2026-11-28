"""Interpolate checkpoints sharing the same initialization; select on val only."""
from pathlib import Path
import json
import sys
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'evaluation'))
from campus22_schema import CLASSES, sha, save_json
from reviewed_detector_pair import evaluate


def blend(original, tuned, output, alpha):
    if not 0 < alpha < 1:
        raise ValueError('Expected 0 < alpha < 1')
    base, fine = YOLO(str(original)), YOLO(str(tuned))
    if list(base.names.values()) != CLASSES or base.names != fine.names:
        raise ValueError('Detector class contract differs')
    base.model.float()
    fine.model.float()
    a, b = base.model.state_dict(), fine.model.state_dict()
    if a.keys() != b.keys() or any(a[k].shape != b[k].shape for k in a):
        raise ValueError('Weights have incompatible architectures')
    with torch.no_grad():
        for key, tensor in a.items():
            if tensor.is_floating_point():
                tensor.mul_(1 - alpha).add_(b[key], alpha=alpha)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    base.save(str(output))
    save_json(output.with_suffix('.provenance.json'), {'base_sha256': sha(original),
        'fine_tuned_sha256': sha(tuned), 'alpha': alpha, 'checkpoint_sha256': sha(output),
        'method': 'Linear interpolation of floating parameters and BN statistics; integer counters retained from original',
        'class_names': CLASSES, 'test_used_for_selection': False})


def main():
    original = ROOT / 'training/runs/campus22_yolo26m_20260924T095615105578Z/weights/best.pt'
    tuned = ROOT / 'training/runs/reviewed_detector_hard_v1/fit/weights/best.pt'
    policy = ROOT.parent / '01_app_magicvision_final/app_flutter_magicvision/assets/models/confidence_policy.json'
    data = ROOT / 'datasets/reviewed_detector_hard_v1/data.yaml'
    candidates = []
    for alpha in (.25, .5, .75):
        name = 'reviewed_detector_blend_' + str(int(alpha * 100))
        checkpoint = ROOT / 'training/runs' / name / 'weights/blended.pt'
        if checkpoint.exists():
            raise FileExistsError('Use a new immutable blend experiment')
        blend(original, tuned, checkpoint, alpha)
        result = evaluate(original, checkpoint, data, policy, ROOT / 'reports' / (name + '_val'), device='cpu')
        candidates.append({'name': name, 'alpha': alpha, 'weights': str(checkpoint),
            'passed': result['candidate_passes_validation_gate'],
            'metrics': result['candidate']['campus18']['micro'], 'priorities': result['candidate']['priorities']})
    eligible = [r for r in candidates if r['passed']]
    selected = max(eligible, key=lambda r: r['metrics']['f0_5']) if eligible else None
    save_json(ROOT / 'reports/reviewed_detector_blend_selection.json', {'candidates': candidates,
        'selected': selected, 'selection_split': 'val', 'test_seen': False, 'model_promoted': False})


if __name__ == '__main__':
    main()
