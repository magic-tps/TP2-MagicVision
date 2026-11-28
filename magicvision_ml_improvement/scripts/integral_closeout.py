"""Validate deliverables and hash the completed experiment without retraining."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/integral_optimization_20261118'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    summary=read(REPORT/'summary.json')
    assert summary['raw_validation_best']['run']=='x_native640'
    assert summary['calibrated_onnx']['calibrated_onnx_passed']
    assert summary['frozen_negative_audit']['false_positive_audit_passed']
    assert not summary['detector_head_validation']['goal_met']
    assert summary['ml_tests_passed']==143 and summary['flutter_tests_passed']==176
    assert sha(ROOT/'configs/verified_training_policy.json')=='598ec3aac98ad521aabd944ef1e1c55b131cb5ba5b3455e6ca2d540ab0d4d66a'
    statuses=[ROOT/'training/semantic_runs'/name/'status.json' for name in (
        'integral_warmup_fix_s_v1','integral_trash_warmup_s_v2','integral_replay_s_v1','integral_replay_l_v1')]
    statuses.append(ROOT/'training/runs/integral_detector_trash_row10_v1/status.json')
    assert all(read(path)['status']=='trained' for path in statuses)
    assert read(REPORT/'training_cycle_status.json')['status']=='completed'
    assert read(REPORT/'resolution_cycle_status.json')['status']=='completed'
    frozen=REPORT/'trash_component_validation/frozen_selection.json'
    comparison=REPORT/'trash_component_validation/comparison.json'
    assert sha(comparison)==read(frozen)['selection_comparison_sha256']
    manual=read(ROOT/'reports/priority4_public_evaluation/manual_files_before.json')
    assert all(sha(path)==expected for path,expected in manual.items())
    old_apk=ROOT.parent/'01_app_magicvision_final/MagicVision_1.1.3_PRIORIDADES.apk'
    assert sha(old_apk)=='a8f98338b045416ccd915b5d4b987a5af42467e21a8216f201564eca5c1539a0'
    apk=read(REPORT/'android_release.json')
    assert sha(apk['apk'])==apk['sha256'] and apk['signature_v2_verified']
    assert apk['same_signing_certificate_as_1_1_3']
    with zipfile.ZipFile(old_apk) as old,zipfile.ZipFile(apk['apk']) as new:
        names=[name for name in old.namelist() if name.endswith(('.onnx','.tflite'))]
        assert all(old.read(name)==new.read(name) for name in names)
    source_pt=ROOT/'training/runs/campus22_yolo26m_20260924T095615105578Z/weights/best.pt'
    assert sha(source_pt)=='d4ed426f5fd9f6e33556ace5378e9211871a5bad8e92d0606a136d72ca567f1a'
    missing=[]
    documents=[ROOT/'docs/OPTIMIZACION_INTEGRAL_20261118.md',ROOT/'README.md',ROOT.parent/'README.md']
    for document in documents:
        for target in re.findall(r'\]\(([^)]+)\)',document.read_text(encoding='utf-8')):
            if '://' not in target and not (document.parent/target.split('#')[0]).resolve().exists():
                missing.append((str(document),target))
    assert not missing,missing
    decision={'closed_on_client_date':'2026-11-19','at_utc':datetime.now(timezone.utc).isoformat(),
        'semantic_research_staging_approved':True,'semantic_highest_miou_candidate':summary['raw_validation_best'],
        'semantic_lower_cost_candidate':'models/integral_l_ade150/semantic_fp32.onnx',
        'calibrated_trash_onnx_validation':summary['calibrated_onnx'],
        'negative_audit_scope':'Known annotated regions only; void255 excluded; no positive recall inferred',
        'detector_head_promoted':False,'detector_fusion_promoted':False,'int8_promoted':False,
        'android_semantic_integration_approved':False,'physical_android_tested':False,
        'apk_engineering_candidate':apk,'original_detector_weights_retained':True,
        'source_policy_sha256':summary['source_policy_sha256']}
    (ROOT/'configs/integral_release_decision.json').write_text(json.dumps(decision,indent=2),encoding='utf-8')
    paths=[*documents,ROOT/'configs/verified_training_policy.json',ROOT/'configs/active_dataset.json',
        ROOT/'configs/integral_release_decision.json',REPORT/'summary.json',REPORT/'comparison.csv',REPORT/'comparison.png',
        frozen,comparison,REPORT/'negative_audit_metric_erratum.json',REPORT/'calibrated_onnx_validation.json',Path(apk['apk']),*statuses]
    for name in ('integral_x_ade150','integral_l_ade150','integral_l_ade150_768','integral_l_replay_ade150'):
        paths+=list((ROOT/'models'/name).glob('*.onnx'))+list((ROOT/'models'/name).glob('*.json'))
    for name in ('scripts','training','evaluation'):
        paths+=list((ROOT/name).glob('integral*.py'))
    paths+=list((ROOT/'datasets/verified_ade150_replay_v2').glob('*.json'))
    paths.append(ROOT/'datasets/verified_ade150_replay_v2/manifest.jsonl')
    checks={str(path.resolve()):sha(path) for path in paths}
    (REPORT/'artifact_checksums.json').write_text(json.dumps({'closed_on_client_date':'2026-11-19',
        'sha256':checks,'original_manual_files_preserved':len(manual),'five_training_runs_completed':True,
        'report_links_valid':True,'source_policy_unchanged':True,'original_model_artifacts_unchanged':True},indent=2),encoding='utf-8')
    state=REPORT/'MISSION_STATE.md'
    text=state.read_text(encoding='utf-8')
    if not text.startswith('# Cierre completado'):
        state.write_text('''# Cierre completado — 19/11/2026

Todos los trabajos y comprobaciones finalizaron. La fuente actual es summary.json y docs/OPTIMIZACION_INTEGRAL_20261118.md. Mayor mIoU: X640,50,17%/58,31%; menor coste y filtro calibrado: L640,94,43% de precisión/20,42% de recall. Cinco entrenamientos locales completos. Detector ajustado, fusiones eINT8 rechazados para promoción. APK1.1.4 candidato con pesos anteriores y firma verificada.143 pruebasML,176Flutter y1omitida. No hay validación física Android. La auditoría de regiones anotadas excluye255:12.261→14 píxeles y5→1 fotografías; el cálculo anterior se conserva en erratum.

Los planes pendientes que aparecen debajo son HISTÓRICOS y ya se ejecutaron; no reiniciar trabajos.

---

'''+text,encoding='utf-8')
    print(json.dumps({'artifacts_hashed':len(checks),'manual_files_preserved':len(manual),
        'five_training_runs_completed':True,'report_links_valid':True,'policy_unchanged':True,
        'best':summary['raw_validation_best']['label'],'phone_validated':False}))


if __name__=='__main__':main()
