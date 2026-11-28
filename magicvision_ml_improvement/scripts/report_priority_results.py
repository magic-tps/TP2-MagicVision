"""Build the final report from completed, hashed experiment artifacts."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'training'))
from public_priority_segmentation import NAMES, sha, save_json


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def build():
    out = ROOT / 'reports/priority4_public_evaluation'
    generated = ROOT / 'datasets/magicvision_priority4_auto_v2'
    progress = read(generated / 'progress.json')
    if progress['status'] != 'completed' or progress['images'] != 24226 or progress['errors']:
        raise ValueError('All 24,226 proposals must finish before the final report')
    generated_rows = [json.loads(line) for line in (generated / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(generated_rows) != 24226 or len({r['sha256'] for r in generated_rows}) != 24226:
        raise ValueError('Generated manifest must contain 24,226 distinct source images')
    from PIL import Image
    for row in generated_rows:
        if row['human_approved'] or row['annotation_origin'] != 'trained_model_proposal':
            raise ValueError('Unexpected reference annotation or approval in proposal dataset')
        for label, digest in (('mask', 'mask_sha256'), ('raw_mask', 'raw_mask_sha256')):
            if sha(row[label]) != row[digest]:
                raise ValueError('Generated mask changed: ' + row['id'])
            with Image.open(row[label]) as mask:
                if mask.size != (row['width'], row['height']) or mask.mode != 'L':
                    raise ValueError('Mask coordinate or storage contract mismatch')
    manual = read(out / 'manual_files_before.json')
    changed = [path for path, digest in manual.items() if not Path(path).is_file() or sha(path) != digest]
    if changed:
        raise ValueError('Original manual files changed: ' + str(changed))
    public = read(ROOT / 'datasets/priority4_public_v2/preparation.json')
    selection = read(out / 'selection.json')
    policy = read(out / 'consensus_v1_pixel_policy.json')
    final_test = read(out / 'consensus_frozen_test_v3/metrics.json')
    detector = read(ROOT / 'reports/reviewed_detector_pair_val/comparison.json')
    blended = read(ROOT / 'reports/reviewed_detector_blend_selection.json')
    semantic_runs = {name: read(ROOT / 'training/semantic_runs' / name / 'status.json')
                     for name in ('priority4_public_s_v2', 'priority4_hierarchical_s_v3')}
    if any(r['status'] != 'trained' for r in semantic_runs.values()):
        raise ValueError('Semantic candidate training must finish')
    models = {}
    for name in ('cityscapes_baseline_val', 'ade_pretrained_val', 'finetuned_s_val', 'segformer_b5_val', 'hierarchical_s_val'):
        r = read(out / name / 'metrics.json')
        models[name] = {'dense_validation': r['per_source']['ADE20K'], 'checkpoint_sha256': r['checkpoint_sha256']}
    result = {'public_data': public, 'generator_selection_frozen_before_test': selection,
              'validation_policy': policy, 'held_out_test': final_test,
              'candidate_models': models, 'generation': progress,
              'generated_manifest_sha256': sha(generated / 'manifest.jsonl'),
              'manual_files_checked_unchanged': len(manual), 'human_approvals_created': 0,
              'generated_mask_files_hash_and_dimensions_verified': 2 * len(generated_rows),
              'semantic_training': semantic_runs, 'detector_candidate_passed': detector['candidate_passes_validation_gate'],
              'detector_weight_blend_experiments': blended,
              'detector_replaced_in_apk': False, 'phone_validated': False,
              'generation_signature': read(generated / 'signature.json')}
    if (generated / 'assembly.json').exists():
        assembly = read(generated / 'assembly.json')
        assembly.update(status='completed', full_manifest_sha256=sha(generated / 'manifest.jsonl'),
                        full_manifest_and_mask_files_verified=True,
                        next_step='Complete; no assembly work remains')
        save_json(generated / 'assembly.json', assembly)
        result['parallel_shard_assembly'] = assembly
    result['generation_elapsed_note'] = 'The generator elapsed_seconds covers its last resumable invocation only; it is not total segmentation time.'
    apk = ROOT.parent / '01_app_magicvision_final/MagicVision_1.1.2_PRECISION.apk'
    result['retained_apk'] = {'path': str(apk), 'sha256': sha(apk), 'model_updated_by_this_segmentation_work': False}
    result['apk_with_priority_profile'] = read(out / 'apk.json')
    save_json(out / 'summary.json', result)
    fmt = lambda value: '—' if value is None else f'{100 * value:.1f} %'
    lines = ['# Resultados: segmentación de las cuatro prioridades', '',
        'Resultados calculados desde los artefactos terminados. La segmentación se ejecuta en la PC. El APK 1.1.3 añade el perfil Prioridades y conserva los pesos del detector anterior.', '',
        f'- Datos públicos con máscara original: **{public["images"]:,} imágenes**.',
        f'- Nuevas propuestas: **{progress["images"]:,} imágenes**, errores: **{progress["errors"]}**.',
        f'- Archivos de revisión manual verificados sin cambios: **{len(manual)}**.',
        '- Aprobaciones humanas creadas automáticamente: **0**.', '',
        '## Comparación en las mismas 580 escenas densas de validación', '',
        '| Modelo | mIoU de las cuatro prioridades |', '|---|---:|']
    labels = {'cityscapes_baseline_val': 'Anterior, Cityscapes (sin tres clases prioritarias)',
              'ade_pretrained_val': 'YOLO26s / ADE20K publicado', 'finetuned_s_val': 'Reentrenamiento de cinco clases',
              'segformer_b5_val': 'SegFormer-B5 / ADE20K publicado', 'hierarchical_s_val': 'Reentrenamiento con subtipos de escalera'}
    for name, data in models.items():
        lines.append(f'| {labels[name]} | {fmt(data["dense_validation"]["priority_miou"])} |')
    lines += ['', 'mIoU mide solapamiento de máscaras. No equivale a la precisión del detector ni del teléfono.', '',
              '## Precisión del consenso y parte recuperada', '',
              'Los umbrales se congelaron con validación. La prueba reservada se evaluó después sin volver a ajustarlos. Un píxel desconocido cuenta como omisión al medir recuperación.', '',
              '| Clase | Píxeles precisos: validación | Parte recuperada: validación | Píxeles precisos: prueba | Parte recuperada: prueba |',
              '|---|---:|---:|---:|---:|']
    for name in NAMES[1:]:
        val = policy['classes'][name]
        test = final_test['filtered_per_source']['ADE20K']['classes'][name]
        lines.append(f'| {name} | {fmt(val["precision_on_public_validation"])} | {fmt(val["recall_on_public_validation"])} | {fmt(test["precision"])} | {fmt(test["recall"])} |')
    lines += ['', 'La precisión pública no garantiza precisión en el campus. Trans10K se informa por separado: solo tiene supervisión de puerta y no permite medir falsos positivos fuera de esa máscara.', '',
              '## Propuestas generadas', '', '| Clase | Imágenes con píxeles aceptados |', '|---|---:|']
    for name in NAMES[1:]:
        lines.append(f'| {name} | {progress["images_with_class"][name]:,} |')
    lines += ['', f'Fracción media desconocida: {fmt(progress["mean_unknown_fraction"])}. Fondo no significa camino libre.', '',
              'Galería: [abrir las vistas previas](../../datasets/magicvision_priority4_auto_v2/index.html).', '',
              '## Detector y SAM', '',
              'El ajuste del detector no pasó el criterio de selección por pérdida de calidad en escaleras y puertas comunes. También se probaron tres interpolaciones de pesos (25 %, 50 % y 75 %); ninguna pasó el criterio. El APK 1.1.3 conserva los pesos anteriores y añade el perfil Prioridades. SAM 2.1 tampoco pasó el piloto de precisión y no se aplica a estas máscaras.', '',
              'En la app: Ajustes de asistencia → Perfil de detección → Prioridades. Activa personas, tachos, escaleras y las dos clases de puerta. Pasaron 168 pruebas Flutter (una omitida) y el análisis estático no encontró problemas. El APK se compiló y se comprobaron sus hashes de modelos; no se probó esta versión en un teléfono.', '',
              'Las máscaras automáticas continúan como propuestas; no reemplazan las correcciones manuales ni se convierten en referencias humanas para entrenar.']
    (out / 'RESULTADOS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'report': str(out / 'RESULTADOS.md'), 'generated': progress['images'], 'manual_unchanged': len(manual)}))


if __name__ == '__main__':
    build()
