"""Write the combined closeout only from completed, hash-bound local results."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ('person', 'trash_can', 'stairs', 'door')
DETECTOR_SHA = 'cd73ce1620605d80aabae0ef74ac138118554089496a7c2329a37a4faed0affe'


def read(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError('Completed artifact is not ready: ' + str(path))
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pct(value):
    return 'Sin soporte' if value is None else f'{value * 100:.3f}'.replace('.', ',')


def link(path, directory):
    return os.path.relpath(path, directory).replace('\\', '/')


def verify_export(path, checkpoint_sha, shape):
    value = read(path)
    require(value['checkpoint_sha256'] == checkpoint_sha and value['parity_passed'] is True
            and value['onnx_checker_passed'] is True and value['output_shape'] == shape
            and value['class_names'] == list(NAMES), 'Export/checkpoint/four-class parity mismatch: ' + str(path))
    require(sha(value['onnx']) == value['onnx_sha256'], 'ONNX checksum mismatch')
    return value


def create_report(report, *, root=ROOT):
    root, report = Path(root).resolve(), Path(report).resolve()
    sem_run = root / 'training/semantic_runs/priority4_x_sigmoid_v1'
    det_run = root / 'training/runs/priority4_detector_m_v1'
    sem_dir, det_dir = root / 'reports/four_class_x_sigmoid_v1', root / 'reports/four_class_detector_m_v1'
    model_dir = root / 'models/priority4_detector_m_v1'
    card = model_dir / 'MODEL_CARD.md'
    for path in (report, card):
        if path.exists():
            raise FileExistsError('Refusing to overwrite: ' + str(path))
    sem_result, det_result = read(sem_run / 'result.json'), read(det_run / 'result.json')
    require(all(value['state'] == 'completed' and value['epochs_completed'] == 12 for value in (sem_result, det_result)), 'Both 12-epoch runs must be completed')
    require(det_result['best_checkpoint_sha256'] == DETECTOR_SHA, 'Unexpected selected detector run')
    for value in (sem_result, det_result):
        require(sha(value['best_checkpoint']) == value['best_checkpoint_sha256'], 'Selected trained checkpoint changed')
    sem, det = read(sem_dir / 'summary.json'), read(det_dir / 'summary.json')
    require(sem['state'] == det['state'] == 'completed' and det['trained4_sha256'] == DETECTOR_SHA
            and sem['checkpoint_sha256'] == sem_result['best_checkpoint_sha256'], 'Completed evaluation/checkpoint binding failed')
    require(det['class_names'] == sem['class_names'] == list(NAMES) and det['class_count'] == sem['output_channels'] == 4, 'Four-class evaluation contract changed')
    require(not sem['independent_evaluation'] and not det['independent_evaluation'] and not det['test_used'], 'Unexpected independent/test claim')
    inventory = read(det_dir / 'artifact_checksums.json')
    for path, expected in {**inventory['inputs_sha256'], **inventory['artifacts_sha256']}.items():
        require(sha(path) == expected, 'Detector evidence changed: ' + path)
    require(sha(det_dir / 'thresholds.json') == det['frozen_thresholds_sha256'], 'Frozen detector policy changed')
    sem_export = verify_export(root / 'models/priority4_x_sigmoid_v1/export_report.json', sem['checkpoint_sha256'], [1, 4, 80, 80])
    det_export = verify_export(model_dir / 'export_report.json', DETECTOR_SHA, [1, 300, 6])
    require(det_export['actual_classifier_finals_checked'] == 6 and det_export['model_to_canonical_class_ids'] == [0, 10, 5, 13], 'Detector classifier/remap contract changed')
    prep_path = root / 'datasets/verified_detection4_v1/preparation.json'
    prep = read(prep_path)
    require(sha(root / 'datasets/verified_detection4_v1/manifest.jsonl') == prep['manifest_sha256'] == det_result['data_manifest_sha256'] == det['data_manifest_sha256'], 'Detection dataset manifest mismatch')
    require(sha(prep_path) == det_export['data_preparation_sha256'], 'Export data preparation changed')
    require(sha(model_dir / 'LICENSE') == det_export['license_sha256'], 'Staged source license changed')
    proof_path = root / 'reports/four_class_models_20261120/source_preservation.json'
    proof = read(proof_path)
    decision_path = proof_path.with_name('deployment_decision.json')
    decision = read(decision_path)
    require(decision['stable_app_replaced'] is False and decision['new_apk_built'] is False
            and decision['automatic_promotion'] is False and decision['detector_checkpoint_sha256'] == DETECTOR_SHA
            and decision['detector_onnx_sha256'] == det_export['onnx_sha256'], 'Recorded deployment decision differs from the reviewed local candidate')
    for key in ('functional_detector_pt', 'functional_detector_onnx', 'functional_apk_1_1_4'):
        item = proof[key]
        require(item['unchanged'] is True and item['actual_sha256'] == item['expected_sha256'] == sha(item['path']), 'Functional source asset changed: ' + key)
    source_sem = read(sem_dir / 'source_x_reference.json')['priority4']
    raw_sem = read(sem_dir / 'benchmark580_raw_0_5.json')
    calibrated_sem = read(sem_dir / 'benchmark580_frozen_thresholds.json')
    require(math.isclose(calibrated_sem['priority4_miou'], sem['selected_threshold_priority4_miou_validation580'], abs_tol=1e-12), 'Semantic metrics disagree')
    native = read(det_run / 'final_native_validation.json')['metrics']
    stats = prep['statistics']['val']['classes']
    frozen = det['frozen_thresholds']
    labels = {'source22': 'Original22', 'init4': 'Init4 sin entrenar', 'trained4': 'Entrenado4'}
    sem_table = '\n'.join(f'| {name} | {pct(source_sem["classes"][name]["iou"])} | {pct(raw_sem["classes"][name]["iou"])} | {pct(calibrated_sem["classes"][name]["iou"])} |' for name in NAMES)
    overview, detailed = [], []
    for mode, label in (('raw', 'Crudo >0,30'), ('calibrated', 'Vector congelado')):
        for role in ('source22', 'init4', 'trained4'):
            value = det[mode][role]
            macro = [sum(value['classes'][name][metric] for name in NAMES) / 4 for metric in ('precision', 'recall', 'f1')]
            overview.append(f'| {label} | {labels[role]} | {pct(value["map50_over_four_classes"])} | {pct(value["map50_95_over_four_classes"])} | {pct(macro[0])} | {pct(macro[1])} | {pct(macro[2])} | {sum(value["classes"][name]["fp"] for name in NAMES)} |')
            for name in NAMES:
                item = value['classes'][name]
                detailed.append(f'| {label} | {labels[role]} | {name} | {pct(item["ap50"])} | {pct(item["ap50_95"])} | {pct(item["precision"])} | {pct(item["recall"])} | {pct(item["f1"])} | {item["tp"]} | {item["fp"]} | {item["fn"]} |')
    checks = []
    for name in NAMES:
        item = det['calibrated']['trained4']['classes'][name]
        enough = item['tp'] >= 10
        coverage_ok = name != 'trash_can' or item['recall'] >= .25
        useful = item['precision'] >= .9 and enough and coverage_ok
        checks.append(f'| {name} | {frozen["thresholds"][name]:g} | {item["tp"]} | {item["fp"]} | {pct(item["precision"])} | {pct(item["recall"])} | {"Sí" if frozen["class_target_met"][name] else "No"} | {"Sí" if enough else "No"} | {"Cumple en val" if useful else "No cumple"} |')
    support = '\n'.join(f'| {name} | {stats[name]["positive_images"]} | {stats[name]["exhaustive_images"]} | {stats[name]["boxes"]} |' for name in NAMES)
    preserved = '\n'.join(f'| {label} | `{proof[key]["expected_sha256"]}` | Sí |' for key, label in
                          (('functional_detector_pt', 'PT funcional original22'), ('functional_detector_onnx', 'ONNX funcional anterior'), ('functional_apk_1_1_4', 'APK funcional 1.1.4 anterior')))
    trash = det['calibrated']['trained4']['classes']['trash_can']
    door = det['raw']['trained4']['classes']['door']
    stairs_old, stairs_new = det['raw']['source22']['classes']['stairs'], det['raw']['trained4']['classes']['stairs']
    latency = det_export.get('desktop_cpu_network_latency')
    latency_text = ''
    if latency and latency.get('threads') == 4 and set(latency['models']) == {'four_class', 'baseline22'}:
        detector_ms = f"{latency['models']['four_class']['median_ms']:.1f}".replace('.', ',')
        baseline_ms = f"{latency['models']['baseline22']['median_ms']:.1f}".replace('.', ',')
        latency_text = (f"Latencia de red en CPU de escritorio, cuatro hilos y medición intercalada comparable: mediana "
                        f"{detector_ms} ms para detector4 frente a {baseline_ms} ms para el ONNX anterior. "
                        'Excluye preprocesado, decodificación y cámara; no representa FPS de teléfono.')
    text = f'''# MagicVision: ambos modelos con cuatro clases — cierre 21/11/2026

Informe combinado iniciado el 20/11 y cerrado el 21/11/2026, según fecha del cliente. Las fechas UTC de cada ejecución se conservan en sus JSON. **Se completaron dos entrenamientos de 12 épocas** y dos exportaciones ONNX comprobadas. La decisión de cierre es **conservar el detector funcional anterior: sin promoción global, sustitución estable ni nuevo APK detector4**. El incremento de AP no satisface por sí solo los objetivos de uso.

## Modelos y datos

Ambos modelos emiten únicamente `person`, `trash_can`, `stairs`, `door`. La segmentación X conserva features preentrenadas ADE150 y reemplaza los clasificadores principal y auxiliar por cuatro logits sigmoid; fondo implícito, GT0 negativo en cuatro canales y GT255 ignorado. Usa 20 119 fotografías humanas originales verificadas; no profesores ni pseudomáscaras. Selección de checkpoint: época {sem_result['best_epoch']}.

El detector M parte del PT original22 y remapea **ambas ramas, seis clasificadores finales**, a cuatro salidas. IDs del modelo `0,1,2,3` corresponden a IDs canónicos `0,10,5,13`; `glass_door14` no se fusiona con puerta. La inicialización conserva features y regresión de cajas; el ajuste congela capas anteriores al índice10 y estadísticas BN. Usa **{prep['images_by_split']['train']} train / {prep['images_by_split']['val']} val**, con cajas humanas originales LVIS y Open Images xclick. No usa componentes semánticos como instancias, etiquetas automáticas o campus pendiente. Clases desconocidas por imagen no generan negativos de entrenamiento ni FP de evaluación.

| Clase detector | Fotos val positivas | Fotos con cobertura exhaustiva | Cajas GT val |
| --- | ---: | ---: | ---: |
{support}

Persona solo cuenta con {stats['person']['positive_images']} fotos positivas y puerta con {stats['door']['positive_images']}; son muestras pequeñas. No se afirma exclusión de esas fotografías del preentrenamiento original22.

## Segmentación: misma validación580

| Variante | mIoU de cuatro objetos (%) |
| --- | ---: |
| X original, proyección de150 a4 | {pct(source_sem['priority4_miou'])} |
| Entrenado4, umbral0,5 | {pct(raw_sem['priority4_miou'])} |
| Entrenado4, umbrales ajustados en val577 | {pct(calibrated_sem['priority4_miou'])} |

| Clase | IoU original (%) | IoU entrenado crudo (%) | IoU entrenado calibrado (%) |
| --- | ---: | ---: | ---: |
{sem_table}

**La media no implica mejora en todas las clases.** Puerta pasa de {pct(source_sem['classes']['door']['iou'])}% a {pct(calibrated_sem['classes']['door']['iou'])}% calibrado. Las 577 imágenes usadas para elegir checkpoint y umbrales están contenidas en las580: esta evaluación **no es test independiente**. Los intervalos bootstrap del informe específico tampoco corrigen ese sesgo de selección.

## Detector: comparación pareada personalizada

Los tres modelos usan las mismas290 fotos, GT y cobertura conocida. `Original22` limita globalmente a Top100 antes de proyectar a4; `Init4` elimina clases del mismo PT sin ningún entrenamiento adicional; `Entrenado4` añade el ajuste local. Esto permite separar el efecto de quitar competidores del efecto de entrenar. No se añade NMS. Cajas en coordenadas originales; P/R/F1/FP a IoU0,5 y confianza estrictamente mayor que el umbral float32.

La AP siguiente es **AP101 personalizada con greedy matching y Top100**, calculada con todos los scores cacheados >0; no es mIoU de píxeles ni la métrica nativa del trainer. Por ello AP no cambia al variar el punto de confianza, aunque P/R/FP sí cambian. Las P/R/F1 de esta tabla son medias simples de las cuatro clases; FP son **cajas**, no píxeles.

| Punto | Modelo | mAP50 (%) | mAP50:95 (%) | P macro (%) | R macro (%) | F1 macro (%) | FP cajas |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(overview)}

La validación **nativa** del mejor checkpoint reporta mAP50={pct(native['metrics/mAP50(B)'])}% y mAP50:95={pct(native['metrics/mAP50-95(B)'])}%. Su pipeline usa Top300 e implementación Ultralytics; se conserva separadamente y no se presenta como equivalente al protocolo personalizado. El registro final de validación en paso13 no es una decimotercera época de entrenamiento.

| Punto | Modelo | Clase | AP50 (%) | AP50:95 (%) | P (%) | R (%) | F1 (%) | TP | FP | FN |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(detailed)}

## Umbrales y decisión práctica

El vector se eligió **solo con predicciones del entrenado4 en val**, grid0,30–0,95 con paso0,025, política `{frozen['policy']}`. Los baselines no eligen umbrales. El mismo vector se aplica a los tres para la comparación calibrada. Una clase sin candidato válido conserva0,30 y queda marcada como objetivo incumplido.

El criterio original de calibración exige P≥90% y TP>0. La comprobación informativa de cierre añade **TP≥10** para evitar llamar éxito a una precisión alta con escasas detecciones y, para tachos, **R≥25%**. Esta comprobación no reelige modelos o umbrales.

| Clase | Umbral | TP | FP | P (%) | R (%) | P90 de calibración | TP≥10 | Criterio útil de cierre |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
{chr(10).join(checks)}

Tachos logra P={pct(trash['precision'])}% con {trash['tp']}TP/{trash['fp']}FP, pero R={pct(trash['recall'])}% **no alcanza25%**. Puerta detecta {door['tp']}/{door['ground_truth_boxes']} cajas a >0,30; la AP positiva de esa clase incluye scores inferiores al umbral y no resuelve esa falta de detecciones. El recall crudo de escaleras baja de {pct(stairs_old['recall'])}% a {pct(stairs_new['recall'])}%. Persona con alta precisión calibrada tampoco equivale a éxito amplio si TP<10. Estos resultados impiden una conclusión de mejora global y sustentan **no reemplazar el detector estable**.

## Artefactos locales y preservación

El ONNX semántico tiene salida `[1,4,80,80]`; el detector `[1,300,6]`, entrada `images=[1,3,640,640]` y salida `output0`. Ambos son FP32/opset17 y pasaron checker y paridad CPU. La paridad detector compara Top100 >0,30 y exige detecciones no vacías en el conjunto de cuatro fotos predeclaradas, sin exigir que todas detecten. Esto verifica fidelidad del exportado, no calidad de campo ni FPS de teléfono.

{latency_text}

| Artefacto funcional anterior | SHA-256 comprobado de nuevo | Sin cambios |
| --- | --- | --- |
{preserved}

Los nuevos modelos se conservan como **artefactos locales entrenados**. No se modifican en este cierre la app estable, sus assets o GT; no se crea ni se aprueba un APK detector4. No se usó test para selección/calibración/exportación, no se realizó prueba física de teléfono y no se afirma desempeño de campus. La cobertura parcial limita cualquier interpretación de FP globales.

- [Resumen semántico]({link(sem_dir / 'summary.json', report.parent)}) y [detalle semántico]({link(root / 'docs/ENTRENAMIENTO_4_CLASES_20261119.md', report.parent)}).
- [Resumen detector]({link(det_dir / 'summary.json', report.parent)}), [umbrales congelados]({link(det_dir / 'thresholds.json', report.parent)}) y [cachés/procedencia SHA-256]({link(det_dir / 'artifact_checksums.json', report.parent)}).
- [Exportación detector]({link(model_dir / 'export_report.json', report.parent)}), [ficha del modelo]({link(card, report.parent)}) y [licencia de fuente preservada]({link(model_dir / 'LICENSE', report.parent)}).
- [Prueba de preservación PT/ONNX/APK]({link(proof_path, report.parent)}).
- [Decisión registrada de no sustituir la app ni crear APK detector4]({link(decision_path, report.parent)}).

Checkpoint detector: `{DETECTOR_SHA}`. ONNX detector: `{det_export['onnx_sha256']}`. Checkpoint semántico: `{sem['checkpoint_sha256']}`. ONNX semántico: `{sem_export['onnx_sha256']}`.
'''
    card_text = f'''# MagicVision detector4 M — candidato local de investigación

12 épocas de ajuste de YOLO26M original22, seis clasificadores finales reales de cuatro clases en ramas one2many/one2one. Orden: `person`, `trash_can`, `stairs`, `door`; IDs canónicos `[0,10,5,13]`. No se fusiona glass_door14. Source PT SHA-256: `{det_result['source_sha256']}`. Checkpoint entrenado: `{DETECTOR_SHA}`.

Datos: {prep['images_by_split']['train']} train/{prep['images_by_split']['val']} val, cajas humanas LVIS/Open Images xclick verificadas y cobertura explícita por clase. No docentes/pseudolabels ni cajas desde componentes semánticos. Persona tiene7 y puerta5 fotos positivas de val; checkpoint y umbrales se eligieron en val, sin test independiente ni exclusión garantizada del preentrenamiento.

ONNX FP32/opset17: `images [1,3,640,640]` RGB/255 con letterbox114; `output0 [1,300,6]` xyxy/score/clase0..3 en coordenadas640. Decodificador: reconstruir coordenadas, Top100 global, confianza estrictamente > umbral float32, sin NMS adicional. Umbrales ajustados en val: `{json.dumps(frozen['thresholds'])}`. Checker y paridad CPU pasaron. ONNX SHA-256: `{det_export['onnx_sha256']}`.

AP101 personalizada Top100: mAP50={pct(det['raw']['trained4']['map50_over_four_classes'])}%; mAP50:95={pct(det['raw']['trained4']['map50_95_over_four_classes'])}%. No equivale a métrica nativa del trainer. Tachos calibrado: P={pct(trash['precision'])}%, R={pct(trash['recall'])}% (objetivo recall25% incumplido); puerta0/6 a >0,30. No hay promoción global ni sustitución estable. Artefacto local, sin nuevo APK detector4 ni validación física Android/FPS de teléfono.

Licencia de fuente Ultralytics: [LICENSE](LICENSE), AGPL-3.0; conservar ese texto y la procedencia. [Informe combinado]({link(report, model_dir)}), [exportación/paridad](export_report.json) y [decisión de no promoción]({link(decision_path, model_dir)}).
'''
    with report.open('x', encoding='utf-8') as stream:
        stream.write(text)
    with card.open('x', encoding='utf-8') as stream:
        stream.write(card_text)
    return {'report': str(report), 'model_card': str(card), 'report_sha256': sha(report), 'model_card_sha256': sha(card),
            'source_preservation_verified': True, 'detector_promoted': False, 'new_apk_created': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=ROOT / 'docs/ENTRENAMIENTO_AMBOS_4_CLASES_20261121.md')
    parser.add_argument('--root', type=Path, default=ROOT)
    print(json.dumps(create_report(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
