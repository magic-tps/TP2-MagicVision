"""Generate the final comparison from completed artifacts, never estimates."""
import csv
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/integral_optimization_20261118'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def percent(value):return f'{100*value:.2f}'.replace('.',',')


def main():
    if read(REPORT/'training_cycle_status.json')['status']!='completed':
        raise RuntimeError('Training/evaluation cycle is incomplete; no final report generated')
    baseline=read(REPORT/'s_native640_retry/metrics.json')
    ordered=[('S original640','s_native640_retry'),('S fallido anterior','failed_s_native640'),
        ('S original768','s_native768'),('M original640','m_native640'),('L original640','l_native640'),
        ('S warmup corregido','warmup_fixed_s_native640'),('Restaurar biases','bias_restore_s_native640'),
        ('S replay original','integral_replay_s_v1_native640'),('L replay original','integral_replay_l_v1_native640'),
        ('L original768','l_native768'),('L original896','l_native896'),('X original640','x_native640')]
    models=[]
    for label,name in ordered:
        value=read(REPORT/name/'metrics.json')
        accepted=(value['ade150']['miou_all_declared_classes']>=baseline['ade150']['miou_all_declared_classes']
            and value['priority4']['priority4_miou']>=baseline['priority4']['priority4_miou']
            and all(value['priority4']['classes'][c]['iou']>=baseline['priority4']['classes'][c]['iou']-.02
                    for c in ('person','trash_can','stairs','door')))
        models.append({'label':label,'run':name,'native150_miou':value['ade150']['miou_all_declared_classes'],
            'priority4_miou':value['priority4']['priority4_miou'],'gpu_total_median_ms':value['latency_ms']['total']['median'],
            'checkpoint_bytes':value['weight_bytes'],'checkpoint':value['weights'],'checkpoint_sha256':value['weights_sha256'],
            'passes_raw_validation_gate':accepted,'metrics':value})
    best=max([m for m in models if m['passes_raw_validation_gate']],key=lambda m:(m['native150_miou'],m['priority4_miou']))
    fields=['label','run','native150_miou','priority4_miou','gpu_total_median_ms','checkpoint_bytes','checkpoint_sha256','passes_raw_validation_gate']
    with (REPORT/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(models)
    labels=[m['label'] for m in models]
    fig,axes=plt.subplots(1,2,figsize=(13,6.5),layout='constrained')
    for ax,key,title in ((axes[0],'native150_miou','mIoU de las 150 clases'),(axes[1],'priority4_miou','mIoU de las cuatro prioridades')):
        values=[100*m[key] for m in models]
        colors=['#176b87' if m['run']==best['run'] else '#8fa9b6' for m in models]
        bars=ax.bar(range(len(models)),values,color=colors)
        ax.set_xticks(range(len(models)),labels,rotation=55,ha='right');ax.set_ylim(0,65)
        ax.set_ylabel('%');ax.set_title(title);ax.grid(axis='y',alpha=.2)
        for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value+.5,f'{value:.1f}',ha='center',fontsize=8)
    fig.suptitle('MagicVision: mismo conjunto de 580 fotografías de validación\nSelección en validación; no prueba independiente del campus')
    fig.savefig(REPORT/'comparison.png',dpi=180);fig.savefig(REPORT/'comparison.svg');plt.close(fig)
    trash=read(REPORT/'trash_component_validation/comparison.json')
    negative=read(REPORT/'trash_frozen_background_audit_ignore255/comparison.json')
    source=read(ROOT/'datasets/verified_ade150_replay_v2/preparation.json')
    apk=read(REPORT/'android_release.json')
    exports=[read(ROOT/'models/integral_l_ade150/export_report.json')]
    for optional in ('integral_l_replay_ade150','integral_s_replay_ade150','integral_l_ade150_768','integral_x_ade150'):
        path=ROOT/'models'/optional/'export_report.json'
        if path.exists():exports.append(read(path))
    quant=[read(ROOT/'models'/name/'quantization_report.json') for name in ('integral_l_ade150_int8','integral_l_ade150_int8_conv')]
    tempo=[]
    for filename in ('android_temporal_mot_results.json','android_temporal_mot09_mot_results.json'):
        value=read(REPORT/filename)
        for rate,result in value['results'].items():
            motion=result.get('motion_association',result.get('motion_prediction',result.get('motion')))
            if motion is None:
                keys=[k for k,v in result.items() if isinstance(v,dict) and k!='baseline' and 'ground_truth_identity_track_id_changes' in v]
                motion=result[keys[0]]
            tempo.append({'sequence':filename,'rate':rate,
                'id_changes_before':result['baseline']['ground_truth_identity_track_id_changes'],
                'id_changes_after':motion['ground_truth_identity_track_id_changes'],
                'fp_observations_before':result['baseline']['false_detection_observations'],
                'fp_observations_after':motion['false_detection_observations']})
    test_bytes=(ROOT/'reports/integral_ml_tests.log').read_bytes()
    test_text=test_bytes.decode('utf-16' if test_bytes.startswith(b'\xff\xfe') else 'utf-8')
    test_count=int(re.search(r'(\d+) passed',test_text).group(1))
    summary={'at':datetime.now(timezone.utc).isoformat(),'raw_validation_best':{k:v for k,v in best.items() if k!='metrics'},
        'models':[{k:v for k,v in m.items() if k!='metrics'} for m in models],
        'data_preparation':source,'source_policy_sha256':sha(ROOT/'configs/verified_training_policy.json'),
        'trash_validation':trash,'frozen_negative_audit':negative,'exports':exports,'quantization':quant,
        'temporal':tempo,'apk':apk,'ml_tests_passed':test_count,'flutter_tests_passed':176,'flutter_tests_skipped':1,
        'calibrated_onnx':read(REPORT/'calibrated_onnx_validation.json'),
        'actual_detector_video':read(REPORT/'actual_detector_video/actual_detector_comparison.json'),
        'actual_detector_baseline_trash':read(REPORT/'actual_trash_detector.json'),
        'detector_head_validation':read(REPORT/'integral_detector_trash_val.json'),
        'overlap_sensitivity':read(REPORT/'pretraining_overlap_sensitivity.json'),
        'semantic_model_integrated_into_android':False,'campus_validated':False,'physical_android_tested':False,
        'final_positive_test_reused_for_tuning':False,
        'limitation':'Validation model selection and public-source original annotations; no independent positive campus test or phone timing.'}
    fusion=REPORT/'detector_semantic_fusion.json'
    if fusion.exists():summary['detector_semantic_fusion']=read(fusion)
    nms=REPORT/'detector_semantic_fusion_nms.json'
    if nms.exists():summary['detector_semantic_fusion_nms']=read(nms)
    summary['negative_audit_metric_erratum']=read(REPORT/'negative_audit_metric_erratum.json')
    summary['negative_audit_uncertainty']=read(REPORT/'negative_audit_uncertainty.json')
    (REPORT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    table='\n'.join(f"| {m['label']} | {percent(m['native150_miou'])} | {percent(m['priority4_miou'])} | {m['gpu_total_median_ms']:.2f} | {m['checkpoint_bytes']/1e6:.2f} |" for m in models)
    priority='\n'.join(f"| {name} | {percent(baseline['priority4']['classes'][name]['iou'])} | {percent(best['metrics']['priority4']['classes'][name]['iou'])} | {percent(best['metrics']['priority4']['classes'][name]['precision'])} | {percent(best['metrics']['priority4']['classes'][name]['recall'])} |" for name in ('person','trash_can','stairs','door'))
    nav_names=('wall','floor','road','sidewalk','path','column','chair','table','pole','step')
    navigation='\n'.join(f"| {name} | {percent(baseline['ade150']['classes'][name]['iou'])} | {percent(best['metrics']['ade150']['classes'][name]['iou'])} |" for name in nav_names)
    trash_table='\n'.join(f"| {name} | {percent(v['precision'])} | {percent(v['recall'])} | {percent(v['iou'])} | {percent(v['f1'])} | {v['fp_pixels']} | {v['fn_pixels']} |" for name,v in trash['alternatives'].items()
        if name in ('baseline','old:pixel:0.05','warmup:pixel:0.05',trash['selected_name']) or name.startswith('native_L:'))
    temporal='\n'.join(f"| {'MOT17-05' if 'mot09' not in v['sequence'] else 'MOT17-09'} | {v['rate']} | {v['id_changes_before']} | {v['id_changes_after']} | {v['fp_observations_before']} / {v['fp_observations_after']} |" for v in tempo)
    qt='\n'.join(f"| {'INT8 todos' if i==0 else 'INT8 Conv'} | {q['bytes']/1e6:.2f} | {percent(q['ade150']['miou_all_declared_classes'])} | {percent(q['priority4']['priority4_miou'])} | {q['interleaved_cpu_network_latency']['fp32']['median_ms']:.1f} / {q['interleaved_cpu_network_latency']['int8']['median_ms']:.1f} | {'Sí' if q['accepted_for_staging'] else 'No'} |" for i,q in enumerate(quant))
    actual=summary['actual_detector_baseline_trash'];head=summary['detector_head_validation']
    original_point=actual['fixed_thresholds']['0.3'];new_point=head['fixed_0.3']
    detector_table='\n'.join(f"| {label} | {percent(ap50)} | {percent(ap)} | {point['tp']} | {point['fp']} | {percent(point['precision'])} | {percent(point['recall'])} |"
        for label,ap50,ap,point in [('Detector22 original',actual['ap50'],actual['ap50_95'],original_point),
                                  ('Solo clasificador de tachos ajustado',head['ap50'],head['ap50_95'],new_point)])
    text=f'''# Optimización integral de MagicVision — 18–19/11/2026

Experimentos iniciados el18/11/2026; cierre de documentación y verificación de entregables el19/11/2026. Se conservan las fechas UTC originales de cada artefacto.

El candidato con mejor resultado de segmentación en la validación fijada es **{best['label']}**, con **{percent(best['native150_miou'])} % de mIoU en las 150 clases** y **{percent(best['priority4_miou'])} % en las cuatro prioridades**. La referencia S, evaluada con el mismo recorrido, obtiene 43,44 % y 51,39 %, respectivamente. El segmentador permanece separado del detector móvil.

El punto de mayor calidad usa X, mientras que L a640 conserva un coste menor y es el único de estos puntos con la política de tachos calibrada. Se entregan como opciones distintas; esa política no se traslada automáticamente a X o a otra resolución.

Se entrega también **MagicVision 1.1.4**, con una corrección comprobada del preprocesado y reutilización del buffer Android. Conserva los pesos originales de detección, profundidad y OCR. No se presenta la mejora de segmentación pública como una mejora ya medida en el teléfono o en el campus.

## Diagnóstico y arquitectura real

El runtime Android contiene un detector YOLO26m de 22 clases, entrada RGB `[1,3,640,640]` y salida `[1,300,6]`; un modelo independiente YOLO26m Depth con salida `[1,1,640,640]`; OCR ML Kit; seguimiento, reglas de alerta y síntesis de voz. El segmentador ADE150 y el especialista binario de tachos son experimentos diferentes: sus logits no cumplen el contrato de salida del detector.

Los tres problemas de mayor impacto fueron:

1. **Calentamiento inadecuado:** el ajuste anterior especificaba AdamW con `lr0=0.00001`, pero heredaba `warmup_bias_lr=0.1`. La curva real del entrenador arranca los sesgos a 10.000 veces la tasa nominal. Se corrigió explícitamente a cero y se ejecutó un ensayo controlado; esa corrección sola no recuperó calidad, por lo que no se atribuye toda la regresión a ella.
2. **Evaluación inconsistente y alcance de métricas:** el 51,45 % anterior era mIoU de personas, tachos, escaleras y puertas, no de las 150 clases. El predictor agrupaba los logits por máximo antes de interpolar, mientras el validador reconstruía las 150 clases antes de argmax. Esas operaciones no conmutan. El nuevo decoder reconstruye por bloques de 16 clases y después aplica argmax y el mapa de prioridades; conserva el recorrido anterior para reproducir resultados históricos.
3. **Datos limitados y particiones sesgadas:** se ajustaban 150 clases con una selección que retenía solo el 10 % de escenas sin prioridades. Además, usar el mismo hash para ese muestreo y para separar validación/prueba colocó todas las negativas seleccionadas en validación y ninguna en la prueba histórica. Se conservaron esos resultados; no se cambiaron sus imágenes para mejorar cifras.

También se encontró un redimensionado previo a la inferencia móvil que no coincidía con el muestreo de medio píxel de OpenCV ni con su redondeo de dimensiones. [Auditoría y evidencia de código](../reports/integral_optimization_20261118/audit_segmentation.md).

El histórico51,45→51,36 % de cuatro prioridades se reproduce con el evaluador anterior. Con la reconstrucción nativa consistente, esos mismos checkpoints dan51,39→51,24 % en cuatro prioridades y43,44→42,11 % en las150 clases. Las alternativas nuevas se comparan con esa referencia recalculada, sin sumar como ganancia un cambio de método.

## Calidad y procedencia de los datos

Se mantienen exclusivamente ADE20K original y LVIS original como fuentes de supervisión. No se entrenó con propuestas automáticas, correcciones del asistente, cajas convertidas a máscaras supuestamente precisas ni máscaras del campus pendientes de aprobación humana.

El replay ADE final tiene **20.119 fotografías de entrenamiento**, 577 de validación interna y 463 en la partición histórica de prueba. El benchmark externo de 580 fotografías permanece intacto. Se apartaron todos los miembros de los grupos similares que cruzaban particiones, 62 fotografías duplicadas con máscaras contradictorias, una copia redundante idéntica y 14 máscaras completamente desconocidas. Se reconstruyeron las máscaras y se comprobaron los píxeles RGB contra el ZIP original.

Otras 946 fotografías originales de validación sin etiqueta de tacho quedaron fuera del entrenamiento: 481 reservadas para calibración y **465 para auditar regiones negativas conocidas**, separadas por grupos y un hash con sal independiente. Las regiones sin anotación255 no prueban ausencia de tachos y se excluyen. La auditoría se abrió después de congelar la selección del filtro; las481 fotografías restantes no se utilizaron.

LVIS conserva su selección de 3.261 fotografías originales y 2.357 recortes exactos de entrenamiento. Los negativos exigen ausencia explícita y las positivas, anotación exhaustiva de `trash_can` original 23. Los recortes no son máscaras inventadas ni fotografías independientes.

Se investigaron las cuatro fuentes solicitadas. ADE aporta las máscaras necesarias; Mapillary tiene clases adecuadas, pero la descarga completa requiere acceso y la muestra oficial devolvió HTTP500; Open Images ofrece máscaras interactivas de Waste container, cuya procedencia y correspondencia no se incorporaron automáticamente bajo la política actual; TACO segmenta residuos, que no equivalen a tachos ni garantizan negativos de recipientes. [Fuentes, licencias, URLs y comprobaciones](../reports/integral_optimization_20261118/verified_sources.md).

No se encontró una exportación del campus con máscara manual y aprobación humana identificable admisible para estos experimentos. Se conservaron los archivos de revisión anteriores. No se inventaron resultados del campus.

## Comparación de segmentación

Las siguientes cifras usan las mismas 580 fotografías de validación, máscaras originales, píxeles desconocidos ignorados y reconstrucción nativa consistente. El mIoU150 promedia las 150 clases declaradas; el mIoU4 agrupa únicamente las cuatro prioridades. La latencia es la mediana en RTX4070 e incluye preparación, red y reconstrucción en este host, sin representar FPS Android. Los checkpoints originales oficiales son preentrenamientos descargados, no entrenamientos locales nuevos.

| Modelo o ensayo | mIoU150 % | mIoU4 % | GPU total ms | Checkpoint MB |
| --- | ---: | ---: | ---: | ---: |
{table}

![Comparación de validación](../reports/integral_optimization_20261118/comparison.png)

Los ensayos locales completados incluyen warmup corregido S, especialista de tachos con warmup corregido, replay S y replay L. La restauración de sesgos fue una ablación de pesos derivada del entrenamiento fallido; no se presenta como entrenamiento nuevo y se rechaza por su fuerte degradación. Todos los originales permanecen intactos. Los protocolos registran fuentes, semilla, tasas, optimizador, épocas, pérdidas y selección de checkpoints en validación.

La comparación S original frente a L original tiene intervalos bootstrap pareados del 95 % para la diferencia de mIoU: **+1,23 a +6,26 puntos** en las cuatro prioridades y **+3,43 a +6,38 puntos** en las 150 clases. La unidad es la fotografía completa y se usan 2.000 remuestreos. Son intervalos descriptivos de validación: los modelos se seleccionaron usando esa misma validación.

En la comparación S frente a X, esos intervalos son **+4,52 a +9,32 puntos** para las cuatro prioridades y **+4,86 a +7,70 puntos** para las150 clases. El análisis adicional de577 fotografías, excluyendo tres posibles solapamientos del preentrenamiento, conserva por separado el benchmark580 original. [Sensibilidad de solapamientos](../reports/integral_optimization_20261118/pretraining_overlap_sensitivity.json).

| Prioridad | IoU S % | IoU candidato % | Precisión candidato % | Recall candidato % |
| --- | ---: | ---: | ---: | ---: |
{priority}

| Clase de contexto o navegación | IoU S % | IoU candidato % |
| --- | ---: | ---: |
{navigation}

Las ganancias no son uniformes: `step` y `pole` deben seguir vigilándose. Ninguna máscara de suelo o camino demuestra por sí sola que una zona sea transitable. Se incluyen IoU, precisión, recall, F1, FP/FN, confusiones y calidad de bordes en los JSON por modelo. La tolerancia de bordes es de dos píxeles en la fotografía original; los contornos se extraen antes de aplicar la exclusión de desconocidos.

X mejora el mIoU de escaleras, pero su F1 de bordes en esa prioridad es26,01 %, frente a27,62 % de L640 y27,71 % de L768. El mayor promedio no demuestra mejores contornos en todos los casos.

Se consultaron alternativas [SegFormer ADE](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) y [DeepLabV3](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.segmentation.deeplabv3_resnet50.html). No se afirma haber entrenado DeepLabV3+ o nuevos SegFormer. Se priorizaron S/M/L con el mismo contrato ADE150, checkpoint original disponible y exportación verificable. [Modelos semánticos y contratos oficiales](https://docs.ultralytics.com/tasks/semantic).

## Tachos: precisión y cobertura

Se compararon el consenso congelado, el veto por píxel anterior, el especialista nuevo, 18 reglas por componentes completos para cada especialista y L con umbrales calibrados únicamente en validación. Los componentes se conservan completos o se eliminan; nunca agregan píxeles al consenso. Los objetivos humanos no proceden de ningún predictor.

| Alternativa | Precisión % | Recall % | IoU % | F1 % | FP píxeles | FN píxeles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{trash_table}

Esta tabla corresponde a la selección PyTorch. El ONNX real, comprobado después con el mismo umbral congelado sobre las mismas257 fotografías, obtiene **94,43 % de precisión y20,42 % de recall**, con187.428 píxelesTP y11.063FP. El acuerdo de la máscara con PyTorch es99,9999 %; no se recalibró el umbral. [Comprobación del ONNX calibrado](../reports/integral_optimization_20261118/calibrated_onnx_validation.json).

La selección registrada fue **{trash['selected_name']}**. Se exigió al menos la precisión de referencia y 90 %, mantener el 98 % del recall de referencia y no aumentar FP ni fotografías negativas con marcas. Las características de decisión se calcularon desde probabilidades float32; los mapas float16 guardados son solo auxiliares de visualización.

En las **regiones anotadas de las465 fotografías reservadas**, la referencia marcó {negative['baseline']['false_positive_pixels']} píxeles y el candidato {negative['candidate']['false_positive_pixels']}; las tasas de fotografías con al menos ocho píxeles marcados en esas regiones fueron {percent(negative['baseline']['negative_photo_positive_rate'])} % y {percent(negative['candidate']['negative_photo_positive_rate'])} %. No se reajustó el filtro tras esa prueba. Las zonas desconocidas se excluyen y no se asegura que la fotografía completa carezca de tachos. Esta auditoría no permite estimar recall positivo ni precisión global. La prueba LVIS281 ya vista permanece excluida de la nueva selección.

**Corrección de evaluación documentada:** el primer recuento de la auditoría incluía los píxeles255 como negativos. Se repitió el mismo modelo y umbral para excluirlos de ambos métodos, conservando el resultado anterior. La selección y el entrenamiento no cambiaron. [Registro de la corrección](../reports/integral_optimization_20261118/negative_audit_metric_erratum.json). La validación LVIS original ya era exhaustiva y sus cifras de precisión/recall no cambian.

[Resultados completos y alternativas](../reports/integral_optimization_20261118/trash_component_validation/comparison.json), [congelación](../reports/integral_optimization_20261118/trash_component_validation/frozen_selection.json), [auditoría de regiones conocidas](../reports/integral_optimization_20261118/trash_frozen_background_audit_ignore255/comparison.json).

## Vídeo y seguimiento

La asociación experimental por movimiento se comprobó con MOT17-05 y MOT17-09, usando las mismas detecciones públicas DPM en ambas variantes y trayectorias humanas como referencia. No son predicciones del detector de MagicVision ni una puntuación MOTChallenge oficial. No se emitieron cajas de objetos ausentes ni se añadieron detecciones.

| Secuencia | Muestreo | Cambios de ID anteriores | Con movimiento | Observaciones falsas antes / después |
| --- | --- | ---: | ---: | ---: |
{temporal}

El resultado temporal fue mixto según secuencia y frecuencia. La variante permanece **desactivada por defecto**. El contador de avisos reales de personas ya agrupa por dirección y no se confunde con un contador teórico de siete segundos por ID. No se alteraron voz, profundidad ni OCR para producir una mejora artificial de estabilidad.

## Detector real de la aplicación: comprobación separada

La segmentación anterior no es el detector que ejecuta el APK. Se evaluó también el ONNX real contra las cajas humanas originales de tachos de LVIS, con252 objetos en257 fotografías de validación. La tabla usa el mismo evaluador y umbral fijo0,30; AP50 y AP50–95 promedian la curva de puntuaciones, no solo ese umbral. Son métricas de una clase y no mAP de las22 clases completas.

| Detector | AP50 % | AP50–95 % | TP a0,30 | FP a0,30 | Precisión % | Recall % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{detector_table}

El ajuste quirúrgico se entrenó cuatro épocas con las mismas cajas humanas admisibles, supervisando únicamente `trash_can10`. Se preservaron bit a bit todos los parámetros y buffers salvo las12 filas permitidas de las seis convoluciones clasificadoras finales. La regresión de cajas, las otras21 clases y sus estadísticas BN quedaron congeladas. Tras el entrenamiento se reconstruyó el modelo desde el original y se copiaron solo esas filas, evitando deriva del promedio EMA.

Se comprobó además un cambio de compatibilidad: el checkpoint original fue exportado con Ultralytics8.4.56 y rama one2one, mientras la versión local8.4.159 podía cargar una propiedad end2end distinta. El experimento fija explícitamente la rama equivalente y verifica paridad con el ONNX original antes de entrenar. Las cajas y las21 puntuaciones no objetivo coinciden bit a bit antes de TopK en dos referencias; TopK puede cambiar la pertenencia de filas de baja puntuación.

**El detector nuevo no se promociona:** aunque AP mejora, aumenta los falsos positivos. Ningún punto de la grilla cumple simultáneamente precisión90 %, recall25 %, FP≤9 y tasa negativa≤2/81. También se probaron60 fusiones por veto semántico y195 controles con NMS limitado a tachos. La mejor fusión+NMS con precisión≥90 % obtiene52TP/5FP, precisión91,23 % y recall20,63 %; mantiene el rechazo al no alcanzar el objetivo de cobertura. No se redujo ese objetivo después de ver resultados. Se identificaron duplicados y errores de localización como limitaciones distintas. [Auditoría del entrenamiento](../reports/integral_optimization_20261118/detector_head_audit.md), [fusión y NMS](../reports/integral_optimization_20261118/detector_semantic_fusion_nms.md).

Se ejecutó el detector real en70 fotogramas públicos MOT, con ambos preprocesados completos de Dart. Con el mismo umbral0,30 para persona, el anterior produce223TP/12FP/415FN y el corregido220TP/11FP/418FN: precisión94,89→95,24 % y recall34,95→34,48 %. El cambio alinea el tensor con la referencia, pero este pequeño ensayo no demuestra mejora global de detección. Un YOLO26n COCO alternativo recupera más personas, pero eleva FP de11 a58 y tiene80 clases en lugar de22; tampoco se integra. Sus mediciones de red en el host fueron18,6ms frente a139,9ms del detector existente, sin representar rendimiento físico Android.

Las verificaciones de los grafos reales midieron unos151ms de red para detección y189ms para profundidad en CPU del host con4 hilos. Las instantáneas RSS fueron aproximadamente158MiB tras cargar detección y446MiB tras inferencia; el proceso con profundidad alcanzó alrededor de515MiB. Incluyen asignadores y bibliotecas, no son picos de memoria ni mediciones Android. La diferencia media del mapa de profundidad respecto al tensor OpenCV bajó de0,119 a0,016 en unidades crudas del modelo; no mide exactitud de distancia física. [Resultados y alcance](../reports/integral_optimization_20261118/android_actual_graph_host_comparison.json).

## ONNX, memoria y Android

La exportación FP32 a640 entrega logits `[1,150,80,80]`, opset17, con entrada RGB NCHW0–1 y letterbox640. A768 la salida es `[1,150,96,96]`. El checker ONNX y la comparación PyTorch/ORTCPU sobre cuatro fotografías pasaron. Se conserva el SHA del checkpoint y del ONNX, el contrato de clases y el mismo decoder nativo.

L FP32 ocupa66,88 MB; su red ORTCPU a640 midió aproximadamente294 ms con2 hilos y163 ms con4 hilos. A768 se midieron211 ms con4 hilos. X FP32 ocupa150,16 MB y midió567 ms con2 hilos y312 ms con4 hilos. Son mediciones del i9-14900K con carga concurrente del host, sin tiempos de preparación o decodificación. X eleva la calidad medida; L mantiene menor coste y el filtro calibrado. [Comparación de capacidad](../reports/integral_optimization_20261118/capacity_ceiling.md).

| Cuantización | MB | mIoU150 % | mIoU4 % | FP32 / INT8 CPU ms, misma prueba2hilos | Aprueba staging |
| --- | ---: | ---: | ---: | ---: | --- |
{qt}

La calibración INT8 usa exclusivamente 32 fotografías originales de entrenamiento. No se usa validación como calibración de cuantización. Un archivo más pequeño no implica menor latencia; se conservan los resultados rechazados como evidencia y no se copian a la app. [Exportación FP32](../models/integral_l_ade150/export_report.json).

En el preprocesado móvil, el error máximo frente a OpenCV en una fotografía original bajó de24/255 a1/255 y el medio de1,0086/255 a0,0846/255. En un benchmark de host con el mismo alcance completo, la mediana pasó de67,46 a62,92 ms; en1280×853 pasó de96,22 a89,20 ms; en un caso de ampliación pequeña pasó de25,92 a27,50 ms. Las pruebas alternaron las variantes tras calentamiento. No son latencias físicas Android.

El trabajador Android serial reutiliza 4.915.200 bytes de buffer directo de entrada en vez de reservarlos cada fotograma. La variante compilada conserva todos los hashes ONNX/TFLite anteriores, firma V2 con el mismo certificado, solo ARM64, versión1.1.4/código2006. Pasaron 176 pruebas Flutter, 1 omitida, {test_count} pruebas ML, análisis Flutter sin incidencias y compilación Kotlin/release. No había dispositivo ADB conectado.

**APK entregado:** [MagicVision1.1.4 PREPROCESADO](../../01_app_magicvision_final/MagicVision_1.1.4_PREPROCESADO.apk). SHA-256 `{apk['sha256']}`. El segmentador no se incorpora automáticamente: su contrato y su coste son diferentes del detector funcional, y no hay mediciones físicas del teléfono ni evaluación manual separada del campus.

## Análisis visual y reproducción

[ONNX X de mayor mIoU](../models/integral_x_ade150/semantic_fp32.onnx), [checkpoint oficial X](../models/semantic_preparation/yolo26x-sem-ade20k.pt), [ONNX L640 calibrado](../models/integral_l_ade150/semantic_fp32.onnx), [política de tachos](../models/integral_l_ade150/trash_pixel_policy.json), [ONNX L768](../models/integral_l_ade150_768/semantic_fp32.onnx), [checkpoint L entrenado localmente](../training/semantic_runs/integral_replay_l_v1/fit/weights/best.pt) y [su ONNX](../models/integral_l_replay_ade150/semantic_fp32.onnx). El detector ajustado también queda como artefacto de investigación rechazado, sin promoción al APK.

[Galería de12casos](../reports/integral_optimization_20261118/semantic_visuals/index.html): selección determinista por mejora IoU, FP restantes y FN restantes para cada prioridad. Incluye fallos del candidato, no solo ejemplos favorables. [Ejemplos de filtros de tachos](../reports/integral_optimization_20261118/trash_component_validation/visual_selection.json).

Desde `magicvision_ml_improvement`, usando el entorno existente:

```powershell
& ../.venv_depth_cu118/Scripts/python.exe scripts/integral_segmentation_audit.py
& ../.venv_depth_cu118/Scripts/python.exe scripts/integral_ade_replay.py --output datasets/verified_ade150_replay_v2 --check
& ../.venv_depth_cu118/Scripts/python.exe scripts/integral_run_cycle.py
& ../.venv_depth_cu118/Scripts/python.exe scripts/integral_training_cycle.py
& ../.venv_depth_cu118/Scripts/python.exe training/integral_train.py --data datasets/verified_ade150_replay_v2/dataset.yaml --output training/semantic_runs/reproduction_replay_s --epochs 6
& ../.venv_depth_cu118/Scripts/python.exe scripts/integral_export.py --weights models/semantic_preparation/yolo26l-sem-ade20k.pt --output models/reproduction_l_fp32
& ../.venv_depth_cu118/Scripts/python.exe scripts/integral_quantize.py --source models/integral_l_ade150/semantic_fp32.onnx --output models/reproduction_l_int8 --conv-only
& ../.venv_depth_cu118/Scripts/python.exe scripts/integral_predict_onnx.py --image RUTA_FOTO --output reports/inspeccion_nueva
```

Los directorios nuevos no se sobrescriben. El último comando genera predicciones marcadas `training_eligible:false`, nunca anotaciones humanas. Los registros y protocolos conservan los comandos exactos de cada ejecución; la suite de tachos y su auditoría exigen entradas congeladas. No se vuelve a abrir una prueba final para seleccionar umbrales.

[Resumen con hashes y tablas](../reports/integral_optimization_20261118/summary.json), [CSV de comparación](../reports/integral_optimization_20261118/comparison.csv).

## Decisión de integración

Se entrega la corrección de preparación de imagen y el buffer reutilizable en un APK candidato verificado en el host. El candidato semántico queda preparado para inspección y exportado con paridad, sin sustituir el detector22 ni certificar desempeño de movilidad. El detector ajustado y la fusión quedan rechazados para promoción. Las mejoras públicas de segmentación son medibles, pero la aceptación completa exige todavía evaluación positiva independiente del campus y rendimiento físico Android. El APK1.1.3 original permanece como respaldo; MagicVision sigue siendo un prototipo experimental de asistencia.
'''
    (ROOT/'docs/OPTIMIZACION_INTEGRAL_20261118.md').write_text(text,encoding='utf-8')
    print(json.dumps({'best':best['label'],'native150_miou':best['native150_miou'],'priority4_miou':best['priority4_miou'],
        'selected_trash':trash['selected_name'],'apk':apk['apk']},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
