# Detector de cuatro clases: contrato y adaptación Android

Auditoría de lectura del 19/11/2026. No se modificó la app, sus modelos ni sus APK. No se ejecutó inferencia GPU ni se entrenó un detector durante esta auditoría.

## Contrato encontrado

La app original está en `../01_app_magicvision_final/app_flutter_magicvision`. Sus activos actuales declaran el checkpoint detector Campus22 `d4ed426f5fd9f6e33556ace5378e9211871a5bad8e92d0606a136d72ca567f1a` y ONNX `4054bf1fce3b2c56c3f3600d619115353f3077f6a3b636e4cd1cb13f01f25ab1`.

| Capa | Evidencia local | Implicación para el candidato |
| --- | --- | --- |
| Configuración Dart | `lib/core/config/local_model_config.dart:31`, `:50`–`:53` | Exige `num_classes=22`, las 22 etiquetas y taxonomía Campus22. Sustituir solo ONNX/labels por cuatro clases será rechazado. |
| Inicialización Kotlin | `android/app/src/main/kotlin/com/example/mi_app/LocalInferenceBridge.kt:98`, `:138`–`:142` | Exige 22 clases y comprueba que metadata `names` del grafo coincide con labels. El candidato necesita un contrato explícito de cuatro clases en ambas capas. |
| Tensor | `assets/models/model_config.json` | Entrada `images [1,3,640,640]`, RGB/255, letterbox114. Salida `output0 [1,300,6]`, `xyxy_conf_class`, end-to-end, sin NMS adicional. Ese tensor puede conservarse con un clasificador real de cuatro salidas. |
| Decodificador | `lib/core/services/local_yolo_processing.dart:128`, `:151`–`:155` | Valida el índice del modelo y lo usa directamente como `Detection.classId`. Sin remapeo, trash_can1 se interpretaría como car1. |
| Filtro de confianza | `lib/core/services/detection_policy.dart:88`–`:97` | Busca umbrales por `campusClassNames[detection.classId]`; necesita el ID canónico antes del filtro. La comparación es estricta `score > float32(threshold)`. |
| Filtro nativo de presencia | `LocalInferenceBridge.kt:244`–`:270` | Filtra `classId<22` antes de decidir ejecutar depth. En el candidato debe validar índices 0..3 del modelo; no contiene la decisión TTS. |
| Reglas y voz | `lib/core/config/campus_contract.dart`, `lib/core/services/walking_assist.dart`, `assistance_commands.dart` | Clases, prioridades, ROI, seguimiento y nombres españoles usan los IDs/nombres canónicos Campus22. |

## Adaptador mínimo propuesto

El candidato debe declarar **cuatro clases reales** en configuración, labels y metadata del grafo; la taxonomía canónica de comportamiento se mantiene como contrato separado. No se propone declarar falsamente un grafo de 22 clases.

| Índice del detector | Nombre del detector | ID canónico existente | Nombre español |
| ---: | --- | ---: | --- |
| 0 | person | 0 | Persona |
| 1 | trash_can | 10 | Tacho de basura |
| 2 | stairs | 5 | Escalera |
| 3 | door | 13 | Puerta |

`door` **no** se remapea a `glass_door14`. Los otros 18 IDs no pueden ser producidos por este modelo ni por el adaptador.

Cambios necesarios únicamente en una copia aislada de la app, después de verificar fuente/datos y tener el candidato entrenado:

1. Configuración versionada con `num_classes=4`, labels exactos `[person,trash_can,stairs,door]`, taxonomía del modelo de cuatro clases y `model_to_canonical_class_ids=[0,10,5,13]`. Mantener separado el contrato de reglas Campus22. Validar el mapeo exacto y sus etiquetas en Dart y Kotlin.
2. Conservar `images/output0`, forma, RGB, letterbox, coordenadas, dtype y ausencia de NMS. Verificar hash del nuevo ONNX y metadata con sus cuatro nombres. En Kotlin validar IDs del modelo 0..3 al decidir si hay detecciones para depth.
3. En Dart validar primero el índice del modelo 0..3, convertirlo al ID canónico y construir `Detection(classId: canonicalId, label: campusClassNames[canonicalId], ...)`. Así filtros, exclusiones, reglas, seguimiento, depth y TTS reciben el mismo significado canónico.
4. Vincular `confidence_policy.json` al SHA del nuevo checkpoint y declarar umbrales medidos en su validación de cajas. Los umbrales antiguos (`person .45`, `trash_can .75`, `stairs .55`, `door .30`) describen el modelo anterior y no prueban calibración del nuevo. Respetar el piso de decodificación `.30` mientras ese contrato no se cambie y evalúe explícitamente.
5. Mostrar como disponibles solamente los cuatro IDs canónicos en preferencias y comandos del candidato, para que la interfaz no sugiera detección de clases ausentes. El remapeo debe aplicarse antes de las preferencias guardadas y de la política de confianza.

Pruebas de integración necesarias: cuatro índices sintéticos producen exactamente IDs0/10/5/13 y sus nombres; índices inválidos no producen detecciones; door no produce glass_door; umbrales/exclusiones actúan sobre la clase correcta; cajas conservan desletterbox; no se añade NMS; readiness rechaza metadata y hashes incompatibles.

## Candidato APK separado

El proyecto original usa `applicationId="com.example.mi_app"` y etiqueta `MagicVision`. Un candidato independiente puede usar un sufijo de aplicación `.detector4candidate`, etiqueta `MagicVision 4 clases` y nombre/version de APK distintos en una copia de trabajo nueva. Mantener el namespace/Kotlin compatible y verificar la resolución de los componentes relativos del manifest. No instalar ni sobrescribir el paquete original como parte de construir el candidato. Registrar SHA de APK/modelos originales antes y después y guardar los APK por separado.

## Evaluador offline preparado

`evaluation/four_class_detector_eval.py` proporciona:

- `remap_model_class`: conversión exacta 0/1/2/3→0/10/5/13.
- `decode_end2end_detections`: salida end-to-end, límites float32 estrictos, reconstrucción a píxeles originales y sin NMS. El baseline22 conserva su TopK/límite global antes de proyectar a las cuatro clases.
- `validate_rows`: solo `split=val`, fuente original humana de cajas/polígonos, checksum de anotación y cobertura exhaustiva por clase. Rechaza componentes semánticos y GT automático.
- `evaluate_predictions`: TP/FP/FN, precisión, recall, F1 y AP101 por clase, con IoU50:95. Excluye las clases sin cobertura exhaustiva de una fotografía en lugar de convertirlas en negativos. La mAP de cuatro clases queda indefinida si faltan GT positivos para alguna clase.
- `compare_results`: exige las mismas fotografías, hashes, anotaciones, cobertura y umbrales para la comparación pareada.
- `predict_model`: runner opcional del tensor real `[B,300,6]`; no fue ejecutado durante esta auditoría.

Una fila de validación debe incluir `id,image,sha256,width,height,split,source,source_annotation_sha256,annotation_origin,exhaustive_classes,boxes`. Cada caja usa `class_id` del detector0..3 y `bbox_xyxy` en píxeles originales. Los orígenes admitidos son `public_original_human_bbox` y `public_original_human_polygon`. Una imagen LVIS verificada solo para trash_can no establece ausencia de person/stairs/door.

La evaluación usa matching greedy por IoU y AP101 documentada; no se presenta como evaluador oficial COCO ni se mezcla con IoU de píxeles de segmentación. La preparación de un dataset de cajas humanas de las cuatro clases y su auditoría de cobertura siguen siendo requisitos antes de entrenar o afirmar desempeño del detector.
