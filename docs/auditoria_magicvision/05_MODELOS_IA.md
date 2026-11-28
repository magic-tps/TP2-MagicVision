# Modelos de inteligencia artificial

## 1. Inventario de modelos del flujo vigente

| Modelo/servicio | Propósito | Archivo/proveedor | Formato | Estado |
|---|---|---|---|---|
| YOLO26m Campus22 | Detección de 22 clases | `assets/models/best.onnx` | ONNX FP32, opset 17 | IMPLEMENTADO/ACTIVO |
| YOLO26m Depth | Profundidad monocular | `assets/models/yolo26m-depth.onnx` | ONNX FP32 | IMPLEMENTADO/ACTIVO CON DETECCIONES |
| ML Kit Text Recognition Latin | OCR | dependencia Android/Google ML Kit | Modelo administrado por plugin | IMPLEMENTADO; artefacto interno no inventariado |
| Motor STT del sistema | Voz a texto | `speech_to_text`/Android | Proveedor del dispositivo | IMPLEMENTADO; modelo/version exacta NO VERIFICADOS |
| Motor TTS del sistema | Síntesis | `flutter_tts`/Android | Proveedor del dispositivo | IMPLEMENTADO; no es modelo propio |
| LFM2-VL 1.6B | VLM histórico | `assets/mobilevlm/lfm2-vl-1.6b` | múltiples assets, ~2,12 GB | NO CONECTADO/NO EMPAQUETADO |

## 2. Detector YOLO26m Campus22

### Identidad y procedencia

| Propiedad | Valor verificado |
|---|---|
| Nombre de contrato | `YOLO26m` |
| Taxonomía | `magicvision-campus22-v1` |
| Archivo | `01_app_magicvision_final/app_flutter_magicvision/assets/models/best.onnx` |
| Tamaño | 81.731.115 bytes |
| SHA-256 ONNX | `4054bf1fce3b2c56c3f3600d619115353f3077f6a3b636e4cd1cb13f01f25ab1` |
| Checkpoint fuente | run `campus22_yolo26m_20260924T095615105578Z/weights/best.pt` |
| SHA-256 fuente | `d4ed426f5fd9f6e33556ace5378e9211871a5bad8e92d0606a136d72ca567f1a` |
| Entrenamiento/exportación | Ultralytics 8.4.56; export Torch 2.7.1+cu118 |
| Inferencia móvil | ONNX Runtime Android 1.23.2, CPUExecutionProvider |
| Precisión | FP32 |
| Optimización móvil | Sesión reutilizada y Depth omitido si no hay detecciones; sin cuantización |

La arquitectura se identifica por el metadato/configuración como **YOLO26m**. La auditoría no reconstruyó capa por capa el grafo ONNX ni debe inferir una variante diferente. El modelo fue entrenado en PyTorch/Ultralytics y exportado a ONNX.

### Entrada y preprocesamiento

- `images`: `[1,3,640,640]`, Float32, NCHW, RGB.
- JPEG decodificado; se rechazan dimensiones mayores a 1280 en el preprocesamiento local.
- Orientación EXIF “horneada” por Flutter.
- Letterbox con `auto=false`, `scale_up=true`, valor de padding 114 e interpolación bilinear con convención compatible OpenCV.
- Normalización únicamente por escala `1/255`; no hay resta de media/desviación.

Evidencia: `assets/models/model_config.json` y `lib/core/services/local_yolo_processing.dart`.

### Salida y posprocesamiento

- `output0`: `[1,300,6]`, Float32, formato `xyxy_conf_class` en píxeles letterbox.
- Se validan finitud, confianza, class ID y geometría.
- Umbral: `score > 0.30` (estricto).
- Máximo: 100 detecciones entregadas.
- Se revierte padding/gain y se normalizan coordenadas respecto de imagen original.
- Configura `iou_threshold=0.65`, pero el código Dart no lo consume.
- El contrato declara `end2end=true`, `nms_in_graph=false`, `requires_nms=false`. No se encontró NMS posterior. Esta combinación requiere documentar cómo la exportación evita duplicados; se clasifica como contrato ambiguo, no como falla demostrada.

### Clases ordenadas

| ID | Clase | Rol CERM principal |
|---:|---|---|
| 0 | person | alta |
| 1 | car | alta |
| 2 | motorcycle | alta |
| 3 | bus | alta |
| 4 | bicycle | alta |
| 5 | stairs | crítica |
| 6 | pothole | crítica |
| 7 | pole | media |
| 8 | traffic_sign | contextual |
| 9 | obstacle | crítica |
| 10 | trash_can | alta |
| 11 | ramp | crítica |
| 12 | curb_step | crítica |
| 13 | door | crítica |
| 14 | glass_door | crítica |
| 15 | chair | media |
| 16 | table_desk | media |
| 17 | backpack | media |
| 18 | construction_barrier | crítica |
| 19 | handrail | contextual |
| 20 | cone | alta |
| 21 | fire_extinguisher | contextual |

Fuente: `labels.txt`, `model_config.json` y `campus_contract.dart`. “Crítica/alta/media/contextual” es prioridad semántica, no el nivel final de riesgo: CERM lo ajusta por posición, área y rango.

### Métricas encontradas

El run Campus22 completó 98 épocas (early stopping antes de 100), 68.834,57 s (~19,12 h). Mejor época por mAP50-95: 78.

| Métrica agregada | Mejor época 78 |
|---|---:|
| Precisión | 0,57324 |
| Recall | 0,44303 |
| mAP50 | 0,45257 |
| mAP50-95 | 0,26854 |

Evidencia: `training/.../results.csv`, `training_summary.json`. Son métricas **documentadas**, no reproducidas durante esta auditoría. El conjunto incluye 23.228 imágenes con anotaciones heredadas y solo 998 con revisión humana explícita; por ello no se presentan como benchmark definitivo.

### Errores y limitaciones

- Contratos/hashes/shape se validan antes de crear sesión; un modelo corrupto falla cerrado.
- Resultados no finitos, clases fuera de rango y cajas inválidas se descartan/rechazan.
- Si el startup del modelo falla, la cámara puede seguir para OCR.
- No hay estimación de incertidumbre, calibración de confianza ni evaluación por iluminación/clima/dispositivo plenamente verificadas.
- Recall agregado moderado y cobertura no evaluable de `fire_extinguisher` impiden afirmar detección confiable de todos los peligros.

## 3. YOLO26m Depth

| Propiedad | Valor verificado |
|---|---|
| Archivo | `assets/models/yolo26m-depth.onnx` |
| Tamaño | 88.385.057 bytes |
| SHA-256 | `5f4b0db1f2770f57ed306f09c1f8f076098151239020be2692fc0045d139ebad` |
| Fuente SHA-256 | `c0ff310571f0f159436e95a2a4fa3f8c40e1fbf36fac66a211347bd189990165` |
| Entrada | `images [1,3,640,640]` |
| Salida | `output0 [1,1,640,640]` |
| Runtime/precisión | ORT 1.23.2, CPU, FP32 |
| Escala | `pretrained_metric_scale=true` |
| Unidades declaradas | `uncalibrated` |
| Calibración de cámara | `null` |
| Constantes registradas | `cal_a=1.0`, `cal_b=1.630859375` como calibración preentrenada, no de la cámara |

### Integración real

Ambos ONNX reciben el mismo tensor letterbox. El puente Kotlin ejecuta primero detección y omite Depth si no hay fila válida por encima del umbral. Con detecciones, serializa el mapa de 640² Float32. Dart recorta ROIs en el espacio letterbox para no usar padding como profundidad.

ROIs del contrato: default `[0.25,0.25,0.75,0.75]`, suelo `[0.25,0.65,0.75,0.95]`, escalera `[0.20,0.80,0.80,0.98]`, puerta `[0.30,0.35,0.70,0.85]`. Se muestrea el mapa, se filtra a `[0,02;150]`, se exige mínimo 8 píxeles y 50 % válido, se recorta p5–p95 y usa p25.

El DTO separa `distanceRawM`/`estimatedDistanceM` de `distanceM`. La app permite usar el valor como **estimación aproximada** para CERM y habla en términos aproximados; no existe una calibración geométrica por dispositivo. La evaluación métrica contra distancias ground truth **NO FUE ENCONTRADA**.

La redacción actual está en `distance_wording.dart`: «a unos 2 metros estimados» o «a menos de un metro estimado». Solo se aplica a una procedencia `estimated` admitida por `Detection.approximateDistanceM`; `uncalibrated` remoto no pasa automáticamente a metros. La UI indica «Distancias de Depth aproximadas, sin calibración». El resultado no se convierte a `distance_m` calibrado ni mejora su error por redondearlo.

### Métricas/validación

Se encontraron benchmarks diagnósticos en PC para una ruta legacy de 10 clases y seis imágenes (`reports/detection_depth_benchmark.json`), y artefactos móviles cortos. Ninguno mide error absoluto/relativo de profundidad contra ground truth; `metric_error` figura nulo. Por tanto, precisión de profundidad: **NO DISPONIBLE**.

## 4. OCR, STT y TTS

ML Kit recibe un archivo JPEG temporal y usa `TextRecognitionScript.latin`. No se encontró un modelo OCR propio, dataset OCR ni CER/WER. El motor puede administrar/descargar recursos según plataforma; el repositorio no permite certificar disponibilidad offline en todos los teléfonos.

STT configura locale español preferido, parciales, modo dictado y `onDevice=true` en modo local. Esa bandera expresa preferencia/solicitud; no prueba que todos los dispositivos tengan un reconocedor español offline. No hay WER. TTS selecciona voz española cuando está disponible; no hay MOS, inteligibilidad ni prueba de carga auditiva.

## 5. Modelos remotos/históricos

`backend/artifacts` conserva checkpoints detector/Depth y contenedores; `tools/local_inference/artifacts_legacy10` y `02_paper_metricas_modelo_final` corresponden a modelos anteriores. El paper histórico reporta P 0,68426, R 0,55655, mAP50 0,58750 y mAP50-95 0,35306 en época 50 para **10 clases**. No deben atribuirse al Campus22 desplegado.

Los archivos LFM2-VL están presentes, pero `pubspec.yaml` solo empaqueta logo y seis assets de `assets/models`; no hay código Cactus/LFM en el flujo actual. Estado: **NO ENCONTRADO EN EJECUCIÓN**.

## 6. Recursos y optimizaciones

- Dos ONNX FP32 suman 170.116.172 bytes de pesos.
- CPUExecutionProvider; GPU/NPU/NNAPI/CoreML no están configurados.
- Sesiones persistentes, ejecución secuencial y Depth condicional reducen overhead.
- No hay INT8/FP16 ni pruning. El usuario sí puede cambiar el modo de captura; la entrada de ambos modelos permanece fija en 640×640.
- La evidencia S25 debug muestra el detector en ~566–673 ms y Depth ~705–852 ms en una muestra histórica de 10 ciclos. No extrapolar a release, otros equipos o FPS estable.

## 7. Relación detector–Depth–CERM

La integración está demostrada en código: detector define cajas/clases; Depth estima valores dentro de ROI; tracker suaviza el rango; CERM combina clase, geometría, rango, confianza y acercamiento. Una salvaguarda impide que una estimación de profundidad lejana reduzca una evidencia visual clara de escalera u obstrucción central. La interacción es **reglada**, no un modelo multimodal entrenado conjuntamente.

`VisionAnalysisService` aplica las clases excluidas después de recibir detector+Depth y antes de CERM/seguimiento/UI/TTS. Esto no modifica taxonomía, pesos, umbral ni coste de las salidas neuronales ya calculadas. La captura directa experimental prepara el mismo tensor desde planos propios; su colorimetría y paridad frente a JPEG requieren evaluación por cámara. No se ejecutó un entrenamiento, exportación ni evaluación de IA para esta revisión documental.

