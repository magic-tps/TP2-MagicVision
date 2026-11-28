# MagicVision: inferencia YOLO26m Campus22 local en Android

Fecha: 2026-10-01. Plataforma objetivo: Samsung Galaxy S25 Ultra, Android ARM64.

**Actualización 02/10/2026:** LFM/Cactus se retiraron del código activo y de la APK. La detección local comienza automáticamente y la interfaz se reorganizó; se conserva el detector Campus22 y la integración Depth presente en el proyecto. La nueva APK debug está instalada: analyze limpio, 96 tests aprobados, uno omitido, inferencias reales consecutivas comprobadas. [Evidencia actual](MAGICVISION_AUTOMATIC_UI_VALIDATION.md). Las cifras, VLM conservado y pruebas offline descritas a continuación corresponden a la entrega histórica del 1 de octubre, no a esta APK.

## 1. Estado de la entrega

La implementacion local esta incorporada al proyecto existente y es el modo predeterminado. Por solicitud del usuario se selecciono el ultimo checkpoint entrenado disponible, `campus22_yolo26m_20260924T095615105578Z`, con 22 clases reales. Se reemplazaron los tres assets del modelo, se endurecieron las validaciones Dart/Kotlin para Campus22 completo y se actualizaron exportador, pruebas y documentacion. El ONNX FP32 fue exportado y ejecutado realmente en PC.

Actualizacion fisica del mismo dia: con autorizacion del usuario se prepararon Flutter, Dart, Java y Android SDK portables. El analizador paso sin observaciones, la suite Flutter obtuvo 87 aprobados y 1 omitido, la APK debug se compilo/instalo y el smoke test ONNX Android paso en un S25 Ultra sin Internet. La app normal registro dos capturas reales con CERM; el usuario confirmo escuchar el resultado offline. La migracion sigue sin validar calidad por clase, USB y toda la regresion funcional. Tener 22 salidas verificadas no significa haber demostrado precision suficiente de las 22 clases. Evidencia y comandos: [validacion S25](../validacion/MAGICVISION_S25_VALIDATION.md).

| Componente | Estado | Evidencia |
|---|---|---|
| Identificacion del checkpoint y clases | VERIFICADO | Lectura directa mediante PyTorch/Ultralytics |
| Integridad del best.pt original | VERIFICADO | SHA256 antes y despues identico |
| Exportacion YOLO26m ONNX FP32 | VERIFICADO | ONNX checker, tipos de tensores y grafo |
| Sesion ONNX Runtime en PC | VERIFICADO | CPUExecutionProvider, inferencias reales |
| Comparacion PyTorch vs ONNX | VERIFICADO | 40 imagenes, 89 detecciones equivalentes |
| Tests Python nuevos | VERIFICADO | 12 tests aprobados |
| Tests existentes del backend seleccionados | VERIFICADO | 31 tests aprobados |
| Servicio Dart, seleccion local y puente Kotlin | VERIFICADO POR COMPILACION Y SMOKE NATIVO | APK y prueba real Android aprobadas |
| Tests Flutter nuevos y existentes | VERIFICADO | 87 aprobados, 1 omitido; analyze sin observaciones |
| APK debug para Flutter ARM64 | GENERADA E INSTALADA | Build local/internal; adb install -r: Success |
| APK release | NO GENERADA | Requiere validacion ampliada y decision de distribucion |
| Inferencia real Android, camara interna y voz offline | VERIFICACION INICIAL APROBADA | Smoke nativo, dos capturas/CERM y voz confirmada por usuario |
| Latencia, memoria y bateria del telefono | OBSERVACIONES INICIALES, NO BENCHMARK | YOLO 717/763 ms, total 1963/2523 ms; PSS del proceso ~1981 MiB; bateria 35,1 C |
| CPU, consumo energetico y estabilidad sostenida | NO MEDIDOS CON PROTOCOLO | Requieren prueba controlada |

No se hizo despliegue AWS, reentrenamiento, cuantizacion, cambio a YOLO nano, uso de Hugging Face ni Firebase. No se publicaron artefactos ni se ejecuto una firma manual.

## 2. Proyecto y respaldo

App: `01_app_magicvision_final/app_flutter_magicvision/`.

Respaldo previo a los cambios: `respaldo_pre_local_onnx_20261001/`. Contiene `lib/main.dart`, `vision_analysis_service.dart`, `pubspec.yaml`, `MainActivity.kt`, `android/app/build.gradle.kts`, `README.md` y las etiquetas originales. Las copias existentes del modelo y el ONNX historico de `runs/` permanecen intactos.

Respaldo anterior a sustituir el modelo de 10 clases: `respaldo_pre_campus22_local_20261001/`. Conserva ONNX/config/labels anteriores, validadores, pruebas, puente Kotlin, README e informes. La carpeta de exportacion anterior se preservo como `tools/local_inference/artifacts_legacy10/`; `artifacts/` corresponde ahora exclusivamente al modelo Campus22. No se eliminaron ni se reemplazaron checkpoints originales.

Respaldo previo a preparar herramientas y probar el S25: `respaldo_pre_prueba_s25_20261001/`. Conserva propiedades Android, lockfile, archivos Dart/Kotlin relevantes, informes y la APK debug historica. Las herramientas portables y scripts de activacion estan en `.android_tools/`; no se modifico el PATH global de Windows.

La carpeta principal no es un repositorio Git. No se crearon commits ni se revirtieron cambios anteriores del usuario.

## 3. Arquitectura anterior

```mermaid
flowchart LR
  Camera[Camara interna o USB] --> Prepare[EXIF, resize y JPEG]
  Prepare --> AWS[AwsObjectDetectionService]
  AWS --> API[API Gateway y Lambda]
  API --> SM[SageMaker y YOLO26m best.pt]
  SM --> Response[DetectionResponse]
  Response --> Mapper[CermDetectionMapper]
  Mapper --> Risk[RiskAssessmentService y CampusRiskEngine]
  Risk --> Analysis[AnalysisResult]
  Analysis --> Voice[TTS y UI]
```

El backend, Lambda, SageMaker, scripts, contratos HTTP y `AwsObjectDetectionService` se conservaron para comparaciones. AWS debe seleccionarse expresamente. Su configuracion/checkpoint historico no se sustituyo ni se desplego: la seleccion Campus22 de esta entrega corresponde al flujo local predeterminado.

## 4. Arquitectura nueva

```mermaid
flowchart LR
  Camera[CameraSource: interna o USB] --> Prepare[EXIF, resize y JPEG existentes]
  Prepare --> Local[LocalObjectDetectionService]
  Local --> Tensor[Isolate: RGB, letterbox, NCHW FP32]
  Tensor --> Channel[MethodChannel local]
  Channel --> Native[Kotlin: ONNX Runtime CPU]
  Native --> ONNX[best.onnx incluido en assets]
  ONNX --> Decode[Isolate: xyxy, score y clase]
  Decode --> Response[DetectionResponse existente]
  Response --> Mapper[CermDetectionMapper existente]
  Mapper --> Risk[RiskAssessmentService y CERM existentes]
  Risk --> Analysis[AnalysisResult]
  Analysis --> Voice[TTS, UI e historial]
```

La interfaz `ObjectDetectionService` ya existia y se reutilizo. No se duplicaron `Detection`, `BoundingBox`, `DetectionResponse`, `DetectionResult` ni `AnalysisResult`. YOLO produce objetos y geometria; CERM sigue calculando riesgos fuera del modelo.

La factoria admite:

```text
INFERENCE_MODE=local   predeterminado
INFERENCE_MODE=aws     baseline remoto existente
```

No existe fallback automatico de local a AWS. En local, `API_BASE_URL` puede estar ausente y AWS puede estar apagado.

## 5. Modelo maestro seleccionado

Checkpoint maestro del flujo local, seleccionado explicitamente como el ultimo modelo de 22 clases:

```text
magicvision_ml_improvement/training/runs/
  campus22_yolo26m_20260924T095615105578Z/weights/best.pt
```

| Propiedad | Valor inspeccionado |
|---|---|
| Familia y escala | YOLO26m, tarea detect, escala m |
| Tamano original | 44.066.969 bytes, aproximadamente 42,026 MiB |
| Parametros del checkpoint | 21.806.812 |
| Fecha interna del checkpoint | 2026-09-24T19:48:28.101181 |
| Ultralytics registrado en checkpoint | 8.4.56 |
| Ultralytics usado para exportar y comparar | 8.4.56 |
| PyTorch ejecutado para exportar y comparar | 2.7.1+cu118, seleccion CPU |
| PyTorch usado durante el entrenamiento original | No consta en el checkpoint; no se infiere |
| Input de entrenamiento registrado | imgsz=640 |
| Cabeza seleccionada | YOLO26 end-to-end one-to-one |
| Numero real de clases | 22 |
| Taxonomia | magicvision-campus22-v1 |

SHA256 original antes y despues:

```text
d4ed426f5fd9f6e33556ace5378e9211871a5bad8e92d0606a136d72ca567f1a
```

El hash previo esta guardado en `tools/local_inference/checkpoint_before.json`. La exportacion lee una copia nueva en `tools/local_inference/artifacts/best.pt`; nunca guarda cambios sobre el original. El exportador rechaza un hash diferente y exige `--replace-assets` para sustituir deliberadamente el ONNX empaquetado. Primero exporta a staging, comprueba clases/grafo/equivalencia y solo publica el nuevo modelo si aprueba. No permite sobrescribir otra exportacion existente en staging.

### Clases reales

| ID | Etiqueta |
|---:|---|
| 0 | person |
| 1 | car |
| 2 | motorcycle |
| 3 | bus |
| 4 | bicycle |
| 5 | stairs |
| 6 | pothole |
| 7 | pole |
| 8 | traffic_sign |
| 9 | obstacle |
| 10 | trash_can |
| 11 | ramp |
| 12 | curb_step |
| 13 | door |
| 14 | glass_door |
| 15 | chair |
| 16 | table_desk |
| 17 | backpack |
| 18 | construction_barrier |
| 19 | handrail |
| 20 | cone |
| 21 | fire_extinguisher |

Las 22 etiquetas de `assets/models/labels.txt`, `model_config.json`, metadata del ONNX, checkpoint y `campusClassNames` de Flutter coinciden exactamente, en orden. Dart rechaza una taxonomia diferente, una lista parcial, un reordenamiento o un numero de clases distinto de 22. Kotlin exige tambien 22 y comprueba las etiquetas del grafo contra el paquete. No se falsifican IDs, no se inventan categorias y el nombre de ID 10 es el canonico `trash_can`.

Se encontraron otros checkpoints:

| Archivo bajo magicvision_ml_improvement/training/runs | Bytes | Clases | SHA256 |
|---|---:|---:|---|
| campus22_yolo26m_20260923T235733683355Z/weights/best.pt | 175.294.700 | 22 | 76daee575c8b4e7690a1af7156c65d3683a7fdcf599b8becf276f7381bf33b48 |
| campus22_yolo26m_20260924T095615105578Z/weights/best.pt | 44.066.969 | 22 | d4ed426f5fd9f6e33556ace5378e9211871a5bad8e92d0606a136d72ca567f1a |

El checkpoint del 24/09 es el seleccionado ahora. El del 23/09 permanece intacto y no se usa. El baseline historico de diez clases en `runs/detect/modelo_final_yolo26m_80e_640_b8/weights/best.pt` tambien permanece intacto, con SHA256 `704361e5746e23160b95976d342484d250a7931fabbbe798dd1d4e48d269367f`.

La existencia y clases del nuevo checkpoint estan verificadas. Su aprobacion como detector final para asistencia segura no se infiere de la exportacion. Las metricas internas historicas de ese checkpoint son precision 0.57324, recall 0.44303, mAP50 0.45257 y mAP50-95 0.26854; no se volvieron a evaluar en esta tarea ni representan resultados del telefono. No se trasladan las metricas del modelo de diez clases a Campus22.

## 6. ONNX creado y contrato comprobado

```text
assets/models/best.onnx
assets/models/labels.txt
assets/models/model_config.json
```

`source_checkpoint` en el JSON documenta la procedencia relativa a la app en el PC. Android no intenta abrir esa ruta ni necesita PyTorch o el `.pt`: ejecuta exclusivamente el ONNX incluido en assets.

| Propiedad | Resultado |
|---|---|
| Tamano ONNX | 81.731.115 bytes, aproximadamente 77,945 MiB |
| Precision de input/output y pesos de punto flotante | FP32 |
| Opset | 17 |
| Batch | 1, estatico |
| Nombre del input | images |
| Input | float32 [1,3,640,640], NCHW, RGB, valores 0..1 |
| Nombre del output | output0 |
| Output | float32 [1,300,6] |
| Cada fila de salida | x1, y1, x2, y2, confidence, class_id |
| Coordenadas de salida | Pixeles de la imagen letterbox 640x640 |
| Operador NonMaxSuppression en el grafo | Ausente |
| NMS externo necesario | No, esta exportacion usa cabeza end-to-end |
| Umbral de confianza | Mayor que 0,30, comparado en float32 |
| Maximo de detecciones entregadas | 100 |

SHA256 ONNX:

```text
4054bf1fce3b2c56c3f3600d619115353f3077f6a3b636e4cd1cb13f01f25ab1
```

Parametros de exportacion: `format=onnx`, `imgsz=640`, `batch=1`, `half=False`, `int8=False`, `dynamic=False`, `simplify=False`, `opset=17`, `nms=False`, `end2end=True`, `device=cpu`.

Ultralytics aplica su fusion habitual de capas para inferencia y elimina ramas que no se usan en la cabeza seleccionada: el grafo exportado registra 20.366.414 parametros fusionados. Esto no es reentrenamiento ni sustitucion por un modelo menor. El archivo maestro mantiene su arquitectura y pesos originales; la equivalencia funcional del artefacto derivado fue comparada en PC.

Se verifico que no hay pesos FP16/INT8 ni operadores de cuantizacion. El crecimiento frente al `.pt` proviene, entre otros factores, de almacenar el artefacto de inferencia en FP32.

## 7. Runtime Android e inicializacion

Dependencia Maven fijada:

```kotlin
implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2")
```

Se eligio el binding oficial Java/Kotlin mediante MethodChannel porque el proyecto ya tiene puentes nativos y permite controlar de forma directa el ciclo de vida, los tensores y los providers. No se agrega un plugin Flutter de ONNX mantenido por terceros. ONNX Runtime permanece como runtime solicitado.

`LocalInferenceBridge` es propietario de una sesion. Al inicializar:

1. Lee la configuracion y valida version, Campus22/22 clases, nombres y dimensiones.
2. Copia el asset mediante streams a `filesDir/onnx_models/<sha256>.onnx` si falta o su cache es invalida.
3. Verifica tamano y SHA256 antes de publicar la copia temporal.
4. Crea la sesion CPU con cuatro hilos intra-op, un hilo inter-op y ejecucion secuencial.
5. Comprueba input/output reales y las etiquetas de metadata del grafo contra `labels.txt`.
6. Ejecuta warmup con tensor valido.
7. Devuelve informacion de readiness a Dart.

Las capturas siguientes reutilizan esa sesion. El modelo no se copia por imagen; la cache se comprueba durante la inicializacion de la sesion. `ensureReady()` comparte la misma Future mientras carga. Al cerrar se encola la liberacion despues de cualquier inferencia activa. Tensores y resultados nativos usan `use` para liberar recursos por ejecucion.

La camara se inicializa aunque el modelo falle, para conservar consumidores como OCR. El fallo YOLO se comunica como error de inferencia local.

Solo se activa CPU. Se consulta la lista de providers compilados en el runtime, pero esa lista no demuestra compatibilidad del modelo con el S25. No se activaron NNAPI, XNNPACK, QNN ni GPU.

## 8. Preprocesamiento

Se conserva `InferenceImageProcessor`: EXIF, orientacion, resize con aspect ratio hasta 640x640, JPEG calidad 80 y retirada de metadata privada. Los dos origenes de camara siguen usando la misma ruta.

`prepareLocalTensor`, en isolate:

1. Decodifica la captura orientada en RGB.
2. Obtiene el input del contrato validado, no de una suposicion sobre otros YOLO.
3. Aplica letterbox fijo: `auto=False`, `scale_up=True`, centrado y padding RGB 114.
4. Usa geometria bilineal de medio pixel y pesos enteros para conservar pixeles uint8 antes de normalizar.
5. Construye NCHW FP32 RGB dividido entre 255.
6. Serializa float32 little-endian en bytes para el MethodChannel.

Kotlin valida cantidad y valores finitos 0..1 y los carga en un FloatBuffer de orden nativo. El tensor 640x640 requiere 4.915.200 bytes; el baseline usa copias por el canal. No se hicieron optimizaciones de memoria o aceleracion prematuras.

**Limite de la verificacion:** PyTorch vs ONNX en PC usa exactamente el LetterBox de Ultralytics/OpenCV. El preprocesador Dart ya se ejecuto en tests Flutter, smoke Android y capturas reales. Los tests de geometria, canales, padding, orientacion y normalizacion aprobaron. Su interpolacion uint8 y la decodificacion JPEG aun deben compararse contra la referencia antes de declarar paridad completa del flujo movil; no se afirma equivalencia bit a bit de los codecs.

Ademas, la comparacion PC fija `rect=False`. El backend AWS puede preparar una entrada rectangular con el predictor original. El artefacto movil usa 640x640 fijo; una diferencia de resize puede cambiar detecciones aunque los pesos sean equivalentes. La comparacion realizada aisla el efecto de exportar, no demuestra identidad de todo el servicio remoto.

## 9. Postprocesamiento y CERM

`decodeLocalDetections` acepta solo la salida inspeccionada [1,300,6]. Valida tamano, filtra NaN/Inf, IDs fraccionarios o fuera de rango, scores invalidos y cajas sin area. Retira padding, divide por el gain y normaliza en las dimensiones de la captura preparada. Recorta al intervalo 0..1, ordena por confianza y limita a 100 detecciones.

No multiplica por un objectness inexistente, no aplica sigmoid de nuevo y no agrega NMS a la cabeza one-to-one. Los tests especifican que las detecciones superpuestas deben conservarse. Si se exporta otra cabeza o layout, el contrato actual lo rechaza; no intenta adivinarlo.

El flujo posterior permanece:

```text
DetectionResponse -> CermDetectionMapper -> DetectionResult
-> RiskAssessmentService -> CampusRiskEngine/CERM -> AnalysisResult -> TTS
```

No se modificaron prioridades, reglas de geometria, regiones, confianza, distancias opcionales, tracking o mensajes de riesgo de CERM. `AnalysisResult.source` identifica ahora `local_onnx` en local. No se calcula profundidad ni se inventan metros: la distancia sigue siendo opcional y esta primera version solo exporta el detector.

## 10. Captura, concurrencia y cancelacion

Se mantienen `CameraSource`, `InternalCameraSource`, `UsbCameraSource` y `UsbCameraBridge`. La camara predeterminada existente sigue siendo USB; para la interna se usa `CAMERA_SOURCE=internal`.

La captura es bajo demanda. No se introdujo streaming 30 FPS. El walking assist existente conserva su control explicito.

Tres mecanismos protegen la entrega:

- `VisionAnalysisService`: `isInferenceRunning`, request ID, generaciones y caducidad de captura.
- `LocalObjectDetectionService`: gate de inferencia y generacion de cancelacion.
- Kotlin: worker unico y gate atomico para inicializacion/inferencia.

El modo local usa `processing` y omite `uploading`. Se mantienen los demas estados existentes. Cancelar invalida la respuesta y evita actualizar UI/TTS con resultados anteriores. El gate no se libera hasta que termine la llamada o isolate activo; no se inicia otra inferencia encima de una cancelada.

Cancelar no aborta por fuerza un kernel CPU ya iniciado: esa computacion puede terminar en segundo plano, pero su resultado se descarta. La sesion se cierra solo despues de `run`, para evitar corrupcion.

## 11. Mediciones y logs

El logger existente escribe en almacenamiento privado, `experiments/inference.jsonl`. Se agregaron:

| Campo | Alcance |
|---|---|
| capture_ms | captura de CameraSource |
| image_preparation_ms | orientacion, resize y JPEG existentes |
| preprocess_ms | image_preparation_ms mas preparacion del tensor local |
| inference_ms | llamada nativa ONNX session.run |
| postprocess_ms | lectura/filtrado de detecciones en isolate |
| channel_roundtrip_ms | ida y vuelta al puente, incluyendo copias y computacion nativa |
| cerm_ms | mapper y evaluacion CERM |
| total_ms | flujo medido por Vision, incluyendo readiness y archivado previo al log |
| detector_total_ms | tiempo medido por el servicio local |
| image_width/image_height | captura preparada, referencia de cajas |
| model_input_width/model_input_height | input ONNX, 640x640 |
| detections_count | objetos entregados |
| model_name/runtime/runtime_version/execution_provider | identificacion de ejecucion |
| onnx_sha256/model_version | ONNX y checkpoint original |

Las mediciones no son fases disjuntas que deban sumar exactamente `total_ms`: hay overhead del canal, scheduling, persistencia e inicializacion. En local, `network_latency_ms` y `cloud_inference_ms` quedan null. En errores las fases no ejecutadas permanecen sin medicion. No se reportaron FPS.

## 12. Privacidad y funciones existentes

El servicio local y el puente Kotlin no hacen HTTP, no suben imagenes y no llaman API Gateway. Se desactiva telemetria de ONNX Runtime. Modelo, imagenes y logs del nuevo flujo permanecen en el telefono.

Tambien se evita configurar el endpoint VLM remoto en modo local, aunque haya un dart-define antiguo. La accion de preparar VLM en local exige archivos incluidos o ya presentes; no inicia una descarga si faltan. Se conserva el VLM empaquetado existente.

En modo local STT pide `onDevice=true` y TTS evita seleccionar voces marcadas como `network_required=true`. El usuario confirmo escuchar el resultado de la app normal en modo avion y sin Wi-Fi. STT offline sigue pendiente de prueba explicita y depende del reconocedor/idioma instalado. No se agrego un motor STT nuevo ni se afirma haber verificado todos los servicios de voz.

OCR, contactos, SOS, GPS, historial y USB conservan su implementacion. SOS/WhatsApp, llamadas, geocoding y navegacion externa pueden necesitar red o servicio celular para su funcion propia; la independencia de red comprobada en PC y en el flujo inicial camara/YOLO/CERM/TTS del S25 no acredita esas acciones externas. El permiso INTERNET sigue presente porque se conserva AWS y otras funciones.

## 13. Validacion PyTorch vs ONNX

Reporte detallado: [PYTORCH_VS_ONNX_VALIDATION.md](01_app_magicvision_final/app_flutter_magicvision/PYTORCH_VS_ONNX_VALIDATION.md).

Datos reproducibles: `tools/local_inference/artifacts/validation.json`, con imagen, hash, cajas, clases, scores y emparejamientos por IoU.

| Medida | Resultado real PC |
|---|---:|
| Imagenes comparadas | 40 |
| Detecciones emparejadas | 89 |
| Diferencias de cantidad/clase por imagen | 0 |
| IoU minimo | 0,9999953508 |
| Delta confianza maximo | 0,0000107586 |
| Delta coordenada maximo | 0,00048828125 pixeles |
| IDs detectados en esta muestra | 0,1,2,4,5,6,7,8,9,10,12,13,14,15,16,17,18,19,20 |

Dataset: `magicvision_ml_improvement/datasets/campus22_full_existing_v1/data.yaml`, split `test`. El contrato YAML de clases se compara con el checkpoint. Se priorizan los dos ejemplos con mayor caja anotada por clase antes de completar 40 imagenes, sin modificar anotaciones. El split contiene 2.418 imagenes y anotaciones de 21 clases.

La muestra incluye ejemplos anotados para los IDs 0..20. Se obtuvieron detecciones equivalentes para 19 clases; `bus` y `ramp` no produjeron detecciones sobre el umbral en esta muestra. `fire_extinguisher` tiene ID 21 real en el modelo y el split train contiene 223 imagenes con 306 anotaciones de esa clase, pero no tiene anotaciones disponibles en test ni val. Su lectura/propagacion se cubre con pruebas sinteticas; eso no demuestra que el detector reconozca extintores con calidad suficiente.

La tabla completa de cobertura por clase esta en el reporte de equivalencia y `validation.json`. Sus conteos comparan predicciones PyTorch/ONNX entre si, no aciertos contra ground truth: pueden incluir errores del detector que ambos runtimes conservan. Los resultados no reemplazan una evaluacion de precision/recall sobre el dataset completo ni una prueba de campo. La imagen del fixture produce `door` con score aproximado 0,302; verifica decoding, no calidad de esa prediccion.

## 14. Pruebas ejecutadas y pendientes

Ejecutado realmente con Python 3.11.16, PyTorch 2.7.1+cu118, Ultralytics 8.4.56, ONNX 1.19.1 y ONNX Runtime 1.23.2:

```powershell
# Desde la raiz Tesis; paquetes de exportacion aislados, sin alterar los entornos anteriores.
$env:PYTHONPATH = (Join-Path (Get-Location) '.local_onnx_packages')
& '.venv_depth_cu118/Scripts/python.exe' '01_app_magicvision_final/app_flutter_magicvision/tools/local_inference/export_validate.py' --validate-only --images 40
& '.venv_depth_cu118/Scripts/python.exe' '01_app_magicvision_final/app_flutter_magicvision/tools/local_inference/test_local_model.py'
& '.venv_depth_cu118/Scripts/python.exe' -m pytest '01_app_magicvision_final/app_flutter_magicvision/backend/test_api.py' '01_app_magicvision_final/app_flutter_magicvision/backend/test_async_api.py' '01_app_magicvision_final/app_flutter_magicvision/backend/test_improvement.py' -q
```

Exportacion realmente ejecutada en esta actualizacion con `--replace-assets --images 40`, despues de respaldar y conservar staging historico. Resultados: validacion aprobada; 12 tests nuevos aprobados; 31 tests backend aprobados. Estos ultimos emitieron dos deprecaciones existentes de Starlette/httpx/anyio, sin fallos. No realizan un despliegue ni prueban la nube. El comando `--validate-only` reproduce la comparacion usando el artefacto empaquetado sin reexportar pesos.

Los 12 tests Python cubren existencia/hash/sesion real; checkpoint Campus22 y metadata/contrato Flutter completo; grafo FP32 sin cuantizacion/NMS; preprocessing NCHW/RGB/normalizacion; EXIF; salida/cajas/padding; solapamientos sin NMS; propagacion sintetica de todos los IDs 0..21; rechazo de IDs/dimensiones invalidos; archivos ausentes/corruptos y tensor incompatible; inferencia/fixture real y cobertura de 40 imagenes; integridad del checkpoint historico de diez clases.

`test/local_inference_test.dart` agrega pruebas de config/labels completas, rechazo de paquetes parciales/reordenados, EXIF, canales, cajas normalizadas, NaN/Inf, errores, reutilizacion, cancelacion, bloqueo de HTTP, mapper/CERM y logging. Hay una prueba sintetica de los 22 IDs a traves de DTO/mapper/CERM/AnalysisResult. El MethodChannel esta simulado en esas pruebas: no representan una inferencia Android real. Un fixture adicional procede de la inferencia ONNX real del PC con ID 13, mas alla del rango del modelo anterior. Estos tests Dart aprobaron dentro de la suite de 87 tests; se omitio una integracion HTTP opt-in por no configurar su servidor.

`integration_test/local_onnx_android_test.dart` agrega un smoke test de las 22 etiquetas, sesion y dos inferencias reales en Android con imagen sintetica vacia. Se ejecuto en Samsung SM-S938U1, Android 16/API 36/arm64-v8a, en modo avion y sin Wi-Fi: 1 test aprobado. Valida carga/ejecucion y paso a CERM, no sensibilidad a objetos reales ni ausencia de trafico de todas las funciones del telefono.

Intentos iniciales reales, anteriores a preparar las herramientas (evidencia historica):

| Comando | Resultado |
|---|---|
| flutter analyze | Exit 1: comando flutter no reconocido |
| flutter test | Exit 1: comando flutter no reconocido |
| flutter build apk --debug --target-platform android-arm64 | Exit 1: comando flutter no reconocido |
| android/gradlew.bat --version | Exit 1: JAVA_HOME no configurado y java ausente del PATH |

Las rutas heredadas de `android/local.properties` apuntaban a `C:\\flutter` y un SDK bajo `C:\\Users\\magic\\...`, inexistentes aqui. Se respaldaron y reemplazaron por rutas reales de `.android_tools/` despues de instalar Flutter 3.35.3/Dart 3.9.2, Temurin JDK 21.0.12.1+1 y SDK/NDK Android con licencias autorizadas. No se descargaron modelos. Los paquetes Python de conversion siguen aislados en `.local_onnx_packages`; la app no los descarga ni los necesita.

Resultados posteriores realmente ejecutados:

| Comando/accion | Resultado |
|---|---|
| flutter pub get | Dependencias resueltas y lockfile regenerado |
| flutter analyze | No issues found |
| flutter test --reporter expanded | 87 aprobados, 1 omitido |
| flutter build apk --debug --target-platform android-arm64 --dart-define=INFERENCE_MODE=local --dart-define=CAMERA_SOURCE=internal --no-pub | Build aprobado, 766,8 s primera ejecucion |
| adb install -r APK normal conservada | Success |
| flutter test integration_test/local_onnx_android_test.dart -d dispositivo --dart-define=INFERENCE_MODE=local --dart-define=CAMERA_SOURCE=internal --no-pub --reporter expanded | 1 aprobado en el telefono offline |
| App normal, camara/CERM y TTS | Dos success en JSONL; voz confirmada por usuario |

La APK normal conservada esta en `.android_tools/test_artifacts/magicvision_campus22_local_debug_arm64.apk`: 1.745.015.553 bytes, SHA256 `f600e6dcf5fe0d069cf369b0c0f9245b01194c6f2cf8fb8f6f5ee3d5031017b9`. El ONNX descomprimido dentro de la APK tiene el hash correcto y su config contiene las 22 clases. El AAR ORT tambien empaqueta otras ABIs; no se afirma que todos los archivos nativos sean exclusivamente ARM64. El APK grande conserva el VLM previo. Despues del test se reinstalo/abrio esta APK normal, no la APK del runner.

Dos capturas de camara interna registraron inferencia CPU de 763,068281 y 717,291510 ms, total de 2522,615 y 1962,535 ms y 3/2 detecciones etiquetadas `person`, sin evaluar acierto. Una observacion del proceso completo dio PSS ~1981,4 MiB; la bateria reporto 35,1 C, 31 % y carga USB activa. No son un benchmark controlado, pico de RAM ni estimacion de consumo de YOLO aislado. Detalle por fase y limites: [validacion S25](MAGICVISION_S25_VALIDATION.md).

## 15. Archivos cambiados y nuevos

Rutas siguientes relativas a la app:

| Archivo modificado | Cambio |
|---|---|
| lib/core/services/vision_analysis_service.dart | factoria local, readiness, fuente CERM y tiempos |
| lib/main.dart | bloqueo de endpoint/descarga VLM en local, STT on-device, preferencia TTS offline |
| pubspec.yaml | tres assets de modelo y integration_test del SDK |
| android/app/build.gradle.kts | dependencia ONNX Runtime Android fijada |
| android/app/src/main/kotlin/com/example/mi_app/MainActivity.kt | registrar y liberar puente ONNX |
| README.md | modo local, baseline AWS explicito y estado de verificacion |
| assets/models/labels.txt | las 22 etiquetas del checkpoint, reemplazo respaldado |

| Archivo nuevo | Responsabilidad |
|---|---|
| assets/models/best.onnx | modelo derivado FP32 |
| assets/models/model_config.json | contrato real y hashes |
| lib/core/config/local_model_config.dart | rechazo de metadata/labels/tensores incompatibles |
| lib/core/services/local_yolo_processing.dart | tensor RGB letterbox y decoding exacto del layout |
| lib/core/services/local_object_detection_service.dart | detector compatible con la interfaz existente |
| lib/core/services/object_detection_factory.dart | seleccionar local/aws, local predeterminado |
| android/app/src/main/kotlin/com/example/mi_app/LocalInferenceBridge.kt | cache, sesion, warmup e inferencia CPU |
| test/local_inference_test.dart | tests unitarios e integracion Dart simulada |
| integration_test/local_onnx_android_test.dart | smoke real Android ejecutado y aprobado |
| tools/local_inference/checkpoint_before.json | identidad del original antes de exportar |
| tools/local_inference/requirements.txt | versiones de conversion/validacion |
| tools/local_inference/export_validate.py | exportacion desde copia y reporte de equivalencia |
| tools/local_inference/test_local_model.py | pruebas reales del modelo/runtime en PC |
| tools/local_inference/artifacts/ | copia de exportacion, JSON y fixtures de prueba |
| PYTORCH_VS_ONNX_VALIDATION.md | resultados reales por imagen |
| MAGICVISION_LOCAL_INFERENCE_REPORT.md | enlace al presente informe de la raiz |

Los tres assets `best.onnx`, `labels.txt` y `model_config.json` se actualizaron juntos para el ultimo Campus22. Se modificaron tambien config Dart, puente Kotlin, manifest del checkpoint, exportador, pruebas Python/Dart/Android, README y reportes. Las etiquetas anteriores quedaron respaldadas. El ONNX historico `runs/.../weights/best.onnx` no se sobrescribio. `pubspec.lock` ya se regenero mediante `flutter pub get`. Los paquetes Python de soporte estan aislados fuera de la app en `.local_onnx_packages/`.

Durante el build se corrigieron cuatro observaciones del analizador sin cambiar comportamiento: dos imports redundantes de typed_data (servicio y smoke test), llaves en un guard de postprocesamiento y un cast innecesario en readiness de Vision. Tambien se actualizaron propiedades Android y archivos generados de plugins. Archivos nuevos de soporte: `.android_tools/install_build_tools.ps1`, `use_build_tools.ps1`, `README.md`, `.ignore` y el informe raiz `MAGICVISION_S25_VALIDATION.md`.

El [informe total del proyecto](INFORME_TOTAL_PROYECTO_MAGICVISION.md) tambien se actualizo para separar el flujo local Campus22 de la infraestructura historica, reflejar escalabilidad local y enlazar esta evidencia. El informe previo de la app del 22/09 permanece historico y tiene aviso del cambio posterior.

## 16. Pasos de compilacion y prueba en S25 Ultra

Los pasos de herramientas, tests, debug, instalacion y smoke nativo ya se ejecutaron. Lo siguiente permite reproducirlos y ampliar pruebas de campo.

1. En este equipo activar `.android_tools/use_build_tools.ps1`. En otro equipo configurar Flutter compatible con Dart >=3.9.2, JDK y Android SDK/NDK y actualizar propiedades con rutas reales.
2. Desde la app ejecutar las verificaciones siguientes. No asumir que la compilacion pasa sin resolver los errores que efectivamente aparezcan.

```powershell
. '..\..\.android_tools\use_build_tools.ps1'
flutter pub get
flutter analyze
flutter test
flutter build apk --debug --target-platform android-arm64 --dart-define=INFERENCE_MODE=local --dart-define=CAMERA_SOURCE=internal
```

3. Conectar el S25 por USB, habilitar depuracion y comprobar `adb devices`. Instalar la APK debug que se genere en `build/app/outputs/flutter-apk/app-debug.apk`.
4. Activar modo avion y desactivar expresamente Wi-Fi/datos. No definir API_BASE_URL. Abrir MagicVision, completar permisos y esperar readiness.
5. Solicitar capturas individuales de persona, escalera, obstaculo, carro, poste, tacho (`trash_can`) y puerta (`door`), ahora todas presentes en el checkpoint. Ampliar a puerta de vidrio, rampa, desnivel, silla, mesa, mochila, barrera, pasamanos, cono, moto, bici, bus y senal. Variar distancia, orientacion y luz; registrar aciertos, omisiones y falsas alarmas. Incluir extintor como prueba pendiente de calidad sin evidencia de anotaciones test/val. No asumir que una clase presente se detecta de forma fiable.
6. Probar USB/Arducam con el modo de camara predeterminado. Comprobar captura, EXIF, overlay, cancelacion, desconexion y reconexion sin resultados anteriores.
7. Comprobar CERM y TTS, STT con idioma offline instalado, OCR, historial, contactos y ubicacion. Distinguir las acciones SOS o geocoding que necesiten conectividad propia.
8. Reproducir el smoke test Android ya aprobado y comparar la imagen de validacion/tensor con la referencia PC antes de afirmar paridad movil. Guardar la APK normal antes del comando y restaurarla despues: el runner reemplaza la salida app-debug.apk.

```powershell
flutter test integration_test/local_onnx_android_test.dart -d <DEVICE_ID> --dart-define=INFERENCE_MODE=local --dart-define=CAMERA_SOURCE=internal --no-pub --reporter expanded
```

9. Ampliar las observaciones iniciales de latencia/memoria/bateria a pruebas repetidas controladas. Usar logs y `adb shell dumpsys meminfo com.example.mi_app`; registrar CPU, condiciones, tiempo, numero de capturas, energia aproximada y errores. La carga USB debe considerarse al evaluar bateria; no hay aun benchmark sostenido.
10. Solo cuando debug, tests y prueba de dispositivo esten aprobados, evaluar un build release ARM64. No se ejecuto release ahora. El proyecto existente tiene una signingConfig debug tambien en release; revisar ese comportamiento antes de cualquier build si se exige un artefacto sin firma. No publicar ni configurar credenciales de firma de distribucion.

## 17. Limitaciones y siguiente trabajo necesario

- Dart/Kotlin, analyze, suite Flutter, APK y smoke Android ya aprobaron; falta ampliar la regresion fisica a USB, STT y funciones existentes.
- Falta validar el preprocessing Dart completo contra Ultralytics, incluyendo JPEG y resampling; la equivalencia de ONNX demostrada se limita al PC.
- La compatibilidad nativa ARM64 se verifico en este S25 Android 16 con paginas de 4096 bytes; no cubre otros dispositivos ni paginas de 16 KiB.
- El VLM ya empaquetado tiene 694 archivos y 2.122.555.588 bytes. Su tamano puede complicar empaquetado, instalacion y RAM junto con YOLO; no se elimino porque es funcionalidad existente.
- Inferencia CPU FP32, copias del tensor e isolates requieren un benchmark antes de optimizar. Las dos latencias reales y la observacion de memoria/bateria estan documentadas sin afirmar FPS, picos ni consumo energetico.
- La caducidad existente es 15 segundos; si la baseline excede ese tiempo, se descartara la captura. Ajustar solo con mediciones y criterio de seguridad.
- El modelo actual incluye las 22 categorias, pero la paridad no demuestra calidad de reconocimiento ni seguridad. Faltan evaluacion por clase y escenas reales, en especial bus/ramp y fire_extinguisher sin ejemplos test/val. La liberacion de datos con revision humana completa no se presume de tener un checkpoint.
- No se exporto modelo de profundidad. El flujo local entrega cajas y confianza, no metros ni tracking nuevo.
- Los providers enumerados por ORT son capacidades compiladas. NNAPI/GPU/QNN necesitan comprobar soporte del modelo y dispositivo; QNN puede requerir otro paquete/build y no se considera disponible por el solo hecho de usar Snapdragon.

Referencias consultadas para la integracion: [ONNX Runtime Java](https://onnxruntime.ai/docs/get-started/with-java.html), [ONNX Runtime mobile](https://onnxruntime.ai/docs/tutorials/mobile/), [API Java de la version 1.23.2](https://github.com/microsoft/onnxruntime/tree/v1.23.2/java/src/main/java/ai/onnxruntime). El contrato se fijo por el checkpoint, codigo local Ultralytics 8.4.56 y grafo exportado; no por copiar un decoder de otro YOLO.
