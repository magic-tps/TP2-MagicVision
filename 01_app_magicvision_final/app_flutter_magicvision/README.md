# MagicVision

## Estado vigente — 5 de noviembre de 2026

La aplicación actual usa únicamente **YOLO26m Campus22** y **YOLO26m Depth** como modelos de visión. LFM y Cactus se retiraron del código activo, las dependencias y los assets de la APK. La cámara interna es la opción predeterminada; la asistencia describe automáticamente los objetos y riesgos del entorno sin pulsar «¿Qué ves?». La captura continúa mientras habla. Los controles principales son **¿Qué ves?**, **Pausar/Reanudar** y **Leer un texto**.

La cámara vuelve a ocupar la pantalla con controles superpuestos. Ambos modelos ONNX FP32 reciben el mismo tensor de la misma captura. La voz anuncia distancias aproximadas con la escala global preentrenada de Depth y prioriza peligros próximos. Las estimaciones se identifican como `estimated`; `distance_m` sigue reservado a una calibración específica de cámara. Depth se omite en capturas sin objetos válidos y el procesamiento local evita una segunda decodificación JPEG.

La cámara Android utiliza Camera2 continuo con la orientación de la textura separada de la del frame de inferencia. El vídeo no se sustituye por una fotografía al recibir resultados. **Cuadros, etiquetas y porcentajes** se superponen con cada análisis vigente; pueden quedar desfasados si la escena se mueve entre inferencias. **Ver captura con cuadros** conserva la inspección de la foto exacta.

| Control | Comportamiento actual |
|---|---|
| Seleccionar cámara | Interna/USB y modos reales, con selección persistente; no exige recompilar para cambiar. |
| Clases de detección: N/22 | Casillas por clase, activar/desactivar todas y persistencia. Se filtran cuadros, resultados y avisos antes de CERM; el modelo sigue teniendo 22 clases. |
| Personas activas | Se agrupan por dirección y su aviso equivalente se espacia 20 s; escaladas conservan prioridad. |
| Distancia | «A unos 2 metros estimados» cuando existe procedencia válida de Depth; no es calibración de cámara. |
| Mantener pantalla encendida | Evita apagado por inactividad con cámara lista; permite bloqueo manual. |
| Continuar con pantalla bloqueada | FGS con notificación y acción Detener para la sesión continua de peligro iniciada visible; no OCR continuo de fondo. |
| Ajustes de asistencia | Velocidad, mensajes breves/detallados, vibración y captura directa experimental, desactivada por defecto. |

Por voz: **desactivar personas**, **activar personas**, **seleccionar clases**, **usar cámara trasera/frontal/USB**, **ajustes de asistencia**. Una clase desactivada deja de avisar incluso ante un peligro de ese tipo. La UI muestra el total activo.

Última evidencia de desarrollo: analyze sin issues, **159 pruebas aprobadas y una omitida**, build e instalación debug ARM64 correctos. La orientación trasera se observó en teléfono y hubo tres inferencias nuevas en reposo; no es una prueba prolongada ni de precisión. La última superposición de cuadros en vídeo todavía requiere observación física; audio bloqueado y Arducam siguen pendientes. Editar esta documentación no vuelve a ejecutar esas comprobaciones.

```powershell
. '..\..\.android_tools\use_build_tools.ps1'
flutter build apk --debug --target-platform android-arm64 --dart-define=INFERENCE_MODE=local --no-pub
adb -d install -r .\build\app\outputs\flutter-apk\app-debug.apk
adb -d shell am start -W -n com.example.mi_app/.MainActivity
```

La APK de ese build está en `build/app/outputs/flutter-apk/app-debug.apk` (348.491.002 bytes observados). Las APK release de entrega de la carpeta superior son anteriores y no se actualizaron con estas funciones. `--no-pub` presupone dependencias ya resueltas; si no lo están, ejecutar antes `flutter pub get`.

Consultar [guía actual](docs/CONTINUOUS_YOLO26.md), [cambios y evidencia detallada](docs/MEJORA_CAMARAS_YOLO.md), [comandos](GUIA_COMANDOS.md) y [auditoría íntegra en un solo Markdown](../../docs/auditoria_magicvision/AUDITORIA_TECNICA_COMPLETA_MAGICVISION.md). Las instrucciones y cifras del apartado siguiente son **históricas**, incluidas sus referencias a LFM, inferencia manual y APK anteriores.

## Documentación histórica

Aplicación Flutter Android de asistencia visual. La detección usa por defecto YOLO26m ONNX FP32 local mediante ONNX Runtime Android y captura discreta desde cámara interna o Arducam USB UVC. OCR, voz, GPS, contactos, SOS, historial y VLM complementario se conservan.

**Migración local Campus22:** [reporte y estado de verificación](MAGICVISION_LOCAL_INFERENCE_REPORT.md), [validación PyTorch vs ONNX en PC](PYTORCH_VS_ONNX_VALIDATION.md), [prueba física S25 Ultra](../../03_documentacion/validacion/MAGICVISION_S25_VALIDATION.md). El modelo activo es el último YOLO26m `campus22_yolo26m_20260924T095615105578Z`, con **22 clases reales**, exportado a ONNX FP32. Se compararon 40 imágenes reales con PyTorch. Analyze, 87 tests Flutter y el build debug aprobaron; un test HTTP opt-in quedó omitido. La APK está instalada y el smoke nativo pasó offline. Dos capturas reales/CERM y voz audible están confirmadas inicialmente; la precisión por clase no está evaluada.

```powershell
flutter run --dart-define=INFERENCE_MODE=local --dart-define=CAMERA_SOURCE=internal
flutter build apk --debug --target-platform android-arm64 --dart-define=INFERENCE_MODE=local --dart-define=CAMERA_SOURCE=internal
```

No hace falta `API_BASE_URL` para el modo local. Imágenes YOLO, CERM y logs permanecen en el dispositivo. El endpoint visual remoto también se desactiva en este modo. El modelo ONNX está incluido en assets; no se descarga durante la ejecución. El runtime copia/verifica el modelo en almacenamiento privado una vez y reutiliza una sesión CPU. El VLM existente ocupa unos 2 GB adicionales en assets.

Para usar la implementación AWS conservada, añadir `--dart-define=INFERENCE_MODE=aws` a los comandos históricos siguientes y configurar su API. La selección es explícita, sin fallback automático a la nube.

```text
CameraSource -> EXIF/resize/JPEG -> LocalObjectDetectionService
 -> RGB letterbox 640x640 NCHW FP32 -> MethodChannel
 -> ONNX Runtime Android CPU -> YOLO26m Campus22
 -> DetectionResponse -> CERM -> TTS + historial
```

## Baseline AWS Conservado

El flujo, configuración y profundidad siguientes pertenecen a la implementación remota histórica. No se desplegó ni sustituyó su checkpoint durante la migración local.

**Integración AWS Async:** [guía y scripts de despliegue](docs/aws-deployment.md). Flutter y la API admiten preparación del servicio, trabajos asíncronos, consulta del resultado, cancelación y caducidad de capturas. El despliegue incluye el modelo, escalado 0..1 y API Gateway/Lambda mediante un rol existente. Consultar [validación funcional](docs/VALIDACION_FUNCIONAL_ASYNC.md) para distinguir las pruebas locales de la nube y el hardware pendientes.

```text
Arducam UVC (IMX219) -> Android USB Host -> captura JPEG
 -> orientación + resize (máximo 640x640, conserva proporción) + JPEG 80
 -> HTTPS POST /v1/inference -> API Gateway -> Lambda (IAM) -> S3 temporal
 -> SageMaker Async -> YOLO26m best.pt -> S3 resultado -> GET por job_id
 -> CermDetectionMapper -> RiskAssessmentService (CERM) -> TTS + historial
                                    + registro experimental JSONL
S3 privado: best.pt + labels.txt + config.json (almacenamiento, no ejecución)
Antes de capturar: /v1/inference/warmup prepara el servicio con una imagen sintética.
```

## Ejecutar Local

Desde esta carpeta, con Flutter y Android SDK configurados:

```powershell
. '..\..\.android_tools\use_build_tools.ps1' # Herramientas portables de este workspace.
flutter pub get
flutter run --dart-define=INFERENCE_MODE=local --dart-define=CAMERA_SOURCE=internal
```

El modelo y sus 22 etiquetas están en `assets/models/`. No se necesita `.env`, API ni acceso a red para YOLO local. Para USB, usar `--dart-define=CAMERA_SOURCE=usb`.

## Ejecutar AWS Histórico

Desde esta carpeta:

```powershell
Copy-Item .env.example .env
# Completar API_BASE_URL con la salida ApiBaseUrl del despliegue.
flutter pub get
flutter run --dart-define-from-file=.env --dart-define=INFERENCE_MODE=aws
```

`.env` contiene configuración de compilación, no secretos, y está ignorado. Flutter no carga ese archivo automáticamente: se requiere `--dart-define-from-file`. Nunca añadir claves AWS, IAM ni tokens permanentes al APK.

Valores iniciales: `API_TIMEOUT_SECONDS=10` por petición HTTP y `API_WARMUP_TIMEOUT_SECONDS=900` solo aplican a AWS. `MAX_CAPTURE_AGE_SECONDS=15` descarta escenas atrasadas en ambos modos. La preparación sucede antes de capturar. `INFERENCE_MAX_WIDTH=640`, `INFERENCE_MAX_HEIGHT=640`, `JPEG_QUALITY=80`, `SAVE_DEBUG_IMAGES=false`. No se estira la imagen: 640x480 queda 640x480; 1920x1080 se reduce a 640x360. En local, Dart prepara el letterbox fijo 640x640; en AWS lo realiza Ultralytics en SageMaker.

Conectar la Arducam por OTG, conceder cámara/micrófono y el diálogo de permiso USB. Pulsar **Que ves** o decir **qué ves**. **Reconectar cámara** permite reintentar tras denegar permisos. El preview no genera subidas automáticas. `continuousAnalysis` permanece desactivado. Las cajas se muestran brevemente sobre la captura analizada, no sobre frames posteriores.

Durante el análisis, **Cancelar** o «cancelar análisis» detiene la espera y descarta resultados tardíos. El backend elimina los objetos de imagen del trabajo al finalizar/cancelar; S3 aplica expiración de un día como respaldo para entradas y salidas abandonadas de la app. La caducidad de la escena no depende de esa eliminación eventual. No se borran el modelo ni los experimentos del script CLI.

En AWS se informa error si falta URL o red. En local, un modelo ausente/corrupto o una cámara desconectada producen error, sin fallback remoto ni resultados simulados. Una respuesta válida sin detecciones sí utiliza la regla de CERM existente para lista vacía.

## Componentes conservados

- OCR: ML Kit; utiliza una captura UVC temporal, eliminada al terminar.
- TTS/STT: `flutter_tts` / `speech_to_text`, mismos comandos y preferencias.
- Audio USB: Android enumera entradas UAC; su política de audio elige la entrada del reconocedor. La app no afirma haber seleccionado USB por su mera presencia. Sin USB se conserva la entrada predeterminada del teléfono.
- CERM: `RiskAssessmentService`; reglas, umbrales y mensajes conservados. El mapper aporta `List<DetectionResult>` y cantidad.
- Contexto semántico existente: `MobileVlmClient`, LFM2.5 remoto o Cactus/LFM local. No hay una clase USCE independiente en esta copia. Este VLM no es YOLO y sus assets se mantienen.
- GPS, navegación, recordatorios, contactos, SOS e historial: lógica existente.

El VLM local conserva sus aproximadamente 2.1 GB de assets. YOLO Campus22 añade 81.731.115 bytes de ONNX. La APK debug normal medida ocupa 1.745.015.553 bytes y se conserva en `../../.android_tools/test_artifacts/magicvision_campus22_local_debug_arm64.apk`. El runner de integración puede reemplazar la APK de `build/`; reinstalar la copia normal después del test.

## Profundidad Opcional Del Backend Histórico

Esta sección conserva herramientas anteriores. No se usó Hugging Face ni se descargaron modelos para el nuevo flujo local. YOLO local no calcula profundidad ni inventa distancias.

El detector de diez clases puede combinarse con YOLO26 Depth S o M dentro del mismo
contenedor y sobre el mismo JPEG. La [guía de ejecución y validación](backend/README.md)
incluye preparación de pesos, Docker CUDA 11.8, ejecución local, ejemplos JSON,
benchmark S/M y evaluación de distancias conocidas con CSV.

Los pesos también pueden prepararse desde el repositorio privado
`magia1709/magicvision-models` mediante `backend/download_models.py`:
[Model storage — Hugging Face Hub](backend/README.md#model-storage--hugging-face-hub).
Hugging Face se usa antes del arranque; la inferencia continúa usando archivos locales.

`ENABLE_DEPTH=false` conserva la respuesta anterior. `ENABLE_DEPTH=true` añade
`distance_m` a cada detección e `inference` con tiempos por etapa; `DEPTH_MODEL`
selecciona el checkpoint local. La variante Depth requiere Ultralytics 8.4.159;
la imagen histórica sigue usando 8.4.56. Ambas fijan PyTorch 2.7.1+cu118 y
Torchvision 0.22.1+cu118. No se cambian API Gateway ni el escalado.

Las distancias monoculares pueden tener error; falta validarlas con la cámara real
del Samsung S25 Ultra y en desplazamientos reales. `distance_m` no es una medición
de seguridad certificada. El flujo experimental Campus22/v2 conserva sus reglas
de calibración y se configura por separado; no es requisito para este backend.

## Modelo y experimentos

Checkpoint maestro local activo: `../../magicvision_ml_improvement/training/runs/campus22_yolo26m_20260924T095615105578Z/weights/best.pt`.
SHA256 original sin cambios: `d4ed426f5fd9f6e33556ace5378e9211871a5bad8e92d0606a136d72ca567f1a`.
SHA256 ONNX FP32: `4054bf1fce3b2c56c3f3600d619115353f3077f6a3b636e4cd1cb13f01f25ab1`.
Clases ordenadas: person, car, motorcycle, bus, bicycle, stairs, pothole, pole, traffic_sign, obstacle, trash_can, ramp, curb_step, door, glass_door, chair, table_desk, backpack, construction_barrier, handrail, cone, fire_extinguisher.

El dataset de prueba no contiene anotaciones de `fire_extinguisher`; `bus` y `ramp` no produjeron detecciones sobre el umbral en la muestra de 40 imágenes. La paridad de exportación no demuestra precisión/recall de las 22 clases.

Checkpoint histórico conservado de 10 clases: `runs/detect/modelo_final_yolo26m_80e_640_b8/weights/best.pt`.
Entrenamiento/reentrenamiento fuera de AWS. Dataset final y métricas de entrenamiento conservados. mAP50 0.58750 y mAP50-95 0.35306 pertenecen al experimento previo; no son mediciones del nuevo flujo cloud/UVC.

El antiguo export TFLite está en `ml/legacy_exports/`, excluido del empaquetado Flutter. El libro Excel de CERM y el material de paper son evidencia histórica: consultar el informe de migración antes de citar sus referencias a la arquitectura anterior.

## Validación

VERIFICADO: exportación FP32, paridad de 40 imágenes/89 detecciones, 12 pruebas del modelo, 31 pruebas seleccionadas del backend, analyze limpio, 87 tests Flutter aprobados/1 omitido y build/instalación debug. En S25 Ultra offline pasó el smoke Android y hay dos capturas/CERM y TTS confirmado por el usuario. YOLO CPU tardó 717/763 ms y el flujo completo 1963/2523 ms en esas capturas; no son un benchmark ni medidas de precisión. PENDIENTE: USB, STT y regresión física completa, calidad de las 22 clases, paridad de codecs/preprocesamiento y medición sostenida de recursos. El toolchain portable ya está disponible.

```powershell
flutter analyze
flutter test
flutter build apk --debug --target-platform android-arm64 --dart-define=INFERENCE_MODE=local --dart-define=CAMERA_SOURCE=internal
flutter test integration_test/local_onnx_android_test.dart -d <DEVICE_ID> --dart-define=INFERENCE_MODE=local --dart-define=CAMERA_SOURCE=internal --no-pub --reporter expanded
python -m venv backend/.venv
backend/.venv/Scripts/python -m pip install -r backend/requirements-test.txt
backend/.venv/Scripts/python -m pytest backend -q
```

Documentación: [análisis y plan de migración](docs/MIGRACION_AWS_UVC.md), [despliegue AWS y API](docs/AWS_DEPLOYMENT.md), [pruebas físicas](docs/PRUEBAS_HARDWARE.md), [arquitectura](ARQUITECTURA_APLICACION.md), [comandos](GUIA_COMANDOS.md), [entrenamiento externo](ml/README_TRAINING.md).
