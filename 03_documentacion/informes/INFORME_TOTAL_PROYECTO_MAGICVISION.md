# Informe total del proyecto MagicVision

> **Revisión de documentación, 05/11/2026:** este informe conserva su corte histórico. El [informe único vigente](../../docs/auditoria_magicvision/AUDITORIA_TECNICA_COMPLETA_MAGICVISION.md) incorpora Camera2 orientada, vídeo con cuadros/porcentajes del último análisis, clases persistentes, personas agrupadas con cooldown de 20 s, metros estimados y servicio para pantalla bloqueada. El último registro es 159 pruebas aprobadas y una omitida; la APK debug ARM64 se instaló. La superposición física final, audio bloqueado, USB, exactitud y estabilidad prolongada siguen pendientes. No se atribuyen a esta APK las pruebas físicas ni métricas históricas del cuerpo siguiente.

Fecha de revisión: 02/10/2026  
Raíz analizada: `C:\Users\User\Desktop\Tomas\Tesis`

**Corrección del 02/10/2026:** LFM/Cactus ya no están en el código activo ni en la APK. La asistencia local analiza automáticamente, con capturas seriales y voz desacoplada. La interfaz actual es `VisionWorkspace`, sin el panel Guardian Pro superpuesto. Se conserva YOLO26m Campus22 de 22 clases y la integración local de Depth presente en el proyecto, sin distancias calibradas. APK debug instalada en S25 Ultra, 96 tests aprobados y uno omitido; capturas consecutivas reales confirmadas. Voz audible y reanudación tras desbloquear aún pendientes de confirmación del usuario. [Evidencia y límites de la versión actual](MAGICVISION_AUTOMATIC_UI_VALIDATION.md). Los tamaños de APK, memoria y pruebas offline del 1 de octubre son históricos.

**Verificación histórica del 01/10/2026:** la inferencia normal usa YOLO26m Campus22 ONNX FP32 local, con las 22 clases del checkpoint `campus22_yolo26m_20260924T095615105578Z`. AWS se conserva como alternativa explícita, no como ruta predeterminada. La exportación y 40 comparaciones en PC están verificadas. Tras preparar las herramientas con autorización, Flutter analyze pasó, 87 tests aprobaron con 1 omitido y la APK debug se compiló/instaló. El smoke ONNX pasó en S25 Ultra offline; la app normal completó dos capturas/CERM y el usuario confirmó escuchar la voz. No está evaluada la precisión de las 22 clases. Evidencia: [informe local](MAGICVISION_LOCAL_INFERENCE_REPORT.md), [validación S25](MAGICVISION_S25_VALIDATION.md) y [comparación PyTorch/ONNX](01_app_magicvision_final/app_flutter_magicvision/PYTORCH_VS_ONNX_VALIDATION.md). Los apartados del backend describen componentes conservados, no servicios usados por el análisis local ni un despliegue comprobado.

## 1. Resumen ejecutivo

El proyecto es un ecosistema completo de tesis alrededor de **MagicVision**, una aplicación de asistencia visual para personas con baja visión o ceguera. Combina una app Flutter, inferencia YOLO local en Android, un baseline cloud AWS conservado, reglas CERM de evaluación de riesgo, voz, OCR, ubicación, contactos, SOS, historial, documentación científica, datasets, entrenamientos y respaldos históricos.

La pieza principal y operativa está en:

```text
01_app_magicvision_final/app_flutter_magicvision
```

El flujo central actual es:

```text
Cámara USB UVC / cámara Android
 -> captura JPEG
 -> corrección de orientación + resize
 -> RGB + letterbox 640x640 + NCHW FP32
 -> LocalObjectDetectionService + MethodChannel Kotlin
 -> ONNX Runtime Android CPU
 -> YOLO26m Campus22 best.onnx + YOLO26m Depth sobre el mismo tensor
 -> DetectionResponse con cajas normalizadas y 22 clases
 -> reglas CERM en Flutter
 -> texto en pantalla + voz TTS
```

El proyecto no es solo una app móvil. También contiene:

- Backend serverless y contenedor de inferencia.
- Pipeline asíncrono de SageMaker.
- Soporte experimental de profundidad monocular.
- Contrato Campus22 de 22 clases y checkpoint real de 22 clases integrado en assets.
- Dataset, herramientas de revisión y configuración de entrenamiento.
- Resultados de entrenamiento, métricas y material para paper.
- Respaldos históricos previos a la migración cloud.
- Documentación amplia sobre arquitectura, despliegue, validación y evolución del modelo.

Se recompiló e instaló la APK local. Hay dos observaciones iniciales de latencia y una de memoria/batería del proceso completo, no un benchmark sostenido del teléfono. La paridad de exportación no equivale a evaluar precisión/recall contra anotaciones.

## 2. Estructura general del workspace

En la raíz se observan estas carpetas y archivos principales:

```text
01_app_magicvision_final/
02_paper_metricas_modelo_final/
ENTRENAR/
magicvision_ml_improvement/
respaldo_pre_prueba_s25_20261001/
.android_tools/
respaldo_pre_async_aws_20260909/
respaldo_pre_migracion_cloud/
Ultralytics/
.venv_campus22/
.venv_depth_cu118/
.campus22_packages/
```

También existen documentos de reporte, métricas y paquetes de entrega:

```text
MAGICVISION_INFORME_COMPLETO_APP.md
MAGICVISION_DETECTION_DEPTH_V1.md
MAGICVISION_CAMPUS22_ENTRENAMIENTO.md
MAGICVISION_INPUTS_OUTPUTS_CAMPUS.md
MAGICVISION_MEJORA_MODELO_REPORTE.md
MAGICVISION_REPORTE_DATASET_ACTUAL.md
MAGICVISION_DIAGNOSTICO_DETECCION.md
ENTREGA_MAGICVISION_AWS_20260910.zip
ENTREGA_MAGICVISION_AWS_CU118_20260919.zip
yolo26n.pt
```

### 2.1 App final

Ruta:

```text
01_app_magicvision_final/app_flutter_magicvision
```

Es la aplicación Flutter principal. Contiene:

- `lib/`: código Dart de la app.
- `backend/`: API, Lambda, SageMaker, Dockerfiles y pruebas Python.
- `docs/`: documentación de migración, AWS, validación y hardware.
- `scripts/`: scripts de despliegue y empaquetado.
- `ml/`: material de ML conservado por la app.
- `test/`: pruebas Flutter.
- `assets/`: logo, detector Campus22 y Depth; los assets históricos LFM en disco no se empaquetan.
- `pubspec.yaml`: dependencias Flutter.

### 2.2 Paper y métricas

Ruta:

```text
02_paper_metricas_modelo_final
```

Contiene resultados, CSV, figuras y captions preparados para documentación académica:

- matrices de confusión;
- curvas precision/recall/F1;
- batches de validación;
- métricas exactas;
- argumentos de entrenamiento.

### 2.3 Mejora de ML y Campus22

Ruta:

```text
magicvision_ml_improvement
```

Contiene la línea experimental y de ampliación del detector:

- contrato `magicvision-campus22-v1`;
- datasets y manifiestos;
- políticas de anotación;
- herramientas de revisión;
- configuración de entrenamiento YOLO26;
- reportes de preflight;
- resultados de runs;
- soporte para detección + profundidad.

### 2.4 Respaldos históricos

Rutas:

```text
respaldo_pre_migracion_cloud
respaldo_pre_async_aws_20260909
```

Son copias históricas. No deben tratarse como la fuente principal actual. Sirven para comparar evolución antes de cloud y antes de la inferencia asíncrona.

## 3. Tecnologías principales

### 3.1 Frontend/app móvil

La app está hecha en **Flutter/Dart**.

Archivo de dependencias:

```text
01_app_magicvision_final/app_flutter_magicvision/pubspec.yaml
```

Dependencias relevantes:

- `camera`: captura con cámara interna.
- `permission_handler`: permisos.
- `google_mlkit_text_recognition`: OCR.
- `speech_to_text`: reconocimiento de voz.
- `flutter_tts`: salida hablada.
- `url_launcher`: llamadas, WhatsApp, SMS y Google Maps.
- `shared_preferences`: persistencia local simple.
- `geolocator`: GPS.
- `geocoding`: geocodificación.
- `http` y `http_parser`: comunicación con API.
- `uuid`: correlación de solicitudes.
- `path_provider`: archivos locales.
- `share_plus`: exportación/compartir.
- `image`: preparación y procesamiento de imágenes.
- ONNX Runtime Android `1.23.2`, dependencia nativa Maven mediante Kotlin/MethodChannel, sin plugin Flutter ONNX adicional.
- `integration_test`, del SDK Flutter, para el smoke nativo ya aprobado en S25 Ultra.

Versión declarada:

```yaml
version: 1.1.0+2
sdk: ^3.9.2
```

### 3.2 Backend

El backend combina:

- **FastAPI** para la API.
- **Mangum** para ejecutar FastAPI sobre AWS Lambda.
- **Boto3** para invocar SageMaker y S3.
- **Pydantic** para validar esquemas.
- **Pillow** para validar/leer imágenes.
- **Flask** dentro del contenedor SageMaker.
- **Ultralytics YOLO** para inferencia.
- **PyTorch/Torchvision** para modelos.

### 3.3 Infraestructura

El diseño cloud usa:

- API Gateway.
- AWS Lambda.
- Amazon S3 para imágenes temporales en modo async.
- SageMaker Endpoint.
- Docker/ECR para imagen de inferencia.
- IAM con roles separados para Lambda y SageMaker.
- AWS SAM mediante `template.yaml`.

### 3.4 Machine Learning

Modelos y líneas ML:

- YOLO26m entrenado para detección.
- Último Campus22 del 24/09 exportado a ONNX FP32 como modelo local predeterminado.
- Modelo histórico de 10 clases.
- Contrato Campus22 de 22 clases.
- YOLO26m Depth local integrado; su distancia métrica requiere calibración validada.
- LFM/VLM y Cactus retirados de la ejecución y paquete actuales; respaldos históricos conservados.

## 4. Arquitectura de alto nivel

```mermaid
flowchart TD
    U[Inicio automático, botón o comando de voz] --> A[Flutter UI y WalkingAssistLoop]
    A --> C[CameraSource]
    C --> P[InferenceImageProcessor]
    P --> D[LocalObjectDetectionService por defecto]
    D --> I[Isolate: letterbox RGB NCHW FP32]
    I --> K[MethodChannel Kotlin]
    K --> O[ONNX Runtime CPU: YOLO26m Campus22 y Depth]
    O --> DTO[DetectionResponse y mapper CERM]
    DTO --> V[VisionAnalysisService]
    V --> R[RiskAssessmentService / CERM]
    R --> T[UI vigente y TTS desacoplado]
    P -. INFERENCE_MODE=aws .-> H[AwsObjectDetectionService]
    H --> G[API Gateway y Lambda]
    G --> SM[SageMaker y S3 async]
    SM --> DTO
```

La arquitectura separa responsabilidades así:

- **Flutter**: interacción, captura, preprocesamiento/decoding en isolates, voz, navegación, contactos y reglas CERM.
- **Kotlin/ONNX Runtime**: sesión local reutilizada, caché privada verificada, warmup e inferencia CPU FP32 sin HTTP.
- **Lambda/API, opcional AWS**: validación de entrada, correlación, seguridad, límites y orquestación de SageMaker.
- **SageMaker, opcional AWS**: carga del checkpoint histórico y ejecución remota de inferencia.
- **S3, opcional AWS**: transporte temporal para inferencia asíncrona.
- **Documentación/ML**: preparación de datasets, entrenamiento, métricas y evidencia.

## 5. Flujo funcional de una detección

El flujo principal ocurre en `VisionAnalysisService`.

Archivo:

```text
01_app_magicvision_final/app_flutter_magicvision/lib/core/services/vision_analysis_service.dart
```

Secuencia:

1. El usuario pide análisis con botón o voz.
2. La app verifica que la cámara esté lista.
3. Espera carga/warmup de la sesión ONNX local; en modo AWS explícito prepara el backend.
4. Captura un frame.
5. Corrige orientación y reduce la imagen.
6. Genera un `request_id` UUID.
7. En local convierte el JPEG a RGB, aplica letterbox y crea el tensor FP32.
8. Ejecuta la sesión ONNX y reconstruye detecciones; solamente en AWS envía JPEG y espera respuesta directa o polling async.
9. Valida que la respuesta coincida con la captura:
   - mismo `request_id`;
   - mismas dimensiones procesadas;
   - vigencia temporal.
10. Mapea detecciones al contrato CERM.
11. Calcula riesgo.
12. Entrega texto y voz al usuario.
13. Registra evento experimental.
14. Puede archivar captura si está habilitado el modo de investigación.

Estados internos:

```text
cameraDisconnected
cameraConnecting
cameraReady
preparing
capturing
uploading
processing
resultReady
error
cancelled
```

Esto permite que la interfaz diferencie conexión, carga, procesamiento, error y cancelación.

Local omite `uploading`. Se impide solapamiento con gates Dart/Kotlin y un worker nativo único. Cancelar invalida la entrega; no interrumpe por fuerza un kernel CPU en curso ni libera el bloqueo antes de que termine. No existe fallback automático a AWS.

## 6. Entrada, procesamiento y salida de imagen

Configuración:

```text
lib/core/config/inference_image_config.dart
```

Valores por defecto:

```text
maxWidth: 640
maxHeight: 640
jpegQuality: 80
timeout: 10 segundos
warmupTimeout: 15 minutos
maxCaptureAge: 15 segundos
continuousAnalysis: true
```

En modo local la asistencia se habilita al iniciar, sin pulsar «¿Qué ves?». `WalkingAssistLoop` serializa capturas e inferencias; el intervalo nominal es 1000 ms pero espera si el procesamiento tarda más. La narración automática no bloquea la siguiente captura. El botón de consulta se conserva como acción opcional. AWS no inicia el bucle automáticamente.

La UI conserva imagen, detecciones y descripción de una misma captura, durante un máximo de cinco segundos desde su adquisición. No dibuja cajas sobre un preview posterior. Segundo plano, OCR y diálogos suspenden el bucle; se conserva la intención de reanudar si estaba habilitado. El límite general de 15 segundos del servicio no sustituye la caducidad más corta de UI y voz.

`timeout` y `warmupTimeout` de HTTP aplican a AWS, no limitan la sesión local. El tensor local es estático `[1,3,640,640]`, RGB NCHW, float32/255, padding 114; la salida es `[1,300,6]` en formato `xyxy, confidence, class_id`. YOLO26 end-to-end no contiene NMS y no requiere NMS externo. Dart retira el letterbox y normaliza las cajas 0–1. La interpolación/decodificación móvil aún requiere comparación real con la referencia PC.

Límites:

- imagen máxima configurable hasta 1280 por eje;
- calidad JPEG entre 70 y 95;
- captura caduca si se excede la ventana configurada;
- la API rechaza imágenes grandes o inválidas;
- no se entrega un resultado tardío si el usuario canceló o la cámara se desconectó.

## 7. Cámara y audio

La app tiene abstracciones:

```text
lib/camera/camera_source.dart
lib/camera/camera_frame.dart
lib/camera/usb_camera_source.dart
lib/camera/internal_camera_source.dart
lib/audio/audio_input_source.dart
```

Hay soporte para:

- cámara USB UVC;
- cámara interna Android;
- detección de entrada de audio USB;
- fallback a entrada de audio del sistema.

Importante: detectar un micrófono USB no garantiza que Android lo elija para `speech_to_text`; esa decisión depende de la política de audio del sistema.

## 8. Servicios principales en Flutter

### 8.1 `VisionAnalysisService`

Coordina todo el ciclo de captura e inferencia. Controla:

- estado de la cámara;
- warmup del servicio;
- captura;
- preprocesamiento;
- selección de detector local o AWS; HTTP solamente en AWS;
- cancelación;
- validación de respuesta;
- evaluación de riesgo;
- logging;
- archivo experimental.

### 8.2 Servicios De Detección Local Y AWS

La interfaz `ObjectDetectionService` y los DTO existentes se reutilizan. `object_detection_factory.dart` elige `INFERENCE_MODE=local` por defecto; AWS debe solicitarse explícitamente.

`lib/core/services/local_object_detection_service.dart` implementa carga compartida `ensureReady()`, preparación/decoding con `compute`, validación del resultado nativo, bloqueo de inferencias simultáneas, cancelación por generación y métricas. `lib/core/config/local_model_config.dart` exige Campus22 completo y las etiquetas canónicas en orden. `lib/core/services/local_yolo_processing.dart` crea el tensor y filtra cajas, scores, IDs y NaN/Inf sin remapear clases.

`android/app/src/main/kotlin/com/example/mi_app/LocalInferenceBridge.kt` usa el canal `magicvision/local_inference`, copia el modelo a `filesDir/onnx_models/<sha256>.onnx` por streams, valida hash/grafo/labels, reutiliza una sesión CPU y cierra tensores/resultados por ejecución. La dependencia nativa es `com.microsoft.onnxruntime:onnxruntime-android:1.23.2`, con 4 hilos intra-op y 1 inter-op. No se activó GPU/NNAPI/QNN. El runtime y dos capturas reales funcionaron en Android; las latencias iniciales están documentadas, sin benchmark sostenido.

El servicio siguiente se conserva como baseline remoto:

Archivo:

```text
lib/core/services/aws_object_detection_service.dart
```

Responsabilidades:

- construir URLs `/v1/inference`;
- validar que `API_BASE_URL` sea HTTPS limpio;
- enviar multipart JPEG;
- manejar timeouts;
- distinguir errores de red, configuración y formato;
- soportar respuestas `200` y `202`;
- resolver jobs async con `GET /v1/inference/{job_id}`;
- cancelar jobs con `DELETE`;
- soportar modo depth por `/v2/inference`.

Validaciones importantes:

- respuesta máxima de 1 MiB;
- `Content-Type` debe ser JSON;
- `request_id` debe coincidir;
- `job_id` debe ser UUID;
- `poll_after_ms` debe estar dentro de rango.

### 8.3 `RiskAssessmentService`

Archivo:

```text
lib/core/services/risk_assessment_service.dart
```

Convierte detecciones en:

- nivel de riesgo: `bajo`, `medio`, `alto`;
- descripción;
- recomendación;
- acción sugerida;
- lista de objetos detectados;
- confianza promedio;
- timestamp;
- fuente.

Internamente usa `CampusRiskEngine`, definido en:

```text
lib/core/services/walking_assist.dart
```

### 8.4 `WalkingAssist`

Archivo:

```text
lib/core/services/walking_assist.dart
```

Contiene lógica avanzada/experimental para asistencia caminando:

- contrato de riesgo por clase;
- estimación de dirección;
- uso opcional de distancia;
- tracking por IoU;
- suavizado de distancia;
- detección de acercamiento;
- cooldown de alertas;
- selección de alertas prioritarias.

El loop está diseñado para procesar una captura a la vez y evitar entregar resultados obsoletos.

### 8.5 Logger y archivo experimental

Archivos:

```text
lib/core/services/experimental_logger.dart
lib/core/services/capture_archive.dart
```

Registran:

- `request_id`;
- timestamp;
- fuente de cámara;
- resolución original;
- resolución de inferencia;
- tamaño JPEG;
- latencias;
- cantidad de detecciones;
- riesgo;
- modelo;
- detecciones;
- texto CERM.

El archivo de capturas se usa solo si está configurado; no es el flujo normal de usuario.

## 9. Modelos de datos

Archivos:

```text
lib/core/models/detection_result.dart
lib/core/models/detection_response.dart
lib/core/models/analysis_result.dart
```

### 9.1 `DetectionResponse`

Representa la respuesta del detector:

- `request_id`;
- `processing_time_ms`;
- `image_width`;
- `image_height`;
- `model_version`;
- detecciones;
- datos opcionales de depth;
- frame/cámara en modo v2.

### 9.2 `DetectionResult`

Representa una detección:

- clase;
- etiqueta;
- confianza;
- bounding box normalizado;
- distancia opcional.

### 9.3 `AnalysisResult`

Representa la salida ya interpretada:

- nivel de riesgo;
- descripción;
- recomendación;
- acción sugerida;
- objetos detectados;
- confianza agregada;
- fecha/hora;
- fuente.

## 10. Contrato Campus22

Archivo:

```text
lib/core/config/campus_contract.dart
```

Taxonomía:

```text
magicvision-campus22-v1
```

Clases:

1. `person`
2. `car`
3. `motorcycle`
4. `bus`
5. `bicycle`
6. `stairs`
7. `pothole`
8. `pole`
9. `traffic_sign`
10. `obstacle`
11. `trash_can`
12. `ramp`
13. `curb_step`
14. `door`
15. `glass_door`
16. `chair`
17. `table_desk`
18. `backpack`
19. `construction_barrier`
20. `handrail`
21. `cone`
22. `fire_extinguisher`

Alias:

```text
trash_bin -> trash_can
```

La política incluye:

- prioridades por clase;
- traducciones al español;
- umbrales de dirección;
- umbrales de distancia;
- geometría de riesgo;
- regiones de interés;
- configuración de tracking;
- cooldown de alertas;
- parámetros de walking assist.

Estado importante: el contrato de 22 clases y un checkpoint entrenado de 22 clases están verificados y conectados al flujo local. El checkpoint proviene de la línea experimental con etiquetas existentes. Esto no modifica la aprobación pendiente de un release con revisión humana completa ni acredita calidad suficiente de todas las clases.

## 11. Reglas de riesgo

El riesgo no sale directamente del modelo YOLO. YOLO entrega cajas, clases y confianza. El riesgo se calcula por reglas.

Factores usados:

- clase detectada;
- prioridad de la clase;
- posición horizontal;
- posición vertical;
- área de la caja;
- si está al centro/frente;
- si está abajo en la imagen;
- distancia opcional;
- si se aproxima en tracking;
- confianza.

Prioridades:

```text
critical: stairs, pothole, curb_step, glass_door, door, obstacle, ramp, construction_barrier
high: trash_can, cone, person, bicycle, motorcycle, car, bus
medium: chair, table_desk, backpack, pole
contextual: traffic_sign, handrail, fire_extinguisher
```

La app evita afirmar que no hay peligro. Si no detecta objetos, el mensaje aclara que eso no confirma un camino libre.

## 12. Backend API

Los apartados 12–16 documentan el baseline AWS conservado. No forman parte de la ejecución YOLO local predeterminada y no se desplegaron durante esta tarea.

Archivo principal:

```text
backend/lambda/api.py
```

Expone:

```text
GET  /health
POST /v1/inference/warmup
POST /v1/inference
GET  /v1/inference/{job_id}
DELETE /v1/inference/{job_id}
POST /v2/inference
```

### 12.1 `/v1/inference`

Recibe:

- imagen JPEG multipart;
- `request_id` opcional;
- timestamp opcional;
- device_id opcional.

Valida:

- tamaño máximo de request;
- tamaño máximo de JPEG;
- tipo `image/jpeg`;
- formato real JPEG;
- dimensiones máximas;
- endpoint SageMaker configurado;
- respuesta del modelo.

Puede trabajar en modo:

- síncrono: invoca endpoint SageMaker y responde directamente;
- asíncrono: crea job S3/SageMaker async y responde `202`.

### 12.2 `/v1/inference/warmup`

Prepara servicio antes de capturar. En modo sync devuelve listo. En modo async envía una imagen sintética para preparar SageMaker.

### 12.3 Polling async

`GET /v1/inference/{job_id}` devuelve:

- `202 processing` si todavía no está listo;
- `200` con resultado si completó;
- `410` si caducó o fue cancelado;
- error si SageMaker falló.

### 12.4 Cancelación

`DELETE /v1/inference/{job_id}` marca el job como cancelado y borra objetos temporales asociados.

### 12.5 `/v2/inference`

Ruta para detección + profundidad. Requiere metadatos de frame:

- `request_id`;
- `frame_id`;
- `timestamp`;
- `camera_id`.

Valida identidad del frame y digest de píxeles para evitar mezclar respuesta con otra imagen.

## 13. Jobs asíncronos

Archivo:

```text
backend/lambda/async_jobs.py
```

Responsabilidades:

- crear jobs con UUID;
- subir JPEG a S3;
- invocar SageMaker async;
- guardar estado de job;
- leer salida o fallo;
- validar respuesta;
- limpiar input/output/failure;
- manejar cancelación;
- manejar expiración.

Rutas S3 usadas:

```text
async-input/app/{job_id}.jpg
async-output/...
async-failure/...
app-jobs/{job_id}.json
```

La limpieza borra solo objetos del job. No borra modelos ni otros recursos.

## 14. Contenedor SageMaker

Archivo:

```text
backend/sagemaker/serve.py
```

El contenedor:

- carga un modelo al iniciar;
- lee `best.pt`;
- lee `labels.txt`;
- lee `config.json`;
- verifica que etiquetas del checkpoint coincidan con `labels.txt`;
- calcula hash SHA256 del modelo;
- elige CPU/CUDA según configuración;
- hace warmup real;
- expone `/ping`;
- expone `/invocations`.

La inferencia:

1. Recibe JPEG.
2. Valida tipo y dimensiones.
3. Aplica orientación EXIF.
4. Convierte a RGB.
5. Ejecuta YOLO.
6. Normaliza cajas.
7. Filtra salidas no finitas o inválidas.
8. Devuelve JSON con detecciones.

Campos por detección:

```json
{
  "class_id": 5,
  "label": "stairs",
  "confidence": 0.91,
  "bbox": {
    "left": 0.2,
    "top": 0.1,
    "right": 0.8,
    "bottom": 0.95
  }
}
```

Con profundidad opcional añade:

```json
"distance_m": 1.74
```

## 15. Dockerfiles

Archivos:

```text
backend/sagemaker/Dockerfile
backend/sagemaker/Dockerfile.depth
```

### 15.1 Dockerfile base

Usa:

- Python 3.11 slim;
- PyTorch 2.7.1 + cu118;
- Torchvision 0.22.1 + cu118;
- CUDA 11.8;
- Ultralytics según requirements;
- `MODEL_DEVICE=cuda`;
- `YOLO_AUTOINSTALL=false`.

### 15.2 Dockerfile depth

Incluye además:

- `ENABLE_DEPTH=true`;
- `DEPTH_MODEL=yolo26s-depth.pt`;
- scripts de profundidad;
- política Campus22;
- requirements depth.

## 16. Infraestructura AWS

Archivo:

```text
backend/template.yaml
```

Define:

- `ModelRole`: rol de SageMaker.
- `Model`: modelo SageMaker.
- `EndpointConfig`: configuración del endpoint.
- `Endpoint`: endpoint en producción.
- `Api`: API Gateway.
- `InferenceFunction`: Lambda.

Controles de seguridad:

- `AllowedClientCidr`: restringe acceso por IP/CIDR.
- API regional.
- throttling:
  - rate limit 1;
  - burst 2.
- Lambda con concurrencia reservada 2.
- SageMaker con network isolation activado.
- permisos IAM limitados al modelo y endpoint.

Limitación: el template base mostrado es para inferencia síncrona; la documentación y scripts complementarios incluyen async.

## 17. Funciones de usuario de la app

Según el código y documentación, la app incluye:

- detección de objetos y riesgo;
- descripción hablada del entorno;
- OCR con ML Kit;
- comandos por voz;
- salida TTS;
- contactos propios;
- contacto SOS;
- llamada telefónica;
- WhatsApp/SMS;
- ubicación GPS;
- geocodificación;
- orientación hacia destino;
- apertura de Google Maps;
- historial;
- exportación/compartir;
- recordatorios/temporizadores en memoria;
- estado de cámara;
- reconexión de cámara;
- cancelación de análisis;
- descripción automática mediante detecciones, CERM y `SceneNarrator`, sin VLM;
- logging experimental;
- captura controlada para dataset.

Limitaciones funcionales:

- no garantiza camino libre;
- el análisis continuo procesa capturas discretas, no todos los fotogramas del preview;
- no confirma que una llamada o mensaje se haya enviado;
- los recordatorios no son alarmas persistentes del sistema;
- ubicación y navegación no calculan rutas interiores accesibles;
- depth no es medición certificada;
- la descripción depende de lo detectado por YOLO y no inventa objetos fuera de sus clases.

## 18. OCR y voz

### 18.1 OCR

Usa:

```text
google_mlkit_text_recognition
```

El flujo OCR toma una captura temporal, reconoce texto latino y lo lee con TTS.

### 18.2 Voz

Entrada:

```text
speech_to_text
```

Salida:

```text
flutter_tts
```

La app interpreta comandos con normalización y reglas, no con un agente conversacional general.

### 18.3 Descripción del entorno

LFM, Cactus, sus descargas y el endpoint visual se retiraron del código activo. `SceneNarrator` describe objetos, posición y riesgos usando detecciones YOLO y reglas existentes. Anuncia cambios y repite una escena estable cada 12 segundos, con prioridad para alertas seleccionadas. La voz no espera ni bloquea la siguiente captura automática; su disponibilidad se controla por separado.

Los assets y respaldos históricos LFM permanecen en disco, pero no forman parte de la APK. No se anuncia «Ruta despejada» a partir de ausencia de detecciones.

## 19. Modelos YOLO y estado ML

### 19.1 Modelo histórico de 10 clases

Clases:

```text
person
car
motorcycle
bus
bicycle
stairs
pothole
pole
traffic_sign
obstacle
```

Métricas históricas reportadas:

```text
mAP50:     0.58750
mAP50-95:  0.35306
Precision: 0.68426
Recall:    0.55655
```

Estas métricas pertenecen al experimento previo y no prueban el rendimiento del flujo cloud/UVC ni del contrato Campus22.

### 19.2 Campus22

Modelo local activo:

```text
magicvision_ml_improvement/training/runs/campus22_yolo26m_20260924T095615105578Z/weights/best.pt
 -> 01_app_magicvision_final/app_flutter_magicvision/assets/models/best.onnx
```

| Propiedad | Verificada |
|---|---|
| Clases | 22, IDs 0–21, idénticas al contrato Campus22 |
| Original | 44.066.969 bytes; SHA256 d4ed426f5fd9f6e33556ace5378e9211871a5bad8e92d0606a136d72ca567f1a |
| ONNX FP32 | 81.731.115 bytes; SHA256 4054bf1fce3b2c56c3f3600d619115353f3077f6a3b636e4cd1cb13f01f25ab1 |
| Conversión | Ultralytics 8.4.56, PyTorch 2.7.1+cu118, opset 17, CPU |
| Paridad PC | 40 imágenes; 89 detecciones equivalentes; 0 diferencias de cantidad/clase |
| Validación Android | APK debug instalada; smoke real aprobado y dos capturas/CERM offline en S25 Ultra |

Se preservaron los checkpoints originales y el artefacto ONNX anterior. No se reentrenó ni cuantizó. `fire_extinguisher` existe en el checkpoint y tiene 223 imágenes/306 anotaciones en train, pero el test/val de `campus22_full_existing_v1` no tiene anotaciones de esa clase; bus/ramp tampoco produjeron predicciones sobre el umbral en la muestra de paridad. Las detecciones equivalentes no se contrastaron como aciertos contra ground truth.

La configuración de aprobación de datos es independiente de esta integración:

Archivo activo:

```text
magicvision_ml_improvement/configs/active_dataset.json
```

Estado:

```json
"training_ready": false
```

Esto significa que el dataset liberado con revisión humana completa todavía no está listo como entrenamiento final validado; no significa que no exista el checkpoint experimental del 24/09.

También existe:

```json
"experimental_training_ready": true
```

Eso se refiere a un modo experimental con etiquetas existentes, no a una liberación final aprobada.

### 19.3 Preflight de entrenamiento

Archivo:

```text
magicvision_ml_improvement/reports/campus22_training_preflight.json
```

Resultado:

```text
ready: false
records: 0
```

Errores principales:

- dataset no liberado;
- no hay ejemplos revisados por clase en train/val/test;
- clases prioritarias requieren 50 escenas revisadas y tienen 0.

Conclusión: ese preflight corresponde al release revisado, no invalida la existencia del checkpoint experimental posterior. Campus22 está entrenado e integrado localmente como candidato, con APK debug instalada y ejecución offline inicial verificada, pero no se presenta como modelo certificado ni release final aprobado. No se alteraron flags de aprobación ni anotaciones para facilitar la integración.

## 20. Configuración de entrenamiento

Archivo:

```text
magicvision_ml_improvement/training/campus22_yolo26.yaml
```

Configuración inicial:

```yaml
model_family: yolo26
model_variant: m
taxonomy: magicvision-campus22-v1
epochs: 100
patience: 20
imgsz: 640
batch: 4
optimizer: AdamW
lr0: 0.001
lrf: 0.01
seed: 42
deterministic: true
workers: 0
cache: false
amp: true
```

Aumentos:

```yaml
hsv_h: 0.01
hsv_s: 0.3
hsv_v: 0.25
degrees: 3.0
translate: 0.05
scale: 0.2
perspective: 0.0001
fliplr: 0.5
flipud: 0.0
mosaic: 0.2
close_mosaic: 15
mixup: 0.0
copy_paste: 0.0
```

Es una configuración razonable para experimento inicial, pero debe validarse con métricas por clase, latencia y test reservado.

## 21. Profundidad opcional

La profundidad se implementa como extensión del backend, no como parte obligatoria del flujo base.

Archivos relevantes:

```text
backend/sagemaker/object_depth.py
backend/sagemaker/detection_depth.py
backend/sagemaker/Dockerfile.depth
backend/README.md
MAGICVISION_DETECTION_DEPTH_V1.md
```

Modos:

- `ENABLE_DEPTH=true`: añade distancia a detecciones existentes.
- `ENABLE_DETECTION_DEPTH=true`: línea Campus22/v2 separada.

Precauciones:

- no activar ambos modos a la vez;
- depth monocular puede fallar por escala, vidrio, oclusiones o superficies;
- falta validación con cámara real y distancias conocidas;
- `distance_m` no es medición certificada de seguridad.

## 22. Pruebas

**Resultados de la migración local, 01/10/2026:** exportación real aprobada; comparación PyTorch/ONNX de 40 imágenes y 89 detecciones; 12 pruebas Python del modelo/contratos aprobadas; 31 pruebas seleccionadas del backend aprobadas. Los primeros intentos Flutter/Gradle fallaron por herramientas ausentes. Después de instalar el toolchain autorizado, `flutter analyze` pasó sin observaciones, `flutter test` obtuvo 87 aprobados y 1 omitido, el build debug aprobó y la APK se instaló. El smoke Android obtuvo 1 aprobado en S25 Ultra en modo avión y sin Wi-Fi. La app normal registró dos capturas/CERM completadas y la voz audible fue confirmada por el usuario. No se trata de resultados históricos de otros informes.

Pruebas añadidas y ejecutadas: `tools/local_inference/test_local_model.py`, `test/local_inference_test.dart` e `integration_test/local_onnx_android_test.dart`. Las Dart cubren los 22 IDs hasta CERM con salida sintética, HTTP bloqueado, errores, cancelación y fixture PC; el MethodChannel unitario es simulado. El smoke Android ejecutó dos inferencias nativas con imagen sintética vacía: verifica runtime/contrato, no aciertos de objetos reales. El test Flutter omitido exige un servidor HTTP local configurado mediante `LOCAL_INTEGRATION_URL`.

### 22.1 Pruebas Flutter

Ubicación:

```text
test/
```

Archivos principales:

```text
async_inference_test.dart
detection_depth_test.dart
improvement_test.dart
inference_test.dart
local_model_integration_test.dart
local_inference_test.dart
usb_sources_test.dart
widget_test.dart
```

Cubren:

- inferencia;
- async;
- integración local de modelo;
- fuentes USB;
- depth;
- widgets básicos;
- mejoras de flujo.

### 22.2 Pruebas backend

Ubicación:

```text
backend/
```

Archivos:

```text
test_api.py
test_async_api.py
test_detection_depth.py
test_download_models.py
test_improvement.py
test_object_depth.py
```

Cubren:

- API;
- inferencia async;
- validación de depth;
- descarga/preparación de modelos;
- mejoras del backend;
- profundidad por objeto.

### 22.3 Comandos documentados

```powershell
flutter analyze
flutter test
flutter build apk --debug --target-platform android-arm64
python -m pytest backend -q
```

Se ejecutó la suite Flutter y el smoke nativo indicados. Del backend se ejecutaron 31 tests seleccionados, no toda su suite ni un despliegue cloud. Las pruebas físicas de USB, STT, OCR, SOS y demás funciones siguen pendientes.

### 22.4 Build Y Prueba Del Teléfono

Herramientas portables: Flutter 3.35.3/Dart 3.9.2, Temurin JDK 21.0.12.1+1, plataformas Android 34/35/36, build-tools 35.0.0, NDK 27.0.12077973, CMake 3.22.1 y ADB 37.0.1. Activación de PATH solo para la sesión: `.android_tools/use_build_tools.ps1`. No se requiere Android Studio para este build CLI. Se respaldaron las propiedades/lockfile/APK anterior y se corrigieron cuatro observaciones del analizador sin cambiar la lógica del modelo.

La APK normal está en `.android_tools/test_artifacts/magicvision_campus22_local_debug_arm64.apk`, con `INFERENCE_MODE=local` y `CAMERA_SOURCE=internal`, 1.745.015.553 bytes y SHA256 `f600e6dcf5fe0d069cf369b0c0f9245b01194c6f2cf8fb8f6f5ee3d5031017b9`. El ZIP contiene el ONNX/config/22 etiquetas correctos. Flutter se compiló para ARM64; el AAR ORT también aporta bibliotecas de otras ABIs. El build tardó 766,8 s, que no es tiempo de inferencia. No se generó release ni se publicó/firma manualmente una distribución.

Teléfono: Samsung SM-S938U1, Android 16/API 36, ABI arm64-v8a y páginas de 4096 bytes. Dos capturas de cámara interna registraron YOLO CPU de 763,068 y 717,292 ms; el flujo completo tardó 2522,615 y 1962,535 ms. El proceso completo mostró una observación de PSS ~1981,4 MiB; batería 35,1 C y 31 % con USB alimentado. No son métricas de YOLO aislado, picos, FPS, consumo energético ni evaluación de calidad. Detalle y comandos: [validación S25](MAGICVISION_S25_VALIDATION.md).

## 23. Seguridad y privacidad

Aspectos positivos:

- El flujo YOLO local no envía imágenes, no hace HTTP ni necesita `API_BASE_URL`.
- Se desactiva telemetría de ONNX Runtime y se valida integridad del modelo empaquetado/copiado.
- El modo local bloquea endpoint visual remoto y descargas VLM; STT pide ejecución on-device y TTS evita voces marcadas como dependientes de red. El usuario confirmó TTS audible offline; STT requiere todavía prueba explícita.
- Los puntos de HTTPS/Lambda/S3 siguientes aplican al baseline AWS, no al análisis local.

- API exige HTTPS desde Flutter.
- `API_BASE_URL` se valida: sin query, fragment ni userinfo.
- request/response tienen límites de tamaño.
- Lambda no debe loguear imagen ni credenciales.
- SageMaker usa network isolation en template.
- S3 usa cifrado `AES256` para objetos temporales.
- Job async limpia input/output/failure.
- Cancelación evita entregar resultados tardíos.
- `.env` contiene configuración de build, no debe contener secretos.
- Tokens Hugging Face se leen de entorno, no de código.

Riesgos:

- imágenes contienen datos sensibles visibles en píxeles;
- si se activa archivo de capturas, se debe controlar consentimiento;
- activar explícitamente el backend cloud implica que la imagen sale del dispositivo;
- logs deben revisarse para evitar datos personales;
- contactos e historial se guardan localmente con `shared_preferences`, no como base cifrada robusta;
- una APK con endpoint embebido puede ser extraída si no hay capa de autenticación adicional.

## 24. Escalabilidad

### 24.1 Escalabilidad actual

**Flujo local predeterminado:** cada teléfono ejecuta su propio modelo. Añadir usuarios no aumenta una cola central de YOLO ni requiere costo de infraestructura por inferencia. Esto no garantiza latencia, estabilidad o autonomía de cada teléfono: aún no hay benchmark físico.

Dentro de un dispositivo se procesa una captura a la vez, batch 1, CPU FP32 y entrada 640x640. Las sesiones de detector y Depth se reutilizan y se rechazan resultados obsoletos; no se propone paralelizar inferencias sin medir RAM, temperatura y comportamiento. La capacidad depende del hardware, codecs, isolates, canal nativo, ambos modelos y funciones coexistentes. LFM ya no participa.

Distribución y mantenimiento: el detector ONNX añade 81.731.115 bytes y Depth 88.385.057 bytes de assets sin contar caché privada ni pesos/activaciones en RAM. Las nuevas versiones deben mantener checkpoint, ONNX, hashes, etiquetas, CERM y pruebas sincronizados. Actualizar la APK debe probarse también con caché antigua. No se implementó distribución remota de modelos. La APK debug actual ocupa 348.371.641 bytes, aproximadamente 332,23 MiB, sin LFM. La cifra anterior de 1.745.015.553 bytes y PSS de 1981,4 MiB corresponden a la APK del 1 de octubre; no constituyen mediciones de memoria de la nueva versión.

**Baseline cloud opcional:** escala de forma controlada, no masiva:

- API Gateway puede recibir tráfico, pero está limitado por throttling.
- Lambda tiene concurrencia reservada baja.
- SageMaker endpoint base usa una instancia.
- En async se desacopla la espera con S3 y polling.
- SageMaker puede escalar según configuración, pero el template base usa una variante con `InitialInstanceCount: 1`.

Esto es apropiado para tesis, laboratorio o piloto controlado.

### 24.2 Cuellos de botella

Principales cuellos:

- en local: inferencia CPU, decode/resize/letterbox, copias del tensor de 4.915.200 bytes, scheduling de isolates y ejecución de otras funciones;
- en local: consumo RAM, calentamiento sostenido, batería y tamaño de ambos modelos; hay tiempos iniciales y tamaño de APK medido, pero faltan pruebas sostenidas y consumo energético controlado;
- los siguientes son propios del modo AWS conservado:

- inferencia YOLO en SageMaker;
- cold start/preparación del endpoint;
- latencia de red móvil;
- subida de JPEG;
- polling async;
- serialización por lock en el contenedor;
- costo de depth si se activa;
- en la versión histórica: assets y memoria de VLM; eliminado de la APK actual.

### 24.3 Escalabilidad técnica posible

Para evolucionar el flujo local, primero medir en S25 Ultra latencias de captura/preprocesamiento/inferencia/postprocesamiento/CERM, memoria y estabilidad. Solo después evaluar providers realmente disponibles y compatibles con este grafo, sin asumir soporte QNN/NNAPI/GPU por el nombre del procesador. La primera baseline conserva FP32 y CPU.

Para escalar la alternativa cloud a más usuarios:

- aumentar concurrencia Lambda;
- configurar autoscaling de SageMaker;
- usar endpoints async con cola y workers;
- separar endpoint de detección y depth;
- cachear warmup o mantener endpoint caliente;
- usar GPU T4/A10 según latencia/costo;
- dividir API por ambientes dev/staging/prod;
- añadir autenticación por usuario/dispositivo;
- observabilidad con CloudWatch metrics estructuradas;
- CI/CD para despliegue reproducible;
- versionado explícito de modelos y contratos.

### 24.4 Escalabilidad funcional

La arquitectura permite agregar:

- nuevas clases;
- reglas CERM por clase;
- calibración por cámara;
- tracking temporal;
- navegación asistida;
- modelos por campus;
- medición de latencia por dispositivo;
- dataset activo con consentimiento.

Pero agregar clases requiere sincronizar:

- dataset;
- `classes.txt`;
- checkpoint;
- `labels.txt`;
- API schema;
- Flutter contract;
- traducciones;
- reglas CERM;
- tests;
- documentación.

## 25. Mantenibilidad

Fortalezas:

- separación clara app/backend/modelo;
- interfaces Dart para detección y cámara;
- validaciones fuertes en API;
- pruebas tanto en Flutter como Python;
- documentación extensa;
- contratos explícitos;
- logs experimentales;
- soporte de rollback mediante respaldos y entregas ZIP.

Debilidades:

- workspace muy grande y con muchos artefactos generados;
- entornos virtuales dentro del workspace contaminan listados;
- respaldos pueden confundirse con código vigente;
- hay caracteres mal codificados en varios Markdown;
- conviven modelo histórico de 10 clases, checkpoint Campus22 local activo y depth experimental; hashes/manifiestos separan sus identidades;
- no hay Git en la raíz analizada;
- hay muchos archivos pesados y resultados de entrenamiento junto al código.

Recomendaciones:

- separar repositorios o carpetas limpias:
  - app;
  - backend;
  - training;
  - paper;
  - artifacts.
- excluir `.venv`, `__pycache__`, datasets y runs de búsquedas normales.
- definir un `README_ESTADO_ACTUAL.md` corto con qué está desplegado realmente.
- versionar contratos de API/modelo.
- automatizar generación de `campus_contract.dart`.
- usar Git en la raíz o repos por módulo.
- crear tags de entregas reproducibles.

## 26. Estado real del proyecto

### Implementado En Código

- App Flutter recompilada, APK debug instalada y smoke ONNX aprobado en S25 Ultra offline.
- Dos capturas reales con cámara interna/CERM y TTS audible confirmado por el usuario.
- Detector local Campus22, ONNX Runtime Android y selección local predeterminada implementados.
- Modelo ONNX FP32 y equivalencia de exportación verificados en PC.
- Captura y preprocesamiento de imagen.
- Cliente AWS con sync/async.
- Lambda/FastAPI.
- SageMaker serving.
- Validación de request/response.
- Reglas CERM.
- TTS/STT.
- OCR.
- Contactos/SOS.
- Ubicación/navegación básica.
- Historial/logging.
- Documentación de despliegue.
- Pruebas unitarias/integración locales.

### Implementado pero experimental o pendiente de validación física

- Detección + profundidad.
- Walking assist con tracking.
- Paridad de codecs/interpolación del preprocesamiento Dart y calidad de las 22 clases en campo; ejecución ARM64 ya verificada en este dispositivo.
- Calibración de distancia.
- Validación física ampliada en Samsung S25 Ultra: USB, STT, funciones auxiliares y estabilidad sostenida.
- Latencia real en AWS con carga.
- Dataset final aprobado de 22 clases.

### No demostrado como final

- Release final de datos aprobado y APK release/distribución; el debug local sí está compilado e instalado.
- Precisión de 22 clases.
- Seguridad certificada del camino.
- Medición exacta de distancia.
- Navegación interior accesible.
- Reducir la latencia del análisis continuo tras medir CPU, memoria y temperatura.

## 27. Riesgos técnicos

- Confundir presencia de 22 clases y paridad ONNX con precisión suficiente o certificación de seguridad.
- Usar métricas históricas de 10 clases para justificar Campus22.
- Presentar depth como distancia exacta.
- Entregar resultados tardíos si no se mantiene la lógica de generación/cancelación.
- Mezclar respaldos con app final.
- Perder trazabilidad de qué checkpoint está desplegado.
- Endpoint sin autenticación fuerte más allá de CIDR.
- Costo cloud si la infraestructura histórica sigue activa; usar modo local no apaga recursos externos.
- Generalizar las dos capturas iniciales a FPS, estabilidad, consumo o precisión sin un protocolo y anotaciones.
- Sobrecarga térmica/RAM por detector y Depth FP32 continuos; pendiente de medición sostenida.
- Dataset sin revisión humana completa.

## 28. Archivos clave para citar

Para la automatización e interfaz del 02/10/2026: [MAGICVISION_AUTOMATIC_UI_VALIDATION.md](MAGICVISION_AUTOMATIC_UI_VALIDATION.md), `lib/ui/vision_workspace.dart`, `lib/core/services/scene_narrator.dart`, `lib/core/services/walking_assist.dart` y [guía actual](01_app_magicvision_final/app_flutter_magicvision/docs/CONTINUOUS_YOLO26.md). Los paths `lib/` son relativos a la app.

Para el estado local actual: [MAGICVISION_LOCAL_INFERENCE_REPORT.md](MAGICVISION_LOCAL_INFERENCE_REPORT.md), [MAGICVISION_S25_VALIDATION.md](MAGICVISION_S25_VALIDATION.md), [PYTORCH_VS_ONNX_VALIDATION.md](01_app_magicvision_final/app_flutter_magicvision/PYTORCH_VS_ONNX_VALIDATION.md), `assets/models/model_config.json`, `tools/local_inference/checkpoint_before.json` y `tools/local_inference/artifacts/validation.json`. Los paths de assets/tools son relativos a la app. Los documentos anteriores siguientes contienen arquitectura/métricas históricas y no sustituyen esas evidencias.

App:

```text
01_app_magicvision_final/app_flutter_magicvision/lib/main.dart
01_app_magicvision_final/app_flutter_magicvision/pubspec.yaml
```

Servicios Flutter:

```text
lib/core/services/vision_analysis_service.dart
lib/core/services/aws_object_detection_service.dart
lib/core/services/risk_assessment_service.dart
lib/core/services/walking_assist.dart
lib/core/services/inference_image_processor.dart
lib/core/config/inference_image_config.dart
lib/core/config/campus_contract.dart
```

Backend:

```text
backend/lambda/api.py
backend/lambda/async_jobs.py
backend/sagemaker/serve.py
backend/template.yaml
backend/sagemaker/Dockerfile
backend/sagemaker/Dockerfile.depth
```

ML:

```text
magicvision_ml_improvement/configs/active_dataset.json
magicvision_ml_improvement/training/campus22_yolo26.yaml
magicvision_ml_improvement/reports/campus22_training_preflight.json
```

Documentación:

```text
LEEME_ESTRUCTURA.md
MAGICVISION_INFORME_COMPLETO_APP.md
MAGICVISION_DETECTION_DEPTH_V1.md
MAGICVISION_CAMPUS22_ENTRENAMIENTO.md
01_app_magicvision_final/app_flutter_magicvision/README.md
01_app_magicvision_final/app_flutter_magicvision/backend/README.md
```

## 29. Conclusión

MagicVision es un proyecto avanzado de asistencia visual con inferencia móvil local predeterminada y una arquitectura cloud conservada para comparación. La app no se limita a detectar objetos: integra cámara, voz, OCR, reglas de riesgo, modelos YOLO, logging, documentación científica y una línea experimental de profundidad.

La arquitectura separa app, inferencia, reglas, API histórica y entrenamiento; valida entradas y salidas, usa IDs de correlación y maneja cancelación. La ejecución local distribuye la carga de YOLO entre teléfonos. Compilación y ejecución Android offline inicial están verificadas. Faltan calidad por clase, regresión física completa y mediciones sostenidas de recursos para acreditar una versión final; autenticación/autoscaling aplican a la alternativa cloud, no son requisitos de una captura YOLO offline.

El punto más importante para defender técnicamente el proyecto es distinguir entre:

- **lo implementado en el flujo principal**: app Flutter + YOLO26m Campus22 ONNX FP32 local + CERM; debug instalado y ejecución inicial offline verificada;
- **lo verificado en PC**: checkpoint de 22 clases íntegro, exportación, 40 comparaciones, pruebas Python, análisis/tests Flutter y build;
- **lo verificado en S25 Ultra**: smoke nativo, dos capturas/CERM, TTS confirmado y observaciones iniciales de latencia/memoria/batería;
- **lo experimental o pendiente de calidad**: detector Campus22 como candidato, profundidad, tracking continuo y release revisado de datos;
- **la alternativa conservada**: AWS/Lambda/SageMaker, solo mediante selección explícita;
- **lo histórico**: métricas del modelo de 10 clases, respaldos y reportes anteriores.

Con esa separación, el proyecto tiene una base clara, defendible y extensible.
