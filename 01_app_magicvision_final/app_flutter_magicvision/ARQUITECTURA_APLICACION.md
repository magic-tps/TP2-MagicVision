# Arquitectura de MagicVision

**Estado vigente: 5 de noviembre de 2026.** Las rutas siguientes se resuelven dentro de esta app. El [informe único completo](../../docs/auditoria_magicvision/AUDITORIA_TECNICA_COMPLETA_MAGICVISION.md) integra inventario, modelos, pruebas y limitaciones.

```mermaid
flowchart TD
    UI[DetectorPage y VisionWorkspace] --> SEL[SelectableCameraSource y catálogo]
    SEL --> C2[PersistentInternalCameraSource y Camera2 Kotlin]
    SEL --> UVC[UsbCameraSource y UsbCameraBridge]
    C2 --> VIDEO[Textura de vídeo continua]
    UVC --> VIDEO
    UI --> VA[VisionAnalysisService]
    VA --> FRAME[Frame reciente JPEG o planos propios opcionales]
    FRAME --> PRE[Preprocesamiento en isolate y tensor RGB 640x640 FP32]
    PRE --> LOCAL[LocalObjectDetectionService y LocalInferenceBridge]
    LOCAL --> YOLO[YOLO26m Campus22 ORT CPU]
    YOLO --> DEP[Depth cuando hay detecciones válidas]
    DEP --> FILTER[Excluir clases elegidas antes de CERM]
    FILTER --> RISK[RiskAssessmentService o tracker y CampusRiskEngine]
    RISK --> ALERT[CampusAlertManager y SceneNarrator]
    ALERT --> AUDIO[SpeechSession y TTS]
    FILTER --> BOX[LiveDetectionPreview y DetectionPainter]
    VIDEO --> BOX
    UI --> PREF[AssistancePreferences persistentes]
    PREF --> FILTER
    UI --> RT[AssistanceRuntime y puente Android]
    RT --> FGS[FGS con notificación y wake lock]
    VA -. INFERENCE_MODE aws .-> AWS[Cliente HTTPS y backend opcionales]
```

## Responsabilidades actuales

| Módulo | Responsabilidad y contrato |
|---|---|
| `SelectableCameraSource` / `CameraCatalog` | Catálogo interno/UVC, modo por cámara y cambio con invalidación de resultados; ORT se reutiliza. |
| `PersistentCameraBridge.kt` | Camera2 + ImageReader YUV420 continuo; copia solo el frame pedido, lo entrega como JPEG/NV21 y conserva sesión sin preview al bloquear. |
| `PersistentInternalCameraSource` | Separa `preview_rotation_degrees`/dimensiones de textura de `rotation_degrees` de los píxeles. No aplica dos veces la rotación del sensor ni el espejo frontal. |
| `LiveDetectionPreview` / `DetectionPainter` | Mantiene el vídeo montado; boxes/score del último análisis con `cover`. Inspector de captura exacta con `contain`. No predice movimiento intermedio. |
| `VisionAnalysisService` | Exclusión de solicitudes, correlación, freshness y filtro de clases antes de CERM/UI/TTS; cambios invalidan respuestas tardías. |
| `LocalObjectDetectionService` | Dos modelos ONNX FP32 empaquetados y fusión ROI; `ObjectDetectionFactory` elige local por defecto o AWS expresamente. |
| `CampusTracker` / `assignTracks` | Asignación global por clase+IoU ≥0,30, historia 5/gap 3 s; sin óptica de flujo ni predicción aprendida. |
| `CampusRiskEngine` | Riesgo heurístico de clase, geometría y rango; una estimación lejana no rebaja evidencia geométrica mayor. |
| `CampusAlertManager` / `SceneNarrator` | Personas agrupadas/deduplicadas por dirección durante 20 s; otras clases 7 s por track/clase; escaladas y caída de rango ≥1 m permiten aviso anticipado. |
| `distance_wording.dart` | Expresa `estimated` como metros estimados; conserva `distance_m` para calibración y no convierte escala desconocida en metros. |
| `AssistancePreferences` | Selección de clases, cámara/perfil mediante su fuente, cuadros, etiquetas, porcentajes, pantalla, hápticos, rate/verbosidad y ruta directa experimental. |
| `AssistanceRuntimeBridge/Service` | Inicio con actividad visible; FGS cámara/micrófono según permisos, notificación con Detener y wake lock renovable. |

## Ciclo de vida y concurrencia

`_canAssist` permite actividad visible o servicio activo. En fondo con sesión continua de peligro habilitada, `MainActivity.onStop` retira superficies visibles conservando lectura Camera2/UVC; al volver las restaura. Sin FGS suspende cámaras. `FLAG_KEEP_SCREEN_ON` evita apagado por inactividad cuando la cámara está lista y el ajuste está habilitado; el bloqueo manual sigue funcionando.

La notificación permite detener; cierre de tarea/motor libera servicio, cámaras y wake lock. El servicio no es un motor Flutter independiente ni se reinicia automáticamente al forzar detención. OCR y diálogos pausan el análisis según el flujo; no hay OCR continuo de fondo. Existe una inferencia por ciclo, con detector y Depth secuenciales; `compute` y ejecutores separan trabajo pesado del render. Servicio: captura máxima configurable 15 s por defecto; bucle/UI: 5 s.

## Datos, errores y estado de evidencia

Contactos/historial/preferencias usan almacenamiento local; `ExperimentalLogger` registra JSONL técnico limitado, incluyendo `excluded_class_ids`, `raw_detections_count` y conteo filtrado. `CaptureArchive` exige flags/consentimiento y mantiene sus límites. No se guardan imágenes por defecto. La captura directa experimental convierte planos propios al mismo tensor y no tiene paridad física de color demostrada por cámara.

La denegación de permisos, cámara desconectada, modelos ausentes/corruptos, caducidad y rechazo del FGS publican errores; no se sustituyen por resultados simulados. Las métricas de Campus22 y hashes no cambian con estos ajustes.

Evidencia reciente: 159 pruebas aprobadas, una omitida y analyze limpio; APK debug ARM64 instalada. Orientación trasera e inferencia puntual en reposo observadas; última superposición, audio bloqueado, USB y duración prolongada pendientes. Esta edición solo documenta esos registros. Véase [MEJORA_CAMARAS_YOLO.md](docs/MEJORA_CAMARAS_YOLO.md).

## Arquitectura histórica de la etapa cloud

El material siguiente se conserva como descripción de una etapa anterior. Sus menciones a AWS como implementación principal, `InternalCameraSource` de laboratorio, VLM y parada incondicional en `onStop` **no describen el flujo vigente** explicado arriba.

```text
Usuario (botón/voz)
  -> DetectorPage
  -> VisionAnalysisService.analyzeCurrentFrame() [exclusión de solicitudes]
       -> CameraSource / UsbCameraSource
            -> MethodChannel + EventChannel
            -> UsbCameraBridge / CameraHelper / Android USB Host
       -> InferenceImageProcessor (isolate: orientación, resize, JPEG)
       -> ObjectDetectionService / AwsObjectDetectionService (HTTPS multipart)
            -> API -> rol IAM -> SageMaker -> YOLO26m completo
       <- DetectionResponse [validación de id, dimensiones, confianza y bbox]
       -> CermDetectionMapper -> CermInput -> RiskAssessmentService
       <- AnalysisResult
  -> UI + TTS + historial existente
  -> ExperimentalLogger (metadatos; imágenes desactivadas por defecto)
```

## Límites de responsabilidad

`ObjectDetectionService` es la interfaz abstracta. `AwsObjectDetectionService` es la implementación principal; la UI no conoce protocolos de SageMaker ni carga modelos YOLO. Un request posee UUID, timeout total de red y cliente HTTP cancelable. No hay reintentos automáticos que dupliquen inferencias.

`CameraSource` separa inicialización, estado, preview, capturas y cierre. `UsbCameraSource` usa eventos nativos de conexión/desconexión. `InternalCameraSource` conserva una alternativa explícita para laboratorio; no se activa automáticamente si falta la Arducam. `frames` emite capturas solicitadas, no un flujo que suba vídeo.

El puente nativo abre una cámara UVC con `com.herohan:UVCAndroid:1.0.13`. USBMonitor utiliza `UsbManager` para permisos. Se comprueba la clase de vídeo en dispositivos e interfaces; no se inventa un VID/PID basándose en el sensor IMX219. La textura de preview permanece local. Un callback copia únicamente el frame solicitado; la codificación ocurre en un executor. Cada sesión y captura se invalidan al cerrar, desconectar o agotar su espera. `onStop` libera la cámara; `onStart` permite reabrirla.

## CERM y contexto semántico

CERM es el nombre de tesis para `RiskAssessmentService`. Recibe detecciones normalizadas y mantiene reglas de zona central/inferior, área aparente, múltiples peligros, niveles alto/medio/bajo y plantillas de recomendación. El cambio de fuente a `aws_sagemaker` no altera las reglas.

La dirección egocéntrica y la distancia aproximada pertenecen a funciones separadas de `main.dart`, conservadas para HUD y resúmenes semánticos. No se añade distancia física calibrada al CERM. Tampoco existe una clase llamada USCE: el contexto visual real se encuentra en `MobileVlmClient` y las funciones que anclan su texto a las detecciones.

OCR y VLM reciben archivos temporales porque sus APIs requieren rutas. Se eliminan en `finally`. El detector cloud trabaja en memoria. La voz, preferencias, contactos, SOS, geolocalización, navegación e historial conservan sus implementaciones anteriores.

## Estados

`cameraDisconnected -> cameraConnecting -> cameraReady -> capturing -> uploading -> processing -> resultReady`.
Cualquier operación puede terminar en `error` o `cameraDisconnected`. Una desconexión invalida la respuesta pendiente. `processing` indica recepción/validación y CERM; el protocolo de una sola respuesta no permite observar el instante exacto de inicio de cómputo remoto. Durante la espera se presenta "Analizando entorno".

No se confunden errores con listas vacías. Los mensajes de conexión se anuncian al cambiar de estado. Solo se admite un análisis activo. Las detecciones vencen tras la ventana de frescura existente y no se reutilizan para crear una recomendación nueva sin captura.

## Datos experimentales

Archivo privado de la app: `applicationSupportDirectory/experiments/inference.jsonl`. Incluye `request_id`, `timestamp` UTC, `camera_source`, `original_resolution`, `inference_resolution`, `jpeg_size_bytes`, `network_latency_ms`, `cloud_inference_ms`, `total_processing_ms`, `detections_count`, `risk_level`, `recommendation`; añade `status` y `error_code` si corresponde. Las métricas que no llegaron a calcularse se registran como null.

`original_resolution` es la resolución del frame capturado, no los 8 MP nominales del sensor. `network_latency_ms` mide la ida/vuelta HTTP completa e incluye backend e inferencia; no es latencia pura de transporte. `cloud_inference_ms` procede de SageMaker. `total_processing_ms` incluye captura, compresión, HTTP y CERM, pero excluye TTS y escritura del registro. Rotación de metadatos: dos archivos de aproximadamente 10 MB. `SAVE_DEBUG_IMAGES=true` permite conservar el JPEG optimizado para pruebas; no se activa por defecto.

## Fuentes técnicas

- [USB Host Android](https://developer.android.com/develop/connectivity/usb/host).
- [UVCAndroid y sus APIs](https://github.com/shiyinghan/UVCAndroid).
- [Política de audio USB Android](https://source.android.com/docs/core/audio/usb).
- [Entrada externa del reconocedor](https://developer.android.com/reference/android/speech/RecognizerIntent#EXTRA_AUDIO_SOURCE): no expuesta por la integración STT actual; su soporte depende del servicio de reconocimiento.
- [Contrato de contenedores SageMaker](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html).
- [Invocación del endpoint](https://docs.aws.amazon.com/boto3/latest/reference/services/sagemaker-runtime/client/invoke_endpoint.html).
- [YOLO26](https://docs.ultralytics.com/models/yolo26/).
