# Arquitectura técnica real

## 1. Estilo arquitectónico observado

La app es un **monolito Flutter con servicios internos y puentes nativos Android**, no una arquitectura limpia estricta. Hay separación útil en cámara, modelos, configuración y servicios, pero `lib/main.dart` concentra ciclo de vida, comandos, OCR, ubicación, navegación, contactos, SOS, persistencia y parte de la presentación. El backend AWS es un subsistema opcional separado.

## 2. Capas y comunicación

| Capa | Componentes | Comunicación |
|---|---|---|
| Presentación | `DetectorPage`, `VisionWorkspace`, `LiveDetectionPreview`, `DetectionPainter`, paneles de cámaras/clases | Vídeo persistente y overlay del último análisis; inspector de foto exacta. |
| Orquestación | `_DetectorPageState`, `VisionAnalysisService`, `WalkingAssistLoop` | Futures, timers, callbacks, generaciones de cancelación. |
| Captura | `SelectableCameraSource`, `PersistentInternalCameraSource`, `UsbCameraSource` | Camera2/UVC nativos por canales; JPEG o píxeles propios, catálogo y perfil persistente. |
| Preprocesamiento | `InferenceImageProcessor`, `local_yolo_processing.dart`, `camera_pixel_decoder.dart` | JPEG o YUV/NV21/BGRA experimental → imagen preparada/tensor en isolate. |
| Política de usuario | `AssistancePreferences`, `DetectionResponse.excludingClasses` | Casillas/voz → clases persistentes → filtro previo a CERM/UI/TTS. |
| Continuidad Android | `AssistanceRuntime`, puente y servicio homónimos; `MainActivity` | Foreground service cámara/micrófono, notificación, wake lock y ciclo de vida. |
| Inferencia | `LocalObjectDetectionService`; `LocalInferenceBridge.kt`; `AwsObjectDetectionService` | MethodChannel local o HTTP(S) remoto. |
| Dominio/riesgo | DTO, `CampusTracker`, `CampusRiskEngine`, `CampusAlertManager`, `RiskAssessmentService` | Objetos tipados; reglas de contrato JSON embebido. |
| Salida auditiva | `SceneNarrator`, `SpeechSession`, `flutter_tts`, `speech_to_text` | Texto y callbacks; motor del sistema. |
| Persistencia | SharedPreferences, `ExperimentalLogger`, `CaptureArchive` | KV/JSON local, JSONL y archivos privados. |
| Servicios externos | Geolocator/geocoding, Maps/WhatsApp/teléfono; AWS opcional | Plugins/URI/HTTPS. |

## 3. Diagrama de componentes

```mermaid
flowchart TB
    subgraph UI[Presentación Flutter]
      DP[DetectorPage / estado]
      VW[VisionWorkspace]
      LP[LiveDetectionPreview y DetectionPainter]
      DIA[Contactos e historial]
    end
    subgraph APP[Orquestación]
      VAS[VisionAnalysisService]
      WAL[WalkingAssistLoop]
      SN[SceneNarrator]
      SS[SpeechSession]
    end
    subgraph CAP[Captura]
      SEL[SelectableCameraSource y catálogo]
      ICS[PersistentInternalCameraSource]
      C2[PersistentCameraBridge Camera2]
      UCS[UsbCameraSource]
      UVC[UsbCameraBridge Kotlin]
    end
    subgraph AI[Inferencia local]
      LODS[LocalObjectDetectionService]
      PRE[YOLO preprocess/postprocess]
      LIB[LocalInferenceBridge Kotlin]
      ORT[ONNX Runtime CPU]
      Y[best.onnx]
      DEP[yolo26m-depth.onnx]
    end
    subgraph DOMAIN[Dominio]
      TR[CampusTracker]
      RE[CampusRiskEngine/CERM]
      AM[CampusAlertManager]
    end
    subgraph DATA[Persistencia]
      SP[SharedPreferences]
      PREF[AssistancePreferences y clases]
      LOG[ExperimentalLogger JSONL]
      ARC[CaptureArchive opt-in]
    end
    subgraph REMOTE[AWS opcional]
      AWSCLI[AwsObjectDetectionService]
      APIGW[API Gateway/Lambda]
      SM[SageMaker + S3 jobs]
    end
    DP --> VW
    VW --> LP
    DP --> VAS
    DP --> WAL
    VAS --> SEL
    SEL --> ICS --> C2
    SEL --> UCS
    UCS --> UVC
    VAS --> LODS
    LODS --> PRE
    LODS --> LIB
    LIB --> ORT
    ORT --> Y
    ORT --> DEP
    WAL --> TR --> RE --> AM --> SN --> SS
    DP <--> SP
    DP <--> PREF
    PREF --> CF[Filtro de clases antes de CERM]
    VAS --> CF
    CF --> WAL
    CF --> LP
    C2 --> LP
    UVC --> LP
    DP --> RT[AssistanceRuntime]
    RT --> FGS[AssistanceRuntimeBridge y Service]
    FGS --> WL[Notificación y wake lock]
    FGS -. actividad oculta .-> C2
    VAS --> LOG
    VAS -. consentimiento y flags .-> ARC
    VAS -. modo aws .-> AWSCLI --> APIGW --> SM
```

## 4. Secuencia principal local

```mermaid
sequenceDiagram
    actor U as Usuario
    participant UI as DetectorPage
    participant Loop as WalkingAssistLoop
    participant Vision as VisionAnalysisService
    participant Cam as CameraSource
    participant Local as LocalObjectDetectionService
    participant Native as LocalInferenceBridge
    participant ORT as ONNX Runtime
    participant CERM as Tracker/CERM/Alerts
    participant TTS as SceneNarrator/SpeechSession
    participant Runtime as AssistanceRuntime/FGS

    U->>UI: Abre la app / concede cámara
    UI->>Vision: initialize()
    Vision->>Cam: initialize()
    Vision->>Local: ensureReady()/warmup
    Local->>Native: initialize(config, hashes)
    Native->>ORT: crear y calentar sesiones CPU
    UI->>Runtime: configurar desde actividad visible
    Runtime-->>UI: background_active o error
    UI->>Loop: start()
    loop Mientras disponible
      Loop->>Vision: analizar captura automática
      Vision->>Cam: captureFrame()
      Cam-->>Vision: JPEG o planos propios + timestamp
      Vision->>Local: detectPrepared(frame)
      Local->>Native: tensor Float32
      Native->>ORT: detector
      ORT-->>Native: [1,300,6]
      alt detecciones válidas
        Native->>ORT: profundidad
        ORT-->>Native: [1,1,640,640]
      else sin detecciones
        Native-->>Local: depth_skipped
      end
      Local-->>Vision: DetectionResponse
      Vision->>Vision: aplicar clases excluidas antes de CERM
      Vision-->>Loop: detecciones correlacionadas
      Loop->>CERM: update + assess + select
      CERM-->>UI: escena/resultado y personas agrupadas
      UI->>UI: mantener textura y actualizar overlay vigente
      CERM->>TTS: alertas priorizadas
      TTS-->>U: mensaje audible
    end
    opt bloqueo con servicio activo y asistencia habilitada
      UI->>Cam: retirar superficie visible; conservar lector
      Note over Loop,Runtime: La captura continúa sin renderizar vídeo
    end
    U->>UI: pausa / cierre / OCR
    UI->>Loop: stop()
    Loop->>Vision: cancel()
```

## 5. Estado y concurrencia

- `VisionAnalysisService` expone estados como cámara desconectada/conectando/lista, preparando, enviando, esperando, procesando, éxito, error y cancelado.
- Cada operación usa generación/correlación para impedir que una respuesta tardía actualice UI o TTS.
- `WalkingAssistLoop` usa `_busy` y `Timer`; nunca pretende procesar 30 FPS ni superponer capturas.
- El canal nativo tiene un executor de un hilo y sesiones ORT con ejecución secuencial. Detector y Depth no se ejecutan en paralelo en producción.
- El posprocesamiento costoso puede ejecutarse en isolate con `compute`, reduciendo bloqueo del isolate UI.
- La narración tiene su propia política temporal; el loop puede continuar mientras se reproduce voz, sujeto a `canDeliver`.

## 6. Memoria y ciclo de vida

`LocalInferenceBridge` copia modelos desde assets a archivos privados verificados por SHA-256/tamaño y conserva dos `OrtSession`. Esto evita recargar por cuadro, pero mantiene aproximadamente 170 MB de pesos FP32 más tensores/runtime. En la evidencia histórica el proceso completo alcanzó ~1.981 MiB PSS en una versión anterior que también incluía otros servicios; no puede atribuirse todo a YOLO.

`AssistanceRuntimeService` mantiene un `PARTIAL_WAKE_LOCK` con timeout de una hora, renovado cada 30 min, mientras la sesión está activa. Iniciado con actividad visible, permite a `_canAssist` conservar captura/voz en fondo. Camera2 cambia a ImageReader sin superficie de preview y UVC retira su superficie; se restauran al volver. Sin servicio, `MainActivity.onStop` suspende cámaras. La notificación permite detener; cierre de tarea/motor libera servicio y wake lock. Forzar detención/revocar permisos o matar el proceso no tienen continuidad garantizada. OCR no tiene sesión continua de fondo.

`FLAG_KEEP_SCREEN_ON` evita el apagado por inactividad dentro de la app, sin impedir el bloqueo manual. La rotación de `SurfaceTexture` y las dimensiones de preview son independientes de la rotación del frame de inferencia. Los archivos OCR se eliminan en `finally`; logger y archivo consentido mantienen sus límites existentes.

## 7. Arquitectura remota opcional

`ObjectDetectionFactory` decide **en compilación** entre local y AWS. La ruta AWS exige HTTPS, limita respuestas, aplica timeouts y correlación; puede usar endpoints v1/v2, jobs asíncronos con polling y cancelación DELETE. `backend/lambda/api.py` adapta HTTP a SageMaker; `async_jobs.py` usa S3 temporal; `backend/sagemaker/serve.py` carga detector/Depth. El repositorio contiene SAM/Docker/tests/artefactos, pero no demuestra que hoy exista un endpoint desplegado.

## 8. Persistencia

| Dato | Medio | Retención/alcance |
|---|---|---|
| Contactos y contacto SOS | SharedPreferences JSON | Persistente local; no cifrado explícito. |
| Historial de comandos/resultados | SharedPreferences JSON | Máximo 250 entradas; exportable. |
| Recordatorios/timers | Memoria | Se pierden al cerrar/reiniciar. |
| Metadatos de inferencia | JSONL en application support | Rotación aproximada 10 MB + anterior. |
| Fotografías de dataset | Archivos privados | Solo flags+consentimiento; máximo 100; default off. |
| Modelos | Assets + caché privada verificada | Persistentes por instalación. |
| Cámara y perfil | SharedPreferences | Selección por dispositivo; no hace fallback silencioso al desconectar. |
| Clases y asistencia | SharedPreferences | IDs excluidos, cuadros/etiquetas/porcentajes, pantalla, voz y captura directa. |

## 9. Deuda arquitectónica observable

1. `main.dart` tiene miles de líneas y demasiadas responsabilidades.
2. Hay dos rutas de evaluación de riesgo: análisis estático (`RiskAssessmentService`) y continuo (`WalkingAssistLoop`), basadas en el mismo motor pero con contextos distintos; exige pruebas de coherencia.
3. Configuración CERM vive como JSON embebido en Dart y copias Python/SageMaker; existe riesgo de deriva aunque haya pruebas de contrato.
4. La selección por `dart-define` evita fallback y dificulta probar una sola APK con políticas dinámicas.
5. Assets VLM desconectados, builds y backups dentro del workspace aumentan peso y ambigüedad.
6. No se observa inyección de dependencias formal ni gestor de estado; los tests usan fakes/adaptadores manuales.

## 10. Interfaces clave

- `CameraSource`: inicializar, capturar, preview, estados/eventos y dispose.
- `ObjectDetectionService`/`FrameDetectionService`: inferencia a partir de bytes o imagen preparada.
- `InferenceReadinessService`: readiness/warmup del modelo.
- `DetectionResponse`, `Detection`, `BoundingBox`: contrato validado de inferencia.
- `AnalysisResult`: riesgo/descripción/recomendación para UI.
- `WalkingAssistLoop.capture/deliver/onScene`: frontera del ciclo continuo.

