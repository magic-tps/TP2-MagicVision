# Flujo funcional completo

## 1. Flujo real desde el arranque hasta una alerta

1. Android inicia `lib/main.dart::main()`, monta `YoloRealtimeApp` y `DetectorPage`.
2. `DetectorPage.initState()` crea servicios de visión/voz, `AssistancePreferences`, `AssistanceRuntime` y `WalkingAssistLoop`. `SelectableCameraSource` restaura cámara/perfil; `CAMERA_SOURCE` solo aporta la preferencia inicial. La inferencia depende de `INFERENCE_MODE`, local por defecto.
3. `_start()` solicita permiso de cámara. Si se deniega, publica estado de error y no inicia visión.
4. `VisionAnalysisService.initialize()` inicializa la cámara. Para modo local llama readiness/warmup del detector; una falla del modelo conserva la cámara utilizable para OCR.
5. `_startVoiceAndPreferences()` carga preferencias —incluidas clases excluidas—, contactos e historial, configura TTS y solicita notificaciones/micrófono cuando corresponde. La escucha depende del motor del teléfono.
6. `_syncContinuousAnalysis()` inicia cuando cámara/modelos están listos, el modo es peligro, no hay diálogo y `_canAssist` es verdadero: app visible o servicio de asistencia activo. `_syncRuntime()` inicia el FGS desde la actividad visible y aplica la preferencia de pantalla encendida. Ambos ajustes están activados por defecto.
7. `WalkingAssistLoop._tick()` garantiza una sola captura en curso. No mantiene una cola; el siguiente tick se programa al terminar, compensando hasta el intervalo nominal de 1000 ms.
8. `_analyzeEnvironmentFromCamera(automatic:true)` delega a `VisionAnalysisService.analyzeCurrentFrame()`.
9. El servicio pide un frame reciente del lector continuo Camera2/UVC y lo recibe como JPEG; la opción experimental entrega píxeles propios sin JPEG de entrada. La textura continúa independientemente de la inferencia. Se registran identidad, tiempo y clases excluidas.
10. `InferenceImageProcessor` valida/ajusta la imagen. En local, `prepareLocalTensor()` decodifica, aplica orientación, letterbox 640×640, padding 114, RGB, bilinear y escala `/255` a NCHW Float32.
11. `LocalInferenceBridge.kt` ejecuta `best.onnx` con ONNX Runtime CPU. Las sesiones se cargan una vez y se reutilizan; el archivo se copia a caché privada solo después de verificar tamaño y SHA-256.
12. El resultado `[1,300,6]` se filtra por finitud, clase y confianza estrictamente mayor a 0,30; se eliminan padding/escala y se normalizan cajas. No se encontró NMS adicional.
13. Si no hay detecciones válidas, Kotlin marca `depth_skipped=true`. Si las hay, ejecuta `yolo26m-depth.onnx` sobre el mismo tensor.
14. `fuseLocalDepth()` toma una ROI por clase, muestrea hasta ~4096 puntos, admite valores 0,02–150, exige ≥8 válidos y fracción ≥0,5, recorta percentiles 5/95 y usa percentil 25. El valor se marca `estimated`; no es `distanceM` calibrada.
15. `DetectionResponse.excludingClasses` filtra la selección persistente antes de CERM. `RiskAssessmentService` evalúa el resultado manual; `CampusTracker` usa asignación global por clase/IoU, suaviza rango y detecta acercamiento en el bucle continuo.
16. `CampusAlertManager` selecciona máximo dos alertas y máximo una crítica. Cooldown general 7 s por track/clase; personas 20 s por dirección, independiente de IDs. Aumento de riesgo o caída de rango ≥1 m permiten aviso anticipado.
17. `SceneNarrator` agrupa personas actuales por dirección, resume máximo dos entradas, usa firma estable 12 s en general y 20 s para personas. Alertas altas/críticas pueden interrumpir. `distancePhrase` expresa estimaciones válidas como metros estimados, sin convertir profundidad desconocida en medición.
18. `LiveDetectionPreview` superpone los cuadros/porcentajes vigentes con `cover` sin sustituir el vídeo por una foto. La hora de último análisis informa su referencia; las cajas no predicen movimiento intermedio. `_showAnalyzedCapture` abre la foto exacta en `contain`. `SpeechSession` serializa/cancela TTS.
19. El bucle continúa mientras se mantengan disponibilidad y `_canAssist`. Al bloquear con FGS activo, Camera2 mantiene solo ImageReader y UVC retira la superficie de preview; al volver se restaura el vídeo. Tres errores consecutivos publican un estado recuperable.
20. Cambiar clases/cámara, desconexión o caducidad invalidan resultados. Pausa, OCR y diálogos detienen el análisis según su función; sin FGS, background suspende cámaras/voz. Detener desde notificación deshabilita asistencia y suspende cámaras ocultas. Cierre de tarea/motor libera servicio, wake lock, cámaras y canales; no hay arranque automático tras forzar detención.

## 2. Diagrama general

```mermaid
flowchart TD
    A[Android abre MagicVision] --> B[main → DetectorPage.initState]
    B --> C{Permiso de cámara}
    C -- Denegado --> E[Estado de error / sin visión]
    C -- Concedido --> D[Inicializar cámara]
    D --> M[Cargar y calentar ONNX local]
    M --> V[Configurar TTS, STT y preferencias]
    V --> BG[Configurar pantalla y servicio desde actividad visible]
    BG --> W{Visible o FGS activo, cámara lista, modo peligro}
    W -- No --> P[Esperar/reanudar]
    W -- Sí --> F[Solicitar frame reciente JPEG o píxeles opcionales]
    F --> G[Preparar imagen y tensor 640×640]
    G --> H[YOLO26m Campus22 CPU]
    H --> I[Filtrar y desletterbox]
    I --> J{¿Detecciones válidas?}
    J -- No --> K[Omitir Depth]
    J -- Sí --> L[YOLO26m Depth + fusión ROI]
    K --> CF[Excluir clases elegidas]
    L --> CF
    CF --> R[Asignación global IoU + CERM]
    R --> S[Priorización, cooldown y narración]
    S --> T[Overlay del último análisis + TTS sobre vídeo continuo]
    T --> W
    W -- Pausa, OCR o fondo sin servicio --> X[Cancelar e invalidar resultado]
    X --> P
    P --> W
```

## 3. Flujo de detección

```mermaid
flowchart LR
    JPEG[JPEG o planos propios de cámara] --> DECODE[Decodificar o convertir; aplicar orientación de captura]
    DECODE --> LB[Letterbox 640², pad 114]
    LB --> RGB[RGB Float32 NCHW /255]
    RGB --> ORT[best.onnx / ORT CPU]
    ORT --> OUT[output0: 1×300×6]
    OUT --> VALID[Finito, clase 0..21, score > 0.30]
    VALID --> BOX[xyxy: quitar padding, dividir gain, normalizar]
    BOX --> MAX[Máximo 100 detecciones]
    MAX --> DEP[Depth cuando hay detecciones válidas]
    DEP --> CF[Excluir clases de la preferencia]
    CF --> DTO[DetectionResponse filtrada para CERM y UI]
```

**Bloqueante:** la captura, preparación y detector se esperan secuencialmente por ciclo. El cálculo Dart pesado usa `compute` donde corresponde, pero el puente nativo usa un worker/sesiones secuenciales. **No hay NMS Dart**; el contrato declara salida end-to-end y `requires_nms=false` aun cuando `nms_in_graph=false`.

## 4. Flujo OCR

```mermaid
flowchart TD
    O1[Botón Leer un texto / comando] --> O2[Detener asistencia continua]
    O2 --> O3[Esperar que inferencia activa termine/cancele]
    O3 --> O4[Capturar JPEG]
    O4 --> O5[Escribir archivo temporal magicvision-captures]
    O5 --> O6[ML Kit TextRecognizer Latin]
    O6 --> O7{¿Texto no vacío?}
    O7 -- Sí --> O8[Mostrar y leer por TTS]
    O7 -- No --> O9[Mensaje: no se reconoció texto]
    O8 --> O10[Eliminar archivo temporal]
    O9 --> O10
    O10 --> O11[Continuar en modo lectura o volver al entorno]
```

La implementación está en `_enterReadingMode`, `_withCameraFile`, `_withImageFile` y `_captureAndReadText` de `lib/main.dart`. OCR no comparte el modelo YOLO y puede seguir disponible aunque falle su inicialización.

## 5. Flujo de profundidad

```mermaid
flowchart TD
    D1[Tensor exacto usado por detector] --> D2{¿Existe detección válida?}
    D2 -- No --> D3[depth_skipped=true]
    D2 -- Sí --> D4[yolo26m-depth.onnx CPU]
    D4 --> D5[Mapa 1×1×640×640]
    D5 --> D6[ROI según clase: default/ground/stairs/door]
    D6 --> D7[Muestreo acotado; válidos 0.02..150]
    D7 --> D8{≥8 y fracción válida ≥0.5}
    D8 -- No --> D9[depth_status=invalid_roi]
    D8 -- Sí --> D10[Trim p5-p95 + quantil p25]
    D10 --> D11[distanceRawM + status estimated]
    D11 --> D12[CERM usa aproximación con salvaguarda geométrica]
```

La salida se etiqueta como estimación por `pretrained_metric_scale`; el archivo declara `distance_units=uncalibrated` y no hay calibración de cámara. `distanceM` calibrada permanece nula.

## 6. Flujo de alertas

```mermaid
flowchart LR
    DET[Detecciones filtradas + rango estimado] --> TRK[Asignación global por clase e IoU ≥0.30]
    TRK --> SMOOTH[Mediana móvil; historia 5]
    SMOOTH --> APP[Acercamiento: 3 muestras, 800 ms, caída 0.4]
    APP --> CERM[CERM: clase + geometría + rango]
    CERM --> SCORE[rank×100 + prioridad + centro + acercamiento + confianza + cercanía]
    SCORE --> SORT[Orden descendente]
    SORT --> DUP{Cooldown 7 s general o 20 s personas sin cambio relevante}
    DUP -- Suprimir --> END[Sin mensaje]
    DUP -- Emitir --> CAP[Máx. 2; máx. 1 crítica]
    CAP --> NARR[SceneNarrator: firma 3/12 s y personas estables 20 s]
    NARR --> TTS[SpeechSession / TTS]
```

## 7. Paralelismo, exclusión y bloqueos

| Proceso | Relación real |
|---|---|
| Capturas continuas | Exclusión mutua mediante `_busy`; no se solapan ni encolan. |
| Detector y Depth móvil | Secuenciales; Depth se omite sin detecciones. |
| TTS y siguiente captura | La narración no tiene que bloquear la captura siguiente, pero se controla entrega para no saturar ni consumir cooldown indebidamente. |
| STT y TTS | `SpeechSession` y lógica principal evitan reemplazos/solapes; disponibilidad del motor es externa. |
| Consulta manual/OCR/diálogos | Pausas temporales del bucle; no cuentan como fallos. |
| AWS asíncrono | POST y polling con correlación; cancelación DELETE best-effort. No coexiste automáticamente con local. |
| UI | Mantiene vídeo y overlay del último análisis; la inspección muestra la foto exacta. El resultado expira a 5 s en la configuración principal. |

## 8. Pausa, cierre y recursos

- `AppLifecycleState` oculto permite continuidad solo si el FGS está activo y la sesión sigue habilitada; sin él detiene el bucle/voz y suspende cámaras. Al volver intenta resincronizar.
- `WalkingAssistLoop.stop()` incrementa generación, cancela timer/inferencia, limpia tracker/alertas y evita entrega tardía.
- `VisionAnalysisService.cancelAnalysis()` invalida la operación activa; respuestas caducadas o de otra generación no llegan a UI/TTS.
- `LocalInferenceBridge.destroy()` encola `closeSession()` en su worker y libera ambas `OrtSession` después de la inferencia activa.
- `dispose()` cancela navegación, recordatorios/timers, subscripciones, cámara, speech y reconocedor de texto.

## 9. Diferencias respecto al contexto inicial

- YOLO26m Campus22, ML Kit OCR, Depth, CERM, tracking, TTS/STT y ONNX Runtime Android **sí existen**.
- El camino predeterminado es **local**, no AWS.
- AWS se conserva como opción compilable, pero un despliegue vigente **NO FUE VERIFICADO**.
- El tracking no es un modelo; es IoU heurístico.
- CERM no es red neuronal; son reglas configuradas.
- La distancia no está calibrada.
- LFM/VLM no está conectado al producto actual.

