# Inventario y funcionalidades reales

## 1. Alcance físico del repositorio

El inventario maestro generado antes de esta auditoría enumera individualmente todos los elementos existentes: **328.364 archivos**, **36.097 carpetas**, **364.461 elementos** y **57,16 GiB** lógicos, excluyendo el propio inventario para evitar autorreferencia. Véase `03_documentacion/INVENTARIO_MAESTRO_COMPLETO.md`. Esta auditoría no interpreta cada archivo de terceros como código propio: distingue fuente activa, datos, modelos, evidencias, builds, dependencias y respaldos.

| Bloque raíz | Responsabilidad | Autoridad/estado |
|---|---|---|
| `01_app_magicvision_final/` | APK 1.1.0/1.1.1 y proyecto Flutter/Android | **Aplicación activa** |
| `02_paper_metricas_modelo_final/` | Figuras y métricas de un experimento histórico de 10 clases | Evidencia histórica; no confundir con Campus22 |
| `03_documentacion/` | Informes, contratos, validaciones, consolidado e inventario | Evidencia y documentación |
| `04_entregables/` | ZIP AWS y hashes | Entregables históricos/opcionales |
| `05_modelos_base/` | Peso base YOLO26n | Modelo base, no app activa |
| `magicvision_ml_improvement/` | Datos, preparación, entrenamiento, evaluación, pruebas y reportes | Pipeline de ML activo/experimental |
| `90_respaldos/` | Copias de hitos anteriores | Histórico; no fuente vigente |
| `91_herramientas/` | Lanzadores anteriores y utilidades | Auxiliar/legado |
| `.android_tools/` | Flutter/SDK/JDK/ADB portables y APK de prueba | Toolchain generado/portable |
| `.venv_*`, `.local_onnx_packages`, `.campus22_packages` | Entornos y paquetes de terceros | Dependencias; no lógica propia |

## 2. Proyecto Android/Flutter activo

**Nombre visible:** MagicVision. **Package Dart:** `mi_app`. **Application ID:** `com.example.mi_app`. **Versión:** `1.1.1+3`. **Entry point:** `lib/main.dart::main()` → `YoloRealtimeApp` → `DetectorPage`. Evidencia: `pubspec.yaml`, `android/app/build.gradle.kts`, `android/app/src/main/AndroidManifest.xml`.

### 2.1 Árbol lógico y responsabilidades

| Ruta | Responsabilidad |
|---|---|
| `lib/main.dart` | Orquestación, ciclo de vida, permisos, comandos, OCR, GPS, navegación, SOS, persistencia y composición UI. |
| `lib/ui/vision_workspace.dart` | Pantalla única adaptable: cámara, estado, resultado, riesgo, controles y menú. |
| `lib/camera/` | Contrato, catálogo, selección persistente, Camera2 interna/USB y fotogramas JPEG/píxeles. |
| `lib/camera/persistent_internal_camera_source.dart` | Fuente Android con textura continua, orientación propia del preview y capturas solicitadas. |
| `lib/core/services/assistance_preferences.dart` | Clases excluidas, pantalla, voz, hápticos, cuadros/etiquetas/porcentajes y captura directa persistentes. |
| `lib/core/services/assistance_runtime.dart` | Estado real del servicio de fondo, errores y parada desde notificación. |
| `lib/core/services/assistance_commands.dart` | Órdenes explícitas de cámara, clases y ajustes. |
| `lib/core/services/distance_wording.dart` | Redacción que distingue aproximación del modelo y calibración. |
| `lib/core/services/track_assignment.dart` | Asignación global por IoU. |
| `lib/core/services/perception_quality.dart` | Avisos heurísticos de luz y detalle; no estima exactitud del detector. |
| `lib/ui/assistance_settings_sheet.dart` | Ajustes de asistencia y las 22 casillas de clases. |
| `lib/ui/camera_settings_sheet.dart`, `detection_geometry.dart` | Selector de dispositivos/modos y geometría `cover`/`contain` de cajas. |
| `lib/audio/audio_input_source.dart` | Selección/preparación de micrófono, incluido puente USB con fallback. |
| `lib/core/config/` | Contrato Campus22/CERM, configuración local y límites de imagen. |
| `lib/core/models/` | DTO de detección, respuesta y resultado de análisis. |
| `lib/core/services/vision_analysis_service.dart` | Pipeline transaccional captura→inferencia→validación→CERM→log. |
| `lib/core/services/local_object_detection_service.dart` | Carga/configuración local, canal nativo, pre/postproceso y fusión Depth. |
| `lib/core/services/local_yolo_processing.dart` | Decodificación, orientación, letterbox, tensor NCHW y cajas. |
| `lib/core/services/local_depth_processing.dart` | Muestreo robusto de ROI de profundidad y estado estimado/no calibrado. |
| `lib/core/services/walking_assist.dart` | Tracker, CERM, alert manager y bucle continuo. |
| `lib/core/services/scene_narrator.dart` | Resumen/supresión temporal de narración. |
| `lib/core/services/speech_session.dart` | Serialización, reemplazo y cancelación de TTS. |
| `lib/core/services/aws_object_detection_service.dart` | Cliente HTTPS síncrono/asíncrono opcional. |
| `lib/core/services/capture_archive.dart` | Archivo consentido y limitado de capturas; desactivado por defecto. |
| `lib/core/services/experimental_logger.dart` | JSONL técnico rotativo en almacenamiento privado. |
| `android/.../LocalInferenceBridge.kt` | ONNX Runtime, caché con hash, sesiones CPU, inferencia y liberación. |
| `android/.../UsbCameraBridge.kt` | Cámara UVC, permisos USB, captura y eventos attach/detach. |
| `android/.../MainActivity.kt` | Canales, cámara y servicio según visibilidad/ciclo de vida. |
| `android/.../PersistentCameraBridge.kt` | Camera2, ImageReader YUV420, preview, JPEG/NV21 y sesión sin preview al bloquear. |
| `android/.../CameraCatalogBridge.kt` | Cámaras internas y UVC reales, modos YUV420 y eventos de disponibilidad. |
| `android/.../AssistanceRuntimeBridge.kt`, `AssistanceRuntimeService.kt` | Servicio foreground cámara/micrófono, notificación y wake lock. |
| `backend/` | API Lambda/FastAPI, trabajos S3 y contenedor SageMaker; ruta remota opcional. |
| `test/` | Pruebas unitarias/widget e integración opt-in; incluye cámaras, preferencias, clases, grupos y overlay. Último registro: 159 aprobadas y una omitida. |
| `integration_test/local_onnx_android_test.dart` | Smoke test Android real de ONNX local. |
| `tools/local_inference/` | Exportación, paridad, verificación APK y artefactos. |
| `assets/models/` | Dos ONNX, etiquetas y contratos JSON empaquetados. |
| `assets/mobilevlm/` | 694 archivos, ~2,12 GB; no declarado en `pubspec.yaml`, sin conexión activa. |

### 2.2 Tecnologías verificadas

| Capa | Tecnología/versión | Evidencia |
|---|---|---|
| UI/app | Flutter 3.35.3 y Dart 3.9.2 en toolchain; SDK `^3.9.2` | `.android_tools`; `pubspec.yaml` |
| Android | minSdk 24; AGP 8.9.1; Kotlin 2.1.0; Java 11; Gradle wrapper 8.12 | archivos Gradle |
| Inferencia móvil | ONNX Runtime Android 1.23.2, `CPUExecutionProvider` | `build.gradle.kts`; config; puente Kotlin |
| Cámara | Camera2 nativo en Android; `camera 0.12.0+1` para catálogo/otras plataformas; UVCAndroid 1.0.13 | `PersistentCameraBridge`; `pubspec.yaml`; Gradle |
| OCR | Google ML Kit Text Recognition 0.15.1, script Latin | `pubspec.yaml`; `_textRecognizer` |
| Voz | `speech_to_text 7.3.0`; `flutter_tts 4.2.5` | `pubspec.yaml`; `main.dart` |
| Ubicación | geolocator 14.0.2; geocoding 4.0.0 | `pubspec.yaml`; navegación |
| Persistencia/compartir | shared_preferences 2.5.5; path_provider 2.1.5; share_plus 12.0.2 | `pubspec.yaml` |
| Red | http 1.6.0; API HTTPS opcional | AWS service |
| ML de escritorio | Python, PyTorch/Ultralytics, OpenCV/NumPy/pytest | `magicvision_ml_improvement` y entornos |

## 3. Tabla exhaustiva de funcionalidades

| Funcionalidad | Problema/objetivo | Entrada | Procesamiento | Salida | Estado | Responsable/evidencia |
|---|---|---|---|---|---|---|
| Inicio Android | Arrancar asistencia | Lanzamiento | `main()` y `DetectorPage.initState` | UI + inicialización | IMPLEMENTADO | `lib/main.dart` |
| Permiso de cámara | Acceder a imagen | Solicitud Android | `Permission.camera.request()` | Continuación o estado denegado | IMPLEMENTADO | `_start()` |
| Cámara interna | Capturar entorno | Sensor Camera2 | YUV420 continuo, textura y copia a JPEG/NV21 bajo demanda | vídeo y frame propio | IMPLEMENTADO | `PersistentInternalCameraSource`; `PersistentCameraBridge` |
| Cámara USB/UVC | Cámara externa | USB host/UVC | Canal Kotlin, permisos, captura | JPEG/eventos | IMPLEMENTADO; físico NO VERIFICADO actual | `UsbCameraSource`; `UsbCameraBridge.kt` |
| Asistencia continua | Analizar sin pulsar botón | App visible o servicio activo; cámara lista | `WalkingAssistLoop`, una captura en curso | Escena/alertas | IMPLEMENTADO | `_canAssist`; `_syncContinuousAnalysis`; intervalo nominal 1000 ms, sin cola |
| Selección de cámara | Elegir fuente y perfil | Catálogo real | Cierra fuente previa, invalida resultado y conserva ORT | Cámara seleccionada/persistencia | IMPLEMENTADO | `SelectableCameraSource`; `CameraSettingsSheet` |
| Vídeo con cuadros y porcentajes | Evitar foto congelada al recibir resultados | Textura + detecciones vigentes | Capa `cover` independiente del vídeo | Bounding boxes, etiquetas, score | IMPLEMENTADO; observación física final pendiente | `LiveDetectionPreview`; `DetectionPainter` |
| Inspección de captura | Comprobar cajas en sus píxeles exactos | `AnalyzedCapture` | Diálogo `contain`, asistencia pausada | Foto anotada con hora | IMPLEMENTADO | `_showAnalyzedCapture` |
| Exclusión de clases | Reducir avisos no deseados | 22 casillas / órdenes de voz | Filtro después del detector+Depth y antes de CERM | Resultados, cajas y avisos filtrados | IMPLEMENTADO | `setExcludedClasses`; `DetectionResponse.excludingClasses` |
| Pantalla encendida | Evitar apagado por inactividad | Preferencia y cámara lista | `FLAG_KEEP_SCREEN_ON` | Vídeo visible mientras se usa | IMPLEMENTADO | `AssistanceRuntimeBridge` |
| Pantalla bloqueada | Continuar sesión iniciada visible | Asistencia continua en modo peligro | FGS, notificación, wake lock y lector sin preview | Inferencia y ruta TTS activas | IMPLEMENTADO; inferencia puntual observada, audio/USB no verificados | `AssistanceRuntimeService`; `MainActivity.onStop` |
| Consulta “¿Qué ves?” | Descripción a demanda | Botón/comando | Pausa temporal del bucle y pipeline | Texto/UI/TTS | IMPLEMENTADO | `_describeSceneDetections` |
| Detección Campus22 | Localizar objetos/peligros | Tensor RGB 640² | YOLO26m ONNX CPU | cajas, clase, confianza | IMPLEMENTADO | `best.onnx`; `LocalInferenceBridge` |
| Personas/vehículos | Presencia y posible riesgo | Imagen | Clases 0–4 | detecciones | IMPLEMENTADO | `labels.txt`; config |
| Escaleras | Desnivel/escalera visible | Imagen | clase `stairs` + ROI/regla geométrica | riesgo/alerta | IMPLEMENTADO, exactitud en campo NO VERIFICADA | clase 5; CERM |
| Baches/bordillos/rampas | Obstáculo de suelo | Imagen | `pothole`, `curb_step`, `ramp`; ROI suelo | riesgo/alerta | IMPLEMENTADO | Campus22/CERM |
| Puertas/vidrio | Paso/obstáculo frontal | Imagen | `door`, `glass_door`; regla de área central | riesgo | IMPLEMENTADO; transparencia incierta | `CampusRiskEngine` |
| Barreras/conos/obstáculos | Construcción/obstrucción | Imagen | clases Campus22 | alerta priorizada | IMPLEMENTADO | contrato y detector |
| Extintor/señal/pasamanos | Contexto universitario | Imagen | detección; prioridad contextual | información, usualmente riesgo bajo | IMPLEMENTADO; extintor no evaluable held-out | contrato |
| Preprocesamiento | Ajustar entrada al ONNX | JPEG | orientación, RGB, letterbox 640, pad 114, bilinear, `/255`, NCHW | Float32 `[1,3,640,640]` | IMPLEMENTADO | `prepareLocalTensor` |
| Posprocesamiento | Convertir salida en objetos | `[1,300,6]` | finitud, umbral >0,30, clase/rango, desletterbox | detecciones normalizadas | IMPLEMENTADO | `decodeLocalYoloOutput` |
| NMS | Suprimir duplicados | cajas YOLO | No hay NMS Dart; contrato afirma no requerido | — | NO ENCONTRADO/CONTRATO AMBIGUO | `nms_in_graph=false`, `requires_nms=false` |
| Profundidad | Estimar cercanía monocular | mismo tensor 640² | segundo ONNX solo si hay detección; ROI y percentil | `distanceRawM`, status estimated | IMPLEMENTADO COMO ESTIMACIÓN | `fuseLocalDepth` |
| Distancia calibrada | Medir metros por cámara | mapa depth+calibración | calibración específica | `distanceM` | NO ENCONTRADO | `camera_calibration=null` |
| Seguimiento | Asociar objetos entre cuadros | cajas sucesivas | misma clase, asignación global IoU ≥0,30, gap 3 s | track ID/historial | IMPLEMENTADO HEURÍSTICO | `CampusTracker`; `assignTracks` |
| Acercamiento | Detectar reducción de distancia | ≥3 muestras/≥800 ms | caída ≥0,4 de la estimación | bonus de prioridad | IMPLEMENTADO | política `tracking` |
| CERM | Traducir detecciones a riesgo | clase, bbox, confianza, rango, track | reglas geométricas/de distancia/prioridad | low/medium/high/critical | IMPLEMENTADO HEURÍSTICO | `CampusRiskEngine` |
| Supresión de alertas | Reducir repetición | riesgo/dirección/track/tiempo | 20 s para personas por dirección; 7 s demás clases; escalada o caída ≥1 m; máx. 2 | selección | IMPLEMENTADO | `CampusAlertManager` |
| Narración de escena | Resumir sin enumerar multitudes | peligros evaluados | top 2, personas agrupadas por dirección; firma 3/12 s y 20 s estable para personas | texto | IMPLEMENTADO | `SceneNarrator`; `groupedHazardMessages` |
| Distancia aproximada hablada | Informar cercanía estimada | `estimated` válido o `calibrated` | Redondeo y procedencia explícita | «2 metros estimados»; nunca metros inventados de escala desconocida | IMPLEMENTADO, error métrico NO VERIFICADO | `distance_wording.dart`; `Detection.approximateDistanceM` |
| Hápticos y voz ajustable | Personalizar avisos | Preferencias | Vibración opcional, rate 0,35–0,65, mensajes breves/detallados | Voz/háptico configurados | IMPLEMENTADO; experiencia física no evaluada | `AssistanceSettingsSheet`; `onScene` |
| Calidad de captura | Informar poca luz o detalle | Imagen preparada | Heurísticas de luminosidad/saturación/detalle | Aviso complementario | IMPLEMENTADO HEURÍSTICO | `perception_quality.dart` |
| Captura directa | Evitar JPEG de entrada | Píxeles YUV/NV21/BGRA | Copia de planos, orientación y preparación en isolate | mismo tensor FP32 | EXPERIMENTAL, desactivada por defecto | `camera_pixel_frame.dart`; `camera_pixel_decoder.dart`; `preparePixels` |
| TTS | Comunicar sin mirar pantalla | texto español | motor del sistema, rate 0,51/pitch 1,04 | audio | IMPLEMENTADO | `_setupVoiceOutput`; `SpeechSession` |
| Silenciar/cancelar voz | Control de audio | botón/comando | detiene/reemplaza sesión | silencio/nueva voz | IMPLEMENTADO | `_stopSpeaking`; `SpeechSession` |
| STT | Control manos libres | micrófono | reconocimiento español, parcial/dictado | comando normalizado | IMPLEMENTADO; offline dependiente del dispositivo | `_setupSpeechCommands` |
| OCR | Leer texto impreso | captura JPEG temporal | ML Kit Latin | texto UI/TTS | IMPLEMENTADO | `_captureAndReadText` |
| Ubicación actual | Orientación contextual | GPS | permisos, posición y geocodificación | dirección hablada | IMPLEMENTADO | `_currentPosition`, `_speakCurrentLocation` |
| Navegación interna | Aproximar dirección a destino | voz+GPS+geocoding | distancia y bearing recto; cue cada 12 s | indicaciones cardinales | PARCIALMENTE IMPLEMENTADO | no usa motor de rutas |
| Abrir Google Maps | Delegar ruta completa | destino/coordenadas | URI externa | app de mapas | IMPLEMENTADO, depende de app/red | `_openCurrentRouteInMaps` |
| Contactos | Llamadas/mensajes accesibles | voz/formulario | validación y SharedPreferences | lista local | IMPLEMENTADO | `VoiceContact`; diálogos |
| SOS | Solicitar ayuda | comando/botón+contacto | ubicación; abre WhatsApp y luego `tel:` | borrador/llamada externa | PARCIALMENTE IMPLEMENTADO | `_triggerSos` |
| Historial | Trazabilidad de comandos/resultados | acciones manuales | JSON en SharedPreferences; máximo 250 | diálogo/exportación TXT | IMPLEMENTADO | `_load/_saveCommandHistory` |
| Recordatorios/temporizador | Ayuda cotidiana | comando de voz | Timer en memoria | TTS al vencer | IMPLEMENTADO EN SESIÓN | `VoiceReminder`; no persistente |
| Logging experimental | Diagnóstico | metadatos de cada ciclo | JSONL privado, rotación ~10 MB | `inference.jsonl` | IMPLEMENTADO | `ExperimentalLogger` |
| Dataset de captura | Recoger evidencia consentida | JPEG+metadatos | flags de compilación, consentimiento, máximo 100, saneamiento | archivo privado | IMPLEMENTADO, DESACTIVADO POR DEFECTO | `CaptureArchive` |
| Inferencia AWS | Descargar cálculo del móvil | JPEG HTTPS | POST/async poll; Lambda/SageMaker | detecciones/Depth opcional | EXPERIMENTAL/OPCIONAL | `INFERENCE_MODE=aws` |
| Fallback local↔remoto | Continuidad automática | fallo de una ruta | conmutación | ruta alterna | NO ENCONTRADO | Factory elige una sola ruta por compilación |
| Almacenamiento cloud de usuario | Historial/contactos remotos | datos personales | base remota | sincronización | NO ENCONTRADO | Persistencia observada es local |
| VLM descriptivo | Descripción generativa | imagen+modelo LFM | inferencia VLM | texto libre | NO ENCONTRADO EN FLUJO ACTIVO | archivos huérfanos en `assets/mobilevlm` |

## 4. Permisos y configuración

`AndroidManifest.xml` declara cámara, micrófono, Internet, ubicación fina/gruesa, `FOREGROUND_SERVICE`, sus tipos cámara/micrófono, `WAKE_LOCK` y `POST_NOTIFICATIONS`. Tanto cámara como USB host son opcionales (`required=false`). `AssistanceRuntimeService` no está exportado y usa `stopWithTask=true`. El tipo micrófono se activa solo con su permiso concedido. `usesCleartextTraffic=true` sigue permitido globalmente, aunque el cliente AWS exige HTTPS. La actividad es `singleTop`, launcher exportado y receptora de eventos USB.

Los conteos físicos de la sección 1 corresponden al inventario previo, no a un nuevo censo tras añadir estos archivos. Las rutas Kotlin abreviadas `android/.../` se resuelven en `android/app/src/main/kotlin/com/example/mi_app/` dentro de la app.

Los permisos se solicitan por función. La cámara se exige al inicio; micrófono y ubicación siguen sus flujos. La denegación de cámara impide el análisis visual. El fallo del modelo local no impide mantener la cámara para OCR, según `VisionAnalysisService.initialize()`.

## 5. Local, remoto e híbrido

- **Predeterminado:** local (`INFERENCE_MODE=local`), modelos ONNX empaquetados, sin envío de fotografías para detección.
- **Remoto:** AWS solo mediante `--dart-define=INFERENCE_MODE=aws` y `API_BASE_URL=https://...`; no hay activación automática.
- **Híbrido:** navegación/geocoding, WhatsApp/llamada, reconocimiento de voz o mapas pueden depender de servicios del dispositivo/red, pero la cadena detector+Depth+CERM local no.
- **Fallback automático:** NO ENCONTRADO.

## 6. Componentes aislados o históricos

| Elemento | Clasificación | Justificación |
|---|---|---|
| `assets/mobilevlm/lfm2-vl-1.6b` | DESCONectado/histórico | No declarado en assets Flutter ni referenciado por código activo. |
| `backend/` y ZIP AWS | EXPERIMENTAL/OPCIONAL | Código completo, pero ruta local es default y despliegue vivo no comprobado. |
| `tools/local_inference/artifacts_legacy10` | Histórico | Detector de 10 clases, no modelo Campus22 activo. |
| `02_paper_metricas_modelo_final` | Histórico | Métricas mejores pero de taxonomía/experimento diferente. |
| `build/`, `.dart_tool/`, `__pycache__`, `.pytest_cache` | Generado | No fuente autoritativa. |
| `90_respaldos` | Recuperación | Contiene estados anteriores; no se debe mezclar con el activo. |

## 7. Datos sensibles y privacidad

No se reproducen claves, tokens, números telefónicos, coordenadas ni capturas privadas. No se encontró una clave embebida en el cliente revisado. Contactos e historial se guardan localmente en SharedPreferences; los logs técnicos son privados a la app; captura de dataset está deshabilitada por defecto. Riesgos pendientes: SharedPreferences no equivale a almacenamiento cifrado, una exportación de historial sale del sandbox, la ruta AWS usa una whitelist CIDR pero no muestra autenticación de identidad por usuario, y ubicación/SOS transfieren información a aplicaciones externas cuando el usuario activa la función.

