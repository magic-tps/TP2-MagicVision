# Auditoría técnica de MagicVision — resumen ejecutivo

**Fecha de corte:** 5 de noviembre de 2026 (America/Lima)  
**Base auditada:** código y artefactos existentes en `C:\Users\User\Desktop\Tomas\Tesis`  
**Aplicación autoritativa:** `01_app_magicvision_final/app_flutter_magicvision`  
**Alcance:** auditoría estática integral, revisión de evidencia histórica y regresión Flutter reproducida. No es una evaluación clínica, de orientación y movilidad, de accesibilidad con usuarios ni una certificación de seguridad.

## Dictamen

MagicVision es un **prototipo experimental Android de asistencia visual**, desarrollado con Flutter/Dart y puentes Kotlin. Su ruta predeterminada captura imágenes de cámara, ejecuta localmente un detector YOLO26m Campus22 y, cuando hay detecciones válidas, un modelo monocular YOLO26m Depth mediante ONNX Runtime CPU. Después aplica seguimiento heurístico por IoU, un motor contextual de riesgo CERM, priorización/cooldown de alertas y salida visual/TTS. También incorpora OCR con ML Kit, comandos de voz, ubicación y orientación directa a un destino, contactos, historial y un flujo SOS mediado por aplicaciones externas.

El núcleo local está **IMPLEMENTADO** y tiene pruebas automatizadas. La alternativa AWS está **IMPLEMENTADA EN CÓDIGO, PERO NO VERIFICADA COMO DESPLIEGUE ACTIVO**. Los archivos de un VLM LFM2-VL permanecen físicamente en `assets/mobilevlm`, pero no figuran en `pubspec.yaml`, no hay referencias en `lib`/Android y no se empaquetan en la aplicación actual: se clasifican como **ARTEFACTO HISTÓRICO/DESCONECTADO**.

El sistema **no está listo para producción ni para afirmar movilidad segura**. La profundidad es una estimación monocular no calibrada para la cámara; la calidad Campus22 se evaluó sobre datos mayoritariamente heredados; una clase no es evaluable en validación/prueba; existen latencias altas en evidencia de teléfono; no hay protocolo sostenido de batería/RAM/FPS, estudio con usuarios, validación de accesibilidad ni evaluación ética de orientación y movilidad.

## Estado por subsistema

| Subsistema | Estado auditado | Evidencia principal | Observación crítica |
|---|---|---|---|
| Cámara interna | IMPLEMENTADO | `persistent_internal_camera_source.dart`; `PersistentCameraBridge.kt`; `_start` | Camera2 continuo; orientación de preview separada de captura; selección en ejecución. |
| Cámara USB/UVC | IMPLEMENTADO, VALIDACIÓN FÍSICA ACTUAL NO ENCONTRADA | `usb_camera_source.dart`; `UsbCameraBridge.kt` | Seleccionable en ejecución; `CAMERA_SOURCE=usb` solo define preferencia inicial. |
| Vídeo y cuadros | IMPLEMENTADO; última superposición física NO VERIFICADA | `LiveDetectionPreview`; `DetectionPainter` | Vídeo continuo, cuadros/porcentajes del último análisis, inspector de captura exacta. |
| Filtro de clases | IMPLEMENTADO | `AssistancePreferences`; `VisionAnalysisService.setExcludedClasses` | Persistente, 22 casillas y control por voz; filtro posterior a inferencia. |
| Pantalla bloqueada | IMPLEMENTADO, COMPROBACIÓN FÍSICA PUNTUAL | `AssistanceRuntimeService`; `_canAssist`; `MainActivity.onStop` | Tres ciclos nuevos en `Dozing`; no demuestra estabilidad prolongada ni audio/USB. |
| Detección Campus22 | IMPLEMENTADO | `LocalObjectDetectionService`; `LocalInferenceBridge.kt`; `assets/models/best.onnx` | 22 clases, FP32, CPU, umbral 0,30. |
| Profundidad monocular | IMPLEMENTADO COMO ESTIMACIÓN | `local_depth_processing.dart`; `yolo26m-depth.onnx`; `depth_config.json` | `camera_calibration=null`; no es distancia métrica certificada. |
| CERM/riesgo | IMPLEMENTADO, HEURÍSTICO | `walking_assist.dart`; `campus_contract.dart` | No es un modelo aprendido. |
| Seguimiento temporal | IMPLEMENTADO, HEURÍSTICO | `CampusTracker`; `track_assignment.dart::assignTracks` | Asignación global por clase+IoU; no es ByteTrack/DeepSORT. |
| Alertas/TTS | IMPLEMENTADO | `CampusAlertManager`; `SceneNarrator`; `SpeechSession`; `flutter_tts` | Cooldown y supresión, sin evaluación formal de carga cognitiva. |
| STT/comandos | IMPLEMENTADO | `main.dart::_setupSpeechCommands`, `_handleVoiceCommand` | Disponibilidad offline depende del motor/idioma del dispositivo; NO VERIFICADO de forma completa. |
| OCR | IMPLEMENTADO | `main.dart::_captureAndReadText`; ML Kit Latin | Prueba física y exactitud OCR actual: NO VERIFICADAS. |
| Navegación | PARCIALMENTE IMPLEMENTADO | `main.dart::_startInternalNavigation`, `_buildNavigationSnapshot` | Orientación por distancia/rumbo; no calcula ruta peatonal giro a giro. |
| SOS | PARCIALMENTE IMPLEMENTADO | `main.dart::_triggerSos` | Abre WhatsApp y llamada; el usuario/app externa completa las acciones. |
| Persistencia | IMPLEMENTADO | SharedPreferences, `ExperimentalLogger`, `CaptureArchive` | Contactos/historial locales; JSONL técnico; imágenes desactivadas por defecto. |
| AWS | EXPERIMENTAL/OPCIONAL | `AwsObjectDetectionService`; `backend/` | Selección por compilación; despliegue vivo NO VERIFICADO. |
| VLM/LFM/Cactus | NO CONECTADO | `assets/mobilevlm` existe; ausencia en `pubspec.yaml` y código activo | No forma parte del flujo vigente. |

## Resultados cuantitativos que sí pueden citarse

| Resultado | Tipo de evidencia | Valor | Límite de interpretación |
|---|---|---:|---|
| Regresión Flutter inicial | **REPRODUCIDA en auditoría original** | 117 aprobadas, 1 omitida, 0 fallos | Estado previo al desarrollo posterior. |
| Regresión Flutter vigente | **REGISTRO DE EJECUCIÓN DEL DESARROLLO** | 159 aprobadas, 1 omitida, 0 fallos | `.dart_tool/classes_tests.log`; no reejecutada para editar documentos. |
| Análisis estático Flutter | **REPRODUCIDO** | `No issues found` | No sustituye revisión de arquitectura/seguridad. |
| Campus22, mejor época 78 | **DOCUMENTADO EN ARTEFACTO** | P 0,57324; R 0,44303; mAP50 0,45257; mAP50-95 0,26854 | Dataset experimental con anotaciones heredadas. |
| Split Campus22 | **DOCUMENTADO** | 16.570 train; 5.238 val; 2.418 test | `fire_extinguisher` ausente de val/test. |
| Paridad PyTorch–ONNX | **DOCUMENTADO** | 40 imágenes; 89/89 detecciones; `passed=true` | Demuestra equivalencia de exportación, no exactitud respecto a ground truth. |
| Latencia ONNX PC CPU | **DOCUMENTADO** | media 135,92 ms (130,19–144,15) | Solo detector y equipo de PC del artefacto. |
| Muestra S25 automática | **DOCUMENTADO, HISTÓRICO** | total mediana 2.179,2 ms; 10 muestras | APK debug, escenas no controladas; no FPS sostenido. |
| Dos capturas S25 previas | **DOCUMENTADO, HISTÓRICO** | total 2.522,6 y 1.962,5 ms | Corresponden a una versión anterior; no atribuir a la actual. |

## Principales hallazgos críticos

1. **Calidad de percepción insuficientemente validada (ALTA):** recall 0,44303 en el mejor registro agregado; faltan resultados por clase plenamente revisados y `fire_extinguisher` no tiene conjunto retenido.
2. **Profundidad no calibrada (ALTA):** el contrato declara `distance_units: uncalibrated` y `camera_calibration: null`; hablar de metros medidos sería incorrecto.
3. **Rendimiento móvil limitado (ALTA):** una muestra debug de S25 registró medianas de ~2,18 s por ciclo; el intervalo nominal de 1 s no implica 1 FPS cuando el procesamiento tarda más.
4. **Distribución Android no endurecida (ALTA):** la variante `release` usa firma debug y no minimiza; `usesCleartextTraffic=true` amplía superficie innecesaria.
5. **Evidencia de usuario/accesibilidad ausente (ALTA):** no se encontraron ensayos formales con personas con discapacidad visual, profesionales de orientación y movilidad ni evaluación de carga de alertas.
6. **Backend remoto sin autenticación de identidad visible (ALTA si se despliega públicamente):** el SAM limita el API por CIDR y throttling, pero el cliente no agrega credenciales y no se observa authorizer por usuario; estado real de despliegue NO VERIFICADO.
7. **Seguimiento heurístico (MEDIA):** la asignación global por IoU reduce ambigüedades del algoritmo codicioso previo, pero siguen posibles cambios de ID ante oclusión, cruces o movimiento rápido. Personas se deduplican también por dirección, con 20 s de cooldown.
8. **Contrato de posprocesamiento ambiguo (MEDIA):** `nms_in_graph=false` y `requires_nms=false`; el `iou_threshold=0.65` no se aplica en Dart.
9. **Dependencias con versiones posteriores disponibles (MEDIA):** la resolución reportó 75 paquetes con versiones incompatibles más nuevas; no se recomienda actualizar sin matriz de regresión.
10. **Repositorio voluminoso y con duplicación histórica (MEDIA):** 57,16 GiB, entornos, builds, backups y assets no activos dificultan reproducibilidad y gobierno.

## Conclusión académica

La revisión actual incorpora cámara seleccionable, alertas agrupadas y clases configurables, distancias estimadas explícitas, controles hápticos/verbosidad y continuidad de sesión en reposo. Son mejoras implementadas, no una nueva medida de exactitud de los modelos ni una validación con población objetivo. La orientación trasera se observó en el teléfono; el último overlay queda pendiente de comprobación física.

El aporte demostrable es la **integración de percepción visual local, profundidad estimada, reglas contextuales y alertas accesibles dentro de una app Android**, acompañada por un pipeline de datos/entrenamiento y pruebas de software. El código respalda una contribución de ingeniería y un prototipo de investigación. Para respaldar una tesis o full paper todavía se requiere una metodología experimental explícita, ground truth revisado, resultados por clase/subgrupo, calibración o evaluación rigurosa de profundidad, benchmarks repetibles y un estudio seguro/ético con usuarios. La relación con ODS 4 y 10 es **potencial y argumentable**, no una medición de impacto lograda.

## Escala de estados usada

- **IMPLEMENTADO:** existe, está conectado al flujo y tiene evidencia estática o de prueba.
- **PARCIALMENTE IMPLEMENTADO:** existe, pero su alcance real es menor al esperado o depende de acciones/servicios externos.
- **EXPERIMENTAL:** prototipo o ruta opcional sin evidencia suficiente de operación sostenida.
- **PLANIFICADO:** aparece en documentos/roadmaps, no en el flujo ejecutable.
- **NO ENCONTRADO:** la búsqueda del repositorio no halló implementación o evidencia.
- **NO VERIFICADO:** puede existir/funcionar, pero la auditoría no pudo demostrarlo.

## Referencias internas de control

- Inventario físico completo: `03_documentacion/INVENTARIO_MAESTRO_COMPLETO.md`.
- Detalle funcional: `docs/auditoria_magicvision/02_INVENTARIO_Y_FUNCIONALIDADES.md`.
- Métricas y límites: `docs/auditoria_magicvision/08_PRUEBAS_Y_METRICAS.md`.
- Problemas priorizados: `docs/auditoria_magicvision/09_PROBLEMAS_Y_LIMITACIONES.md`.

