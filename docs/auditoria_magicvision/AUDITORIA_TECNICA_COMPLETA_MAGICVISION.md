# AUDITORÍA TÉCNICA COMPLETA DE MAGICVISION

**Documento único consolidado**  
**Fecha de corte:** 5 de noviembre de 2026 (America/Lima)  
**Repositorio auditado:** `C:\Users\User\Desktop\Tomas\Tesis`  

Este archivo integra íntegramente el informe general y los doce capítulos técnicos de la auditoría. Las secciones conservan sus tablas, diagramas Mermaid, rutas de evidencia, estados de implementación, métricas, limitaciones, roadmap, análisis académico, glosario y guía de sustentación.

**Actualización integrada:** cámara Camera2 orientada, overlay de cuadros/porcentajes sin congelar vídeo, selección persistente de clases, personas agrupadas, metros estimados y servicio de continuidad con pantalla bloqueada. Regresión registrada: 159 aprobadas y una omitida. Esta edición solo documenta código y evidencia existentes; no ejecuta pruebas nuevas.

## Índice

1. [Informe general de auditoría técnica — MagicVision](#capitulo-1)
2. [Auditoría técnica de MagicVision — resumen ejecutivo](#capitulo-2)
3. [Inventario y funcionalidades reales](#capitulo-3)
4. [Flujo funcional completo](#capitulo-4)
5. [Arquitectura técnica real](#capitulo-5)
6. [Modelos de inteligencia artificial](#capitulo-6)
7. [CERM y sistema de alertas](#capitulo-7)
8. [Interfaz y experiencia de usuario](#capitulo-8)
9. [Pruebas, métricas y reproducibilidad](#capitulo-9)
10. [Problemas, limitaciones y análisis crítico](#capitulo-10)
11. [Roadmap técnico priorizado](#capitulo-11)
12. [Contribución académica, ODS y Student Outcomes](#capitulo-12)
13. [Guía para sustentación](#capitulo-13)


---

<a id="capitulo-1"></a>

<!-- INICIO: INFORME_GENERAL_MAGICVISION.md -->

# Informe general de auditoría técnica — MagicVision

**Fecha:** 5 de noviembre de 2026  
**Proyecto activo:** `01_app_magicvision_final/app_flutter_magicvision`  
**Versión declarada:** 1.1.1+3  
**Plataforma principal:** Android/Flutter  
**Clasificación:** prototipo experimental de asistencia visual; no dispositivo médico ni sistema certificado de orientación y movilidad.

**Revisión documental:** incluye los cambios de cámara, clases, riesgo y ciclo de vida implementados el 05/11/2026. La auditoría original ejecutó 117 pruebas; el último desarrollo autorizado dejó un registro de **159 aprobadas y una omitida**. Esta revisión lee esos registros y el código actual; no vuelve a ejecutar pruebas, entrenamientos ni instalaciones. El informe íntegro en un solo archivo es [AUDITORIA_TECNICA_COMPLETA_MAGICVISION.md](AUDITORIA_TECNICA_COMPLETA_MAGICVISION.md).

## 1. Objetivo y método de auditoría

Se inspeccionaron el workspace completo, aplicación, Kotlin nativo, configuraciones, manifiestos, modelos, backend opcional, pipeline de ML, datos, entrenamiento, pruebas, métricas, reportes, documentación, artefactos históricos y respaldos. El inventario físico previo registra 328.364 archivos, 36.097 carpetas y 57,16 GiB; `03_documentacion/INVENTARIO_MAESTRO_COMPLETO.md` contiene el anexo elemento por elemento.

La auditoría:

- tomó `01_app_magicvision_final/app_flutter_magicvision` como app vigente;
- trató `90_respaldos`, consolidado, legacy10 y paper histórico como evidencia histórica;
- no modificó código fuente, configuración de producción ni modelos;
- no descargó modelos/datasets;
- reprodujo `flutter analyze` y la suite Flutter;
- no ejecutó un estudio físico, clínico, de accesibilidad ni con usuarios.

## 2. Qué hace realmente MagicVision

MagicVision abre una cámara interna o USB, captura imágenes y, en su modo predeterminado, procesa localmente un detector YOLO26m de 22 clases mediante ONNX Runtime CPU. Si hay detecciones válidas ejecuta un segundo modelo de profundidad monocular, fusiona una estimación por región, asocia objetos entre cuadros por IoU y aplica CERM, un motor de reglas que considera clase, posición, tamaño, cercanía estimada, confianza y persistencia. Selecciona alertas con cooldown y las presenta en UI/TTS.

Funciones adicionales reales:

- OCR latino con Google ML Kit;
- comandos en español mediante STT y respuestas TTS;
- ubicación/geocodificación y orientación directa a destino;
- apertura de rutas externas;
- contactos, llamadas, SMS, WhatsApp y SOS mediado;
- historial/exportación, temporizadores y recordatorios de sesión;
- logging experimental privado y captura de dataset opt-in;
- ruta AWS opcional, seleccionada por compilación.
- selección de cámara interna/USB y perfil durante la ejecución, con preferencias persistentes;
- vídeo continuo con cuadros, etiquetas y porcentajes del último análisis vigente, más inspección de su captura exacta;
- selección persistente de las 22 clases, aplicada antes de CERM, cuadros y avisos;
- personas agrupadas por dirección y cooldown de 20 s para una situación equivalente;
- continuidad con pantalla bloqueada mediante servicio Android visible en notificación, y control independiente del apagado por inactividad;
- vibración opcional, velocidad/verbosidad de voz, diagnósticos heurísticos de calidad y captura directa experimental.

No se encontró fallback automático local/remoto, routing peatonal giro a giro, distancia calibrada, almacenamiento cloud de usuario ni VLM conectado. Los archivos LFM2-VL existen en disco pero no están declarados en `pubspec.yaml` ni referenciados por el código activo.

## 3. Flujo funcional resumido

```mermaid
flowchart LR
    A[Inicio y permisos] --> B[Cámara + readiness]
    B --> C[JPEG de frame continuo o NV21 opcional]
    C --> D[Letterbox RGB 640² NCHW /255]
    D --> E[YOLO26m Campus22 ONNX CPU]
    E --> F[Filtrado score > 0.30 y cajas]
    F --> G{Detecciones}
    G -- Sí --> H[Depth ONNX + ROI robusta]
    G -- No --> I[Depth omitido]
    H --> CF[Excluir clases elegidas por el usuario]
    I --> CF
    CF --> J[Asignación global IoU + CERM]
    J --> K[Cooldown y priorización]
    K --> L[Vídeo con cuadros del último análisis + TTS]
    L --> C
```

El loop procesa una captura a la vez; no acumula cola. Detector y Depth son secuenciales. El servicio tiene un límite configurable de captura de 15 s por defecto; el bucle/UI aplican además 5 s. Cancelación, desconexión, cambio de clases y caducidad invalidan la entrega. OCR y diálogos pausan temporalmente el bucle. `_canAssist` permite continuar en background cuando `AssistanceRuntimeService` está activo y la sesión permanece habilitada; sin ese servicio se suspende. El servicio debe iniciarse con la actividad visible, no sobrevive a forzar detención y no convierte OCR en lectura continua de fondo.

## 4. Arquitectura

La app es un monolito Flutter con servicios internos, MethodChannels Kotlin y dos opciones de inferencia. `VisionAnalysisService` es la frontera del pipeline; `LocalObjectDetectionService` prepara/fusiona; `LocalInferenceBridge.kt` administra ORT; `WalkingAssistLoop` incorpora tracker/CERM/alertas; `SceneNarrator` y `SpeechSession` gobiernan voz. `main.dart` sigue concentrando UI state, voz, OCR, navegación, contactos, SOS y persistencia.

`SelectableCameraSource` conserva la identidad del servicio al cambiar de cámara. Android usa `PersistentInternalCameraSource` → `PersistentCameraBridge`/Camera2; UVC usa su puente. La orientación de la textura se separa de la de los píxeles de inferencia. `LiveDetectionPreview` conserva el vídeo montado y usa `DetectionPainter` con `cover`; el inspector usa `contain`. `AssistanceRuntime` coordina servicio, notificación y estado de fondo; las preferencias de clases se filtran antes de CERM, no dentro del grafo neuronal.

La ruta AWS incluye cliente HTTPS, Lambda/FastAPI, S3 para jobs y SageMaker. El template restringe API por CIDR y aplica throttling, pero no implementa identidad de usuario visible; el estado desplegado es NO VERIFICADO.

## 5. Modelos vigentes

### Detector

- `best.onnx`, 81.731.115 bytes, SHA-256 `4054bf...f25ab1`.
- YOLO26m, 22 clases, FP32, opset 17.
- Entrada `[1,3,640,640]`; salida `[1,300,6]`.
- ONNX Runtime 1.23.2, CPUExecutionProvider.
- Umbral 0,30 y máximo 100.
- No se encontró NMS Dart; el contrato dice `nms_in_graph=false` y `requires_nms=false`.

### Depth

- `yolo26m-depth.onnx`, 88.385.057 bytes, SHA-256 `5f4b0d...39ebad`.
- Entrada `[1,3,640,640]`; salida `[1,1,640,640]`; FP32 CPU.
- Usa mismo tensor del detector y solo se ejecuta con detecciones válidas.
- `distance_units=uncalibrated`, `camera_calibration=null`.
- Produce estimación aproximada; no medición física certificada.
- `estimated` se expresa como «a unos 2 metros estimados»; una salida `uncalibrated` sin procedencia métrica no se convierte en metros. `distance_m` sigue reservado a calibración. Véanse `distance_wording.dart` y `Detection.approximateDistanceM`.

### Servicios de IA externos

OCR es ML Kit Latin; STT/TTS dependen del motor Android. No hay CER, WER ni evaluación de voz disponible.

## 6. Campus22

Clases: person, car, motorcycle, bus, bicycle, stairs, pothole, pole, traffic_sign, obstacle, trash_can, ramp, curb_step, door, glass_door, chair, table_desk, backpack, construction_barrier, handrail, cone y fire_extinguisher.

Dataset experimental del modelo activo:

| Split | Imágenes |
|---|---:|
| train | 16.570 |
| val | 5.238 |
| test | 2.418 |

Solo 998 registros tienen revisión humana explícita; 23.228 conservan anotaciones heredadas. `fire_extinguisher` no aparece en val/test. El dataset formal candidato sigue `training_ready=false`; el conjunto experimental existing-labels está listo solo según su preflight técnico.

## 7. Métricas

### Modelo Campus22 desplegado

Mejor época 78 del run de 98 épocas:

| Precisión | Recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|
| 0,57324 | 0,44303 | 0,45257 | 0,26854 |

Valores documentados, no rerun. No certifican seguridad ni cada clase.

### Paridad ONNX

40 imágenes, 89 detecciones PyTorch y 89 ONNX, `passed=true`; latencia PC CPU media 135,916 ms. Esto prueba equivalencia de exportación en la muestra, no precisión respecto a ground truth.

### Android

Una muestra debug histórica de 10 ciclos S25 tuvo mediana total 2.179,204 ms, detector 598,188 ms y Depth 777,700 ms. Escena no controlada, candidato previo y no benchmark sostenido. FPS release, RAM pico por modelo, CPU, energía y temperatura controlada no están disponibles.

### Modelo histórico de 10 clases

El paper reporta cifras mejores (P 0,68426, R 0,55655, mAP50 0,58750, mAP50-95 0,35306), pero corresponden a otra taxonomía/época y no deben atribuirse a Campus22.

## 8. CERM y alertas

CERM es heurístico. Dirección: izquierda `<0,38`, derecha `>0,62`, centro en otro caso. “En trayectoria” requiere centro y bottom ≥0,68. Bandas de rango: critical <1, high <2, medium <4. Tracker: misma clase, IoU ≥0,30, historia 5, gap 3 s. Acercamiento: ≥3 muestras, ≥800 ms y caída ≥0,4.

Score:

```text
100×rank(risk) + bonus de prioridad + 20 centro + 10 acercamiento
+ confianza + 1/(1+distancia)
```

Cooldown general de 7 s por track/clase; para personas, 20 s por dirección, independiente de cambios de ID. Se permite avisar antes si aumenta el riesgo o el rango disminuye ≥1 m. Máximo dos alertas/ciclo y una crítica. `SceneNarrator` usa 3/12 s en general y 20 s para personas estables; `groupedHazardMessages` agrupa las personas actuales por dirección y toma la distancia actual más cercana con procedencia compatible. Alertas altas y críticas pueden interrumpir una narración. La asignación del tracker maximiza globalmente IoU con `assignTracks`, conservando umbral 0,30. Son reglas probadas en software, no calibración humana.

## 9. Interfaz y accesibilidad

Pantalla principal con cámara, estado, riesgo/resultado, TTS/STT, SOS, consulta manual, pausa, OCR, contactos, historial y menú. Hay layout adaptable, texto grande, tooltips y algunas Semantics. No se encontró una auditoría completa de TalkBack, orden de foco, contraste ni estudio de usabilidad con personas ciegas. La navegación interna solo da bearing/distancia recta. SOS abre aplicaciones externas y no garantiza entrega.

**Clases de detección: N/22** abre las casillas y permite activar/desactivar todas. «Desactivar personas» y «activar personas» modifican la misma preferencia. Una clase excluida no aparece en resultados ni genera alertas; el modelo conserva sus 22 salidas. Los cuadros en vídeo pertenecen al **último análisis**, no a cada frame del sensor, y pueden desalinearse si cambia la escena. El inspector permite verificar la alineación con la foto exacta. Los ajustes de pantalla están activados por defecto; la notificación ofrece **Detener**.

## 10. Pruebas

Reproducido el 05/11/2026:

- Auditoría inicial: `flutter analyze` sin issues y 117 pruebas aprobadas, una omitida.
- Último desarrollo: `flutter analyze --no-pub` sin issues; `flutter test --no-pub --reporter expanded`: **159 aprobadas, una omitida, cero fallos**, según `.dart_tool/classes_tests.log`.
- APK debug ARM64 local compilada e instalada como actualización; `am start` terminó correctamente. `.dart_tool/classes_build.log` conserva el build; los registros de instalación de esta sesión acreditan la actualización.

La omitida requiere backend TLS/modelo explícito. No se volvió a ejecutar `integration_test/local_onnx_android_test.dart`. Hubo comprobaciones funcionales puntuales en SM-S938U1/API 37: orientación trasera observada y tres inferencias nuevas mientras Android permaneció en `Dozing`. No se verificó físicamente la superposición de la última APK porque el teléfono volvió a bloquearse; tampoco su audibilidad ni USB en reposo. Los reportes Python/backend históricos no se suman como ejecuciones actuales.

## 11. Estado actual

**Prototipo avanzado/experimental.** La integración local y los mecanismos defensivos están implementados; el producto no está listo para producción, movilidad autónoma ni afirmaciones de eficacia. La ruta AWS es opcional/no verificada; LFM es histórico/desconectado; Depth es estimada; navegación y SOS son parciales.

## 12. Problemas principales

1. Falta ground truth plenamente revisado y holdout completo.
2. Recall/mAP actuales dejan riesgo material de falsos negativos.
3. Profundidad no calibrada ni evaluada contra distancias reales.
4. Latencia móvil release/sostenida no conocida; muestra debug lenta.
5. Sin estudio con usuarios, expertos OM o accesibilidad completa.
6. Release Android firmado con debug; cleartext permitido globalmente.
7. Tracking y CERM son heurísticos no calibrados.
8. Contrato NMS ambiguo.
9. `main.dart` excesivamente acoplado.
10. Repositorio voluminoso/duplicado y sin commit raíz verificable.

## 13. Diez mejoras prioritarias

1. Definir claims, hazard analysis y protocolo ético.
2. Revisar ground truth Campus22 y crear holdout completo por clase.
3. Medir calidad por clase/subgrupo y falsos negativos críticos.
4. Evaluar/calibrar Depth y contrastar las aproximaciones explícitas con distancias reales; no atribuirles exactitud por mostrarlas en metros.
5. Benchmark release sostenido y multidispositivo.
6. Validación segura con usuarios y profesionales OM.
7. Evaluar INT8/FP16 y estrategias de Depth condicional sin perder calidad.
8. Mejorar tracking y calibrar CERM con escenarios anotados.
9. Endurecer release, privacidad y ruta AWS.
10. Modularizar app y establecer CI/manifiestos/repositorio reproducible.

## 14. Contribución académica

La contribución defendible es una integración local Android de detección contextual, profundidad estimada, seguimiento y alerta auditiva para entorno universitario, con contratos de integridad/frescura y pipeline de experimentación. El impacto sobre inclusión o educación es una hipótesis.

MagicVision se alinea potencialmente con ODS 10.2 y ODS 4.3/4.5, pero no mide sus indicadores. Puede evidenciar resultados ABET de análisis, diseño, comunicación, responsabilidad ética y fundamentos de CS; trabajo en equipo y logro individual requieren evidencia educativa adicional.

## 15. Información faltante para respaldar tesis/full paper

- problema, objetivo general, específicos e hipótesis oficiales;
- requisitos y criterios de aceptación;
- ground truth auditado y resultados por clase/subgrupo;
- error métrico de profundidad;
- baselines y ablations;
- benchmark Android release sostenido;
- estudio de accesibilidad/usuarios con ética aprobada;
- protocolo de privacidad/seguridad;
- commit/manifiesto reproducible y licencias de datos;
- amenazas a validez y análisis estadístico.

## 16. Control de calidad de esta auditoría

### Comprobaciones realizadas

- Entry point, manifest, Gradle, dependencias y assets.
- Código Dart/Kotlin del flujo local, OCR, voz, navegación, SOS y persistencia.
- Backend AWS y selección por compilación.
- Configs/hashes/shapes de ambos ONNX.
- CERM, tracking, cooldown y ciclo de vida.
- Dataset/preflight/run/métricas y paridad.
- Evidencia S25 con separación por versión.
- Suite Flutter y análisis estático.
- ODS y ABET contra fuentes oficiales vigentes.

### No ejecutado/no verificado

- Build release nuevo con estas funciones y firma de producción.
- Integration test Android automatizado repetido para la última APK.
- Superposición final de cuadros/porcentajes observada físicamente y continuidad USB en reposo.
- Backend AWS desplegado.
- Python completo/entrenamiento.
- Inferencia de modelos o evaluación dataset completa.
- OCR/STT/USB/SOS físicos.
- Benchmark sostenido o estudio humano.

### Integridad

La auditoría inicial fue documental; el desarrollo posterior autorizado sí modificó la app y añadió las funciones descritas. **Esta actualización solo modifica documentación**: conserva código, ONNX/PT, configuración y datasets, y no repite pruebas ni instala APK. Las métricas del modelo permanecen históricas. No se incluyen secretos, contactos, coordenadas ni capturas privadas.

## 17. Índice de documentos

1. `01_RESUMEN_EJECUTIVO.md`
2. `02_INVENTARIO_Y_FUNCIONALIDADES.md`
3. `03_FLUJO_COMPLETO.md`
4. `04_ARQUITECTURA_TECNICA.md`
5. `05_MODELOS_IA.md`
6. `06_CERM_Y_ALERTAS.md`
7. `07_INTERFAZ_Y_EXPERIENCIA.md`
8. `08_PRUEBAS_Y_METRICAS.md`
9. `09_PROBLEMAS_Y_LIMITACIONES.md`
10. `10_ROADMAP_DE_MEJORAS.md`
11. `11_ODS_Y_OUTCOMES.md`
12. `12_GUIA_PARA_SUSTENTACION.md`

## 18. Glosario abreviado

**Campus22:** taxonomía de 22 clases. **CERM:** motor heurístico de riesgo. **ORT:** ONNX Runtime. **Paridad:** equivalencia PyTorch/ONNX, no precisión. **Depth:** estimación monocular. **IoU:** solapamiento de cajas. **Freshness:** edad permitida de captura. **Ground truth:** referencia revisada. **OM:** orientación y movilidad. **TTS/STT/OCR:** texto a voz, voz a texto y reconocimiento óptico.

<!-- FIN: INFORME_GENERAL_MAGICVISION.md -->

---

<a id="capitulo-2"></a>

<!-- INICIO: 01_RESUMEN_EJECUTIVO.md -->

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

<!-- FIN: 01_RESUMEN_EJECUTIVO.md -->

---

<a id="capitulo-3"></a>

<!-- INICIO: 02_INVENTARIO_Y_FUNCIONALIDADES.md -->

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

<!-- FIN: 02_INVENTARIO_Y_FUNCIONALIDADES.md -->

---

<a id="capitulo-4"></a>

<!-- INICIO: 03_FLUJO_COMPLETO.md -->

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

<!-- FIN: 03_FLUJO_COMPLETO.md -->

---

<a id="capitulo-5"></a>

<!-- INICIO: 04_ARQUITECTURA_TECNICA.md -->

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

<!-- FIN: 04_ARQUITECTURA_TECNICA.md -->

---

<a id="capitulo-6"></a>

<!-- INICIO: 05_MODELOS_IA.md -->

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

<!-- FIN: 05_MODELOS_IA.md -->

---

<a id="capitulo-7"></a>

<!-- INICIO: 06_CERM_Y_ALERTAS.md -->

# CERM y sistema de alertas

## 1. Naturaleza y localización

CERM existe y está implementado principalmente en:

- `lib/core/config/campus_contract.dart`: política serializada.
- `lib/core/services/walking_assist.dart`: `CampusTracker`, `CampusRiskEngine`, `CampusAlertManager`, `WalkingAssistLoop`.
- `lib/core/services/risk_assessment_service.dart`: resultado manual agregado.
- `lib/core/services/scene_narrator.dart`: supresión y resumen de escena.
- `lib/core/services/cerm_detection_mapper.dart`: adaptación de DTO.
- `track_assignment.dart`: asignación global por IoU; `distance_wording.dart`: redacción de rango y procedencia.
- `VisionAnalysisService.setExcludedClasses`: política del usuario aplicada antes de llegar al motor.

Es un **motor heurístico determinista**, no un modelo aprendido. “CERM” no tiene checkpoint, entrenamiento ni métrica propia de clasificación encontrada.

## 2. Entradas y salidas

| Entrada | Uso |
|---|---|
| Clase/class ID | Prioridad y nombre español; asociación de tracks. |
| Confianza | Término pequeño del score de orden. |
| Bounding box normalizada | centro, dirección, área, borde inferior e IoU. |
| Rango aproximado | bandas de riesgo, suavizado y cambio de distancia. |
| Estado estimado/calibrado | evita mezclar escalas y protege evidencia geométrica. |
| Tiempo de captura | orden, caducidad, gaps, acercamiento y cooldown. |
| Persistencia/track ID | deduplicación temporal. |

Salidas: dirección (`left/center/right`), `inPath`, riesgo (`low/medium/high/critical`), score, distancia aproximada redondeada, estado de acercamiento y mensaje español. `RiskAssessmentService` transforma el riesgo máximo a `bajo/medio/alto` para UI.

## 3. Política exacta

### Dirección y geometría

- Izquierda si centro X `< 0,38`.
- Derecha si centro X `> 0,62`; lo demás es centro.
- `inPath=true` si dirección centro y `bbox.bottom ≥ 0,68`.
- Área grande: `≥0,18`; área cercana: `≥0,06`.

### Umbrales de rango

| Banda | Condición estricta |
|---|---:|
| `critical` | distancia `<1,0` |
| `high` | distancia `<2,0` |
| `medium` | distancia `<4,0` |
| `low` | distancia `≥4,0` o regla geométrica baja |

Una detección lateral nunca queda `critical`: se reduce a `high`. Para todas las clases no contextuales con rango estimado, si el riesgo geométrico calculado es mayor que el riesgo por distancia, se conserva el geométrico. Así no se rebaja una obstrucción por sobreestimar su rango. Puerta/puerta de vidrio central con área ≥0,18 se eleva a `high` si quedaría low/medium.

### Riesgo geométrico sin rango

```text
si stairs, o (inPath y prioridad critical/high) → high
si prioridad critical, o área ≥ 0,06             → medium
en otro caso                                      → low
```

Las clases contextuales permanecen `low`.

### Score de prioridad

```text
score = 100 × rank(risk)
      + bonus_prioridad       # contextual 0, medium 10, high 20, critical 30
      + 20 si centro
      + 10 si acercándose
      + confianza
      + 1/(1+distancia), si existe
```

`rank`: low=0, medium=1, high=2, critical=3. El score ordena alertas; no es una probabilidad ni un riesgo clínicamente calibrado.

## 4. Seguimiento temporal

`CampusTracker` crea IDs crecientes no reutilizados durante la sesión. `assignTracks` maximiza globalmente la suma de IoU entre detecciones y tracks de la misma clase, con umbral ≥0,30, sustituyendo la asociación codiciosa anterior. El track caduca tras 3.000 ms sin observación y conserva hasta 5 cajas/confianzas/rangos. La asignación global no añade predicción de movimiento ni garantiza identidad en oclusiones.

La distancia usa mediana móvil (`rolling_median`); también calcula EMA α=0,35, aunque la política selecciona mediana. Si una nueva medida cruza una banda más cercana, se usa inmediatamente para no retrasar el peligro. “Acercándose” exige al menos 3 muestras, tramo ≥800 ms y caída primera–última ≥0,4. Si cambia entre escala estimada y calibrada, limpia el historial para no mezclarlas.

Limitaciones: no usa velocidad física, optical flow, embeddings ni compensación por movimiento de cámara; puede cambiar IDs con oclusiones/cruces.

## 5. Duplicados, cooldown e histéresis

`CampusAlertManager` usa `(trackId,classId)` para clases generales y una memoria separada por dirección para personas. Conserva la última alerta hasta 60 s. Los IDs nuevos de personas en una misma dirección no generan por sí solos un aviso nuevo. Una alerta puede volver a emitirse antes del cooldown si:

- aumenta el rank de riesgo; o
- la distancia cae al menos 1,0 respecto de la última alerta.

En otro caso se suprime durante 7.000 ms, o **20.000 ms para personas** (`personCooldownMs`). Solo se toma una persona representativa por dirección en cada selección. Máximo dos alertas y una crítica por ciclo. `SceneNarrator` usa ventana mínima de 3 s y firma estable de 12 s en general, 20 s para personas; sus pequeños cambios de distancia redondeada no cambian esa firma. Alertas altas y críticas pueden interrumpir narración. Esto está probado en software, sin evaluación de carga cognitiva con usuarios.

## 6. Mensajes

Plantilla base:

```text
[Cuidado. ][Posible ]{clase o grupo de personas} {dirección}[, rango aproximado].
```

Se antepone «Cuidado» si rank ≥2 y «Posible» si el score es <0,55; esto no calibra una probabilidad. `distancePhrase` comunica una procedencia `estimated` como «a unos 2 metros estimados» o «a menos de un metro estimado», redondeando a metros enteros. `calibrated` conserva redacción aproximada sin etiqueta de modelo. No se atribuyen metros a profundidad de escala desconocida. Un resultado vacío aclara que no detectar objetos **no confirma que el camino esté libre**.

`groupedHazardMessages` produce un mensaje por dirección de personas y toma el rango actual más cercano con procedencia compatible. Ejemplo reconstruido, no medición: tres personas centrales con estimaciones 3,0 / 1,6 / 2,2 producen «Cuidado. Grupo de 3 personas al frente, la persona más cercana a unos 2 metros estimados». Se conservan las demás clases y sus prioridades.

Excluir una clase mediante ajustes/voz la elimina antes de CERM, cuadros, descripción y seguimiento, aunque fuera peligrosa. Los modelos siguen calculando sus salidas: el filtro no modifica pesos ni taxonomía. La interfaz muestra el total de clases activas y «sin personas» cuando corresponde.

## 7. Ejemplos reconstruidos con configuración real

Estos ejemplos son ejecuciones lógicas de las reglas, no escenas medidas ni resultados de un usuario.

### Escalera central sin rango

- Clase `stairs`, bbox centro X 0,50, bottom 0,90.
- Prioridad critical; `inPath=true`.
- Sin rango → riesgo geométrico `high`.
- Score mínimo aproximado: `200 + 30 + 20 + confianza`.
- Mensaje: “Cuidado. escaleras al frente.”

### Persona a 0,8 de rango estimado, lateral

- Clase `person`, prioridad high, centro X 0,20.
- Rango 0,8 cruza critical, pero por lateral se limita a `high`.
- Distancia hablada: «a menos de un metro estimado»; `distance_m` calibrado permanece nulo.

### Puerta de vidrio grande al frente

- Clase `glass_door`, área 0,20, centro.
- Aunque el rango sugiriese low/medium, regla específica la eleva a `high`.
- Esto es una heurística preventiva; no demuestra que el detector distinga vidrio en todas las condiciones.

### Repetición estable

- Mismo track/clase/riesgo y rango sin caída ≥1,0: se suprime 7 s; personas en la misma dirección, 20 s aunque cambie el ID.
- La firma estable de narración espera 12 s en general, 20 s para personas; escaladas conservan prioridad.

## 8. Diferencias entre riesgo manual y continuo

`RiskAssessmentService.assess()` crea peligros sin track/acercamiento, los evalúa, ordena y resume cinco. El bucle continuo añade tracking, suavizado y supresión. Ambos usan `CampusRiskEngine`, pero una consulta manual no tiene la misma evidencia temporal; por eso un texto manual no debe presentarse como alerta temporal equivalente.

## 9. Riesgos de diseño

| Riesgo | Impacto |
|---|---|
| Umbrales no calibrados con usuarios/escenas | Sobrealerta o silencio ante peligros reales. |
| Rango monocular no calibrado | Bandas métricas pueden no corresponder a metros físicos. |
| IoU sin modelo de movimiento | Cambios de ID siguen siendo posibles; para personas el cooldown por dirección reduce repetición por este motivo. |
| Clases excluidas expresamente | Sus objetos no generan avisos, incluso ante un riesgo alto. |
| Confianza casi no influye frente a rank×100 | Una detección apenas sobre 0,30 puede dominar por clase/geometría. |
| Clases contextuales siempre low | Puede omitir situaciones contextuales relevantes. |
| Máximo dos alertas | Reduce saturación, pero puede ocultar peligros simultáneos. |

## 10. Estado de validación

Las reglas tienen pruebas unitarias para umbrales, 22 clases, tracking, acercamiento, cooldown, una crítica por ciclo, profundidad estimada y narración. No se encontró ground truth de “riesgo correcto”, evaluación con expertos, estudio de comprensión de mensajes ni validación de movilidad. Estado: **IMPLEMENTACIÓN VERIFICADA; VALIDEZ HUMANA/OPERACIONAL NO VERIFICADA**.

<!-- FIN: 06_CERM_Y_ALERTAS.md -->

---

<a id="capitulo-8"></a>

<!-- INICIO: 07_INTERFAZ_Y_EXPERIENCIA.md -->

# Interfaz y experiencia de usuario

## 1. Estructura de pantallas

La aplicación usa una pantalla principal (`VisionWorkspace`) sobre la vista de cámara, con dos paneles adaptables:

1. Cabecera: MagicVision, modo/estado, micrófono/voz, botón SOS y menú.
2. Panel de resultado: “Tu entorno”, “Peligro detectado” o “Texto reconocido”; descripción, recomendación y navegación.
3. Acciones: “¿Qué ves?”/“Leer ahora”, “Pausar/Reanudar”, “Leer un texto”/“Volver al entorno”, Contactos e Historial.
4. Menú: comandos, contactos, historial, ajustes de asistencia, ubicación, hora, fecha y estado de modelos.
5. Paneles/diálogos: cámaras y perfiles, ajustes con 22 clases, captura analizada, contactos/SOS e historial/exportación.

Si la cámara no está lista, se muestra estado y “Reconectar cámara”. La UI cambia entre portrait/landscape mediante `LayoutBuilder` y fue probada en anchos pequeños/texto grande.

## 2. Recorrido principal

1. El usuario abre la app y concede cámara; luego puede conceder micrófono y ubicación cuando corresponda.
2. En modo local, la asistencia visual comienza automáticamente cuando cámara/modelos quedan listos.
3. La cámara permanece en vídeo al recibir resultados. Los cuadros/etiquetas/porcentajes corresponden al último análisis vigente, cuya hora se muestra; pueden desalinearse si se mueve cámara/objeto entre inferencias. **Ver captura con cuadros** abre los píxeles exactos analizados y pausa asistencia hasta cerrar.
4. Las alertas priorizadas se leen por TTS. El usuario puede silenciar, pausar o pedir “¿Qué ves?”.
5. “Leer un texto” cambia a OCR, pausa el bucle y lee el texto reconocido.
6. La voz permite pedir entorno, peligro, lectura, ubicación, ruta, contactos, llamadas, WhatsApp, SOS, fecha/hora, recordatorios y ayuda.
7. **Mantener pantalla encendida** evita apagado por inactividad con cámara lista. **Continuar con pantalla bloqueada** mantiene la asistencia continua en modo peligro mediante servicio/notificación iniciado con la app visible. Sin servicio activo, se suspenden cámaras/voz. La notificación permite detener la asistencia. Cerrar la tarea/forzar detención no conserva la sesión.
8. **Clases de detección: N/22** abre las casillas; las clases desactivadas se omiten de cuadros, resultados y avisos. Se guardan por instalación y pueden cambiarse por voz. Desactivar todas muestra 0/22; el detector mantiene su taxonomía original.

## 3. Estados visibles

| Estado | Respuesta de interfaz |
|---|---|
| Cámara desconectada/conectando/lista | Texto de estado y reconexión. |
| Preparando/enviando/esperando/procesando | Indicador “Observando/analizando”. |
| Resultado vigente | Vídeo con cuadros del último análisis; captura exacta disponible en inspector. |
| Resultado caducado/cancelado | Se limpian captura y cajas; no se narra tarde. |
| Modo lectura | Panel “Texto reconocido”, acción “Leer ahora”. |
| Riesgo alto | Panel/borde rojo y “Peligro detectado”. |
| Ruta activa | Destino/distancia compacta y botón detener. |
| Tres errores seguidos | Asistencia se pausa con instrucción de reanudar. |
| Clases filtradas | Total activo; «sin personas» si se excluye esa clase. |
| Distancia estimada | «Metros estimados» y aviso de aproximación sin calibración. |
| Error de servicio de fondo | Se muestra el error; no se afirma continuidad activa. |

## 4. Interacción por voz

`_listenForCommands` escucha en español con resultados parciales, hasta tres minutos y pausa de cinco segundos. La normalización retira acentos/variaciones para clasificar intención. Comandos implementados incluyen pausar/reanudar, cancelar voz/análisis, consulta de escena/peligro, OCR, ubicación/ruta/mapas, contactos/llamadas/SMS/WhatsApp, SOS, historial/resumen, hora/fecha/repetir, temporizador/recordatorio y ayuda.

Limitaciones:

Órdenes nuevas verificadas en el parser: `desactivar personas`, `activar personas`, `ignorar personas`, `activar clase escalera`, `seleccionar clases`, `clases de detección`; también selección de cámara, cuadros/etiquetas/porcentajes, vibración y mensajes breves/detallados. Las personas activas se agrupan por dirección y su repetición equivalente se espacia 20 s, sin impedir escaladas.

- “onDevice” no garantiza que el paquete de idioma offline exista.
- Ruido, reverberación y voz simultánea TTS/STT no tienen evaluación de campo.
- El parser es basado en reglas; frases no previstas pueden fallar.
- Los temporizadores/recordatorios no persisten tras cierre.

## 5. OCR

El usuario entra al modo lectura, apunta la cámara y activa “Leer ahora” o comando. ML Kit reconoce script latino y el resultado se muestra/lee. Si no hay texto o hay error, se informa. No se encontraron controles de idioma múltiple, selección de región, estabilización, autofocus guiado, corrección de inclinación explícita ni métrica de OCR.

## 6. Navegación y ubicación

La “navegación interna” resuelve un destino por geocodificación y calcula distancia/bearing en línea recta desde actualizaciones GPS. Anuncia cues aproximadamente cada 12 s, considera llegada a ≤18 m y avisa si la distancia aumenta >9 m. No consulta red peatonal, cruces, interiores, obstáculos ni instrucciones giro a giro. “Abrir ruta externa” delega a Google Maps/otra app.

Por tanto, es **orientación direccional experimental**, no navegación accesible certificada. GPS puede degradarse en interiores, edificios altos o campus con caminos no rectos.

## 7. Contactos y SOS

Los contactos pueden agregarse por diálogo o asistente de voz, marcarse como SOS, llamarse o abrirse en WhatsApp. El comando SOS obtiene ubicación, abre un mensaje de WhatsApp y después una URI telefónica. Android y las aplicaciones externas pueden requerir confirmación; el código no demuestra envío automático ni establecimiento de llamada. Sin contacto SOS, informa cómo registrar uno.

No debe describirse como servicio de emergencia garantizado. Depende de permisos, GPS, conectividad, SIM, WhatsApp/app telefónica y acción del usuario.

## 8. Accesibilidad observada

### Implementado

- TTS y STT; botones de al menos 48 px de alto en acciones principales.
- Tooltips en iconos, casillas de clase y textos de estado; falta revisar su uso completo con TalkBack.
- Diseño responsive y pruebas con escala de texto grande.
- Estados textuales además de color/icono.
- Acciones principales visibles y SOS destacado.
- Vibración opcional para peligros prioritarios, velocidad de voz 0,35–0,65 y mensajes breves/detallados persistentes.

### Parcial/no encontrado

- No se encontró auditoría TalkBack completa, orden de foco, roles/labels de todos los controles ni prueba con lector de pantalla real.
- No se encontró contraste WCAG medido ni edición libre de cooldowns. Hápticos/verbosidad sí están implementados, sin estudio de experiencia física con usuarios.
- No hay estudio de usabilidad con personas ciegas/baja visión.
- La vista depende considerablemente de superposición visual para usuarios con visión residual.

## 9. Fallas y recuperación

| Falla | Comportamiento encontrado |
|---|---|
| Permiso cámara denegado | No inicia visión; estado visible. |
| Cámara desconectada | Invalida resultado, anuncia desconexión y ofrece reconectar. |
| Modelo local falla al iniciar | Cámara queda disponible para OCR; detección no. |
| Captura/inferencia vieja | Se descarta, no llega a UI/TTS. |
| Tres fallos continuos | Loop se detiene y pide reanudar. |
| STT/TTS no disponible | Manejo por mensajes/estado; comportamiento por dispositivo NO VERIFICADO. |
| GPS/geocoding falla | Mensaje de imposibilidad; no inventa ubicación. |
| Aplicación externa ausente | `_openExternal` informa fallo. |
| Clase desactivada | Se omite por elección del usuario; se invalida la respuesta previa y no genera alertas. |
| Inicio de FGS rechazado | Mantiene error visible; requiere reactivar con app visible. |

La orientación trasera se comprobó visualmente en el teléfono tras separar la transformación de textura de la de captura. La última APK añadió después la superposición en vídeo: su presencia física quedó pendiente por bloqueo del teléfono, aunque compilación y prueba de widget pasaron. No se extiende esa observación a frontal, USB o todos los giros.

## 10. Funciones que requieren o pueden requerir conexión

| Función | Conectividad |
|---|---|
| YOLO+Depth+CERM local | No requiere Internet una vez instalada. |
| OCR ML Kit | Puede depender de disponibilidad del modelo del dispositivo; offline universal NO VERIFICADO. |
| STT/TTS | Depende de motores/paquetes instalados; offline NO GARANTIZADO. |
| Geocodificación | Frecuentemente requiere servicio/red; implementación del plugin. |
| GPS básico | No exige Internet, pero asistencia/precisión puede variar. |
| WhatsApp/SMS/llamada | Requiere app y conectividad/servicio adecuados. |
| Mapas externos | Generalmente red o mapas offline preinstalados. |
| Inferencia AWS | Sí, HTTPS. |

## 11. Limitaciones en situaciones reales

La cámara monocular puede fallar por oscuridad, glare, vidrio, lluvia, motion blur, oclusión, objetos pequeños y ángulos no representados. El detector solo conoce 22 clases; una ausencia de detección no significa paso libre. Depth no está calibrado. Alertas de ~2 s por ciclo en evidencia debug pueden llegar tarde para caminar. GPS no resuelve interiores ni rutas accesibles. La app debe considerarse apoyo experimental complementario, nunca sustituto de bastón, perro guía, entrenamiento de orientación/movilidad o juicio del usuario.

<!-- FIN: 07_INTERFAZ_Y_EXPERIENCIA.md -->

---

<a id="capitulo-9"></a>

<!-- INICIO: 08_PRUEBAS_Y_METRICAS.md -->

# Pruebas, métricas y reproducibilidad

## 1. Ejecuciones de software y fecha de evidencia

Desde `01_app_magicvision_final/app_flutter_magicvision`, usando `.android_tools/use_build_tools.ps1`:

| Comando | Resultado reproducido el 05/11/2026 |
|---|---|
| `flutter analyze` | `No issues found`, 0 errores |
| `flutter test --timeout 30s --reporter compact` | **117 aprobadas, 1 omitida, 0 fallos** |

La tabla anterior identifica la auditoría inicial. El desarrollo autorizado posterior, del mismo 05/11/2026, dejó los registros más recientes:

| Evidencia | Resultado registrado | Procedencia |
|---|---|---|
| Análisis estático | `flutter analyze --no-pub`: sin issues | Salida de ejecución de esta sesión |
| Suite completa | **159 aprobadas, una omitida, cero fallos** | `.dart_tool/classes_tests.log` |
| APK | Debug ARM64 local compilada | `.dart_tool/classes_build.log`; `build/app/outputs/flutter-apk/app-debug.apk` |
| Instalación | `adb install -r`: Success; `am start`: Status ok | Salida de ejecución de esta sesión |

La APK observada ocupa **348.491.002 bytes**. Es un artefacto debug, no una nueva release de producción; las APK de entrega ubicadas fuera de `build/` no fueron sustituidas. Esta actualización documental solo lee registros y metadatos: **no reejecuta** suite, build, instalación, benchmark ni modelos.

La omitida es `test/local_model_integration_test.dart`: requiere backend TLS/modelo mediante `LOCAL_INTEGRATION_URL`. No se volvió a ejecutar `integration_test/local_onnx_android_test.dart`. Durante el desarrollo posterior sí hubo dispositivo y comprobaciones puntuales manuales/ADB, descritas abajo. Los 75 paquetes con versiones incompatibles posteriores corresponden a la resolución registrada en la auditoría inicial, no a una consulta nueva de versiones.

Estas pruebas validan software. No prueban precisión clínica, seguridad al caminar, accesibilidad con personas reales ni calidad de experiencia.

## 2. Cobertura funcional de pruebas Flutter

| Archivo | Cobertura principal |
|---|---|
| `async_inference_test.dart` | Correlación, polling, expiración, cancelación y errores asíncronos. |
| `continuous_scene_test.dart` | Captura continua sin solape, voz ocupada, fallos y pausas. |
| `detection_depth_test.dart` | Profundidad, CERM, 22 clases, tracking, narración y cancelación. |
| `improvement_test.dart` | Contratos, mapeo, mensajes y límites. |
| `inference_test.dart` | DTO, imagen, HTTPS, multipart, freshness, logging y desconexión. |
| `local_inference_test.dart` | Factory local, contratos ONNX, readiness, profundidad y pipeline sin HTTP. |
| `local_model_integration_test.dart` | Integración HTTPS real opt-in; omitida sin servidor. |
| `speech_session_test.dart` | Serialización/reemplazo/cancelación TTS. |
| `usb_sources_test.dart` | attach/detach, captura tardía y fallos USB simulados. |
| `vision_workspace_test.dart` | Layouts, texto grande, acciones y preview. |
| `widget_test.dart` | Voz, riesgos, distancias, navegación y render principal. |
| `camera_selection_test.dart` | Catálogo, modos/persistencia, cambio de fuente, invalidación y geometría de cajas. |
| `assistance_precision_test.dart` | Conversión de planos/strides, orientación, calidad, asignación global y salvaguarda geométrica. |
| `assistance_runtime_test.dart` | Preferencias de pantalla, error/stop del servicio, textura persistente y rotación preview distinta de captura. |
| `detection_controls_test.dart` | Clases persistentes y voz, filtro antes de CERM/captura, invalidación en curso, grupos y cooldown de personas. |
| `live_overlay_test.dart` | Overlay de score/cajas con `cover`, cámara conservada al cambiar resultados/visibilidad. |
| `integration_test/local_onnx_android_test.dart` | Sesión ORT real Android offline y reutilización; no ejecutada ahora. |

No hay un reporte de cobertura de líneas/branches actual; cantidad de pruebas no equivale a cobertura exhaustiva.

## 3. Evidencia Python/backend histórica

Se encontraron JUnit XML con ejecuciones previas sin fallos, por ejemplo:

| Artefacto | Tests documentados | Estado | Reproducido ahora |
|---|---:|---|---|
| `reports/campus22_tests.xml` | 91 | 0 fallos/errores | No |
| `reports/campus22_v2_python_tests.xml` | 211 | 0 fallos/errores | No |
| `reports/backend_tests.xml` | 31 | 0 fallos/errores | No |
| `reports/pipeline_tests.xml` | 14 | 0 fallos/errores | No |

Son snapshots de fechas/estados distintos y se solapan; no deben sumarse como “total único”.

## 4. Dataset Campus22

### Conjunto experimental realmente asociado al modelo desplegado

| Split | Imágenes |
|---|---:|
| train | 16.570 |
| val | 5.238 |
| test | 2.418 |
| total | 24.226 |

Procedencia de revisión: 5.104 imágenes legacy, 19.122 añadidas, 998 human-reviewed y 23.228 con anotaciones heredadas. `fire_extinguisher` tiene 223 imágenes en train y **cero en val/test**, por lo cual `all_classes_evaluable=false`. Evidencia: `campus22_full_existing_preflight.json` y `magicvision_resume.json`.

`configs/active_dataset.json` distingue correctamente:

- contrato/dataset formal candidato: `training_ready=false`;
- conjunto experimental `existing-labels`: `experimental_training_ready=true`.

Un preflight “ready” comprueba integridad/contrato del experimento, no convierte anotaciones heredadas en ground truth completamente revisado.

## 5. Entrenamiento y calidad de detección

Run: `magicvision_ml_improvement/training/runs/campus22_yolo26m_20260924T095615105578Z`.

| Campo | Valor documentado |
|---|---:|
| Máximo configurado | 100 épocas |
| Completadas | 98 |
| Duración | 68.834,57 s (~19,12 h) |
| Mejor época | 78 |
| Precisión | 0,57324 |
| Recall | 0,44303 |
| mAP50 | 0,45257 |
| mAP50-95 | 0,26854 |
| Última época mAP50-95 | 0,26533 |

Hardware de informes del entorno: RTX 2070 Max-Q 8 GB, CUDA 12.8/PyTorch 2.11 en `campus22_hardware.json`; otros artefactos usan Torch 2.7.1+cu118 para exportación. Como algunos reportes de hardware contienen referencia histórica de 10 clases, el emparejamiento exacto de cada medición con el run debe hacerse por archivo/fecha, no por proximidad de carpeta.

No se encontró en los artefactos auditados una tabla final confiable por cada una de las 22 clases sobre un holdout completamente humano. Precision/recall/mAP agregados no representan por igual clases raras.

## 6. Modelo histórico del paper

`02_paper_metricas_modelo_final` reporta un experimento de **10 clases** cuya mejor época 50 tuvo P 0,68426, R 0,55655, mAP50 0,58750 y mAP50-95 0,35306. No es el Campus22 desplegado y no se usa para justificar sus 22 clases.

## 7. Paridad PyTorch–ONNX

`tools/local_inference/artifacts/validation.json`:

| Medida | Resultado documentado |
|---|---:|
| Imágenes reales | 40 |
| Detecciones PyTorch | 89 |
| Detecciones ONNX | 89 |
| Resultado global | `passed=true` |
| Original sin cambios | `true` |
| ONNX PC CPU media | 135,916 ms |
| Mín.–máx. | 130,186–144,153 ms |

Esto valida **paridad de exportación en la muestra**, no exactitud frente a anotaciones. Tampoco equivale a latencia Android porque el hardware/pipeline difieren.

## 8. Rendimiento móvil

### Muestra automática S25, versión de 02/10/2026

`phone_latency_before.json`, 10 ciclos debug no controlados:

| Fase | Mediana (ms) | Rango (ms) |
|---|---:|---:|
| Total | 2.179,204 | 2.037,366–2.384,865 |
| Captura | 302,484 | 277,911–312,182 |
| Preparación imagen | 148,089 | 116,904–235,469 |
| Preproceso | 298,535 | 253,603–384,732 |
| Detector | 598,188 | 566,211–672,507 |
| Depth | 777,700 | 704,918–851,939 |
| Posproceso | 16,869 | 9,735–36,980 |

El artefacto registra 5 muestras con detecciones y 5 sin; sin embargo pertenece a un candidato anterior a la optimización que hoy omite Depth sin detecciones. No se usa para cuantificar el beneficio actual. “Intervalo de 1000 ms” no implica 1 FPS: el loop espera la finalización.

### Evidencia S25 previa, histórica

`03_documentacion/validacion/MAGICVISION_S25_VALIDATION.md` registra dos capturas de una APK anterior: total 2.522,615 y 1.962,535 ms; detector 763,068 y 717,292 ms. Una observación `dumpsys` mostró PSS total ~1.981,4 MiB, batería 35,1 °C y USB activo. El propio documento advierte que esos datos no se atribuyen a la versión posterior y no son benchmark.

### No disponible

- FPS sostenido y percentiles p90/p95/p99 en release.
- CPU por núcleo, energía por minuto y descarga de batería controlada.
- RAM pico atribuida por modelo.
- estabilidad térmica prolongada.
- comparación Android FP32 vs INT8/FP16.

## 9. Comprobaciones físicas recientes y profundidad

### Comprobaciones puntuales del 05/11/2026

Dispositivo observado: **SM-S938U1, Android API 37**. Con permiso de cámara/micrófono/notificaciones concedido se observó el FGS con tipos `0xC0`, notificación 4101 y wake lock `MagicVision:assistance`. `mHoldScreenWindow` confirmó la ventana MagicVision; la orientación trasera corregida se inspeccionó en la pantalla real.

En un intervalo de unos 14 s, `dumpsys power` indicó `Dozing` en ambos extremos y se registraron tres inferencias nuevas `success` de cámara interna:

| Inicio UTC | Captura (ms) | Total de ciclo (ms) |
|---|---:|---:|
| 18:43:23.853 | 137,226 | 2447,826 |
| 18:43:26.315 | 166,771 | 2597,774 |
| 18:43:28.920 | 154,029 | 2556,461 |

Son observaciones funcionales de una compilación de esa sesión, previas a los últimos filtros/overlay; no un benchmark de la APK final ni evidencia de audio audible, exactitud métrica o movilidad segura. La superposición física de la última APK quedó pendiente por bloqueo del teléfono. Los valores provienen de campos técnicos consultados del JSONL privado, sin reproducir capturas ni datos personales. El detalle de la sesión está en `docs/MEJORA_CAMARAS_YOLO.md` de la app.

### Precisión física de profundidad no disponible

No se encontró MAE, RMSE, AbsRel, δ1/δ2/δ3 ni protocolo con distancias ground truth para el modelo activo. `detection_depth_benchmark.json` es diagnóstico de seis imágenes y modelo legacy; declara `metric_error=null`. Las pruebas unitarias verifican geometría/contratos, no precisión física.

## 10. Pruebas físicas y funcionales pendientes

| Área | Estado |
|---|---|
| Cámara interna + detector/CERM | Evidencia histórica y ciclos nuevos en reposo del 05/11; no evaluación sistemática. |
| TTS audible en reposo / STT bloqueado | Ruta habilitada por código; escucha física independiente NO VERIFICADA. |
| Cámara USB Arducam/UVC | NO VERIFICADA físicamente en versión actual. |
| OCR real | NO VERIFICADO sistemáticamente. |
| STT offline español | NO VERIFICADO sistemáticamente. |
| Contactos/SOS/ubicación/mapas | Código y tests; regresión física completa NO ENCONTRADA. |
| Background/reanudación | Tres inferencias nuevas en `Dozing`; larga duración, otros equipos y última APK completa pendientes. |
| Cuadros/porcentajes en vídeo final | Test widget aprobado; observación física final pendiente. |
| Personas con discapacidad visual | NO ENCONTRADO. |
| Expertos de orientación y movilidad | NO ENCONTRADO. |
| Validación clínica | NO APLICA/NO ENCONTRADA. |

## 11. Reproducibilidad

Fortalezas: configs, hashes, splits, seed, runs, pesos, resultados CSV, artefactos ONNX y toolchains portables existen. Debilidades: workspace de 57 GiB con duplicados/builds/entornos; rutas absolutas en reportes; datos con licencias/procedencia diversas; no hay repositorio Git visible en la raíz para asociar cada resultado a commit; algunos documentos describen versiones históricas.

## 12. Interpretación correcta

- **Métrica documentada:** existe en CSV/JSON/log; no necesariamente rerun.
- **Métrica de software ejecutada:** analyze/suite registrados en sus etapas originales. Esta actualización documental no los vuelve a ejecutar. Las comprobaciones físicas puntuales no son métricas de exactitud ni validación humana.
- **No disponible:** no se inventa ni aproxima.
- Pruebas verdes prueban comportamiento previsto del software; no demuestran que el comportamiento sea seguro o correcto frente al mundo físico.

<!-- FIN: 08_PRUEBAS_Y_METRICAS.md -->

---

<a id="capitulo-10"></a>

<!-- INICIO: 09_PROBLEMAS_Y_LIMITACIONES.md -->

# Problemas, limitaciones y análisis crítico

## 1. Criterio de severidad

- **Crítica:** puede causar daño, exposición grave o invalidez de resultados si se despliega sin corregir.
- **Alta:** bloquea producción/tesis concluyente o afecta fuertemente seguridad, precisión o disponibilidad.
- **Media:** degrada mantenibilidad, rendimiento o confiabilidad; requiere planificación.
- **Baja:** deuda/claridad sin impacto inmediato demostrado.

## 2. Hallazgos priorizados

| ID | Severidad | Hallazgo | Evidencia | Impacto |
|---|---|---|---|---|
| H01 | CRÍTICA para uso de movilidad autónoma | No existe evidencia para garantizar camino libre o movilidad segura | Mensaje vacío de `RiskAssessmentService`; ausencia de estudio con usuarios | Falso sentido de seguridad si se comunica mal. |
| H02 | ALTA | Profundidad sin calibración de cámara | `depth_config.json`: `uncalibrated`, `camera_calibration:null` | Umbrales “métricos” pueden no corresponder a distancia física. |
| H03 | ALTA | Dataset/holdout no plenamente revisado | 998 human-reviewed vs 23.228 inherited; preflight | Métricas pueden estar sesgadas por omisiones/errores heredados. |
| H04 | ALTA | `fire_extinguisher` no evaluable en val/test | `missing_classes_by_split` | No se puede defender calidad de las 22 clases. |
| H05 | ALTA | Recall agregado 0,44303 y mAP50-95 0,26854 | `results.csv`, época 78 | Riesgo de falsos negativos; insuficiente para seguridad. |
| H06 | ALTA | Latencia móvil corta ~2,18 s/ciclo en APK debug histórica | `phone_latency_before.json` | Alertas potencialmente tardías; no hay benchmark release actual. |
| H07 | ALTA | Release firmado con clave debug | `android/app/build.gradle.kts` | No apto para distribución segura/Play Store. |
| H08 | ALTA si AWS se publica | API restringida por IP, sin autenticación de identidad en cliente | `template.yaml` ResourcePolicy CIDR; cliente solo `Accept` | IP compartida/NAT no identifica usuario; exposición/abuso si política cambia. |
| H09 | ALTA | Evaluación con usuarios/OM/accesibilidad no encontrada | búsqueda en docs/tests | No sustenta utilidad, comprensión ni seguridad humana. |
| H10 | MEDIA-ALTA | `usesCleartextTraffic=true` | Manifest | Permite tráfico HTTP de otros componentes aunque AWS exija HTTPS. |
| H11 | MEDIA | Contrato NMS ambiguo | `nms_in_graph=false`, `requires_nms=false`, IoU no usado | Posibles duplicados si la salida exportada no los resuelve. |
| H12 | MEDIA | Tracking por IoU sin modelo de movimiento | `CampusTracker`; `assignTracks` global | Puede cambiar IDs ante oclusión/cruces; la deduplicación por dirección mitiga repetición de personas. |
| H13 | MEDIA | CERM no calibrado con evidencia humana | umbrales fijos en `campus_contract.dart` | Sobrealerta, fatiga o priorización inadecuada. |
| H14 | MEDIA | `main.dart` concentra demasiadas responsabilidades | Miles de líneas, múltiples dominios y overlay | Cambios frágiles, pruebas y ownership difíciles. |
| H15 | MEDIA | Ruta navegación no es routing peatonal | bearing/distancia en `main.dart` | Instrucciones pueden ignorar edificios, cruces o barreras. |
| H16 | MEDIA | SOS es mediado, no entrega garantizada | `_triggerSos` abre apps externas | Puede fallar sin app/red/confirmación. |
| H17 | MEDIA | Persistencia sensible no cifrada explícitamente | SharedPreferences contactos/historial | Riesgo en dispositivo comprometido/backups/exportación. |
| H18 | MEDIA | Repositorio enorme y sin raíz Git verificada | inventario 57,16 GiB; no `.git` raíz | Reproducibilidad, versionado y revisión dificultados. |
| H19 | MEDIA | Assets VLM huérfanos ~2,12 GB | `assets/mobilevlm`, no `pubspec` | Confusión, copias y almacenamiento innecesario. |
| H20 | MEDIA | 75 paquetes tienen versiones posteriores incompatibles | salida reproducida de `flutter` | Riesgo futuro de soporte/seguridad; actualización no trivial. |
| H21 | RESUELTO EN CÓDIGO | USB host dejó de ser obligatorio | Manifest `required=false` | La ausencia de USB host no excluye por ese requisito; hardware USB real pendiente. |
| H22 | MEDIA | No hay fallback local/remoto | `ObjectDetectionFactory` | Una falla deja la ruta sin alternativa. |
| H23 | BAJA-MEDIA | Release sin minify/shrink | Gradle | APK y superficie mayores; se desactivó por compatibilidad ML Kit. |
| H24 | BAJA-MEDIA | Descripción `pubspec` genérica | “A new Flutter project.” | Baja calidad de metadatos y mantenibilidad. |
| H25 | MEDIA-ALTA | Cuadros en vídeo con desfase entre capturas | `LiveDetectionPreview`; hora de último análisis; ventana 5 s | Movimiento puede desalinear cajas; el inspector exacto permite contrastarlas. |
| H26 | MEDIA-ALTA | Exclusión voluntaria de clases | `setExcludedClasses`; casillas y voz | Una clase excluida deja de avisar aunque fuera peligrosa; UI debe comunicar la selección. |
| H27 | MEDIA | Continuidad de fondo limitada por proceso/fabricante | FGS, wake lock, `onTaskRemoved` | Cámara/CPU activas consumen energía; pruebas prolongadas y USB en reposo pendientes. |
| H28 | CORREGIDO; MATRIZ FÍSICA PENDIENTE | Doble rotación del preview Camera2 | Separación `preview_rotation_degrees` / `rotation_degrees` | Trasera observada derecha; frontal/USB/giros no validados en conjunto. |

## 3. Riesgos de percepción

- Objetos fuera de 22 clases son invisibles al detector.
- Cajas pequeñas, ocluidas, borrosas, a contraluz o fuera del dominio pueden omitirse.
- Vidrio es especialmente sensible a reflejos/transparencia; el código reconoce incertidumbre, pero no hay benchmark específico final.
- Escalera, bache y bordillo necesitan diversidad de geometrías/cámaras; métricas agregadas ocultan el desempeño crítico.
- Una confianza >0,30 puede activar una prioridad alta; CERM pondera clase/geometría mucho más que confianza.
- No se encontró detección explícita de superficie mojada, cable o ascensor; fueron excluidos de Campus22.

## 4. Rendimiento y energía

Los dos modelos son FP32/CPU y pesan ~170 MB. El ciclo captura, decodifica, crea tensor, cruza MethodChannel, ejecuta detector y opcionalmente Depth. La evidencia debug muestra que Depth es más lento que el detector. No hay perfil sostenido release, por lo que no se sabe si la asistencia mantiene latencia aceptable, consumo o temperatura durante uso real. Ejecutar continuamente cámara+dos ONNX+TTS/GPS puede ser energéticamente costoso; esto es una inferencia arquitectónica, no una medición.

## 5. Concurrencia y ciclo de vida

Fortalezas: una operación por vez, generaciones de cancelación, descarte de stale, filtro que invalida resultados y servicio explícito de continuidad en fondo. Sin FGS, background suspende cámara/voz. Riesgos restantes:

- callbacks de plugins nativos y lifecycle pueden variar entre fabricantes;
- cerrar cámara/ORT durante detach o background requiere pruebas stress físicas;
- un ciclo >5 s caduca aunque termine correctamente;
- speech, diálogo, navegación y cámara comparten un `State` grande;
- no se probaron rotación, low-memory kill y reanudación prolongada en matriz de dispositivos.

## 6. Privacidad y seguridad

### Positivo

- Inferencia local por defecto; imágenes no se guardan por defecto.
- Captura de dataset requiere flags y consentimiento; sanea metadatos y limita 100.
- Hash/tamaño de modelos verificados; backend limita tamaño/tipos y no devuelve imágenes en jobs.
- AWS usa HTTPS y recurso de API con CIDR whitelist; SageMaker tiene network isolation.

### Pendiente

- El Manifest permite cleartext global.
- Contactos/historial no usan almacenamiento cifrado explícito.
- Falta política de privacidad/retención visible en app.
- CIDR no equivale a autenticación/autorización por usuario.
- No se verificó SAST/SCA, SBOM, firma release, Play Integrity ni gestión de vulnerabilidades.
- Logs y exports pueden contener texto sensible; deben tener esquema de minimización y borrado.

## 7. Deuda y duplicación

El workspace conserva builds, caches, venvs, toolchains, modelos base, modelos activos, artefactos legacy, copias consolidadas y backups. Esto ofrece trazabilidad, pero dificulta saber qué es autoritativo. Hay contratos similares en Dart/Python/JSON; informes históricos con cifras válidas para versiones distintas; dos rutas de inferencia; y lógica de UI/dominio en `main.dart`. Se necesita un manifiesto de release por commit/hash y almacenamiento externo para binarios/datasets.

## 8. Qué impide producción

1. No existe definición/aceptación de riesgo de uso.
2. No hay validación robusta de exactitud crítica ni profundidad.
3. No hay estudio con población objetivo y profesionales.
4. Latencia/energía/estabilidad release no están caracterizadas.
5. Firma, seguridad, privacidad y cumplimiento de distribución incompletos.
6. Navegación/SOS no son servicios garantizados.
7. Falta monitoreo de fallos y proceso de actualización segura del modelo.

## 9. Fortalezas técnicas

- Contratos estrictos de hash/shape/clases/freshness.
- Inferencia local y privacidad por defecto.
- Separación `distanceM` calibrada vs estimada.
- Cancelación y correlación cuidadosas.
- Mensaje explícito de que ausencia de detección no confirma seguridad.
- Pruebas extensas de software y artefactos de paridad.
- Pipeline ML con procedencia, preflight y advertencias honestas.

<!-- FIN: 09_PROBLEMAS_Y_LIMITACIONES.md -->

---

<a id="capitulo-11"></a>

<!-- INICIO: 10_ROADMAP_DE_MEJORAS.md -->

# Roadmap técnico priorizado

Esta tabla describe trabajo **pendiente**, no funcionalidades ya entregadas. Cámara seleccionable, orientación, clases, agrupación de personas, ajustes y continuidad con pantalla bloqueada ya se implementaron; todavía requieren validación de campo. P0 bloquea afirmaciones de eficacia; P1 una beta investigativa; P2 mejora ingeniería.

| Mejora | Problema actual | Evidencia | Propuesta | Beneficio esperado | Dificultad | Prioridad | Validación necesaria |
|---|---|---|---|---|---|---|---|
| Definir claims y protocolo de seguridad | Riesgo de presentar apoyo como garantía | H01/H09 | Especificar uso previsto, exclusiones, hazard analysis y stop criteria con comité ético/OM | Comunicación responsable | Media | P0 | Revisión ética, legal y de expertos |
| Completar ground truth Campus22 | 23.228 anotaciones heredadas | preflight | Revisar estratificadamente imágenes y cajas críticas; registrar acuerdo interanotador | Métricas defendibles | Alta | P0 | Auditoría de etiquetas y muestreo independiente |
| Holdout completo por clase | Extintor ausente y clases raras | preflight | Crear test separado por sesión/fuente, con todas las clases y negativos verificados | Evaluación por clase | Alta | P0 | P/R/AP e IC por clase/subgrupo |
| Evaluar/calibrar Depth | No hay error métrico | `camera_calibration=null` | Dataset de distancias por dispositivo/altura/óptica; comparar MAE/AbsRel; decidir si calibrar o eliminar lenguaje métrico | Riesgo consistente | Alta | P0 | Ground truth láser/cinta, múltiples escenas y teléfonos |
| Benchmark Android release | Solo muestras debug cortas | artefactos S25 | Protocolo ≥30 min, warm/cold, p50/p95/p99, RAM/CPU/batería/temperatura, varios dispositivos | Presupuesto real de latencia/energía | Media | P0 | Scripts y condiciones repetibles |
| Validación con usuarios segura | No existe evidencia UX real | búsqueda | Estudio por fases: laboratorio estático → recorridos controlados con acompañamiento; consentimiento y accesibilidad | Comprensión/carga/valor real | Alta | P0 | Comité ético, OM, métricas humanas; nunca usar app sola |
| Cuantización evaluada | 170 MB FP32 y latencia alta | modelos/config | Probar INT8 estático/dinámico o FP16 solo si ORT/provider lo soporta; calibración representativa | Menor RAM/latencia | Media-Alta | P1 | Paridad, AP por clase, Depth error, benchmark móvil |
| Optimizar Depth condicional | Depth domina tiempo | latencias | Mantener skip sin detección; evaluar frecuencia adaptativa/ROI o modelo menor con criterios de riesgo | Menor latencia/energía | Media | P1 | No degradar recall de alertas ni error de rango |
| Evaluar y robustecer tracking | Asignación global IoU sin movimiento | `CampusTracker`; `assignTracks` | Usar la asignación actual como baseline y comparar motion/Kalman o tracker liviano | Menos ID switches/duplicados | Media | P1 | MOTA/IDF1/ID switches en secuencias campus |
| Calibrar CERM | Umbrales heurísticos | contrato | Dataset de escenarios anotados por expertos; análisis de sensibilidad y ablation | Prioridad más defendible | Alta | P1 | Recall de peligros, tasa de alertas y carga cognitiva |
| Resolver contrato NMS | Config ambigua | model config | Inspeccionar grafo/export; documentar supresión o agregar NMS probado | Evitar duplicados | Baja-Media | P1 | Fixtures con cajas solapadas y paridad |
| Modularizar `main.dart` | Acoplamiento alto | archivo principal | Extraer controllers de voz, navegación, contactos, OCR y lifecycle; interfaces inyectables | Mantenibilidad/testabilidad | Media | P1 | Regresión vigente de 159 pruebas más nuevas pruebas de contratos |
| Endurecer release Android | Firma debug/cleartext | Gradle/Manifest | Keystore seguro fuera del repo, cleartext false, shrink con reglas, SBOM y pipeline firmado | Distribución segura | Media | P1 | Build release, firma, ML Kit/ORT, pruebas SCA |
| Mejorar almacenamiento privado | SharedPreferences sensible | contactos/historial | Minimización, borrado, consentimiento, cifrado con Keystore cuando aplique | Privacidad | Media | P1 | Threat model y pruebas de migración |
| Autenticar ruta AWS | CIDR sin identidad | template/client | Si se conserva: auth de corta duración, WAF/quotas, no secretos embebidos; o retirar de build local | Menos abuso/exposición | Alta | P1 | Pen test, IAM least privilege, logs sin PII |
| Accesibilidad sistemática | TalkBack/contraste no auditados | UI/tests; hápticos/verbosidad ya configurables | Revisar Semantics, foco, contraste y uso de clases/pantalla por voz | Uso más inclusivo | Media | P1 | TalkBack, Accessibility Scanner y usuarios |
| Matriz de dispositivos | Evidencia puntual de un teléfono | docs | Gamas distintas desde minSdk 24, incluyendo API 37 observado, formatos de página y cámaras/idiomas | Compatibilidad real | Alta | P1 | Suite física automatizada |
| Navegación responsable | Bearing recto puede engañar | navegación | Reetiquetar como orientación; usar proveedor de rutas accesibles solo con datos fiables y advertencias | Menos interpretación errónea | Alta | P1 | Evaluación de rutas, interiores y fallos |
| Gobernanza de repositorio | 57 GiB/duplicados | inventario | Git/LFS/DVC o registry; separar datos/modelos/builds; manifiesto de release con hashes | Reproducibilidad | Media | P2 | Reconstrucción limpia desde snapshot |
| Política de dependencias | 75 upgrades disponibles | salida Flutter | Renovate/Dependabot, ventanas de actualización y pruebas por plugin | Soporte/seguridad | Media | P2 | Analyze, tests, build y dispositivo |
| CI integral | Evidencia dispersa | logs/XML | Pipeline determinista Flutter+Python+hashes+APK smoke; artefactos versionados | Menos regresiones | Media | P2 | Ejecución limpia y repetible |
| Validar overlay y todas las cámaras | Última superposición física pendiente | `LiveDetectionPreview`; orientación observada solo en trasera | Comprobar porcentajes, `cover`, frontal, giros, modos y movimiento; medir desfase | Correspondencia visual documentada | Media | P1 | Escenas controladas y comparación con captura exacta |
| Medir alertas en multitudes | Cooldown de personas 20 s es heurístico | `CampusAlertManager`; `groupedHazardMessages` | Comparar agrupación/selección con casos anotados y evaluación ética de carga | Menos repetición sin ocultar escaladas | Media-Alta | P1 | Avisos/min, recall de peligros, comprensión y preferencias |
| Caracterizar pantalla bloqueada | Solo tres ciclos puntuales comprobados | FGS/wake lock y `Dozing` | Ensayos sostenidos con bloqueo, audio, USB/OTG, revocación y cierre | Continuidad y energía reproducibles | Media | P1 | Matriz de teléfonos, temperatura, batería, recuperación y cese real |

## Orden recomendado

### Etapa 1 — validez antes de optimización

Claims, ética, ground truth, holdout, profundidad y benchmark. No reentrenar todavía por inercia: primero determinar si la limitación proviene de datos, taxonomía, umbral, dominio o arquitectura.

### Etapa 2 — modelo y alertas

Solo si la evaluación confirma brechas: balancear/revisar clases, reentrenar con diseño controlado, comparar baseline vs candidato, calibrar umbral y CERM. Reentrenar está justificado si la revisión demuestra falsos negativos sistemáticos, clases raras insuficientes o domain shift; no por el simple deseo de una cifra mayor.

### Etapa 3 — dispositivo y producto

Optimización ORT/cuántica, tracking, accesibilidad, privacidad, release y matriz Android. Toda optimización debe conservar exactitud/seguridad por clase.

### Etapa 4 — estudio humano

Pruebas escalonadas con acompañamiento profesional, nunca movilidad autónoma basada solo en el prototipo. Definir resultados como comprensión, carga, tiempo de respuesta y utilidad percibida, no “seguridad garantizada”.

## Criterios mínimos de salida de una beta investigativa

- Holdout humano y completo, con resultados por clase/subgrupo.
- Depth calibrada/evaluada o mensajes sin metros.
- Latencia p95 y estabilidad sostenida aceptadas por protocolo.
- TalkBack/contraste y flujo sin visión verificados.
- Firma release, privacidad y threat model cerrados.
- Protocolo ético aprobado y disclaimers claros.
- Cero afirmaciones de camino libre o reemplazo de ayudas primarias.

<!-- FIN: 10_ROADMAP_DE_MEJORAS.md -->

---

<a id="capitulo-12"></a>

<!-- INICIO: 11_ODS_Y_OUTCOMES.md -->

# Contribución académica, ODS y Student Outcomes

## 1. Lo demostrado y lo que aún es una hipótesis

| Dimensión | Demostrado por código/evidencia | Requiere evidencia adicional |
|---|---|---|
| Problema técnico | Integrar detección local, Depth, riesgo y voz en Android | Magnitud del problema en la población/campus objetivo |
| Solución | Prototipo funcional con 22 clases, OCR, TTS/STT y servicios auxiliares | Efectividad comparada frente a baseline/alternativas |
| Privacidad | Inferencia visual local predeterminada | Percepción de privacidad, cumplimiento y threat model completo |
| Accesibilidad | Controles, voz, layouts y Semantics parciales | Usabilidad TalkBack y con personas ciegas/baja visión |
| Calidad IA | Métricas agregadas y paridad ONNX | Ground truth íntegro, clases raras, campo y profundidad |
| Impacto educativo/social | Potencial de apoyo en campus | Participación, retención, autonomía o inclusión realmente medidas |
| Personalización de asistencia | Selección persistente de clases, agrupación de personas, velocidad/verbosidad y hápticos | Preferencias, carga cognitiva y riesgos de excluir clases evaluados con usuarios |
| Continuidad Android | Servicio de cámara y tres inferencias puntuales en reposo | Audio, batería, estabilidad prolongada, dispositivos/USB y beneficio real |

## 2. Problema y objetivos

No se encontró un documento autoritativo con la redacción formal de **problema de investigación, objetivo general, objetivos específicos e hipótesis**. Por tanto, no se atribuye una formulación inventada a la tesis. Como mapa para revisar con el autor:

- El código demuestra que es viable construir un prototipo Android que transforma percepción visual local en información auditiva contextual.
- Puede alinearse con un objetivo de diseño/implementación/evaluación técnica.
- No demuestra por sí mismo mejora de autonomía, seguridad, desempeño académico o inclusión.

Una defensa debe insertar la redacción oficial de la tesis y luego mapear cada objetivo a evidencia. Si el objetivo dice “mejorar movilidad” o “incrementar seguridad”, hace falta un diseño humano/operacional; métricas mAP y tests de software no bastan.

## 3. Diseño experimental que puede sostenerse

### Evidencia disponible

- Entrenamiento YOLO26m Campus22 con configuración y splits preservados.
- Métricas de validación por época.
- Exportación ONNX y paridad en 40 imágenes.
- Pipeline Android y pruebas unitarias/widget.
- Observaciones cortas en Galaxy S25 Ultra.
- Registro actual de 159 pruebas aprobadas, una omitida; instalación debug y orientación trasera observada. Son evidencia de ingeniería, no eficacia de movilidad.

### Diseño aún necesario

1. Preguntas/hipótesis explícitas y variables.
2. Baselines: detector anterior, modelo sin Depth/CERM, y/o configuraciones de alerta.
3. Holdout humano por clase y subgrupo sin fuga por sesión/fuente.
4. IC/bootstrap y análisis de falsos positivos/negativos críticos.
5. Evaluación de Depth con ground truth.
6. Benchmark Android repetido y controlado.
7. Estudio de accesibilidad/usuario con protocolo ético y acompañamiento.

## 4. ODS 10 — Reducción de las desigualdades

La meta pertinente es **10.2**: promover la inclusión social, económica y política de todas las personas, incluidas las personas con discapacidad. Fuente oficial: [Naciones Unidas, ODS 10](https://sdgs.un.org/goals/goal10).

MagicVision se relaciona **potencialmente** con 10.2 al investigar una herramienta de acceso contextual en campus. El código no mide el indicador 10.2.1 ni demuestra reducción de desigualdad. Para sostener contribución se necesitarían indicadores de acceso/participación, barreras reducidas, uso real, aceptabilidad y cobertura, desagregados y con diseño ético.

## 5. ODS 4 — Educación de calidad

Metas pertinentes:

- **4.3:** acceso igualitario a educación técnica, vocacional y superior.
- **4.5:** acceso igualitario para grupos vulnerables, incluidas personas con discapacidad.
- **4.a:** instalaciones educativas sensibles a discapacidad y entornos inclusivos/seguros, si el marco institucional la incorpora.

Fuente oficial: [Naciones Unidas, ODS 4](https://sdgs.un.org/goals/goal4).

El contexto universitario y las clases campus permiten argumentar relevancia para acceso al entorno educativo. No se encontraron datos de matrícula, permanencia, aprendizaje o acceso al campus atribuibles a MagicVision. La relación es de **alineación del propósito**, no de impacto comprobado.

## 6. ABET Computing Student Outcomes

Se usa como referencia la versión **2026–2027** de los criterios CAC. Fuente oficial: [ABET Criteria for Accrediting Computing Programs 2026–2027](https://www.abet.org/accreditation/accreditation-criteria/criteria-for-accrediting-computing-programs-2026-2027/).

| Outcome ABET | Evidencia posible en MagicVision | Brecha para demostrar logro estudiantil |
|---|---|---|
| 1. Analizar un problema complejo y aplicar principios de computación | Descomposición cámara→IA→riesgo→voz; análisis de datos y límites | Documento de requisitos, alternativas y razonamiento individual/equipo |
| 2. Diseñar, implementar y evaluar una solución | App Android, modelos, CERM, tests y artefactos | Evaluación contra requisitos medibles y usuarios; trazabilidad formal |
| 3. Comunicar eficazmente | Informes, diagramas, documentación y mensajes accesibles | Presentación/paper revisados y evidencia de comunicación a audiencias distintas |
| 4. Responsabilidad profesional, legal y ética | Privacidad local, advertencias, consentimiento de captura, licencias de datos | Evaluación ética formal, privacidad, sesgo, seguridad y protocolo humano |
| 5. Trabajo en equipo/liderazgo | NO VERIFICABLE desde código | Roles, contribuciones, decisiones, retrospectivas y evaluación de equipo |
| 6 CS. Aplicar teoría de CS y fundamentos de desarrollo | ML/CV, estructuras, concurrencia, arquitectura móvil, evaluación | Explicar fundamentos, complejidad, decisiones y comparación con alternativas |

El repositorio puede ser evidencia de producto, pero ABET evalúa resultados del estudiante/programa; no se infiere automáticamente autoría, liderazgo o dominio individual.

## 7. Contribución académica defendible

Una formulación prudente sería: integración y evaluación técnica preliminar de un pipeline local Android para detección contextual de elementos universitarios y generación de alertas auditivas, con contratos de frescura, privacidad y control temporal. La novedad no debe atribuirse a inventar YOLO, OCR o Depth, sino a su integración, taxonomía Campus22, CERM y decisiones de despliegue, siempre comparadas con literatura/alternativas.

## 8. Limitaciones del estudio a declarar

- Prototipo experimental y una plataforma móvil principal.
- Métricas agregadas sobre anotaciones mayormente heredadas.
- Clase sin evaluación retenida.
- Profundidad sin calibración ni error métrico.
- Pocas observaciones físicas y en debug.
- Ausencia de evaluación longitudinal/usuarios/OM.
- Dependencia de condiciones de cámara, motores de voz y servicios externos.
- No reemplaza ayudas de movilidad ni garantiza seguridad.

## 9. Evidencia necesaria para tesis/full paper

- Redacción oficial de problema, objetivos, hipótesis y alcance.
- Protocolo, aprobación ética y caracterización de participantes si hay estudio humano.
- Tabla por clase y matriz de confusión del modelo vigente.
- Ablation detector solo vs +Depth vs +tracking/CERM.
- Análisis de error cualitativo y cuantitativo.
- Repetibilidad con commits/hashes/entorno.
- Amenazas a validez interna, externa, de constructo y conclusión.

<!-- FIN: 11_ODS_Y_OUTCOMES.md -->

---

<a id="capitulo-13"></a>

<!-- INICIO: 12_GUIA_PARA_SUSTENTACION.md -->

# Guía para sustentación

## 1. Tesis técnica central

MagicVision demuestra la factibilidad de ejecutar en Android una cadena local de percepción y asistencia: cámara → YOLO26m Campus22 → profundidad monocular estimada → tracking/CERM → interfaz y voz. El aporte demostrable es la integración y trazabilidad del prototipo; no es una certificación de movilidad segura.

## 2. Guion recomendado de 12 diapositivas

1. Problema y población, usando evidencia académica externa a incorporar.
2. Alcance y claims: apoyo experimental, no reemplazo de ayudas.
3. Requisitos: privacidad local, frescura, respuesta auditiva y campus.
4. Arquitectura extremo a extremo.
5. Dataset/taxonomía Campus22 y procedencia.
6. Detector y exportación ONNX.
7. Depth y su limitación de calibración.
8. CERM, tracking y supresión de alertas.
9. App/UX: OCR, voz, navegación, contactos/SOS.
10. Pruebas y métricas, separando reproducido/documentado/no disponible.
11. Limitaciones y riesgos.
12. Roadmap experimental y contribución ODS/ABET.

## 3. Flujo resumido para explicar oralmente

“La app restaura la cámara elegida y carga dos sesiones ONNX CPU. Solicita un frame reciente JPEG o píxeles directos opcionales, prepara RGB letterbox 640 por 640 y ejecuta Campus22; con detecciones válidas, ejecuta Depth sobre el mismo tensor. Excluye las clases elegidas antes de CERM y seguimiento. El tracker usa asignación global por clase e IoU; CERM aplica reglas. Personas se agrupan por dirección, se priorizan máximo dos avisos y TTS anuncia distancias como estimadas. El vídeo permanece en movimiento con cuadros del último análisis; el inspector muestra la foto exacta. Un servicio iniciado visible permite continuar en reposo. Cambios de clases, cancelación, desconexión y caducidad invalidan resultados.”

## 4. Cifras que pueden citarse

- 22 clases Campus22.
- 24.226 imágenes experimentales: 16.570/5.238/2.418.
- 998 revisadas explícitamente y 23.228 heredadas.
- Mejor época 78: P 0,57324; R 0,44303; mAP50 0,45257; mAP50-95 0,26854.
- ONNX detector 81.731.115 bytes; Depth 88.385.057 bytes.
- Paridad: 40 imágenes y 89/89 detecciones, no exactitud.
- Regresión vigente registrada: 159 tests aprobados, uno omitido; analyze limpio. No se reejecutó para editar documentación.
- Muestra móvil histórica: ~2,18 s mediana/ciclo debug; no FPS estable.

Siempre mencionar la fuente y limitación junto a la cifra.

## 5. Cifras/afirmaciones que no deben hacerse

- “Detecta todos los obstáculos” o “camino seguro/despejado”.
- “La profundidad mide metros exactos”.
- “Funciona a 30 FPS” o “1 FPS” sin benchmark actual.
- “Tiene 95 % de precisión” si no existe esa métrica.
- Usar métricas del modelo histórico de 10 clases como Campus22.
- “Validado con personas ciegas” o “clínicamente validado”.
- “SOS llama/envía automáticamente” sin explicar mediación externa.
- “Navegación giro a giro” para el bearing directo.
- “AWS está desplegado” sin evidencia operativa.

## 6. Preguntas probables y respuestas trazables

### ¿Por qué YOLO26m?

El repositorio conserva el run y exportación del modelo m; el compromiso buscado fue capacidad frente a una variante pequeña. Sin embargo, no hay comparación móvil final n/s/m para Campus22, por lo que no se afirma que sea óptimo.

### ¿CERM es inteligencia artificial?

Es lógica contextual heurística sobre salidas de modelos. La IA aprendida está en detector/Depth/OCR/STT; CERM codifica reglas, tracking y prioridades auditables.

### ¿Cómo evitan alertas repetidas?

Asignación global por IoU; clave track+clase y 7 s para clases generales. Personas se agrupan/deduplican por dirección durante 20 s, aunque cambie el ID. Aumento de riesgo o caída ≥1 m permiten aviso anticipado. Máximo dos avisos/ciclo; no se ha evaluado formalmente carga cognitiva.

### ¿Por qué Depth no es una distancia real?

El modelo da escala preentrenada, pero `camera_calibration` es nula y las unidades se declaran no calibradas. Se usa como estimación aproximada y necesita evaluación física.

### ¿Funciona sin Internet?

El núcleo YOLO+Depth+CERM local sí. OCR/STT/TTS dependen de recursos instalados; geocoding/mapas/WhatsApp/AWS pueden requerir red.

### ¿Qué se validó en teléfono?

Hay evidencia histórica y observaciones puntuales nuevas en SM-S938U1/API 37: instalación debug, orientación trasera y tres inferencias nuevas en `Dozing`. El último overlay quedó pendiente de observación física al bloquearse el teléfono; audio en reposo, USB, exactitud y estabilidad prolongada no se deducen de esas comprobaciones.

### ¿Qué significa desactivar personas u otra clase?

Se filtran sus detecciones antes de CERM, cuadros y avisos; el modelo conserva sus 22 clases. La elección se guarda y puede hacerse por voz. Una clase excluida no advertirá peligros de ese tipo.

### ¿Los cuadros siguen objetos en tiempo real?

Se actualizan con cada análisis vigente mientras el vídeo continúa. No se predice el movimiento entre capturas, por lo que puede haber desfase; la foto del inspector sí conserva la correspondencia exacta con las cajas.

### ¿Qué pasa si no detecta nada?

La app dice que no se detectaron objetos, pero explícitamente aclara que esto no confirma camino libre.

### ¿Principal limitación?

Falta de ground truth plenamente revisado y evaluación humana/operacional; además, Depth no calibrada y latencia móvil por caracterizar.

### ¿Contribución académica?

Integración local trazable de percepción, contexto temporal y alerta auditiva para un dominio universitario; su impacto social aún es hipótesis a evaluar.

## 7. Demostración segura

- Usar una escena de mesa controlada, sin caminar.
- Mostrar versión/hash/configuración.
- Ejecutar detección, OCR y pausa/reanudación.
- Aclarar que las cajas son predicciones.
- Tener plan B con video/logs si falla hardware.
- No activar SOS hacia un contacto real sin coordinación.
- No pedir a una persona con discapacidad que dependa del prototipo.

## 8. Evidencias para anexos

| Evidencia | Ruta |
|---|---|
| Código app | `01_app_magicvision_final/app_flutter_magicvision/lib` |
| Config modelo | `assets/models/model_config.json`, `depth_config.json` |
| CERM | `lib/core/config/campus_contract.dart` y `walking_assist.dart` |
| Métricas | `training/runs/.../results.csv` |
| Preflight | `reports/campus22_full_existing_preflight.json` |
| Paridad | `tools/local_inference/artifacts/validation.json` |
| Rendimiento | `phone_latency_before.json`; documentos S25 |
| Tests | `test/`, `integration_test/`, reportes XML |
| Inventario | `03_documentacion/INVENTARIO_MAESTRO_COMPLETO.md` |

## 9. Glosario

| Término | Definición en este proyecto |
|---|---|
| Campus22 | Taxonomía ordenada de 22 clases para contexto universitario. |
| YOLO26m | Variante de detector registrada por la configuración/Ultralytics. |
| ONNX | Formato de intercambio usado para despliegue móvil. |
| ORT | ONNX Runtime Android. |
| Letterbox | Redimensionado conservando aspecto con padding. |
| Bounding box | Rectángulo normalizado de una detección. |
| CERM | Motor contextual heurístico de riesgo y mensajes. |
| IoU | Intersección sobre unión usada para asociar cajas. |
| NMS | Supresión de cajas duplicadas; no se encontró etapa explícita local. |
| Depth monocular | Estimación de profundidad desde una sola imagen. |
| TTS/STT | Texto a voz / voz a texto. |
| OCR | Reconocimiento óptico de caracteres. |
| mAP50 / mAP50-95 | Métricas de detección a umbrales IoU; no son “seguridad”. |
| Paridad | Similitud entre implementación PyTorch y ONNX, no calidad ground truth. |
| Ground truth | Anotación de referencia validada para evaluación. |
| Freshness | Edad máxima aceptada de una captura/resultado. |

## 10. Datos faltantes antes de cerrar tesis/paper

1. Problema, objetivo e hipótesis oficiales.
2. Matriz de requisitos y trazabilidad.
3. Holdout completamente revisado y resultados por clase.
4. Error de Depth con protocolo físico.
5. Benchmark release sostenido y multidispositivo.
6. Análisis de falsos negativos críticos.
7. Estudio de accesibilidad/usuario con aprobación ética.
8. Baselines y ablations.
9. Versión Git/DOI/manifiesto reproducible.
10. Amenazas a validez y declaración de datos/licencias.

## 11. Checklist de coherencia final

- Modelo activo: Campus22 de 22 clases, no legacy 10.
- Ruta default: local, no AWS.
- Distancia: estimada/no calibrada.
- CERM: reglas, no red neuronal.
- Tests: software, no validación humana.
- Teléfono: separar evidencia histórica, observaciones puntuales del 05/11 y verificaciones físicas pendientes de la última APK.
- ODS: alineación potencial, no impacto medido.
- ABET: evidencia de proyecto, no logro automático del outcome.

<!-- FIN: 12_GUIA_PARA_SUSTENTACION.md -->

---
