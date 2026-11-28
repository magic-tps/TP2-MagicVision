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

