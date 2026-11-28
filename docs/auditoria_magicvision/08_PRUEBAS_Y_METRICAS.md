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

