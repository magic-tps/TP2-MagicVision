# MagicVision: ampliación de datos para las once clases

Actualización posterior al informe de mejora inicial. Estado del inventario: 2026-09-21T03:20:37.361295+00:00.

Se descargaron e importaron **10.032 registros adicionales**. Tras excluir coincidencias SHA256 con todo lo anterior y repeticiones entre fuentes, esta ampliación aporta **10.032 imágenes nuevas distintas**. El inventario combinado contiene **19.444 imágenes distintas**. **Las once clases recibieron ejemplos nuevos.**

## Distribución medida

| ID | Clase | Imágenes antes | Nuevas distintas en esta ampliación | Total de imágenes distintas |
| ---: | --- | ---: | ---: | ---: |
| 0 | person | 4420 | 2040 | 6460 |
| 1 | car | 1090 | 1404 | 2494 |
| 2 | motorcycle | 282 | 821 | 1103 |
| 3 | bus | 283 | 821 | 1104 |
| 4 | bicycle | 254 | 857 | 1111 |
| 5 | stairs | 1266 | 801 | 2067 |
| 6 | pothole | 1510 | 3036 | 4546 |
| 7 | pole | 37 | 579 | 616 |
| 8 | traffic_sign | 448 | 1006 | 1454 |
| 9 | obstacle | 317 | 806 | 1123 |
| 10 | trash_bin | 1018 | 384 | 1402 |

“Antes” incluye el dataset original y la ampliación previa de 4.308 imágenes. Las clases pueden coexistir; no sumar sus columnas como imágenes independientes. Los conteos son por SHA256: variantes visualmente similares siguen pendientes de revisión. Las columnas no son una partición de entrenamiento aprobada. [Inventario JSON](magicvision_ml_improvement/reports/expansion_v3_inventory.json) y [CSV](magicvision_ml_improvement/reports/expansion_v3_distribution.csv).

## Fuentes incorporadas

- **Open Images**: 6047 imágenes nuevas aceptadas en este lote. Metadatos de imágenes CC-BY-2.0 y anotaciones CC-BY-4.0; autor/enlace conservados. Se excluyen IDs y hashes ya adquiridos, y el muestreo es reproducible. Bench e hidrante se asignan a `obstacle` según el alcance anterior; no se usa cualquier objeto desconocido como obstáculo. Las clases humanas Man/Woman/Boy/Girl se unifican a `person`. [Fuente oficial](https://storage.googleapis.com/openimages/web/factsfigures_v7.html).
- **HOT-OSM / UC Berkeley, Street-level Poles**: 579 imágenes, 960 cajas de postes importadas; licencia declarada CC-BY-SA-4.0 y revisión de procedencia individual pendiente. Se excluyen torres y negativos no revisados para las once clases. Se conservaron train/val/test de origen. 9 registros se pusieron fuera de la importación por cajas inválidas. [Dataset publicado](https://huggingface.co/datasets/hotosm/streetlevel-poles).
- **RDD2022**: 3036 imágenes con anotaciones D40, convertidas a `pothole`; las grietas D00/D10/D20 no se convierten en huecos. Se usa India, Japón y Estados Unidos, licencia CC-BY-4.0. Los enlaces por país devolvieron 403; se extrajeron sus ZIP desde el repositorio oficial de Figshare mediante rangos HTTP y CRC del archivo contenedor, evitando el ZIP completo de 13 GB. [Catálogo y licencia](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547).
- **Smart Bin / subconjunto legacy**: 370 imágenes adicionales de tachos, 403 cajas y 100 grupos de captura del publicador; licencia MIT declarada por imagen. Se conservan splits y grupos; los recortes de un mismo tacho no se cuentan como nuevas imágenes. Son escenas de una ciudad durante una semana, por lo que no demuestran diversidad geográfica ni rendimiento en el campus. [Dataset y procedencia](https://huggingface.co/datasets/arudaev/smart-bin-detect).

**Cuota de tachos no completada:** se plantearon 800 imágenes adicionales en Open Images, pero quedaban solo 14 compatibles tras excluir la recopilación anterior. La segunda fuente aporta 370; frente a esa meta orientativa aún faltan 416 imágenes distintas. No se duplicaron datos para aparentar que se alcanzó. El inventario total de tachos figura en la tabla y supera la meta inicial de 1.000, que pertenecía a la etapa anterior.

Cada fuente conserva anotaciones, licencia, autor/procedencia disponibles y hashes. No se descargaron imágenes privadas del teléfono ni se usaron datos sintéticos como si fueran del campus.

## Calidad y posibilidad de entrenar

Se revisaron automáticamente 19444 registros: 0 errores de integridad/geometría, 0 conflictos de etiquetas para imágenes idénticas y 500 grupos por similitud, copia o sesión. Los grupos deben inspeccionarse: un grupo por sesión no significa que todas sus imágenes sean duplicadas. [Galería con cajas](magicvision_ml_improvement/reports/quality_v3/index.html).

Las anotaciones públicas son útiles, pero no garantizan cobertura de **todas las once clases en cada imagen**. En una muestra real de 220 imágenes de la recopilación anterior de Open Images y los postes nuevos, el modelo anterior sugirió cajas adicionales o distintas en 112; son propuestas que pueden estar equivocadas, **no una tasa de errores confirmados** ni una evaluación del inventario completo. No se añadieron automáticamente a ground truth. [Propuestas para revisar](magicvision_ml_improvement/reports/annotation_gaps_v3.json).

Open Images documenta etiquetas no exhaustivas. Si se entrena YOLO tratando un objeto sin etiquetar como fondo, puede aumentar precisamente las omisiones que se quieren corregir. Por eso no basta con cambiar una bandera de aprobación. [Protocolo oficial de Open Images](https://storage.googleapis.com/openimages/web/evaluation.html), [guía de preparación de Ultralytics](https://docs.ultralytics.com/yolov5/tutorials/tips-for-best-training-results).

Se añadió un **editor local de cajas**: permite añadir, eliminar o cambiar clases, guardar etiquetas YOLO, registrar una decisión por imagen y exportar un manifiesto corregido con hashes de revisión. La documentación explica cómo guardar el TXT en su lugar correcto; la página no aprueba datos automáticamente. [Procedimiento de revisión](magicvision_ml_improvement/configs/review_workflow.md).

Se preparó un [primer lote equilibrado de 275 imágenes para revisión](magicvision_ml_improvement/datasets/review_v3_batch01/index.html), que conserva el inventario completo como referencia para seguir por lotes. Es un punto de inicio, no una validación completa del dataset.

El entrenador ahora comprueba que las imágenes y etiquetas coincidan con lo revisado, que no entren archivos ajenos al manifiesto y que no haya grupos compartidos entre particiones. Los derivados fotométricos no cuentan como nuevas escenas independientes. La partición conserva los archivos de etiquetas revisados sin reescribir su contenido.

**Aprobadas como completas en este momento: 0. No se ejecutó entrenamiento definitivo ni se sustituyó el checkpoint.** El conjunto reunido está preparado para revisión y conversión al entrenamiento; no se presenta como un dataset ya certificado. Hay hardware CUDA disponible y configuraciones E1/E2, pero descargar más datos no reemplaza corregir etiquetas.

## Secuencia para entrenar y demostrar una mejora

1. Revisar los paquetes locales, corregir objetos faltantes y procedencia, y registrar las decisiones. Priorizar postes, escaleras, tachos y clases con peor recall. Incluir negativos reales verificados.
2. Ejecutar `quality` y `split` sobre el manifiesto aplicado, manteniendo todas las filas originales en el manifiesto para conservar los holdouts. Resolver grupos que cruzan particiones.
3. Ejecutar `training/preflight.py`; entrenar E1 a 640 y E2 a 960 únicamente con la versión revisada, conservando el checkpoint anterior.
4. Comparar ambos modelos sobre las mismas escenas reservadas: precision **y** recall por clase, mAP, FP por imagen y latencia. Una precisión mayor obtenida eliminando detecciones no resuelve las omisiones. Los objetivos 95 % recall personas/escaleras y 90 % tachos siguen siendo metas, no resultados obtenidos.
5. Añadir escenas del S25 dentro de la universidad y reservar recorridos distintos. Fotos de carreteras o postes de servicios públicos aportan ejemplos, pero no acreditan rendimiento en pasillos del campus.

Los comandos están en [README](magicvision_ml_improvement/README.md). Las métricas del modelo anterior permanecen en el [informe de mejora inicial](MAGICVISION_MEJORA_MODELO_REPORTE.md). No hay un nuevo porcentaje de precisión que reportar porque no se ha entrenado y evaluado un candidato con estas imágenes. No se modificó AWS ni se publicó una APK.

## Verificación del flujo

- La suite `pytest` pasó 48 pruebas, incluidas importación, mapeos, selección equilibrada, revisión vinculada a hashes, separación de escenas y descarga por rangos. Las cinco pruebas adicionales del conversor RDD/postes también pasaron. [Resultado JUnit](magicvision_ml_improvement/reports/pipeline_v3_tests.xml).
- El editor se probó con Chromium/Playwright: dibujar, eliminar, exportar un TXT YOLO válido, descarga alternativa y vista de 390 px sin desbordamiento. No se modificaron ni aprobaron las etiquetas reales durante la prueba. [Resultado del navegador](magicvision_ml_improvement/reports/review_editor_browser_test.json).
- El lote inicial contiene 275 imágenes y ejemplos de las once clases, tomados del inventario combinado. [Comprobación del lote](magicvision_ml_improvement/reports/review_v3_batch01_validation.json).

Estas comprobaciones validan el software y la integridad de archivos; no son métricas de un detector nuevo.
