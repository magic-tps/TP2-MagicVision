# MagicVision: datos, evaluación e integración

**Resultado de la misión integral:** [informe, modelos y comparativas](docs/OPTIMIZACION_INTEGRAL_20261118.md).
En las mismas 580 fotografías de validación, la referencia S obtiene 43,44 % de
mIoU150 y 51,39 % de mIoU4; X a 640 obtiene 50,17 % y 58,31 %. L mantiene menor
coste, con 48,91 % y 55,57 % a 768. El filtro de tachos
L a 640 alcanza 94,43 % de precisión de píxeles y 20,42 % de recall con el ONNX
real. Estos modelos están preparados para inspección y no sustituyen el detector
móvil. El APK 1.1.4 corrige el preprocesado y conserva sus pesos anteriores.
El detector de tachos ajustado y las fusiones no aprobaron el criterio completo.

**Política vigente, 18/11/2026:** solo segmentaciones públicas originales
verificadas; el campus requiere máscaras manuales con aprobación humana.
La primera etapa verificó 14.336 fotografías y rechazó dos entrenamientos;
queda como [historial de preparación](docs/DATOS_VERIFICADOS_20261118.md).
La misión integral amplió ADE, ejecutó cinco entrenamientos nuevos y comparó
las alternativas con los resultados indicados arriba. El APK conserva sus pesos.
`ENTRENAR_SEGMENTACION_VERIFICADA.cmd` utiliza ahora el replay ADE limpio;
`ENTRENAR_TACHOS_VERIFICADOS.cmd` reproduce el especialista binario.
Ambos admiten `--check` para verificar sin entrenar; para entrenar se debe indicar
`--output` a una carpeta de experimento nueva.
`ENTRENAR_CAMPUS22.cmd` y los modos antiguos de etiquetas heredadas están bloqueados.
Las propuestas automáticas no se admiten como etiquetas de entrenamiento.

Para reproducir los ciclos nuevos, usar `scripts/integral_run_cycle.py`,
`scripts/integral_training_cycle.py` y los comandos del informe. El conjunto
ampliado verificado está en `datasets/verified_ade150_replay_v2/`.

Los inventarios y procedimientos históricos se conservan a continuación. La
documentación complementaria está reunida en
[`03_documentacion`](../03_documentacion/).

## Archivo histórico del proceso de ML

Los inventarios y procedimientos siguientes describen etapas anteriores. El estado vigente es el informe de optimización integral enlazado al inicio y `configs/active_dataset.json`.

La propuesta de **22 categorías y 24.770 imágenes únicas** excluía cables, pisos mojados y ascensores. Su inventario candidato era `datasets/campus22_v1/manifest.jsonl` y el editor usaba `--taxonomy campus22`. En esa etapa aún no existían una división aprobada ni un checkpoint de esas 22 clases. Consultar el [informe de la app de esa etapa](../03_documentacion/informes/MAGICVISION_INFORME_COMPLETO_APP.md), el [procedimiento YOLO26m](../03_documentacion/diseno_dataset/MAGICVISION_CAMPUS22_ENTRENAMIENTO.md) y el [reporte V5](../03_documentacion/diseno_dataset/MAGICVISION_AMPLIACION_CAMPUS_V5.md).

La etapa inicial de diez clases y la preparación del soporte para `trash_bin` están documentadas en [MAGICVISION_MEJORA_MODELO_REPORTE.md](../03_documentacion/informes/MAGICVISION_MEJORA_MODELO_REPORTE.md).

La ampliación posterior a **once clases** está en [MAGICVISION_AMPLIACION_DATASET_V3.md](../03_documentacion/diseno_dataset/MAGICVISION_AMPLIACION_DATASET_V3.md). Su inventario es `datasets/expanded_v3/manifest.jsonl`; se conserva [el lote de revisión con editor de cajas](datasets/review_v3_batch01/index.html) y [el procedimiento de esa etapa](configs/review_workflow.md). La recopilación por sí sola no acreditaba una mejora del detector.

## Entorno de la etapa histórica

Estas instrucciones reproducen el entorno anterior. Para el ciclo actual se usa `.venv_depth_cu118` y los comandos del informe integral.

Comandos PowerShell desde `D:\Escritorio\Tesis`, salvo indicación contraria. Se recomienda un entorno virtual dedicado. No cambiar la versión CUDA del contenedor AWS a partir de la instalación local.

```powershell
python -m venv .venv_magicvision
.venv_magicvision/Scripts/python -m pip install -r magicvision_ml_improvement/requirements.txt
# Instalar por separado PyTorch compatible con la GPU y el controlador.
python magicvision_ml_improvement/training/experiments.py hardware
```

En aquella ejecución se usó Ultralytics 8.4.56 / PyTorch 2.11.0+cu128. Los comandos históricos posteriores usan `python`: se debe activar el entorno correspondiente. `hardware.json` registra los recursos de esa etapa. La arquitectura cloud descrita allí fue reemplazada posteriormente por la inferencia local ONNX de la app actual.

## Descarga y procedencia

El descargador conserva licencia, autor, enlaces originales, atributos, hashes y cajas públicas. Las descargas existentes se reutilizan. No compartir un caché entre particiones de Open Images diferentes. Revisar [sources.json](configs/sources.json) y [annotation_policy.md](configs/annotation_policy.md).

```powershell
python magicvision_ml_improvement/scripts/data_pipeline.py baseline
python magicvision_ml_improvement/scripts/download_datasets.py --split validation --people 1560 --stairs 1200 --bins 1000 --output magicvision_ml_improvement/datasets/openimages
python magicvision_ml_improvement/scripts/download_datasets.py --split train --people 0 --stairs 1200 --bins 1000 --output magicvision_ml_improvement/datasets/openimages_train
python magicvision_ml_improvement/scripts/download_datasets.py --split train --people 0 --stairs 0 --bins 0 --negative-candidates 500 --metadata-cache magicvision_ml_improvement/datasets/openimages_train/metadata --output magicvision_ml_improvement/datasets/openimages_negative_candidates
```

`validation` en el nombre de la fuente no designa la partición final de MagicVision. Las macetas son candidatos para negativos difíciles: no se convierten automáticamente en obstáculos ni en imágenes negativas verificadas. Las cifras no se suman por categoría como si fueran imágenes diferentes.

Para COCO y exportaciones YOLO, el subcomando `convert --help` describe el importador común. Ejemplo COCO:

```powershell
python magicvision_ml_improvement/scripts/data_pipeline.py convert --format coco --annotations RUTA/instances.json --images RUTA/images --mapping magicvision_ml_improvement/configs/coco_mapping.json --source coco_nuevo --output magicvision_ml_improvement/datasets/coco_nuevo/manifest.jsonl
```

Para Roboflow se necesita la exportación autorizada del proyecto y comprobar su licencia y clases exactas. No hay una clave disponible ni se descargó ese proyecto. Se conserva el descargador COCO anterior; no se repite una descarga masiva de personas cuando Open Images ya cubre la meta de recopilación.

## Revisión, anotación y particionado

Para reproducir la ampliación v3, reutilizando la metadata de Open Images descargada en los pasos anteriores:

```powershell
python magicvision_ml_improvement/scripts/expand_openimages.py --exclude-manifest magicvision_ml_improvement/datasets/legacy_manifest.jsonl --exclude-manifest magicvision_ml_improvement/datasets/openimages/manifest.jsonl --exclude-manifest magicvision_ml_improvement/datasets/openimages_train/manifest.jsonl --exclude-manifest magicvision_ml_improvement/datasets/openimages_negative_candidates/manifest.jsonl
python magicvision_ml_improvement/scripts/download_rare_sources.py poles
python magicvision_ml_improvement/scripts/download_rare_sources.py rdd
python magicvision_ml_improvement/scripts/download_smartbin.py --exclude-manifest magicvision_ml_improvement/datasets/legacy_manifest.jsonl --exclude-manifest magicvision_ml_improvement/datasets/openimages/manifest.jsonl --exclude-manifest magicvision_ml_improvement/datasets/openimages_train/manifest.jsonl --exclude-manifest magicvision_ml_improvement/datasets/openimages_negative_candidates/manifest.jsonl --exclude-manifest magicvision_ml_improvement/datasets/openimages_expansion_v3/manifest.jsonl
python magicvision_ml_improvement/scripts/build_expansion_report.py
```

`expand_openimages.py` usa cuotas de imágenes **adicionales**, excluye IDs/hashes anteriores y recupera las cajas compatibles de cada imagen. Indicar los manifiestos de exclusión expresamente permite reanudar el lote aunque después se creen índices consolidados. La selección queda guardada con su semilla. No usa Street light como sustituto automático de `pole`. El importador de fuentes raras conserva XML/parquet y los splits originales; RDD2022 tiene una alternativa oficial por rangos de Figshare cuando falla el enlace por país. `download_smartbin.py` importa solo el subconjunto legacy con licencia MIT, sin descargar los recortes derivados ni los negativos de otras categorías.

El control previo a entrenamiento se ejecuta también automáticamente desde `experiments.py train`. Para inspeccionarlo sin iniciar CUDA:

```powershell
python magicvision_ml_improvement/training/preflight.py --data RUTA/dataset_revisado/data.yaml --output magicvision_ml_improvement/reports/preflight_revisado.json
```

Los comandos siguientes conservan la reproducción de la etapa inicial; para v3 usar el manifiesto consolidado o la última versión revisada.

```powershell
python magicvision_ml_improvement/scripts/data_pipeline.py quality --manifest magicvision_ml_improvement/datasets/legacy_manifest.jsonl magicvision_ml_improvement/datasets/openimages/manifest.jsonl magicvision_ml_improvement/datasets/openimages_train/manifest.jsonl magicvision_ml_improvement/datasets/openimages_negative_candidates/manifest.jsonl --output magicvision_ml_improvement/reports/quality_final
```

Abrir `reports/quality_final/index.html` para las primeras visualizaciones. `quality.json` contiene la cola completa, cajas inválidas, conflictos de etiquetas y grupos de duplicados/sesión. Para revisar otro subconjunto, crear un manifiesto con esas filas y volver a ejecutar `quality`. Los `.txt` están en formato YOLO y `configs/classes_v2.txt` define los IDs para importar en una herramienta de anotación.

Cada imagen debe revisarse respecto de las once clases, incluyendo las originales. Las anotaciones públicas y las preanotaciones pueden ser incompletas. Registrar responsable, fecha, procedencia/licencia y cobertura completa siguiendo `annotation_policy.md`. No editar masivamente `review_status` para superar el control de entrenamiento.

```powershell
python magicvision_ml_improvement/scripts/data_pipeline.py preannotate --images RUTA/lista_imagenes.txt --weights 01_app_magicvision_final/app_flutter_magicvision/runs/detect/modelo_final_yolo26m_80e_640_b8/weights/best.pt --output magicvision_ml_improvement/datasets/propuestas_nuevas
python magicvision_ml_improvement/scripts/data_pipeline.py split --manifest RUTA/manifest_revisado.jsonl --output magicvision_ml_improvement/datasets/magicvision_v2_revisado
```

El modelo anterior no puede preanotar la clase nueva. Las propuestas nunca son ground truth. El particionador agrupa por sesión/recorrido, SHA256 y pHash; mantiene los holdouts históricos y rechaza grupos que cruzan sus particiones. Los conflictos de etiquetas sobre una misma imagen requieren reconciliación. No sobrescribe una versión de dataset existente. `training_ready` exige representación de las once clases en train/val/test. Inspeccionar además cantidad y diversidad por clase, no solo ese indicador.

## Capturas del Samsung

El teléfono no estaba conectado y la APK instalada no pudo identificarse. El código principal conserva `UsbCameraSource`; no se cambió a cámara interna suponiendo que correspondiera a la APK. Primero registrar `adb devices`, versión de paquete, APK y hash/versión del endpoint usado en el teléfono. La clase `InternalCameraSource` existente no basta para identificar la lente física del S25.

El archivo optativo se activa en una compilación de investigación mediante:

```text
--dart-define=CAPTURE_DATASET=true
--dart-define=CAPTURE_CONSENT=true
--dart-define=CAPTURE_SESSION_ID=sesion_anonima_01
--dart-define=CAPTURE_ROUTE_ID=recorrido_anonimo_A
```

Está desactivado por defecto; ambos indicadores y nombres válidos son obligatorios. Guarda hasta cien pares en `getApplicationSupportDirectory()/dataset_captures`: original JPEG sin metadatos EXIF/XMP/IPTC, JPEG exacto enviado y metadatos permitidos. La eliminación de metadatos no altera los píxeles comprimidos; la orientación EXIF se conserva como un campo separado. No guarda GPS ni identificadores del dispositivo. El registro experimental guarda clase/confianza/cajas, CERM, versión y correlación; las descripciones visuales se registran con su prompt e ID de captura.

`original_resolution` sigue la referencia orientada que usaba la app; `original_resolution_reference` lo indica expresamente. `stored_original_resolution` contiene las dimensiones de los píxeles del JPEG archivado antes de aplicar orientación. Así se puede reconstruir la relación entre el original sin EXIF y el JPEG enviado sin confundir ancho/alto en verticales rotadas.

Antes de capturar, obtener y documentar consentimiento aplicable al estudio y a las personas participantes; usar recorridos controlados y evitar terceros innecesarios. Los indicadores de compilación no sustituyen ese proceso. Exportar manualmente el directorio privado desde un dispositivo de investigación autorizado, con acceso restringido. No usar carpetas públicas ni sincronización automática. Revisar y borrar tomas innecesarias al finalizar cada sesión; fijar la fecha de eliminación con el responsable del estudio. Los rostros pueden identificar personas aunque no haya GPS. No subir capturas privadas a herramientas externas sin autorización.

```powershell
python magicvision_ml_improvement/scripts/data_pipeline.py import-captures --folder RUTA/capturas_exportadas --output magicvision_ml_improvement/datasets/campus/manifest.jsonl
```

El importador usa el JPEG enviado, conserva la ruta al original y agrupa por sesión/recorrido. No crea negativos verificados. Para el diagnóstico inicial reservar 30–50 escenas variadas, anotarlas, separar por sesiones y ampliar el lote antes de sacar conclusiones de fiabilidad.

## Entrenamiento y aumentos

```powershell
python magicvision_ml_improvement/training/experiments.py transfer
python magicvision_ml_improvement/training/experiments.py train --experiment E1 --data magicvision_ml_improvement/datasets/magicvision_v2_revisado/data.yaml
python magicvision_ml_improvement/training/experiments.py train --experiment E2 --data magicvision_ml_improvement/datasets/magicvision_v2_revisado/data.yaml
```

E1/E2 comparten semilla, optimizador y aumentos; cambian resolución y batch por memoria. Configuración en `training/experiment_config.yaml`. El control exige datos revisados, todas las clases y un mínimo piloto de cincuenta imágenes distintas de escaleras y tachos en train. Ese mínimo no acredita fiabilidad. Para 960 se comprueba VRAM nominal de 8 GiB; todavía debe medirse el uso real del batch. Si hay OOM, reducir batch documentadamente y repetir la comparación correspondiente; no asumir que la capacidad nominal basta.

La inspección de transferencia prueba compatibilidad de tensores al pasar de diez a once clases; no entrena un modelo. E3 debe recibir `--weights RUTA/mejor_candidato.pt` seleccionado en validación y un dataset revisado versionado. Ajustar su resolución en la configuración si E2 gana. Nunca seleccionar E3 usando test.

Los aumentos geométricos de YOLO actualizan las cajas. Revisar visualmente que recortes/mosaic no destruyan ejemplos esenciales del primer escalón. Para aplicar además desenfoque, iluminación, contraste y JPEG moderados sin modificar geometría:

```powershell
python magicvision_ml_improvement/scripts/augment_train.py --dataset magicvision_ml_improvement/datasets/magicvision_v2_revisado --output magicvision_ml_improvement/datasets/magicvision_v2_photo
```

Solo crea derivados de train; conserva grupos/etiquetas y copia val/test sin cambios. No incrementa la cantidad de escenas independientes recopiladas. No se ejecutó sobre los datos pendientes de revisión.

## Evaluación reproducible

```powershell
python magicvision_ml_improvement/evaluation/evaluate_models.py --weights 01_app_magicvision_final/app_flutter_magicvision/runs/detect/modelo_final_yolo26m_80e_640_b8/weights/best.pt --data 01_app_magicvision_final/app_flutter_magicvision/ml/configs/data.yaml --imgsz 640 --output magicvision_ml_improvement/reports/E0_nueva_ejecucion
```

Usar `--imgsz 960` en otra carpeta para cambiar únicamente el tamaño de inferencia. Conservar 640 y añadir `--compression app640` para comparar la aproximación PIL de JPEG80. La evaluación no sobrescribe predicciones existentes. Caché con confianza mínima 0.001, sweeps 0.15/0.20/0.25/0.30, IoU de correspondencia 0.50, asignación uno a uno por clase/confianza; duplicados cuentan como FP. AP se calcula en 101 puntos para IoU 0.50:0.05:0.95. No es numéricamente idéntico al evaluador histórico de Ultralytics. YOLO26 end-to-end puede ignorar el parámetro IoU de NMS: no atribuirle una mejora sin medir.

```powershell
python magicvision_ml_improvement/evaluation/generate_report.py
python magicvision_ml_improvement/evaluation/evaluate_subgroups.py --predictions magicvision_ml_improvement/reports/E0_640/predictions.jsonl --manifest RUTA/manifest_con_tags_verificados.jsonl --output magicvision_ml_improvement/reports/subgrupos_revisados.json
```

Los subgrupos necesitan `scene_tags_verified: true` y `tag_evidence`; son subconjuntos de escenas, pueden superponerse y evalúan todos sus objetos anotados. No convertir tamaño de caja a metros. Test final exige `--split test --final-test`, después de elegir candidato y umbrales con validación.

## Pruebas y despliegue

```powershell
python -m pytest magicvision_ml_improvement/tests -q
# Desde la carpeta de la app:
flutter analyze --no-pub
flutter test --no-pub
python -m pytest backend -q
python backend/testing/run_integration.py --native-model --artifacts ../../magicvision_ml_improvement/reports/integration_nueva --image ml/datasets/dataset_final_magicvision/images/val/coco_filtered_000000001490.jpg
```

El modo nativo de integración necesita Flask y las dependencias del backend; las dependencias faltantes en esta máquina se instalaron únicamente en `magicvision_ml_improvement/test_deps`. En ese caso establecer `PYTHONPATH` a ese directorio antes de ejecutar Python. No añadirlo a un despliegue. El runner usa modelo real, FastAPI HTTPS y Flutter, con almacenamiento/transporte AWS simulados; no prueba AWS ni cámara/TTS físicos.

El artefacto local `models/baseline_704361e5_640.tar.gz` contiene los pesos originales para rollback. Para un futuro candidato validado, desde la app:

```powershell
python backend/package_model.py --weights RUTA/candidato_validado.pt --labels ../../magicvision_ml_improvement/configs/classes_v2.txt --imgsz 640 --confidence 0.30 --output ../../magicvision_ml_improvement/models/candidato_VERSION.tar.gz
```

El empaquetador comprueba nombres reales del checkpoint, no permite sobreescritura y conserva SHA256. Rechaza etiquetar pesos de diez clases como once. Ajustar resolución/confianza solo a lo seleccionado con evidencia. No existe todavía un artefacto candidato validado para subir.

Antes de cualquier despliegue autorizado: identificar la infraestructura real, guardar versión de Lambda/contenedor, configuración de endpoint/almacenamiento y artefacto previo; probar la versión candidata en un entorno aislado con las mismas reglas de autenticación y límites. Primero actualizar y verificar validadores/servidor antes de enviar imágenes mayores desde Flutter. Medir tiempo de transferencia, latencia total y costo por solicitud en esa infraestructura; los tiempos CUDA locales no sirven como precios o latencias AWS. Para volver atrás, restaurar esas versiones y referencias anteriores junto con los parámetros de imagen compatibles. Los respaldos de fuentes están en `original_sources`; no sobrescribir modificaciones posteriores al restaurarlos.

No se ejecutó ningún despliegue productivo ni se publicó una APK.

## MagicVision 2.0: preparación semántica

El pipeline separado de segmentación global está en `tools/semantic_preparation`.
Consultar [comandos y flujo de revisión](docs/semantic_preparation/README.md),
[informe de la preparación](reports/semantic_preparation/FINAL_REPORT.md) y
[galería de propuestas](datasets/magicvision_semantic_v1/previews/index.html).
No se ha iniciado entrenamiento semántico ni se han aprobado automáticamente máscaras.
