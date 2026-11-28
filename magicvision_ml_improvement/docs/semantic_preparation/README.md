# MagicVision 2.0: pipeline semántico

Preparación local separada del detector Campus22 y de Android. No ejecuta entrenamiento. El estado actual y las cantidades reales están en [FINAL_REPORT.md](../../reports/semantic_preparation/FINAL_REPORT.md).

Desde PowerShell en `magicvision_ml_improvement`:

```powershell
$SemanticPython = (Resolve-Path ..\.venv_campus22\Scripts\python.exe).Path
& $SemanticPython -m tools.semantic_preparation --help
& $SemanticPython -m tools.semantic_preparation init
& $SemanticPython -m tools.semantic_preparation audit --resume
& $SemanticPython -m tools.semantic_preparation select --count 300
& $SemanticPython -m tools.semantic_preparation fetch-models
& $SemanticPython -m tools.semantic_preparation propose
& $SemanticPython -m tools.semantic_preparation sam
& $SemanticPython -m tools.semantic_preparation fuse
& $SemanticPython -m tools.semantic_preparation validate --require-all
& $SemanticPython -m tools.semantic_preparation previews
& $SemanticPython -m tools.semantic_preparation manifest
& $SemanticPython -m tools.semantic_preparation export-cvat
& $SemanticPython -m tools.semantic_preparation readiness --allow-proposals
& $SemanticPython -m tools.semantic_preparation verify-originals --full
& $SemanticPython -m tools.semantic_preparation report
```

Todos los subcomandos aceptan `--config PATH` y `--dry-run`. `propose` y `sam` admiten `--split train|val|test` y `--limit N`. `previews` admite `--limit`. La selección piloto conserva los splits históricos; no baraja sesiones entre splits. Una imagen por componente SHA/pHash/grupo/vídeo evita saturar el piloto con escenas casi iguales. Las sesiones no documentadas siguen desconocidas. La cobertura de clases de detección no equivale a cobertura de superficies.

Los generadores se reanudan automáticamente si coinciden hashes de imagen, checkpoint, taxonomía, código y configuración. Verifican cada artefacto antes de omitirlo. Un cambio de entradas exige una versión nueva del dataset. Una ejecución parcialmente fallida registra errores y regenera solo elementos incompletos. Los metadatos JSON se escriben al terminar cada muestra. `audit --resume` usa tamaño/mtime y la huella auditada como caché; omitir `--resume` recalcula todos los hashes. `verify-originals --full` vuelve a verificar SHA256.

Las imágenes del piloto se referencian en manifiestos; las carpetas `images/` y `masks/` de la raíz no son un release entrenable todavía. CVAT empaqueta las 300 imágenes en un ZIP y el smoke test copia dos muestras. El release final copia únicamente imágenes aprobadas, como alternativa segura en Windows a enlaces simbólicos o hardlinks que podrían permitir modificar el original. Nunca se copian de nuevo las 24.226 imágenes.

## Estados y aprobación

`generated`, `pending_review`, `needs_correction`, `reviewed`, `approved`, `rejected`. Los generadores producen `pending_review`. `validate` comprueba estructura y recibos, sin asignar calidad semántica. `other_background` solo representa cielo, techo, terreno desnudo o valla identificados explícitamente; no absorbe objetos desconocidos. Todo conflicto y región desconocida queda en 255.

Se requiere un recibo **humano real** para una importación `reviewed`/`approved`. No existe un comando que apruebe automáticamente propuestas. El operador registra decisiones después de revisar los píxeles, nunca antes. Ver [CVAT.md](CVAT.md).

Tras aprobar la taxonomía, registrar `datasets/magicvision_semantic_v1/manifests/taxonomy_approval.json` con el nombre del revisor real, fecha ISO y SHA256 de `configs/semantic_taxonomy_v1.yaml`:

```json
{"reviewer":"NOMBRE REAL TRAS REVISIÓN", "approved_at":"FECHA ISO REAL", "taxonomy_sha256":"SHA256 REAL DEL YAML"}
```

No se creó este recibo durante la preparación. Para crear el release después de la revisión:

```powershell
& $SemanticPython -m tools.semantic_preparation import-cvat .\correcciones.zip --reviews .\recibos_reales.json
& $SemanticPython -m tools.semantic_preparation validate --require-all
& $SemanticPython -m tools.semantic_preparation export
& $SemanticPython -m tools.semantic_preparation readiness
```

`export` exige aprobación de taxonomía, al menos una máscara aprobada por split y todas las imágenes test aprobadas; congela una copia con `release_lock.json`. Repetir el mismo export comprueba integridad. Cambios posteriores requieren otro directorio de release; nunca se reescribe el test congelado. `readiness` devuelve código 3 mientras falten aprobaciones o release. `readiness --allow-proposals` solo comprueba IO con propuestas y jamás habilita entrenamiento. Código 2 indica error; 0 ejecución correcta.

## Modelos y dependencias

El entorno existente se reutiliza sin actualizarlo. `requirements-semantic.txt` registra dependencias; las versiones reales y hardware están en `reports/semantic_preparation/environment.json`. `semantic_train_config.yaml` prepara un primer experimento YOLO26n-sem con batch 2/resolución 640/seed fija; requiere release aprobado. El pipeline no contiene llamadas a `train()`.

- [YOLO26 semántico oficial](https://docs.ultralytics.com/tasks/semantic): pesos `yolo26n-sem.pt`, `task=semantic`, Cityscapes 19 clases. El checkpoint local y API se comprobaron con Ultralytics 8.4.56. Las clases floor/stairs/ramp/door no existen en este checkpoint. Código/pesos bajo términos Ultralytics AGPL-3.0; copias de licencia y hashes junto al checkpoint.
- [Cityscapes](https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py): distinguir labelId de trainId. Se mapean nombres comprobados del checkpoint, no índices supuestos. Building no se convierte a wall; road nunca a sidewalk. Las licencias y procedencia de las imágenes originales no se sustituyen por la licencia del modelo.
- [ADE20K](https://github.com/CSAILVision/semantic-segmentation-pytorch/blob/master/data/object150_info.csv): floor/stairs/stairway/door aportan propuestas adicionales, no ramp. CSV 1-based y canales 0-based se distinguen en la taxonomía.
- [SegFormer B0 ADE20K](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512): alternativa implementada como adaptador offline, no ejecutada ni descargada. Requiere snapshot local Hugging Face y dependencias opcionales en entorno separado. [Licencia NVIDIA](https://github.com/NVlabs/SegFormer/blob/master/LICENSE): investigación/evaluación no comercial. No se propone para despliegue comercial sin resolver términos. El adaptador no infiere que ADE floor es interior.
- [SAM ViT-B](https://github.com/facebookresearch/segment-anything): máscaras de instancias con prompts de cajas; SAM Apache-2.0 y adaptador Ultralytics AGPL-3.0. Se inspeccionó `ultralytics.data.converter.yolo_bbox2segment`: utiliza SAM pero escribe polígonos por append y asume estructura de etiquetas. El adaptador propio usa un prompt por instancia, comprueba dimensiones/clase de origen y guarda máscaras binarias, metadatos y conversión semántica explícita. No rellena rectángulos ni escribe las etiquetas originales.

`fetch-models` descarga únicamente desde releases oficiales con HTTPS verificado y conserva licencias/SHA256. Durante esta sesión `requests` no reconocía un certificado local; se usó la confianza de Windows mediante PowerShell, sin desactivar TLS. Los hashes registran la identidad de los ficheros descargados, no una firma independiente del proveedor.

Para la alternativa SegFormer, copiar semantic_preparation.yaml a otra configuración, elegir un directorio nuevo de dataset y establecer `semantic.backend: segformer`, `semantic.checkpoint: RUTA_SNAPSHOT_LOCAL`, `semantic.mapping: ade20k_zero_based`, `semantic.device: '0'`. Preparar el piloto con esa configuración y ejecutar `propose --config RUTA_CONFIG`. Se comprueban los 150 nombres contra el config oficial guardado en configs/segformer_b0_ade20k_source_config.json y se registra la huella de todos los ficheros del snapshot. No se descarga automáticamente ni se asume compatibilidad de otra taxonomía de 150 canales.

La comprobación final de ADE20K corrigió la correspondencia de vehículo para excluir boat(76) e incluir minibike(116). La taxonomía inicial y los 599 metadatos de generación previos se conservaron en `annotations/versions/`. Los mapas Cityscapes/SAM existentes se reproyectaron y se comprobó que sus píxeles eran idénticos; no se repitió inferencia ni se asignó aprobación. Evidencia: reports/semantic_preparation/taxonomy_revision.json. El CSV oficial y el config del modelo permiten verificar los IDs alternativos.

## Pruebas

```powershell
& $SemanticPython -m pytest tests/test_semantic_preparation.py -q
& $SemanticPython -m pytest tests -q
```

Fixtures pequeños prueban lectura/errores, cajas, máscaras, mapeos, fusiones, duplicados/fugas, estadísticas, CVAT RGB/P/L, recibos humanos, congelación, YAML, manifiestos, reanudación, no modificación de originales y un minibatch del framework. Los backends de inferencia se simulan; no descargan modelos.
