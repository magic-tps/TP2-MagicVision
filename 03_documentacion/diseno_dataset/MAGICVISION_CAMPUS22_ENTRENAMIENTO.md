# MagicVision: preparación y entrenamiento YOLO26m con 22 clases

Decisión del usuario aplicada el 22/09/2026: retirar `cable`, `wet_floor` y `elevator`. Las fuentes antiguas se conservan; usar el inventario **campus22_v1** y su editor de 22 categorías para el trabajo nuevo.

**Preparación actual: dataset anterior más datos nuevos.** El lanzador
`ENTRENAR_CAMPUS22.cmd` usa `campus22_full_existing_v1`: 24.226 imágenes
(5.104 anteriores y 19.122 nuevas), 83.242 cajas y las 998 correcciones aprobadas.
La separación es 16.570 train, 5.238 val y 2.418 test. Se excluyeron 541 imágenes
vacías sin verificar y 3 imágenes duplicadas con etiquetas contradictorias.
Las 23.228 imágenes restantes conservan etiquetas heredadas y no se presentan como
revisadas manualmente. Es un entrenamiento experimental con `--existing-labels`;
FireNet permanece agrupado en train y no tiene evaluación independiente de extintores.
Véanse las [instrucciones actuales](COMO_ENTRENAR_CAMPUS22.md). Los procedimientos
de revisión completa y reportes V2 que siguen documentan la vía estricta y el
estado histórico; no son el dataset elegido por el lanzador actual.

## Archivos activos

- [Contrato activo](magicvision_ml_improvement/configs/active_dataset.json).
- [Manifiesto](magicvision_ml_improvement/datasets/campus22_v1/manifest.jsonl) y [mapeo de IDs](magicvision_ml_improvement/datasets/campus22_v1/class_mapping.json).
- [Editor de 110 imágenes](magicvision_ml_improvement/datasets/review_campus22_batch01/index.html).
- [Configuración YOLO26m](magicvision_ml_improvement/training/campus22_yolo26.yaml).
- [Resultado de la revisión previa](magicvision_ml_improvement/reports/campus22_training_preflight.json).
- [Workset V2 sin aprobaciones inventadas](magicvision_ml_improvement/datasets/campus22_work_v2/manifest.jsonl).
- [Editor restante priorizado](magicvision_ml_improvement/datasets/review_campus22_remaining/index.html).

Las clases 0–17 conservan sus IDs. Las nuevas posiciones son 18=barrera, 19=pasamanos, 20=cono y 21=extintor. No utilizar TXT de 25 clases con el YAML de 22. Las imágenes con objetivos exclusivamente retirados se excluyeron sin transformarlas en negativos.

## Revisión y división

Aplican las definiciones de la [política de anotación](magicvision_ml_improvement/configs/campus_v4_annotation_policy.md) para los nombres retenidos, con el nuevo mapeo de IDs. Revisar todos los objetos de las **22** clases en cada imagen, corregir cajas, evitar etiquetas duplicadas y confirmar procedencia. `obstacle` sigue necesitando un criterio delimitado. Una mochila detectada no implica que esté en el piso.

El editor de 22 clases permite dibujar/eliminar cajas. Guardar debe reemplazar el archivo correspondiente dentro de `labels/`. Después:

```powershell
python magicvision_ml_improvement/scripts/review_dataset.py refresh --package magicvision_ml_improvement/datasets/review_campus22_batch01
python magicvision_ml_improvement/scripts/review_dataset.py decide --help
python magicvision_ml_improvement/scripts/review_dataset.py apply --help
```

Las decisiones deben reflejar una revisión real y se vinculan a hashes de imagen/etiquetas. `apply` genera un manifiesto nuevo con las decisiones, sin aprobar el resto automáticamente. El primer lote no cubre todo el dataset. Se pueden exportar otros lotes con `--taxonomy campus22`, usando siempre manifiestos de ese contrato.

Cuando exista un manifiesto revisado, generar una versión nueva de la división. En el siguiente ejemplo `RUTA_MANIFIESTO_REVISADO` es un marcador que debe reemplazarse por el resultado real de `apply`:

```powershell
python magicvision_ml_improvement/training/campus22.py release --manifest RUTA_MANIFIESTO_REVISADO --output magicvision_ml_improvement/datasets/campus22_release_v2
python magicvision_ml_improvement/training/campus22.py check --data magicvision_ml_improvement/datasets/campus22_release_v2/data.yaml
```

La división agrupa origen/hash/similitud, conserva holdouts de origen y rechaza grupos conflictivos hasta resolverlos. Las proporciones orientativas 70/20/10 no fuerzan el traslado de imágenes de test a entrenamiento. Todas las clases necesitan representación revisada en train/val/test. El mínimo piloto heredado exige 50 imágenes distintas de entrenamiento para escaleras y tachos; no garantiza rendimiento ni sustituye revisar diversidad. Los 285 grupos con conflictos de partición requieren atención.

`campus22_release_v1` es el registro del intento actual sin imágenes aprobadas; no sobrescribirlo como si fuera una liberación exitosa. Los scripts de preparación/división exigen una carpeta nueva para proteger trabajo de anotación.

## Entrenamiento autorizado, una vez superados los controles de datos

```powershell
python magicvision_ml_improvement/training/campus22.py train --data magicvision_ml_improvement/datasets/campus22_release_v2/data.yaml
```

El lanzador actual parte de `magicvision_ml_improvement/models/yolo26m.pt`, el modelo base de Detection descargado. Ultralytics adapta la cabeza al número de clases de `data.yaml`. El checkpoint histórico de diez clases se conserva para comparación; no es el peso predeterminado del entrenamiento nuevo.

Configuración inicial: 640, batch 4, hasta 100 épocas, paciencia 20, AdamW, semilla 42 y AMP. Usar `magicvision_ml_improvement/.venv_depth/Scripts/python.exe`: este entorno aislado incorpora Ultralytics 8.4.159; el entorno histórico se conserva. La GPU detectada es RTX 2070 Max-Q de unos 8 GiB. Antes de entrenar, el perfilador estima el batch y el lanzador lo limita al configurado; si rechaza la ejecución, el resultado y el código de salida indican bloqueo. Los experimentos se guardan por separado en `magicvision_ml_improvement/training/runs`.

El entrenamiento compara checkpoints con validación. Después evaluar precision/recall por clase, mAP, omisiones y latencia; reservar el test final y capturas del S25 Ultra. La app/API actuales requieren adaptación a 22 nombres y reglas antes de desplegar el candidato. Este procedimiento no sustituye automáticamente ningún checkpoint ni publica cambios en AWS.
