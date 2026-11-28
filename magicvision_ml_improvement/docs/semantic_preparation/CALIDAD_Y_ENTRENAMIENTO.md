# Calidad de máscaras y preparación para entrenamiento

El panel actualizado está en **http://localhost:8767**. Se abre también con
`VER_REVISION_EN_VIVO.cmd` o `CORREGIR_MASCARAS.cmd`, en la raíz de la tesis.
El editor CVAT sigue disponible en http://localhost:8080/projects.

## Qué se comprobó

Se terminó el barrido de las 24.226 imágenes y las 83.242 máscaras de objetos.
Las correcciones automáticas conservan los originales y siguen pendientes de
validación visual. Las once imágenes con correcciones del asistente también
son borradores parciales. Ni un hash correcto ni la puntuación de SAM prueban
que la etiqueta describa bien la fotografía.

Los informes actuales están en `reports/segmentation_full/training_quality/`:

- `QUALITY_REPORT.json` y `CALIDAD_PARA_ENTRENAR.md`: cobertura y bloqueos.
- `review_priority.csv`: todas las imágenes ordenadas para revisar, con enlaces.
- `class_coverage.csv`: cobertura de cada clase en train, val y test.
- `image_quality.jsonl`: evidencia individual de cada máscara seleccionada.
- `EXIF_ALIGNMENT_SMOKE.json`: carga real de imágenes y máscaras alineadas.

`reports/segmentation_full/instance_readiness.json` comprueba COCO RLE y un
minibatch real de Torch, conservando huecos y componentes separados. Esto no
certifica el loader YOLO de instancias: su contrato de polígonos TXT necesita
una adaptación verificada antes de entrenar. El conjunto semántico de once
clases y el de instancias de veintidós clases tienen contratos diferentes.

## Corregir y guardar

1. Filtra las alertas y elige una imagen. Selecciona superficies u objetos.
2. Abre «Editar esta imagen en CVAT». Esa imagen queda protegida frente al
   barrido automático. Corrige contornos, etiquetas y objetos omitidos y guarda
   los cambios en CVAT.
3. Vuelve al panel y comprueba la máscara actual. «Guardar copia local» integra
   ambos modos como borradores versionados, sin aprobarlos automáticamente.
4. Registra la revisión solamente después de revisar todas las clases del modo
   elegido. La aprobación para entrenamiento es una decisión explícita separada.
   El otro modo conserva su propio estado.

Las decisiones se vinculan al hash de la imagen, la máscara, la taxonomía y la
geometría de CVAT. Si cambian, se invalida la confirmación y se conserva el
historial. La exportación vuelve a consultar CVAT antes de aceptar un recibo.
Una imagen sin objetos solo es un negativo si se ha confirmado expresamente.
Una máscara completamente desconocida (255) no aporta supervisión semántica.

## Qué falta para una versión fiable

Hay que completar la revisión visual de validación y prueba, corregir los casos
sin supervisión y ampliar las escenas de piso interior. La presencia de esa
clase en ocho borradores no basta para evaluar bien su calidad. Las cajas
heredadas tampoco garantizan que estén anotados todos los objetos visibles.

La exportación aprobada exige evidencia vigente, taxonomía confirmada y un
conjunto de prueba congelado. El YAML semántico apunta al conjunto completo.
Las imágenes con orientación EXIF problemática se preparan como PNG sin EXIF,
conservando exactamente los píxeles originales usados por las máscaras; los
archivos fuente permanecen intactos.

Para regenerar los controles, desde `magicvision_ml_improvement`:

```powershell
..\.venv_campus22\Scripts\python.exe -m tools.semantic_preparation.training_quality --config configs/segmentation_full.yaml
..\.venv_campus22\Scripts\python.exe -m tools.semantic_preparation readiness --config configs/segmentation_full.yaml --allow-proposals
..\.venv_campus22\Scripts\python.exe -m tools.semantic_preparation.instance_readiness
```

La carga de propuestas solo prueba formatos y transformaciones. No aprueba
etiquetas, no mide precisión y no inicia entrenamiento.
