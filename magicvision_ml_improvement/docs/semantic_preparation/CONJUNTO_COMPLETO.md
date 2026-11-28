# Segmentación de las 24 226 imágenes

La configuración `configs/segmentation_full.yaml` incluye todo el dataset
`campus22_full_existing_v1`: 16 570 train, 5 238 val y 2 418 test; 83 242 cajas.
No toma una muestra ni limita el trabajo a las 300 imágenes del piloto.

Ejecutar `SEGMENTAR_TODA_LA_DATA.cmd` en la raíz de Tesis inicia o reanuda el
proceso en segundo plano con la GPU. Si ya hay una ejecución activa muestra su
estado. El equipo debe seguir encendido. El progreso queda en
`reports/segmentation_full/PROGRESO.html` y `progress.json`; los registros tienen
fecha y hora en el nombre.

Para detener al terminar la imagen actual, crear un archivo llamado `STOP` en
`reports/segmentation_full/`. El lanzador lo retira al reanudar. Si un cierre
abrupto deja `run.lock`, el lanzador comprueba si su PID sigue vivo antes de
retirar el bloqueo. Las imágenes ya completas se verifican y se reutilizan.

## Archivos resultantes

Todo se escribe en `datasets/magicvision_segmentation_full_v1/`:

- `manifests/full_manifest.jsonl`: las 24 226 imágenes con rutas, splits y hashes.
- `annotations/auto/semantic`: mapa semántico de 11 clases y salida original de Cityscapes.
- `annotations/auto/sam`: PNG binario por caja para las 22 clases, con su correspondencia y calidad propuesta por SAM.
- `annotations/auto/fused`: mapa semántico combinado, conflicto y procedencia.
- `cvat/`: 98 lotes de hasta 250 imágenes, conservando los splits.

Cada lote genera un ZIP de imágenes, un ZIP `*_annotations.zip` con máscaras
semánticas, `*_labels.json`, metadatos de intercambio y plantilla de revisión,
y `*_instances_coco.zip` con instancias COCO RLE sin pérdida de agujeros ni
regiones separadas. El mismo ZIP de imágenes sirve para ambas tareas CVAT.

## Corrección manual

Para superficies: crear una tarea CVAT con las clases de `*_labels.json`,
cargar `*_images.zip` e importar `*_annotations.zip` como **Segmentation Mask**.
Corregir con pincel, borrador o polígonos. Para instancias: crear otra tarea
con las 22 clases originales, cargar el mismo ZIP de imágenes e importar
`*_instances_coco.zip` como **COCO 1.0**. Mantener las imágenes y nombres originales
al exportar correcciones. Las instancias usan categorías COCO 1–22; las clases
YOLO originales siguen siendo 0–21 y quedan registradas en los JSON por imagen.

La importación semántica existente también admite el manifiesto completo:

```powershell
..\.venv_campus22\Scripts\python.exe -m tools.semantic_preparation import-cvat correcciones.zip --config configs/segmentation_full.yaml
```

No marcar como revisada una máscara que no se haya inspeccionado. Una caja
revisada anteriormente no equivale a una máscara revisada. La importación de
correcciones de instancias COCO requiere conservar la relación de sus 22 clases;
el importador semántico no se debe usar para esas instancias.

## Límites concretos

El generador semántico Cityscapes no reconoce piso interior, rampas, escaleras
ni puertas con su propia taxonomía. SAM aporta propuestas de las cajas de
rampas/escaleras/puertas; el piso interior y las superficies sin cajas necesitan
completarse manualmente. Las regiones desconocidas/conflictivas quedan en 255.
El proceso no inventa superficies transitables ni considera una propuesta como
verdad de referencia. Los objetos no incluidos en las cajas originales requieren
anotación manual adicional. Hay tres imágenes con advertencia de EXIF y 509 con
cajas muy pequeñas, identificadas en el manifiesto.

Cada fallo queda registrado por imagen o por caja. Una caja fallida no descarta
las demás de la imagen. No se inicia entrenamiento ni se cambian los modelos
de la app durante esta generación.
