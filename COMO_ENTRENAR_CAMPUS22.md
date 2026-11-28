# Entrenar las 22 clases con el dataset anterior y los datos nuevos

**Guía histórica, reemplazada el 18/11/2026.** El lanzador de esta guía está
bloqueado por contener etiquetas heredadas sin verificación de sus píxeles.
Use la [guía vigente de datos y entrenamiento verificados](magicvision_ml_improvement/docs/DATOS_VERIFICADOS_20261118.md).
No ejecute procedimientos antiguos para eludir esa política.

Haz doble clic en **ENTRENAR_CAMPUS22.cmd**, en esta misma carpeta. También puedes
ejecutar desde PowerShell, situado en la carpeta de este proyecto:

```powershell
.\ENTRENAR_CAMPUS22.cmd
```

También funciona `.\ENTRENAR\_CAMPUS22.cmd`.
El lanzador utiliza el entorno local `.venv_campus22`; puedes indicar otro
intérprete mediante la variable `CAMPUS22_PYTHON`.

Si vuelves a mover el proyecto a otra carpeta o equipo, ejecuta primero:

```powershell
python .\magicvision_ml_improvement\training\relocate_existing_dataset.py
```

Este script comprueba los hashes de todas las imágenes y etiquetas antes de
actualizar las rutas. Conserva los metadatos anteriores en `before_relocation`
dentro del dataset; si esa carpeta ya existe, detiene la nueva migración para
no sobrescribirla.

El entrenamiento no se ha iniciado durante la preparación. El lanzador usa la
GPU, verifica el dataset y calcula el batch antes de empezar. La configuración es
YOLO26m, hasta 100 épocas, paciencia de 20, imágenes de 640 y batch máximo de 4.
No cierra automáticamente la ventana si ocurre un error.

La consola muestra la configuración real al comenzar y, después de cada época,
su duración incluyendo validación, el tiempo transcurrido y el tiempo restante
estimado hasta el máximo de épocas. La estimación aparece desde la primera época
y puede acortarse por parada temprana. Al finalizar muestra el tiempo total, las
épocas completadas y la ruta de `best.pt`. También guarda estos datos en
`training_summary.json` dentro de la carpeta de la ejecución, incluso si se
interrumpe con Ctrl+C después de iniciar el entrenador.

Para comprobar los archivos sin entrenar:

```powershell
.\ENTRENAR_CAMPUS22.cmd --check
```

## Datos conservados

El lanzador usa **24.226 imágenes: las 5.104 anteriores y 19.122 nuevas**.
Las **998 revisiones humanas** se incorporan con prioridad sobre las etiquetas
originales. Las otras 23.228 imágenes conservan sus anotaciones de origen y su
estado de revisión real; no se consideran aprobadas manualmente por este cambio.
No se descargó más información.

| Grupo | Imágenes |
| --- | ---: |
| Entrenamiento | 16.570 |
| Validación | 5.238 |
| Prueba | 2.418 |
| Total | 24.226 |

El conjunto completo contiene 83.242 cajas. El entrenamiento anterior del piloto
usó solo 686 imágenes de entrenamiento; esta ejecución utiliza 16.570 y empieza
un experimento nuevo, conservando los pesos y resultados del piloto.

La copia preparada está en
`magicvision_ml_improvement/datasets/campus22_full_existing_v1/`.
El inventario original tiene 24.770 imágenes únicas. Se apartaron 541 imágenes
con etiquetas vacías sin confirmación de negativo y 3 imágenes duplicadas con
anotaciones contradictorias (6 registros). La lista está en `excluded.jsonl`.
El lanzador muestra la cantidad real de imágenes de train, val y test después de
verificar el manifiesto. El piloto de 998 imágenes y sus pesos se conservan como
experimento separado; el lanzador ya no lo utiliza.

## Alcance de esta ejecución con anotaciones existentes

El modo `--existing-labels` permite entrenar con las etiquetas históricas y de
las fuentes añadidas, conservando las correcciones. Verifica archivos, hashes,
cajas, nombres de clases y separación por grupos. Los controles habituales de
revisión humana completa siguen disponibles y no se han cambiado para aprobar
las imágenes restantes.

Las etiquetas heredadas pueden omitir objetos de las 22 clases. Por tanto, las
métricas de esta ejecución son experimentales y no equivalen a evaluar sobre un
conjunto completamente revisado. Las 22 clases están presentes en entrenamiento.

FireNet tiene 227 registros en el inventario completo y no identifica sesiones.
La inspección visual anterior solo cubrió 30 imágenes: no se extrapola al resto.
Se mantiene el grupo completo en entrenamiento para evitar contaminar la
evaluación. Esto deja a `fire_extinguisher` sin ejemplos de validación/prueba;
no se podrá afirmar rendimiento independiente de esa clase con este conjunto.
Los videos completos de ROADWork y los grupos de duplicados permanecen juntos.

## Resultados

Los resultados se guardarán en una nueva carpeta dentro de
`magicvision_ml_improvement/training/runs/campus22_yolo26m_FECHA/`.
Los pesos elegidos con validación estarán en `weights/best.pt` y el último estado
en `weights/last.pt`. El entrenamiento no despliega el modelo ni cambia la app.

Después corresponde evaluar el modelo seleccionado en el conjunto de prueba;
ese conjunto no se utiliza para elegir épocas ni ajustar parámetros.

La evidencia de la preparación está en
`magicvision_ml_improvement/datasets/campus22_full_existing_v1/preparation_report.json`.
