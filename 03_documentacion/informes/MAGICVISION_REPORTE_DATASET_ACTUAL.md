# Reporte completo del dataset actual de MagicVision

> Actualización del 22/09/2026: el inventario activo, después de retirar cables, pisos mojados y ascensores, contiene **24.770 imágenes únicas y 22 clases**. Consultar el [informe completo](MAGICVISION_INFORME_COMPLETO_APP.md) y el [entrenamiento YOLO26m](../diseno_dataset/MAGICVISION_CAMPUS22_ENTRENAMIENTO.md). Las cifras siguientes conservan el corte histórico V3 de once clases.

Fecha del inventario: 21/09/2026. El manifiesto consolidado es `magicvision_ml_improvement/datasets/expanded_v3/manifest.jsonl`.

## Resumen

El dataset actual reúne **19.444 imágenes únicas** y **57.657 cajas YOLO** para las once clases de MagicVision. Se conservaron los diez IDs originales y se añadió `trash_bin` como ID 10.

Las imágenes están descargadas, convertidas y verificadas automáticamente. Todavía **no constituyen un conjunto aprobado para entrenamiento**: hay 0 registros con revisión humana completa y 0 pesos nuevos entrenados con este inventario.

## Clases e inventario

| ID | Clase | Imágenes con la clase | Cajas | Imágenes nuevas en esta ampliación |
|---:|---|---:|---:|---:|
| 0 | `person` | 6.460 | 23.307 | 2.040 |
| 1 | `car` | 2.494 | 7.498 | 1.404 |
| 2 | `motorcycle` | 1.103 | 2.063 | 821 |
| 3 | `bus` | 1.104 | 1.800 | 821 |
| 4 | `bicycle` | 1.111 | 2.457 | 857 |
| 5 | `stairs` | 2.067 | 2.501 | 801 |
| 6 | `pothole` | 4.546 | 9.173 | 3.036 |
| 7 | `pole` | 616 | 1.020 | 579 |
| 8 | `traffic_sign` | 1.454 | 3.545 | 1.006 |
| 9 | `obstacle` | 1.123 | 2.073 | 806 |
| 10 | `trash_bin` | 1.402 | 2.220 | 384 |

Las clases pueden coexistir en una imagen; por eso la suma de la columna de imágenes por clase es mayor que 19.444.

## Fuentes

| Fuente | Registros en el manifiesto | Contenido principal | Licencia/condición |
|---|---:|---|---|
| Dataset original MagicVision | 5.104 | Las diez clases originales | Procedencia heredada; requiere revisión para las once clases |
| Open Images | 10.355 | Personas, vehículos, bicicletas, escaleras, señales, obstáculos y algunos contenedores | Imágenes con metadatos CC-BY-2.0 y anotaciones CC-BY-4.0; revisar atribución individual |
| HOT-OSM Street-level Poles | 579 | Postes | CC-BY-SA-4.0 declarada; procedencia individual incompleta |
| RDD2022 | 3.036 | Baches (`D40` → `pothole`) | CC-BY-4.0; solo se importaron cajas D40 |
| Smart Bin legacy | 370 | Tachos (`bin` → `trash_bin`) | MIT para el subconjunto legacy; no se importaron recortes ni negativos |

El inventario bruto de los manifiestos contiene 19.447 filas; tres duplicados exactos fueron colapsados en el manifiesto consolidado, que conserva 19.444 IDs e imágenes únicas.

## Distribución de origen

El dataset original conserva sus particiones: 3.572 imágenes de entrenamiento, 1.020 de validación y 512 de prueba. Las fuentes nuevas conservan sus particiones cuando las publican, pero Open Images no trae una partición final de MagicVision. RDD2022 solo aporta imágenes anotadas del subconjunto de entrenamiento; no se importaron imágenes de prueba sin cajas. Smart Bin conserva 305 imágenes de entrenamiento y 65 de validación. HOT-OSM conserva 132 de entrenamiento, 291 de validación y 156 de prueba.

Las fuentes públicas no tienen todas la misma información de sesión o recorrido. RDD2022 agrupa de forma conservadora por país y bloques de nombres consecutivos; HOT-OSM conserva grupos derivados del identificador de origen; Smart Bin conserva `capture_cluster`. Esas agrupaciones deben revisarse antes de aceptar una división final.

## Control de calidad

El análisis automático del manifiesto consolidado produjo:

- 19.444 imágenes inspeccionadas.
- 0 errores de lectura, tamaño o geometría.
- 0 conflictos de etiquetas para imágenes con el mismo hash.
- 0 cajas duplicadas detectadas.
- 500 grupos de posible copia, similitud perceptual o misma sesión que deben inspeccionarse para evitar fugas entre entrenamiento y evaluación.
- Las propuestas del modelo anterior en 220 imágenes marcaron posibles cajas faltantes o mal clasificadas en 112 imágenes. Son propuestas no verificadas y no se incorporaron automáticamente.

La galería de calidad está en `magicvision_ml_improvement/reports/quality_v3/index.html`. El reporte automático está en `magicvision_ml_improvement/reports/quality_v3/quality.json`.

## Estado de revisión y entrenamiento

Los 5.104 registros heredados tienen estado `legacy10`; los 14.340 registros restantes tienen estado `needs_review`. Ningún registro tiene todavía revisión completa de las once clases, procedencia, responsable, fecha y hashes de revisión. Por este motivo:

- `training_ready = false`.
- No se ejecutó E1 ni E2 con este dataset.
- El checkpoint operativo de diez clases no fue reemplazado.
- No se modificó AWS ni se publicó una APK.

El primer lote para revisión contiene 275 imágenes equilibradas y ejemplos de las once clases: `magicvision_ml_improvement/datasets/review_v3_batch01/index.html`. El procedimiento para corregir cajas, registrar decisiones y aplicar un lote está en `magicvision_ml_improvement/configs/review_workflow.md`.

## Interpretación técnica

El dataset actual ya corrige la carencia de volumen que existía para escaleras, postes, vehículos, baches y tachos. Sin embargo, el número de imágenes no equivale por sí solo a precisión. Open Images puede tener anotaciones no exhaustivas para la taxonomía de MagicVision; si una persona o un tacho visible queda sin caja, YOLO puede aprenderlo como fondo. Además, RDD2022 está dominado por escenas viales y Smart Bin por una ciudad y una semana, por lo que todavía existe una brecha con pasillos, escaleras y tachos de la universidad vistos desde un Samsung S25 Ultra.

## Próximo paso para entrenar

1. Revisar todas las imágenes del primer lote y continuar con lotes sucesivos, comprobando las once clases visibles.
2. Marcar negativos solo después de comprobar explícitamente que no contienen ninguno de los once objetos.
3. Ejecutar el control de calidad y la división agrupada sobre el manifiesto aplicado.
4. Ejecutar `training/preflight.py`; solo si devuelve `ready=true`, entrenar E1 a 640 y E2 a 960.
5. Comparar ambos candidatos con el modelo actual en las mismas escenas reservadas, usando precisión, recall por clase, mAP, falsos positivos y latencia.
6. Incorporar capturas reales del campus y del S25 Ultra antes de afirmar que la app mejoró en el entorno universitario.

## Evidencias

- [Inventario JSON](magicvision_ml_improvement/reports/expansion_v3_inventory.json)
- [Distribución CSV](magicvision_ml_improvement/reports/expansion_v3_distribution.csv)
- [Manifiesto consolidado](magicvision_ml_improvement/datasets/expanded_v3/manifest.jsonl)
- [Reporte de calidad](magicvision_ml_improvement/reports/quality_v3/quality.json)
- [Resultado de comprobaciones](magicvision_ml_improvement/reports/v3_completion_checks.json)
- [Editor de revisión](magicvision_ml_improvement/datasets/review_v3_batch01/index.html)
