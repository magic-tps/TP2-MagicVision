# MagicVision: nuevas imágenes reales para las clases con poca cobertura

> **Actualización de alcance:** se retiraron cables, pisos mojados y ascensores del próximo entrenamiento. El inventario activo de 22 clases y el estado de YOLO26m están en el [informe completo de la app](../informes/MAGICVISION_INFORME_COMPLETO_APP.md). Las cifras siguientes conservan el inventario V5 de adquisición.

Fecha del corte: **22/09/2026, hora de Lima**. Se incorporaron **1.769 imágenes reales nuevas** respecto de V4, verificadas por hash, decodificación y dimensiones. El inventario combinado contiene **25.311 imágenes únicas**, **25.314 registros** y **82.720 cajas/propuestas geométricas** para el contrato existente de 25 categorías.

La ampliación aumenta especialmente barreras y conos. **Rampas, cables, derrames y ascensores todavía tienen cobertura insuficiente o anotación pendiente.** Hay **0 registros aprobados con cobertura humana completa de las 25 clases**. No se entrenó ni sustituyó ningún modelo, ni se midió una mejora de precisión con estos datos.

## Cambios medidos frente a V4

Las cifras de las dos columnas centrales son imágenes únicas con alguna caja de esa clase. Una imagen puede aparecer en varias filas. Los candidatos sin cajas no se suman a esas columnas.

| Clase | V4 con cajas | V5 con cajas | Candidatos sin cajas en V5 |
|---|---:|---:|---|
| Barrera de obra | 13 | **1.013** | 0 |
| Cono | 63 | **1.218** | 69 reales |
| Cable/extensión | 179 sintéticas | 179 sintéticas | **63 reales** |
| Piso mojado/derrame | 0 | 0 | **2 reales y 213 sintéticos** |
| Rampa | 129 | 129 | 0 |
| Ascensor | 0 | 0 | 84 reales |
| Pasamanos | 400 | 400 | 0 |
| Extintor | 225 | 225 | 0 |
| Persona | 7.378 | **7.837** | 0 |
| Señal | 1.454 | **2.118** | 0 |

El desglose completo, incluidas las clases sin cambios, está en [distribution.csv](magicvision_ml_improvement/datasets/expanded_campus_v5/distribution.csv). Siguen existiendo cajas para 23 categorías; `wet_floor` y `elevator` aún no tienen cajas. El total conserva **392 imágenes sintéticas** heredadas de V4. No se agregaron imágenes sintéticas en V5.

## Fuentes efectivamente incorporadas

| Fuente | Imágenes nuevas | Anotación incorporada | Condición registrada |
|---|---:|---|---|
| [ROADWork, repositorio de los autores](https://github.com/anuragxel/roadwork-dataset) y [archivo CMU](https://kilthub.cmu.edu/articles/dataset/ROADWork_Data/26093197) | **1.635 reales** | **10.129 cajas** compatibles con cuatro clases | Autores declaran ODC-By-1.0 para el dataset; conservar atribución. MIT corresponde al código. |
| [Hazards & Robots, versión 3.1](https://zenodo.org/records/7859211) | **134 reales** | Clasificación por fotograma: 63 cables, 69 conos y 2 derrames; **sin cajas** | CC-BY-4.0; conservar atribución. |

### ROADWork

Se seleccionaron escenas priorizando distintos grupos de origen, con semilla 42 y límites progresivos de 1, 2, 4 y 8 imágenes por grupo. La selección contiene 750 grupos según los metadatos de ciudad, video y secuencia disponibles; no equivale a 750 sesiones confirmadas. Se preservaron las particiones GPS `train` y `val` del publicador.

El mapeo conserva `Cone` como cono; `Barrier` y `Barricade` como barrera de obra; trabajadores y policías como persona; y señales temporales como señal. Se incorporaron **2.555 cajas de barreras, 5.138 de conos, 1.027 de personas y 1.409 de señales**. Cercas, tambores y categorías de vehículos ambiguas no se remapearon automáticamente. Esto deja objetos visibles pendientes de completar según las 25 clases de MagicVision.

Solo se extrajeron imágenes de `images.zip`, con sus anotaciones originales guardadas. No se incorporó `discovered_images.zip`, que contiene material externo con otras condiciones. El catálogo conserva una declaración general `InCopyright`; el manifiesto también registra la declaración explícita de licencia del dataset de los autores. No se marcó la procedencia como aprobada automáticamente.

Son escenas viales vistas desde vehículos. Aportan variedad de obras, pero no sustituyen imágenes a pie dentro de la universidad. [Reporte de descarga](magicvision_ml_improvement/datasets/campus_additions_v5/roadwork/download_report.json).

### Hazards & Robots

Son imágenes de pasillos universitarios tomadas por una cámara de robot de baja altura. Se muestrearon fotogramas separados por 150 posiciones y un máximo de 30 por tramo continuo de clase/entorno. Se conservaron los IDs de fotograma y se agruparon conservadoramente los mismos entornos físicos entre particiones.

Se descargaron **134 de 138 imágenes seleccionadas**. Cuatro solicitudes de cables recibieron HTTP 429 y quedaron registradas como fallidas, fuera del inventario. No hay una descarga activa pendiente.

La inspección de la muestra permite ver cables, conos y líquido visible en los dos candidatos de derrame. Es una comprobación visual limitada, no una revisión de todo el conjunto. Los TXT vacíos son soporte para dibujar las cajas: **no son negativos verificados ni etiquetas de detección completas**. [Reporte de descarga y errores](magicvision_ml_improvement/datasets/campus_additions_v5/hazards_robots/download_report.json).

Los dos derrames seleccionados proceden de tramos de 211 y 93 fotogramas de origen. Descargar todos esos fotogramas consecutivos aumentaría el conteo sin demostrar variedad de derrames. Las dos vistas actuales tampoco representan dos lugares independientes confirmados.

## Búsqueda adicional y carencias que siguen abiertas

| Clase/fuente investigada | Resultado de esta búsqueda |
|---|---|
| Rampas, fuente de barreras de accesibilidad usada en V4 | Sus 129 imágenes etiquetadas como rampa ya estaban incorporadas; repetir la descarga no añade variedad. |
| [RampNet](https://github.com/ProjectSidewalk/RampNet) | Usa panoramas y anotaciones puntuales; no se importó como cajas YOLO. Requiere revisar acceso, condiciones y conversión. |
| [Cables reales de Malvido](https://github.com/pablomalvido/cables_segmentation) | Se identificaron 100 imágenes reales con máscaras. La evidencia de licencia ya guardada describe el conjunto sintético; falta aclarar su aplicación a las imágenes reales. No se incorporaron. |
| [HD10K](https://github.com/gaussianopensource/dl_active_cleaning) | Fuente candidata de suciedad/líquidos; no se encontró licencia explícita del dataset en el material revisado. No se incorporó. |
| [TraCon](https://github.com/ikatsamenis/Cone-Detection) | Candidato adicional de conos; condiciones del dataset pendientes. Se priorizó la fuente ROADWork ya incorporada. |
| [Rampas en Roboflow](https://universe.roboflow.com/peiqi-liu/ramp-ietjs/dataset/21) y [pisos mojados](https://universe.roboflow.com/irfan-ahmed-vikux/wet-floor/dataset/1) | Páginas candidatas; no se obtuvo ni inspeccionó una exportación. No se suman al inventario. |

La ejecución de `agent-browser` mediante `npx` para comprobar páginas adicionales fue rechazada por la revisión automática debido al límite de uso del servicio de aprobación. Esa comprobación opcional quedó pendiente; no afecta las verificaciones locales de las dos fuentes descargadas.

La prioridad siguiente es conseguir variedad real de **rampas, cables, derrames y ascensores**, completar cajas y revisar las categorías presentes en cada imagen. También siguen siendo limitados extintores y pasamanos. No hay un número de imágenes que por sí solo garantice una precisión determinada.

## Verificación y preparación para revisión

- Todas las etiquetas se comprobaron contra los 25 IDs y los límites geométricos. Se decodificaron y verificaron por SHA256 las **1.769 imágenes nuevas: 0 errores en los registros incorporados**. Esto es distinto de las cuatro solicitudes fallidas, que no forman parte del inventario.
- Los píxeles del inventario anterior no se volvieron a auditar en esta ejecución; se conserva su evidencia histórica. El manifiesto V4 mantiene su SHA256 original.
- Continúan los **3 grupos de duplicados exactos con variantes de anotación** heredados de V4. Las cajas/propuestas no equivalen a objetos únicos confirmados.
- El inventario combinado tiene **953 grupos** relacionados por origen, hash o similitud perceptual; **302** contienen particiones de origen distintas. Son señales pendientes de resolver antes de definir entrenamiento, validación y prueba; no una nueva división aprobada.
- Pasaron **86 pruebas automatizadas** de las herramientas. Incluyen mapeo de clases, límites de cajas, muestreo, candidatos sin cajas y aislamiento de reportes por versión. [Resultado XML](magicvision_ml_improvement/reports/campus_v5_tests.xml). No miden precisión del detector.
- Se exportó un [lote nuevo de 200 imágenes con editor](magicvision_ml_improvement/datasets/review_campus_v5_batch01/index.html). Tiene cero decisiones de aprobación. La [muestra visual de ambas fuentes](magicvision_ml_improvement/reports/campus_v5_sources_sample.jpg) es una ayuda para inspección.

Al editar, guardar debe reemplazar el TXT correspondiente dentro de `labels/` del paquete. Descargar una copia a otra carpeta no modifica las etiquetas del paquete. Luego ejecutar `review_dataset.py refresh`; la revisión del lote tampoco actualiza por sí sola el inventario completo.

## Archivos y reproducción local

- [Manifiesto V5](magicvision_ml_improvement/datasets/expanded_campus_v5/manifest.jsonl).
- [Calidad y conteos](magicvision_ml_improvement/datasets/expanded_campus_v5/quality.json).
- [Conflictos entre particiones de origen](magicvision_ml_improvement/datasets/expanded_campus_v5/source_split_conflicts.json).
- [Lista de manifiestos de entrada](magicvision_ml_improvement/configs/campus_v5_manifests.txt).
- [Importador de las nuevas fuentes](magicvision_ml_improvement/scripts/download_campus_v5.py). Requiere los catálogos, índices ZIP y anotaciones conservados en `datasets/campus_v5_research`; no es un descargador desde cero sin esos metadatos.
- [Política de anotación vigente](magicvision_ml_improvement/configs/campus_v4_annotation_policy.md). La versión de adquisición V5 conserva el contrato `magicvision-campus-v4-25` y sus IDs.

SHA256 del manifiesto V5:

```text
f3979bad537c4594a63d435318115d8a2475ebd71b77d74bdcb9074cfef23d97
```

Para reconstruir el inventario desde las fuentes ya presentes, en `D:\Escritorio\Tesis`:

```powershell
$campusV5Manifests = Get-Content magicvision_ml_improvement/configs/campus_v5_manifests.txt
python magicvision_ml_improvement/scripts/campus_inventory.py --manifests $campusV5Manifests --baseline magicvision_ml_improvement/datasets/expanded_campus_v4/manifest.jsonl --output magicvision_ml_improvement/datasets/expanded_campus_v5 --report magicvision_ml_improvement/reports/campus_v5_inventory.json
python magicvision_ml_improvement/scripts/preview_campus_v5.py
python -m pytest magicvision_ml_improvement/tests -q
```

Después de corregir el lote de revisión:

```powershell
python magicvision_ml_improvement/scripts/review_dataset.py refresh --package magicvision_ml_improvement/datasets/review_campus_v5_batch01
```

**Antes de entrenar:** completar anotaciones de todas las clases presentes, resolver duplicados y grupos, adaptar el pipeline de once a 25 clases y reservar capturas reales del S25 Ultra para comparar omisiones y falsas alarmas por clase contra el modelo actual.
