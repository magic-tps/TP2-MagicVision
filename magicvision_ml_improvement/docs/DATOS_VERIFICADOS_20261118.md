# Datos verificados y resultado del entrenamiento — 18/11/2026

Se prepararon **14.336 fotografías originales** de fuentes públicas con anotación humana y se completaron dos entrenamientos. **Ninguno aprobó los criterios para sustituir modelos de la app.** Los pesos se conservan como investigación y el APK 1.1.3 permanece intacto.

## Política aplicada

La instrucción del usuario queda registrada en [verified_training_policy.json](../configs/verified_training_policy.json). Los entrenamientos nuevos utilizan exclusivamente máscaras originales verificadas contra sus archivos de origen. Se excluyen propuestas de modelos, correcciones del asistente y etiquetas heredadas sin procedencia verificable de sus píxeles.

Para usar datos del campus se exige geometría manual y aprobación humana identificable. En los once registros exportados encontrados, el origen era `assistant_visual_correction` y el estado `pending_review`: ninguno se incorporó. Esto no determina si existen trabajos manuales sin exportar en CVAT. No se crearon aprobaciones humanas ni se modificaron los 36 archivos previos de revisión e historial; se comprobó su SHA-256. [Auditoría de exportaciones](../datasets/verified_ade150_v1/campus_manual_audit.json), [integridad del historial](../reports/verified_training_20261118/manual_files_preserved.json).

Las 24.226 propuestas de `magicvision_priority4_auto_v2` quedan para inspección visual y tienen `training_eligible: false`. El espejo de Trans10K queda fuera de los entrenamientos nuevos hasta verificar la distribución original y la correspondencia de clases. No se convirtió segmentación genérica de vidrio en puertas de vidrio.

## Fuentes y preparación

ADE20K proporciona anotaciones del MIT Scene Parsing Benchmark. Se reutilizó el archivo original de MIT, comprobando su SHA-256 y reconstruyendo cada máscara de entrenamiento desde sus PNG originales. Los identificadores 1–150 se convierten a 0–149; el identificador sin anotación se mantiene como desconocido 255. Se conserva la cabeza de 150 clases para mantener la distinción entre otros objetos. [Repositorio oficial de ADE20K](https://github.com/CSAILVision/sceneparsing), [archivo original](https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip).

LVIS incorpora segmentaciones y verificaciones humanas, con metadatos que distinguen categorías negativas y anotaciones no exhaustivas. Se descargaron los JSON originales de FAIR y las fotografías COCO correspondientes. Se usa únicamente `trash_can`, categoría original 23: basura suelta y contenedores industriales no se convierten en tachos. Un negativo solo es admisible cuando la categoría está explícitamente en `neg_category_ids`; la ausencia de un polígono no basta. Se excluyeron 37 fotografías positivas con anotación parcial. [API oficial de LVIS](https://github.com/lvis-dataset/lvis-api), [publicación del método de anotación](https://openaccess.thecvf.com/content_CVPR_2019/html/Gupta_LVIS_A_Dataset_for_Large_Vocabulary_Instance_Segmentation_CVPR_2019_paper.html), [anotaciones train](https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip), [anotaciones val](https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip).

| Conjunto utilizado | Fotografías originales | Entrenamiento | Validación | Prueba |
| --- | ---: | ---: | ---: | ---: |
| ADE150 verificado | 11.075 | 10.032 | 580 | 463 |
| LVIS tachos, selección final | 3.261 | 2.723 | 257 | 281 |

Son **dos tareas y conjuntos separados**. Las 14.336 fotografías no forman un único entrenamiento combinado. En ADE se excluyeron cuatro imágenes de dos grupos con similitud perceptual entre particiones y dos máscaras originales completamente desconocidas. Los listados de imágenes admisibles, no la mera presencia de archivos en una carpeta, determinan qué entra al entrenamiento.

La selección inicial de LVIS tenía 3.266 fotografías. Se apartaron cinco con contenedores industriales de otra categoría para evitar ambigüedad de alcance. Se añadieron **2.357 recortes exactos exclusivamente de entrenamiento**, obtenidos de las fotografías y máscaras humanas existentes: no son nuevas fotografías independientes ni máscaras generadas. El especialista tiene 5.080 muestras de entrenamiento y 5.618 muestras en total. Validación y prueba contienen solo fotografías completas.

Se comprobaron las fotografías LVIS frente a las 22.210 fotografías originales disponibles de ADE mediante huellas de píxeles y similitud perceptual, sin encontrar solapamientos con el criterio fijado. Los derivados de una fotografía permanecen en su misma partición. Esto reduce contaminación entre los experimentos, pero no demuestra que cada fotografía sea desconocida para todos los modelos fundacionales preentrenados.

Los verificadores comprueban hashes de archivos fuente, fotografías, máscaras, manifiestos, listas de particiones y política. En LVIS reconstruyen los píxeles desde los polígonos originales; en los recortes comparan sus coordenadas y píxeles con el padre. Se conservan identificadores originales, anotaciones, licencias de las imágenes y recibos de adquisición.

Una inspección visual del asistente de 16 muestras de entrenamiento quedó en [source_QA_selection.json](../reports/verified_training_20261118/source_QA_selection.json). Es un control puntual; no equivale a revisión humana local de todas las máscaras. La verificación de procedencia tampoco garantiza que cada borde del dataset público sea perfecto.

## Entrenamientos realizados

**Modelo ADE150:** ajuste del YOLO26s semántico original, conservando sus 150 clases, con AdamW, tasa inicial 0,00001, entrada 640, primeras diez capas congeladas y nueve épocas completadas. Para reducir memoria se supervisaron puntos muestreados de las etiquetas humanas, con ponderación inversa al muestreo y validación sobre mapas completos. La idea se apoya en la supervisión por puntos utilizada en [PointRend](https://openaccess.thecvf.com/content_CVPR_2020/html/Kirillov_PointRend_Image_Segmentation_As_Rendering_CVPR_2020_paper.html) y [Mask2Former](https://github.com/facebookresearch/Mask2Former/blob/main/mask2former/modeling/criterion.py); no se implementaron sus arquitecturas completas. Las pruebas verifican equivalencia de pérdida y gradientes al usar la cuadrícula completa. No se usó un profesor para generar objetivos.

El entrenamiento completo es `verified_ade150_s_v3`, unos 19,1 minutos. Las versiones v1 y v2 se interrumpieron durante el perfilado de coste y memoria; no se presentan como entrenamientos completados.

**Especialista de tachos:** cabeza binaria inicializada desde el mismo modelo original de ADE, supervisión humana de LVIS, recortes exactos, negativos explícitos, entrada 768, AdamW con tasa inicial 0,00005 y diez épocas completadas. Selección del checkpoint por IoU del tacho en las fotografías completas de validación; unos 5,6 minutos. Se probó tanto como segmentador independiente como filtro que solo elimina píxeles de tacho ya aceptados por el consenso anterior.

Los protocolos, resultados por época y pesos están en:

- [ADE150 v3](../training/semantic_runs/verified_ade150_s_v3/protocol.json).
- [Tachos v1](../training/semantic_runs/verified_trash_s_v1/protocol.json).

## Resultados y decisión

El ADE150 nuevo **no mejoró** el criterio externo de las cuatro prioridades sobre las mismas 580 fotografías de validación: mIoU **0,51448 → 0,51359**. Se exigía mejorar al menos 0,005 y evitar regresiones de precisión y falsos positivos por clase. Se rechazó y no se abrió nuevamente la prueba ADE para elegir este candidato. [Comparación por clase](../reports/verified_training_20261118/ade_candidate_val/comparison.json).

En LVIS, el especialista usado solo dio más cobertura pero más falsas marcas: en validación, precisión **81,56 %**, recuperación **57,41 %** y marcas en **8 de 81 fotografías negativas verificadas**. Se rechazó como reemplazo y no se evaluó esa alternativa en prueba.

El filtro conservador conserva únicamente píxeles ya aceptados por el consenso anterior y cuyo valor del especialista supera el umbral fijado. Por construcción no crea nuevos píxeles positivos. El umbral **0,05** se seleccionó en validación y se congeló antes de la prueba independiente:

| Evaluación LVIS | Referencia: precisión | Filtro: precisión | Referencia: recuperación | Filtro: recuperación | Decisión |
| --- | ---: | ---: | ---: | ---: | --- |
| Validación, 257 fotografías | 91,71 % | 92,73 % | 20,14 % | 20,02 % | Pasó a prueba |
| Prueba, 281 fotografías | 87,84 % | 89,50 % | 18,80 % | 18,46 % | Rechazado para publicar |

En prueba, los píxeles falsamente marcados bajaron de **24.307 a 20.234 (−16,76 %)**, manteniendo el **98,19 %** de los píxeles verdaderamente positivos de referencia. Ninguna de las 75 fotografías negativas produjo ocho o más píxeles positivos en ninguno de los dos métodos. Aun así, el filtro **no alcanzó el mínimo fijado del 90 % de precisión**, y su recuperación absoluta sigue siendo baja. No se redujo ese mínimo después de ver la prueba.

Los intervalos bootstrap del 95 %, tomando fotografías completas como unidad, fueron: precisión de referencia **79,97–94,67 %** y del filtro **82,48–95,17 %**; recuperación de referencia **12,73–26,62 %** y del filtro **12,42–26,23 %**. Son intervalos amplios: no constituyen una garantía de desempeño en el campus. [Validación](../reports/verified_training_20261118/trash_val/comparison.json), [congelación de la selección](../reports/verified_training_20261118/trash_frozen_selection.json), [prueba independiente](../reports/verified_training_20261118/trash_test/comparison.json).

**Cambio de protocolo documentado:** tras ver validación y antes de abrir prueba se corrigió el requisito de recuperación absoluta para el filtro. El 25 % inicialmente planteado era imposible con una referencia de 20,14 %, porque un filtro que solo resta no puede aumentar recuperación. Para ese uso se exigió conservar al menos el 95 % de la recuperación de referencia. El especialista independiente mantuvo el suelo absoluto del 25 %. Los requisitos de precisión y falsos positivos no cambiaron. Esta modificación se registra como una enmienda posterior a validación, no como un protocolo inalterado: [registro original](../reports/verified_training_20261118/selection_plan.json), [enmienda](../reports/verified_training_20261118/selection_plan_amendment.json).

La corrección posterior de un indicador de procedencia en el JSON de prueba conserva el archivo original y su hash; no cambia métricas, umbrales, aceptación ni predicciones. [Registro de la corrección](../reports/verified_training_20261118/trash_test/metadata_correction.json).

## Uso y reproducción

Desde la raíz de la tesis, estos comandos verifican todos los datos sin entrenar:

```bat
ENTRENAR_SEGMENTACION_VERIFICADA.cmd --check
ENTRENAR_TACHOS_VERIFICADOS.cmd --check
```

Para un experimento nuevo debe indicarse una carpeta de salida nueva con `--output`. Los entrenamientos completados no se sobrescriben:

```bat
ENTRENAR_SEGMENTACION_VERIFICADA.cmd --output magicvision_ml_improvement/training/semantic_runs/verified_ade150_next
ENTRENAR_TACHOS_VERIFICADOS.cmd --output magicvision_ml_improvement/training/semantic_runs/verified_trash_next
```

`ENTRENAR_CAMPUS22.cmd`, los modos antiguos de etiquetas heredadas y el entrenador anterior que mezclaba el espejo de Trans10K quedan bloqueados bajo la política actual. Los generadores de propuestas siguen siendo herramientas de inspección; su salida no es admisible como supervisión. No se renombraron esas propuestas como datos manuales.

Los dos checkpoints completados tienen `release_approved: false` en sus archivos `release_decision.json`. No se exportaron como modelos aceptados ni se copiaron a los assets del APK. Una cabeza semántica binaria o de 150 clases tampoco sustituye directamente el contrato del detector móvil de 22 clases.

Se aprobaron **48 pruebas** de mapeo de clases, pérdidas y gradientes, píxeles desconocidos, duplicados, negativos exhaustivos, recortes y bloqueos de entrenamiento. Las verificaciones finales de datos se guardan en `reports/verified_ade150_final_check.log` y `reports/verified_trash_final_check.log`.

El APK `MagicVision_1.1.3_PRIORIDADES.apk` conserva SHA-256 `a8f98338b045416ccd915b5d4b987a5af42467e21a8216f201564eca5c1539a0`. Este experimento no modifica la app ni demuestra mejora de detección en el teléfono. Personas, escaleras y puertas se cubren con ADE; no se obtuvo una nueva fuente verificada que distinga específicamente puertas de vidrio.

El resultado entregable es un corpus trazable, dos entrenamientos medidos y una decisión de publicación que impide presentar como mejora validada un candidato que no alcanzó los criterios. [Resumen y hashes de toda la evidencia](../reports/verified_training_20261118/summary.json).
