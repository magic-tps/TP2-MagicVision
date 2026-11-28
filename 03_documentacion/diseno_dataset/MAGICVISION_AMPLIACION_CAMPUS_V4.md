# MagicVision: ampliación del dataset para entornos universitarios

> **Contrato activo desde el 22/09/2026: 22 clases**, excluyendo cables, pisos mojados y ascensores. Consultar el [informe completo de la app](../informes/MAGICVISION_INFORME_COMPLETO_APP.md) y el [procedimiento YOLO26m](MAGICVISION_CAMPUS22_ENTRENAMIENTO.md). Este documento conserva la adquisición histórica de 25 clases.

> Corte histórico V4. La continuación del 22/09/2026 añade 1.769 imágenes reales y está documentada en [MAGICVISION_AMPLIACION_CAMPUS_V5.md](MAGICVISION_AMPLIACION_CAMPUS_V5.md). Las cifras siguientes conservan el inventario V4.

Fecha del corte: **21/09/2026, hora de Lima**. Inventario calculado desde imágenes y etiquetas locales, después de terminar las descargas.

Se añadieron **4.098 imágenes únicas** al inventario V3. El conjunto reunido contiene **23.542 imágenes únicas**, **72.591 cajas/propuestas geométricas** y un contrato de **25 categorías** que conserva los IDs 0–10. Hay cajas para 23 categorías; `wet_floor` y `elevator` tienen candidatos pendientes de anotar.

Esto es una ampliación de datos, **no un modelo nuevo entrenado ni una mejora de precisión medida**. Hay **0 imágenes aprobadas con cobertura humana completa de las 25 clases**. Las anotaciones de las fuentes pueden omitir otros objetos presentes.

## Datos incorporados para las categorías solicitadas

Las columnas de imágenes cuentan hashes únicos. Una imagen puede contener varias clases; no se deben sumar las filas como si fueran imágenes distintas. Las cajas incluyen propuestas derivadas de máscaras y variantes en conflicto, que se detallan más abajo.

| ID | Categoría | Imágenes reales con cajas | Imágenes sintéticas con cajas | Cajas/propuestas | Candidatos sin cajas |
|---:|---|---:|---:|---:|---:|
| 11 | Rampa — `ramp` | 129 | 0 | 143 | 0 |
| 12 | Desnivel/bordillo — `curb_step` | 500 | 0 | 738 | 0 |
| 13 | Puerta — `door` | 511 | 0 | 715 | 0 |
| 14 | Puerta de vidrio — `glass_door` | 500 | 0 | 2.060 | 0 |
| 15 | Silla — `chair` | 617 | 0 | 3.058 | 0 |
| 16 | Mesa/escritorio — `table_desk` | 731 | 0 | 1.590 | 0 |
| 17 | Mochila — `backpack` | 500 | 0 | 829 | 0 |
| 18 | Cable/extensión — `cable` | 0 | 179 | 179 | 0 |
| 19 | Piso mojado/derrame — `wet_floor` | 0 | 0 | 0 | 213 sintéticos |
| 20 | Barrera de obra — `construction_barrier` | 13 | 0 | 160 | 0 |
| 21 | Pasamanos — `handrail` | 400 | 0 | 633 | 0 |
| 22 | Ascensor — `elevator` | 0 | 0 | 0 | 84 reales |
| 23 | Cono — `cone` | 63 | 0 | 199 | 0 |
| 24 | Extintor — `fire_extinguisher` | 225 | 0 | 313 | 0 |

Las 4.098 imágenes nuevas se componen de **3.706 reales y 392 sintéticas**. Hay 3.801 imágenes nuevas con alguna caja y 297 candidatos nuevos sin cajas. La pertenencia a una categoría de búsqueda o clasificación no acredita que la imagen sea adecuada para entrenar detección.

También se conservaron las anotaciones compatibles de clases anteriores presentes en estas fuentes. Por ejemplo, `person` pasó a 7.378 imágenes con cajas y `stairs` a 2.476. El desglose de las **25 clases** está en [distribution.csv](magicvision_ml_improvement/datasets/expanded_campus_v4/distribution.csv).

## Fuentes descargadas y límites de uso

| Fuente | Imágenes nuevas únicas | Contenido utilizado | Condiciones registradas |
|---|---:|---|---|
| [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html) | 1.999 | Puertas, sillas, mesas y mochilas; cajas compatibles incidentales | Metadatos individuales CC-BY-2.0; anotaciones CC-BY-4.0; conservar atribución |
| [Image Dataset of Accessibility Barriers](https://zenodo.org/records/6382090) | 824 | Rampas, desniveles, pasamanos y escaleras | CC-BY-4.0; XML CVAT y atributos originales conservados |
| [Trans10K / Trans2Seg](https://github.com/xieenze/Trans2Seg), [copia utilizada](https://huggingface.co/datasets/rdyzakya/Trans10K-v2) | 500 | Máscaras de puertas de vidrio y cajas derivadas | Uso académico según [condiciones del proyecto base](https://github.com/xieenze/Segment_Transparent_Objects); verificar condiciones para otro uso |
| [AutoExpert / PandaSet](https://huggingface.co/datasets/autoexpert-cvpr2026-workshop/dataset-public) | 27 | Barreras temporales, conos y objetos incidentales | CC-BY-NC-SA-4.0 |
| [Malvido: cables](https://doi.org/10.23729/93af7b3a-0f99-418b-9769-3ab8f345909a), [repositorio del autor](https://github.com/pablomalvido/cables_segmentation) | 179 | Imágenes sintéticas con máscaras de cables | CC-BY-4.0; no equivalen a fotos reales del campus |
| [Traffic_Cone](https://huggingface.co/datasets/Junhan0518/Traffic_Cone) | 47 | Conos con cajas VOC | Apache-2.0 declarada por el publicador; procedencia individual pendiente de revisión |
| [FireNet, UCL](https://rdr.ucl.ac.uk/articles/dataset/FireNet/9137798) | 225 | Extintores con cajas VOC | CC-BY-NC-4.0; material para uso no comercial |
| [Warehouse Safety Hazard](https://huggingface.co/datasets/Jsohal174/warehouse-safety-hazard-dataset) | 213 | Escenas sintéticas clasificadas como derrame | CC-BY-4.0; no incluyen cajas de detección |
| [Wikimedia Commons: puertas de ascensor](https://commons.wikimedia.org/wiki/Category:Elevator_doors) | 84 | Fotos para selección y anotación | Licencia individual CC BY, CC BY-SA o dominio público; autor y enlace conservados |

Los manifiestos registran archivos, hashes, fuentes, licencias, particiones y agrupaciones cuando están disponibles. En fuentes de GitHub/Hugging Face se conservaron las revisiones usadas. No se presenta este material público como capturas de la universidad del usuario.

Trans10K conserva **300 imágenes de train, 100 de validación y 100 de test**. Son particiones de origen, no una división final del dataset combinado. La extracción RGB usa el mapa de colores documentado por la copia descargada; la definición de clases del autor también se guardó como evidencia. Deben revisarse los límites de las instancias derivadas.

Para ascensores se obtuvieron 5 originales con SHA1 contrastado y 79 miniaturas oficiales de 960 píxeles solicitadas mediante la API. Las miniaturas tienen hash local propio y no se comparan con el SHA1 del original. Se excluyeron 11 respuestas con dimensiones distintas a las declaradas; la descarga se detuvo después de tres respuestas HTTP 429. El objetivo de 100 quedó en **84**, sin contar solicitudes fallidas como imágenes incorporadas. Se siguió la [recomendación de tamaños estándar de Wikimedia](https://www.mediawiki.org/wiki/Common_thumbnail_sizes).

## Qué requiere corrección antes de entrenar

1. **Completar las 25 categorías por imagen.** La etiqueta de mochila no garantiza que esté en el piso. Las puertas de Open Images necesitan revisión del material para separar `door` y `glass_door`. Objetos diversos en el suelo siguen requiriendo un criterio consistente para `obstacle`.
2. **Corregir cajas derivadas.** Las 2.060 cajas de vidrio proceden de componentes conectados de máscaras: una puerta puede producir varios componentes. Los cables tienen una caja que engloba el conjunto de píxeles de cable; puede contener varios cables. Estos números no son conteos de objetos confirmados.
3. **Anotar candidatos.** Las 213 escenas de derrames y las 84 fotos de ascensores tienen TXT vacíos como soporte del editor, con estado pendiente. No son negativos verificados. En los derrames hay que distinguir líquido visible de manchas secas, reflejos o imágenes inadecuadas.
4. **Ampliar cobertura real.** Solo hay 13 imágenes con barreras de obra y 63 con conos. Cables y derrames todavía necesitan ejemplos reales del campus, vistos desde el teléfono. El número de cajas no compensa poca diversidad de escenas.
5. **Resolver duplicados y particiones.** No usar una división aleatoria de fotogramas de la misma secuencia. Las agrupaciones por tarea, autor/día o fuente completa son pistas conservadoras, no sesiones confirmadas.

Los criterios por clase están en [campus_v4_annotation_policy.md](magicvision_ml_improvement/configs/campus_v4_annotation_policy.md).

## Verificación realizada

- **23.545 registros y 23.542 imágenes únicas.** Hay tres grupos de duplicados exactos con anotaciones diferentes: uno de conos y dos de FireNet. Se conservaron las variantes para resolver el conflicto; no se sumaron como imágenes nuevas. El total de cajas conserva geometrías diferentes de esas variantes y, por tanto, no representa exclusivamente objetos únicos.
- Se comprobaron todas las etiquetas contra el contrato de 25 clases. En los **4.101 registros nuevos**, se verificaron el hash, la decodificación y las dimensiones de la imagen: **0 errores en los registros incorporados**. La comprobación de píxeles del inventario anterior se conserva en [quality_v3](magicvision_ml_improvement/reports/quality_v3/quality.json).
- Se encontraron **552 grupos** unidos por origen, hash o similitud perceptual; **183** contienen particiones de origen distintas. Son señales para revisar fugas entre particiones, no una división ya corregida. La evidencia está en [source_split_conflicts.json](magicvision_ml_improvement/datasets/expanded_campus_v4/source_split_conflicts.json).
- FireNet dejó fuera **36 imágenes** cuya dimensión no coincide con su anotación. Cables dejó fuera una imagen sin máscara. Los registros de exclusión permanecen en los reportes de cada fuente.
- Open Images marca 314 imágenes con categorías jerárquicas coexistentes para revisar solapamientos y 189 con anotaciones de grupos/representaciones excluidas por el importador. Esas advertencias no equivalen a errores visuales confirmados.
- **82 pruebas automatizadas pasaron**, incluyendo IDs, límites de cajas, conservación del contrato anterior, candidatos sin cajas, revisión de 25 clases y descarga de miniaturas. Resultado: [campus_v4_tests.xml](magicvision_ml_improvement/reports/campus_v4_tests.xml). Las pruebas de código no miden precisión del detector.

El dataset real de [derrames PIAP](https://cloud.piap.pl/index.php/s/ApiXNzt4ZUUSRks) se descargó e inspeccionó: 112 imágenes y 190 anotaciones. No se encontró una licencia explícita del dataset en el archivo y la entrada de licencia COCO está vacía. Permanece separado, **fuera del manifiesto y de todos los totales anteriores**, pendiente de aclarar sus condiciones. No se infirió una licencia a partir del artículo.

## Archivos para revisar y reproducir

- [Inventario consolidado V4](magicvision_ml_improvement/datasets/expanded_campus_v4/manifest.jsonl).
- [Reporte de calidad y conteos](magicvision_ml_improvement/datasets/expanded_campus_v4/quality.json).
- [Distribución de las 25 categorías](magicvision_ml_improvement/datasets/expanded_campus_v4/distribution.csv).
- [Editor visual: primer lote de 280 imágenes](magicvision_ml_improvement/datasets/review_campus_v4_batch01/index.html). Incluye candidatos de derrames y ascensores para dibujar sus cajas; no registra aprobaciones automáticamente.
- [Muestra visual de fuentes](magicvision_ml_improvement/reports/campus_v4_sources_sample.jpg) y [ejemplo de cajas derivadas de vidrio](magicvision_ml_improvement/reports/glass_v4_sample.jpg). Son muestras de inspección, no una validación completa.

SHA256 del manifiesto consolidado:

```text
131a6df73238def9234127ae3874adfe1eebe11f8ab3c164e5b4b58fc0ade872
```

Para reproducir el inventario desde `D:\Escritorio\Tesis`, después de disponer de las fuentes locales:

```powershell
$campusManifests = Get-Content magicvision_ml_improvement/configs/campus_v4_manifests.txt
python magicvision_ml_improvement/scripts/campus_inventory.py --manifests $campusManifests
```

El editor se abre directamente con `index.html`. Guardar en el navegador debe reemplazar el TXT correspondiente dentro de `labels/`; descargar otro archivo no actualiza las etiquetas por sí solo. Después de corregir las cajas:

```powershell
python magicvision_ml_improvement/scripts/review_dataset.py refresh --package magicvision_ml_improvement/datasets/review_campus_v4_batch01
```

El lote contiene las fuentes nuevas; el inventario anterior también necesita revisión para las 25 categorías. **No se entrenó, exportó ni sustituyó ningún checkpoint con estos datos.** El pipeline de entrenamiento anterior sigue siendo de once clases. Antes de pasar a 25 se necesita completar anotaciones, resolver grupos/particiones, adaptar la configuración de entrenamiento y evaluar contra el modelo actual en capturas reales reservadas del S25 Ultra. No hay todavía una base para afirmar que la precisión será muy superior.
