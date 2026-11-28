# Entrenamiento de cuatro clases — 19/11/2026

Se completaron **12 épocas** sobre 20 119 imágenes humanas verificadas. El checkpoint elegido corresponde a la **época 4**, con mIoU de cuatro clases de **58,06%** en las 577 fotografías de validación interna. Los resultados siguientes proceden de archivos completados y verificados por SHA-256.

## Arquitectura y supervisión

Se ajustó el X original de ADE20K, cuyo extractor y decodificador proceden del preentrenamiento de 150 clases. Se reemplazaron los clasificadores finales principal y auxiliar por **cuatro canales reales**, ordenados `person`, `trash_can`, `stairs`, `door`; no se conserva un clasificador de 150 salidas. Los logits se convierten con sigmoid independiente. El fondo es ausencia de los cuatro objetos: valor GT `0` supervisa cuatro negativos, `1..4` identifica los objetos y `255` queda excluido de BCE y Dice.

Las máscaras originales ADE se verificaron contra el archivo oficial antes de entrenar y se remapearon: `12→person`, `138→trash_can`, `53/59→stairs`, `14/58→door`. Se conservaron las **11,250 imágenes negativas** de train. Se usaron **cero** pseudomáscaras, propuestas automáticas, profesores, correcciones del asistente e imágenes de campus. Test no se utilizó para entrenamiento, checkpoint, umbrales ni exportación.

La época 1 actualizó solamente los dos clasificadores finales (AdamW, LR base 0.001); las épocas 2–12 ajustaron las capas desde índice 10 (LR 1e-05) y esos finales (LR 0.0001). Las capas anteriores al índice 10 y todas las estadísticas BatchNorm quedaron congeladas. Cada fase tuvo warmup de hasta 100 pasos para todos los grupos; la segunda usó descenso coseno hasta 0,1×. Se usó BCE densa + Dice de cuatro clases + BCE auxiliar ×0,4, AMP FP16, resolución 640, batch 8 y semilla 20261119.

## Comparación sobre las mismas 580 fotografías

La mIoU es la media aritmética de exactamente cuatro IoU de objetos; excluye el fondo de ese promedio. Se reconstruyeron los logits a las coordenadas originales antes de sigmoid, umbral y evaluación. La referencia X tiene decodificación nativa de 150 clases y después se proyecta a las mismas cuatro clases.

| Variante | mIoU de cuatro clases (%) |
| --- | ---: |
| X original: decodificación nativa150 | 58,31 |
| Cuatro salidas: umbral fijo 0,5 | 58,06 |
| Cuatro salidas: umbrales calibrados | 59,61 |

| Variante | Clase | IoU (%) | Precisión (%) | Recall (%) | F1 (%) | Píxeles FP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| X original: decodificación nativa150 | person | 85,23 | 90,96 | 93,12 | 92,02 | 416,157 |
| X original: decodificación nativa150 | trash_can | 49,30 | 71,81 | 61,13 | 66,04 | 22,659 |
| X original: decodificación nativa150 | stairs | 38,79 | 80,64 | 42,77 | 55,90 | 91,172 |
| X original: decodificación nativa150 | door | 59,94 | 76,70 | 73,29 | 74,95 | 915,411 |
| Cuatro salidas: umbral fijo 0,5 | person | 86,05 | 90,25 | 94,87 | 92,50 | 460,832 |
| Cuatro salidas: umbral fijo 0,5 | trash_can | 49,29 | 82,86 | 54,89 | 66,03 | 10,725 |
| Cuatro salidas: umbral fijo 0,5 | stairs | 42,84 | 79,55 | 48,14 | 59,98 | 109,844 |
| Cuatro salidas: umbral fijo 0,5 | door | 54,08 | 80,99 | 61,94 | 70,20 | 597,819 |
| Cuatro salidas: umbrales calibrados | person | 86,35 | 91,97 | 93,39 | 92,67 | 366,681 |
| Cuatro salidas: umbrales calibrados | trash_can | 50,37 | 81,03 | 57,11 | 67,00 | 12,627 |
| Cuatro salidas: umbrales calibrados | stairs | 45,37 | 78,42 | 51,84 | 62,42 | 126,690 |
| Cuatro salidas: umbrales calibrados | door | 56,37 | 78,43 | 66,71 | 72,10 | 754,097 |

Los umbrales elegidos son `person`=0.8, `trash_can`=0.1, `stairs`=0.1, `door`=0.1 (`per_class_proposal`). Su selección maximiza mIoU solo en validación577; el benchmark580 no participa como argumento de esa elección. Las propuestas orientadas a precisión de 0,90, si figuran en el JSON, son exploratorias y no sustituyen esa política ni demuestran precisión de 0,90 en campus.

## Alcance de la evidencia

Las **577 fotografías de selección están contenidas en las 580 de comparación**. Tanto el checkpoint como los umbrales se ajustaron con ese conjunto solapado. Estas cifras describen validación y **no son una prueba independiente**, aunque las listas y los GT originales se hayan preservado. No se evaluó el test retenido ni se puede inferir desempeño en campus.

El bootstrap pareado remuestrea fotografías completas con índices compartidos y recalcula mIoU desde TP/FP/FN agregados. Sus intervalos percentiles del 95% describen variabilidad entre fotografías de validación; **no corrigen el sesgo de selección** del checkpoint ni de los umbrales, ni establecen una mejora independiente.

| Diferencia frente a X | Δ mIoU (puntos porcentuales) | Intervalo percentil 95% (puntos) |
| --- | ---: | ---: |
| Umbral 0,5 − X original | -0,25 | [-3,53; 3,32] |
| Calibrado − X original | 1,30 | [-2,40; 5,74] |

## Auditoría adicional de negativos

Se auditaron **481 fotografías ADE originales negativas**, fuera de entrenamiento y de validación de selección, después de congelar checkpoint y umbrales. Este diagnóstico no eligió modelo ni umbrales. Se contabilizaron FP exclusivamente sobre **99,401,308 píxeles humanos conocidos**; **8,735,448 píxeles no anotados/GT255 quedaron excluidos**. No se infiere la ausencia de objetos o de errores en esas regiones excluidas. Un conjunto negativo no mide recall positivo ni precisión global; tampoco demuestra desempeño de campus o exclusión del preentrenamiento original.

| Variante | Clase | Píxeles FP en región conocida | Fotografías con ≥8 píxeles FP conocidos |
| --- | --- | ---: | ---: |
| X original nativo150 | person | 7,304 | 14 |
| X original nativo150 | trash_can | 4,809 | 10 |
| X original nativo150 | stairs | 49,367 | 19 |
| X original nativo150 | door | 371,888 | 53 |
| Cuatro salidas, 0,5 | person | 2,833 | 7 |
| Cuatro salidas, 0,5 | trash_can | 5,415 | 4 |
| Cuatro salidas, 0,5 | stairs | 38,061 | 7 |
| Cuatro salidas, 0,5 | door | 231,264 | 28 |
| Cuatro salidas, umbrales congelados | person | 2,138 | 7 |
| Cuatro salidas, umbrales congelados | trash_can | 6,032 | 5 |
| Cuatro salidas, umbrales congelados | stairs | 40,762 | 7 |
| Cuatro salidas, umbrales congelados | door | 283,361 | 31 |

[Auditoría y procedencia](../reports/four_class_x_sigmoid_v1/background_audit481/report.json). Estos recuentos son descriptivos de ese conjunto y no constituyen garantía de falsos positivos nulos.


## Curvas y artefactos

![Evolución de las 12 épocas](../reports/four_class_x_sigmoid_v1/training_history.png)

El ONNX FP32 exportado conserva salida cruda `[1, 4, 80, 80]` de cuatro logits, opset 17; checker y paridad CPU pasaron. La paridad numérica verifica el formato exportado, no calidad adicional. El modelo está preparado como artefacto local: **sin integración Android ni validación física de teléfono**. La preservación de APK y aplicaciones se documenta por separado.

- [Resultado del entrenamiento](../training/semantic_runs/priority4_x_sigmoid_v1/result.json) y [historial](../training/semantic_runs/priority4_x_sigmoid_v1/history.json).
- [Resumen de comparación y procedencia](../reports/four_class_x_sigmoid_v1/summary.json) y [umbrales congelados](../reports/four_class_x_sigmoid_v1/frozen_thresholds.json).
- [Paridad y exportación](../models/priority4_x_sigmoid_v1/export_report.json), [ficha del modelo](../models/priority4_x_sigmoid_v1/MODEL_CARD.md) y [licencia AGPL de la fuente](../models/priority4_x_sigmoid_v1/LICENSE).
- [Inventario SHA-256 de código, datos, checkpoints e informes](../models/priority4_x_sigmoid_v1/artifact_checksums.json). El inventario identifica el código actual del cierre; no prueba por sí solo que cada archivo de código fuese idéntico al iniciar el entrenamiento.

SHA-256 del checkpoint seleccionado: `c8bf906478ee23e462ebd88e33ccb559510013c2640921aa73c90d8f2a119b2d`.
