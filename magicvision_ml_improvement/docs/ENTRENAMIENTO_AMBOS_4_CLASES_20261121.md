# MagicVision: ambos modelos con cuatro clases — cierre 21/11/2026

Informe combinado iniciado el 20/11 y cerrado el 21/11/2026, según fecha del cliente. Las fechas UTC de cada ejecución se conservan en sus JSON. **Se completaron dos entrenamientos de 12 épocas** y dos exportaciones ONNX comprobadas. La decisión de cierre es **conservar el detector funcional anterior: sin promoción global, sustitución estable ni nuevo APK detector4**. El incremento de AP no satisface por sí solo los objetivos de uso.

## Modelos y datos

Ambos modelos emiten únicamente `person`, `trash_can`, `stairs`, `door`. La segmentación X conserva features preentrenadas ADE150 y reemplaza los clasificadores principal y auxiliar por cuatro logits sigmoid; fondo implícito, GT0 negativo en cuatro canales y GT255 ignorado. Usa 20 119 fotografías humanas originales verificadas; no profesores ni pseudomáscaras. Selección de checkpoint: época 4.

El detector M parte del PT original22 y remapea **ambas ramas, seis clasificadores finales**, a cuatro salidas. IDs del modelo `0,1,2,3` corresponden a IDs canónicos `0,10,5,13`; `glass_door14` no se fusiona con puerta. La inicialización conserva features y regresión de cajas; el ajuste congela capas anteriores al índice10 y estadísticas BN. Usa **4553 train / 290 val**, con cajas humanas originales LVIS y Open Images xclick. No usa componentes semánticos como instancias, etiquetas automáticas o campus pendiente. Clases desconocidas por imagen no generan negativos de entrenamiento ni FP de evaluación.

| Clase detector | Fotos val positivas | Fotos con cobertura exhaustiva | Cajas GT val |
| --- | ---: | ---: | ---: |
| person | 7 | 9 | 21 |
| trash_can | 176 | 257 | 252 |
| stairs | 31 | 31 | 38 |
| door | 5 | 5 | 6 |

Persona solo cuenta con 7 fotos positivas y puerta con 5; son muestras pequeñas. No se afirma exclusión de esas fotografías del preentrenamiento original22.

## Segmentación: misma validación580

| Variante | mIoU de cuatro objetos (%) |
| --- | ---: |
| X original, proyección de150 a4 | 58,314 |
| Entrenado4, umbral0,5 | 58,064 |
| Entrenado4, umbrales ajustados en val577 | 59,614 |

| Clase | IoU original (%) | IoU entrenado crudo (%) | IoU entrenado calibrado (%) |
| --- | ---: | ---: | ---: |
| person | 85,226 | 86,050 | 86,346 |
| trash_can | 49,301 | 49,292 | 50,374 |
| stairs | 38,790 | 42,836 | 45,370 |
| door | 59,939 | 54,079 | 56,368 |

**La media no implica mejora en todas las clases.** Puerta pasa de 59,939% a 56,368% calibrado. Las 577 imágenes usadas para elegir checkpoint y umbrales están contenidas en las580: esta evaluación **no es test independiente**. Los intervalos bootstrap del informe específico tampoco corrigen ese sesgo de selección.

## Detector: comparación pareada personalizada

Los tres modelos usan las mismas290 fotos, GT y cobertura conocida. `Original22` limita globalmente a Top100 antes de proyectar a4; `Init4` elimina clases del mismo PT sin ningún entrenamiento adicional; `Entrenado4` añade el ajuste local. Esto permite separar el efecto de quitar competidores del efecto de entrenar. No se añade NMS. Cajas en coordenadas originales; P/R/F1/FP a IoU0,5 y confianza estrictamente mayor que el umbral float32.

La AP siguiente es **AP101 personalizada con greedy matching y Top100**, calculada con todos los scores cacheados >0; no es mIoU de píxeles ni la métrica nativa del trainer. Por ello AP no cambia al variar el punto de confianza, aunque P/R/FP sí cambian. Las P/R/F1 de esta tabla son medias simples de las cuatro clases; FP son **cajas**, no píxeles.

| Punto | Modelo | mAP50 (%) | mAP50:95 (%) | P macro (%) | R macro (%) | F1 macro (%) | FP cajas |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Crudo >0,30 | Original22 | 37,904 | 27,811 | 55,110 | 32,623 | 36,756 | 17 |
| Crudo >0,30 | Init4 sin entrenar | 40,149 | 28,855 | 55,110 | 32,623 | 36,756 | 17 |
| Crudo >0,30 | Entrenado4 | 54,036 | 39,257 | 56,897 | 42,716 | 48,251 | 67 |
| Vector congelado | Original22 | 37,904 | 27,811 | 49,242 | 29,386 | 35,035 | 1 |
| Vector congelado | Init4 sin entrenar | 40,149 | 28,855 | 49,242 | 29,386 | 35,035 | 1 |
| Vector congelado | Entrenado4 | 54,036 | 39,257 | 70,887 | 29,198 | 36,823 | 4 |

La validación **nativa** del mejor checkpoint reporta mAP50=57,482% y mAP50:95=42,320%. Su pipeline usa Top300 e implementación Ultralytics; se conserva separadamente y no se presenta como equivalente al protocolo personalizado. El registro final de validación en paso13 no es una decimotercera época de entrenamiento.

| Punto | Modelo | Clase | AP50 (%) | AP50:95 (%) | P (%) | R (%) | F1 (%) | TP | FP | FN |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Crudo >0,30 | Original22 | person | 45,014 | 31,668 | 72,727 | 38,095 | 50,000 | 8 | 3 | 13 |
| Crudo >0,30 | Original22 | trash_can | 14,014 | 9,234 | 60,870 | 5,556 | 10,182 | 14 | 9 | 238 |
| Crudo >0,30 | Original22 | stairs | 90,182 | 68,419 | 86,842 | 86,842 | 86,842 | 33 | 5 | 5 |
| Crudo >0,30 | Original22 | door | 2,405 | 1,924 | 0,000 | 0,000 | 0,000 | 0 | 0 | 6 |
| Crudo >0,30 | Init4 sin entrenar | person | 45,721 | 31,944 | 72,727 | 38,095 | 50,000 | 8 | 3 | 13 |
| Crudo >0,30 | Init4 sin entrenar | trash_can | 14,920 | 9,638 | 60,870 | 5,556 | 10,182 | 14 | 9 | 238 |
| Crudo >0,30 | Init4 sin entrenar | stairs | 90,269 | 68,448 | 86,842 | 86,842 | 86,842 | 33 | 5 | 5 |
| Crudo >0,30 | Init4 sin entrenar | door | 9,686 | 5,389 | 0,000 | 0,000 | 0,000 | 0 | 0 | 6 |
| Crudo >0,30 | Entrenado4 | person | 50,150 | 34,093 | 75,000 | 42,857 | 54,545 | 9 | 3 | 12 |
| Crudo >0,30 | Entrenado4 | trash_can | 49,298 | 34,933 | 66,477 | 46,429 | 54,673 | 117 | 59 | 135 |
| Crudo >0,30 | Entrenado4 | stairs | 88,784 | 66,304 | 86,111 | 81,579 | 83,784 | 31 | 5 | 7 |
| Crudo >0,30 | Entrenado4 | door | 27,912 | 21,697 | 0,000 | 0,000 | 0,000 | 0 | 0 | 6 |
| Vector congelado | Original22 | person | 45,014 | 31,668 | 100,000 | 33,333 | 50,000 | 7 | 0 | 14 |
| Vector congelado | Original22 | trash_can | 14,014 | 9,234 | 0,000 | 0,000 | 0,000 | 0 | 0 | 252 |
| Vector congelado | Original22 | stairs | 90,182 | 68,419 | 96,970 | 84,211 | 90,141 | 32 | 1 | 6 |
| Vector congelado | Original22 | door | 2,405 | 1,924 | 0,000 | 0,000 | 0,000 | 0 | 0 | 6 |
| Vector congelado | Init4 sin entrenar | person | 45,721 | 31,944 | 100,000 | 33,333 | 50,000 | 7 | 0 | 14 |
| Vector congelado | Init4 sin entrenar | trash_can | 14,920 | 9,638 | 0,000 | 0,000 | 0,000 | 0 | 0 | 252 |
| Vector congelado | Init4 sin entrenar | stairs | 90,269 | 68,448 | 96,970 | 84,211 | 90,141 | 32 | 1 | 6 |
| Vector congelado | Init4 sin entrenar | door | 9,686 | 5,389 | 0,000 | 0,000 | 0,000 | 0 | 0 | 6 |
| Vector congelado | Entrenado4 | person | 50,150 | 34,093 | 100,000 | 33,333 | 50,000 | 7 | 0 | 14 |
| Vector congelado | Entrenado4 | trash_can | 49,298 | 34,933 | 90,000 | 7,143 | 13,235 | 18 | 2 | 234 |
| Vector congelado | Entrenado4 | stairs | 88,784 | 66,304 | 93,548 | 76,316 | 84,058 | 29 | 2 | 9 |
| Vector congelado | Entrenado4 | door | 27,912 | 21,697 | 0,000 | 0,000 | 0,000 | 0 | 0 | 6 |

## Umbrales y decisión práctica

El vector se eligió **solo con predicciones del entrenado4 en val**, grid0,30–0,95 con paso0,025, política `precision90`. Los baselines no eligen umbrales. El mismo vector se aplica a los tres para la comparación calibrada. Una clase sin candidato válido conserva0,30 y queda marcada como objetivo incumplido.

El criterio original de calibración exige P≥90% y TP>0. La comprobación informativa de cierre añade **TP≥10** para evitar llamar éxito a una precisión alta con escasas detecciones y, para tachos, **R≥25%**. Esta comprobación no reelige modelos o umbrales.

| Clase | Umbral | TP | FP | P (%) | R (%) | P90 de calibración | TP≥10 | Criterio útil de cierre |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| person | 0.65 | 7 | 0 | 100,000 | 33,333 | Sí | No | No cumple |
| trash_can | 0.825 | 18 | 2 | 90,000 | 7,143 | Sí | Sí | No cumple |
| stairs | 0.35 | 29 | 2 | 93,548 | 76,316 | Sí | Sí | Cumple en val |
| door | 0.3 | 0 | 0 | 0,000 | 0,000 | No | No | No cumple |

Tachos logra P=90,000% con 18TP/2FP, pero R=7,143% **no alcanza25%**. Puerta detecta 0/6 cajas a >0,30; la AP positiva de esa clase incluye scores inferiores al umbral y no resuelve esa falta de detecciones. El recall crudo de escaleras baja de 86,842% a 81,579%. Persona con alta precisión calibrada tampoco equivale a éxito amplio si TP<10. Estos resultados impiden una conclusión de mejora global y sustentan **no reemplazar el detector estable**.

## Artefactos locales y preservación

El ONNX semántico tiene salida `[1,4,80,80]`; el detector `[1,300,6]`, entrada `images=[1,3,640,640]` y salida `output0`. Ambos son FP32/opset17 y pasaron checker y paridad CPU. La paridad detector compara Top100 >0,30 y exige detecciones no vacías en el conjunto de cuatro fotos predeclaradas, sin exigir que todas detecten. Esto verifica fidelidad del exportado, no calidad de campo ni FPS de teléfono.

Latencia de red en CPU de escritorio, cuatro hilos y medición intercalada comparable: mediana **188,6 ms** para detector4 frente a **191,7 ms** para el ONNX anterior. Excluye preprocesado, decodificación y cámara; no representa FPS de teléfono.

| Artefacto funcional anterior | SHA-256 comprobado de nuevo | Sin cambios |
| --- | --- | --- |
| PT funcional original22 | `d4ed426f5fd9f6e33556ace5378e9211871a5bad8e92d0606a136d72ca567f1a` | Sí |
| ONNX funcional anterior | `4054bf1fce3b2c56c3f3600d619115353f3077f6a3b636e4cd1cb13f01f25ab1` | Sí |
| APK funcional 1.1.4 anterior | `cb721d72268e5f78c2b531d3f2f4f551cadb144f438af116817e0bc38025e57d` | Sí |

Los nuevos modelos se conservan como **artefactos locales entrenados**. No se modifican en este cierre la app estable, sus assets o GT; no se crea ni se aprueba un APK detector4. No se usó test para selección/calibración/exportación, no se realizó prueba física de teléfono y no se afirma desempeño de campus. La cobertura parcial limita cualquier interpretación de FP globales.

- [Resumen semántico](../reports/four_class_x_sigmoid_v1/summary.json) y [detalle semántico](ENTRENAMIENTO_4_CLASES_20261119.md).
- [Resumen detector](../reports/four_class_detector_m_v1/summary.json), [umbrales congelados](../reports/four_class_detector_m_v1/thresholds.json) y [cachés/procedencia SHA-256](../reports/four_class_detector_m_v1/artifact_checksums.json).
- [Exportación detector](../models/priority4_detector_m_v1/export_report.json), [ficha del modelo](../models/priority4_detector_m_v1/MODEL_CARD.md) y [licencia de fuente preservada](../models/priority4_detector_m_v1/LICENSE).
- [Prueba de preservación PT/ONNX/APK](../reports/four_class_models_20261120/source_preservation.json).
- [Decisión registrada de no sustituir la app ni crear APK detector4](../reports/four_class_models_20261120/deployment_decision.json).

Checkpoint detector: `cd73ce1620605d80aabae0ef74ac138118554089496a7c2329a37a4faed0affe`. ONNX detector: `87317ffc11e80e0960b1a25693d62e8005ed593aa7ce3316f2d992b431600207`. Checkpoint semántico: `c8bf906478ee23e462ebd88e33ccb559510013c2640921aa73c90d8f2a119b2d`. ONNX semántico: `466e0c9d6723d13ba0f9e9e17dedc8b46050ea87fb3b3254ef782b0e31ec3c1c`.
