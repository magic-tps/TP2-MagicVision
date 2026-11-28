# Diagnóstico de objetos omitidos en MagicVision

> Estado actual: [informe completo de la app y dataset de 22 categorías](MAGICVISION_INFORME_COMPLETO_APP.md). Se excluyeron cables, pisos mojados y ascensores del próximo entrenamiento YOLO26m. El diagnóstico siguiente corresponde a la versión inicial; descargar datos no equivale a haber entrenado o mejorado el detector.

> Diagnóstico inicial, previo a las modificaciones. Las evaluaciones nuevas, correcciones y pendientes están en [MAGICVISION_MEJORA_MODELO_REPORTE.md](MAGICVISION_MEJORA_MODELO_REPORTE.md). Los apartados siguientes conservan la evidencia de la versión anterior.

Fecha: 20/09/2026. Problema reportado: la app con cámara interna de un Samsung S25 Ultra omite personas, escaleras y tachos de basura.

La revisión identifica carencias del dataset y posibles pérdidas en el procesamiento y en la descripción. No se ha inspeccionado la APK instalada, capturado imágenes del teléfono ni ejecutado una evaluación nueva del modelo. Los hallazgos del código corresponden a esta carpeta de trabajo y deben contrastarse con la versión instalada.

## Hallazgos comprobados

### 1. Escaleras: muy pocos ejemplos de entrenamiento

Conteo directo de los archivos de etiquetas del dataset final:

| Clase | Anotaciones train | Imágenes train con la clase | Anotaciones val | Anotaciones test |
| --- | ---: | ---: | ---: | ---: |
| Persona | 7471 | 1881 | 2114 | 1192 |
| Escalera | 20 | 16 | 10 | 8 |
| Obstáculo genérico | 400 | 243 | 59 | 53 |
| Poste | 39 | 24 | 14 | 7 |

El conteo completo está en [MAGICVISION_DISTRIBUCION_DATASET.csv](MAGICVISION_DISTRIBUCION_DATASET.csv). Una anotación es una caja; una imagen puede tener varias cajas.

La falta de diversidad de escaleras es una hipótesis fuerte para explicar fallos en el campus. La matriz normalizada guardada muestra 0.80 en la diagonal de escaleras, pero la validación contiene solo diez anotaciones de esa clase: ese valor no establece fiabilidad en otros edificios o cámaras.

### 2. Tachos: no hay una clase específica

Las diez clases configuradas no incluyen `trash_bin`. La preparación de COCO convierte bancas e hidrantes a `obstacle`; el filtro de otras fuentes también agrupa cercas, barreras y otros elementos como obstáculos. No hay evidencia aquí de una categoría anotada específicamente para tachos. La mera presencia de `obstacle` no garantiza que el modelo generalice a cualquier objeto que obstruya el paso.

Si se necesita decir «tacho de basura», hay que añadir una clase con ejemplos etiquetados y actualizar el modelo, etiquetas, contrato y consumo en la app. Si solo se necesita advertir «obstáculo», puede mantenerse la clase existente y ampliarla con tachos y un criterio consistente de anotación.

### 3. Ya hay omisiones en la evaluación guardada

La fila de la época 50 registra precision 0.68426, recall 0.55655, mAP50 0.58750 y mAP50-95 0.35306. El recall reportado es un agregado del evaluador, no la tasa exacta de detección de personas en el campus. No debe describirse como «68 % de exactitud».

La matriz de confusión guardada muestra omisiones en todas las clases. Es una evidencia del experimento guardado, no una medición de la APK actual. Su punto de operación puede diferir del usado para reportar precision/recall.

El historial termina en la época 75; el mejor mAP50-95 registrado está en la 50. Entrenar más épocas con los mismos ejemplos no tiene una mejora demostrada en ese historial.

### 4. La imagen que usa el detector está reducida

En la configuración actual, la app conserva la proporción y reduce la imagen a un máximo de 640 × 640, con JPEG de calidad 80; el servidor usa `imgsz=640`. Una imagen vertical 1080 × 1920, por ejemplo, se enviaría como 360 × 640. Las capacidades nominales de la cámara no equivalen a la resolución que recibe YOLO.

Esto puede perjudicar objetos pequeños, aunque falta comparar capturas reales para atribuirle los fallos. La fuente interna existente usa `ResolutionPreset.high` y selecciona la primera cámara trasera expuesta por el plugin; no verifica aquí qué lente concreta del teléfono corresponde a esa selección.

### 5. Detectar un objeto y mencionarlo son pasos distintos

La configuración local de inferencia consultada usa confianza mínima 0.30. CERM recibe las detecciones, pero sus plantillas no enumeran siempre todos los objetos. Una persona que no cumple la regla de cercanía puede coexistir con la frase de riesgo bajo «El camino parece libre».

El resumen para el generador visual aplica filtros adicionales: persona ≥ 0.65, hueco ≥ 0.30 y las otras clases configuradas ≥ 0.55. Una persona con confianza 0.50 puede estar detectada y ser omitida del resumen del generador. Se limita además el resumen a tres tipos de objetos, y las detecciones vencen a los dos segundos. El VLM captura otra imagen: no está garantizado que corresponda exactamente al fotograma de YOLO.

Si hay una caja o un registro de persona pero no se anuncia, el problema debe tratarse en filtros/redacción; reentrenar no es la única explicación.

### 6. Hay una diferencia de versión por aclarar

`main.dart` instancia `UsbCameraSource()` en esta entrega. El usuario está usando cámara interna. Existe una clase `InternalCameraSource`, pero ese archivo principal no la selecciona. Es necesario identificar la APK y el checkpoint que realmente ejecuta antes de atribuirle la configuración de este repositorio o preparar una corrección.

## Secuencia de solución propuesta

1. **Identificar la versión en uso.** APK, fecha/versión, cámara seleccionada y modelo local o endpoint real. Comparar el identificador/hash del modelo con `best.pt` del experimento. No asumir que la entrega AWS es la APK probada.
2. **Obtener un lote diagnóstico del campus.** Empezar, como prueba práctica y no como validación definitiva, con 30–50 imágenes variadas del teléfono: personas cercanas/lejanas y parcialmente tapadas, diferentes escaleras vistas desde arriba y abajo, tachos y escenas sin esos objetos. Anotar manualmente los objetos relevantes. Guardar el fotograma original y el JPEG exacto que llega al detector.
3. **Separar las etapas.** Registrar detecciones crudas (clase, confianza, bbox), resultado CERM, resumen/prompt VLM y mensaje final de cada caso. Clasificar el fallo como objeto no detectado, filtrado, detectado pero no mencionado, clase no cubierta o descripción incorrecta.
4. **Medir los umbrales sobre el mismo lote.** Comparar, por ejemplo, 0.15, 0.20, 0.25 y 0.30 como candidatos diagnósticos, incluyendo los filtros del resumen. Para evaluar valores inferiores a 0.30 hay que ejecutar el detector con ese mínimo inferior; las cajas ya descartadas por el servidor no se recuperan cambiando solo Flutter. Registrar omisiones y falsas alarmas por clase. No adoptar un umbral únicamente porque produce más cajas.
5. **Comparar resolución sin confundir variables.** Primero comparar original y versión comprimida con el mismo modelo/configuración; después evaluar tamaños de inferencia mayores, por ejemplo 960, en una prueba local compatible. Medir también latencia. La API actual limita entradas a ancho 1280 y alto 720, por lo que no basta con cambiar un valor del servidor para aceptar capturas verticales mayores.
6. **Ampliar y revisar el dataset.** Priorizar variedad de escaleras y ejemplos reales de personas del campus. Añadir tachos según la decisión de clase y revisar qué significa `obstacle`. Revisar cajas, etiquetas faltantes y escenas negativas. No basta con duplicar las dieciséis imágenes de escaleras existentes.
7. **Separar por sesión/lugar antes de entrenar.** Evitar distribuir fotogramas casi iguales del mismo recorrido entre entrenamiento y prueba. El script de división existente baraja imágenes individuales; no realiza separación por recorrido. Reservar sesiones para validación de umbrales y otras para la prueba final.
8. **Comparar el modelo nuevo con el actual.** Evaluar en las mismas imágenes reservadas: recall por clase, precision, falsos positivos por imagen, omisiones de peligros y latencia. Solo sustituir el checkpoint cuando haya evidencia de mejora y estén actualizadas las clases/consumidores correspondientes.

No se han cambiado umbrales ni iniciado un entrenamiento: faltan las imágenes del problema y la identificación de la APK para medir una corrección, y no hay base para prometer un porcentaje de mejora.

## Fuentes

- Etiquetas: `01_app_magicvision_final/app_flutter_magicvision/ml/datasets/dataset_final_magicvision/labels/{train,val,test}`.
- Métricas: `02_paper_metricas_modelo_final/datos/metricas_epoch50_exactas.csv` y `results_modelo_final_yolo26m_80e_640_b8.csv`.
- Curvas: `02_paper_metricas_modelo_final/figuras/03_matriz_confusion_normalizada.png` y `05_curva_f1_confianza.png` (F1 agregado máximo aproximado 0.60 con confianza 0.273; no es un umbral óptimo demostrado para el campus).
- Código: `lib/main.dart`, `lib/core/config/inference_image_config.dart`, `lib/core/services/inference_image_processor.dart`, `lib/core/services/risk_assessment_service.dart`, `lib/camera/internal_camera_source.dart`, `ml/scripts/download_coco.py`, `ml/scripts/filter_yolo_classes.py`, `ml/scripts/split_dataset.py`.
- La documentación oficial explica cómo evaluar en imágenes nuevas representativas y comparar errores antes de reentrenar: [Ultralytics: pruebas del modelo](https://docs.ultralytics.com/guides/model-testing/).
- Subir el umbral suele aumentar la precisión a costa de perder detecciones; bajar el umbral requiere medir falsas alarmas: [Ultralytics: confianza](https://www.ultralytics.com/glossary/confidence).
- Los agregados de precision/recall y la matriz de confusión pueden usar puntos de operación distintos: [Ultralytics: validación](https://docs.ultralytics.com/modes/val/).
