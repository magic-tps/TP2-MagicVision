# MagicVision 1.1.4: correcciones de inferencia y auditoría temporal

Esta versión corrige la preparación de píxeles y reduce las reservas de memoria del puente Android. **No incorpora pesos nuevos ni un segmentador semántico a la app.** La detección Campus22 y la estimación de profundidad continúan como dos grafos independientes. OCR, voz, calibración de profundidad, clases y perfiles mantienen sus contratos existentes.

## Cambios de ingeniería aceptados

- La reducción inicial de la fotografía usa geometría bilineal de medio píxel, igual que el letterbox de OpenCV, y redondea dimensiones al entero par más cercano en los empates. Antes, `image.copyResize` aplicaba otra geometría antes del letterbox correcto. En una fotografía ADE de validación, el error máximo de los canales uint8 frente a OpenCV pasó de 24 a 1 y el error medio de 1,0086 a 0,0846. Son métricas de correspondencia de píxeles, no precisión del detector.
- Se comparte el muestreador RGB entre la reducción inicial y el tensor NCHW. Cuando el tamaño ya coincide, se evita volver a interpolar.
- El worker serial de ONNX reutiliza el buffer directo de entrada de 4.915.200 bytes, inicialmente usado para warmup. Se mantienen las verificaciones de tamaño, finitud, rango, tipos, hashes y formas; ambos grafos terminan antes de reutilizarlo. Se elimina esa reserva directa nueva por fotograma. No se afirma una mejora de FPS o RAM total medida en teléfono.

## Seguimiento experimental

Se implementó una variante de asociación que utiliza dos observaciones recientes para estimar el desplazamiento. Mantiene la restricción de clase y el IoU mínimo de 0,3. Las predicciones solo ayudan a asignar un identificador a una detección actual; no dibujan cajas, no anuncian objetos ausentes y no generan distancias.

La variante permanece **desactivada por defecto** (`CampusTracker(useMotionPrediction: false)`). En MOT17-05, con detecciones DPM oficiales y GT humano, los cambios de ID bajaron de 195 a 177 a 14 FPS y de 108 a 101 a 2 FPS, pero subieron de 53 a 54 a 1 FPS. También se observó mayor duración de algunos IDs falsos. Una segunda secuencia, MOT17-09, evaluada sin retocar parámetros, mostró mejoras de identidad, pero no elimina la regresión observada en la primera.

Las cajas positivas y sus falsos positivos no cambiaron en estas pruebas de asociación. Las alertas reales de personas tampoco cambiaron: ya se agrupan por dirección y usan 20 segundos de cooldown. Un contador analítico de 7 segundos por ID se documenta por separado y no representa mensajes de voz ejecutados. No se atribuyen estas cifras a la precisión del YOLO de MagicVision ni al campus.

## Verificación

Las pruebas incluyen comparación del pipeline completo con fixtures OpenCV, RGB/letterbox, movimientos y cruces, caducidad, cambios de clase, desaparición inmediata de objetos ausentes y continuidad de las distancias. La compilación Kotlin de release pasó sin generar un APK en esta fase. Las mediciones temporales se ejecutaron en el host Windows con Dart AOT; no hay un dispositivo Android conectado para medir su latencia.

Evidencia y scripts de reproducción: `magicvision_ml_improvement/reports/integral_optimization_20261118/android_*` y `magicvision_ml_improvement/scripts/audit_android_preprocessing.py`, `audit_temporal_mot.py`.

Los originales y los avisos de licencia del proyecto se conservan. No se reemplazaron los assets de detección ni de profundidad. La publicación de un APK y sus comprobaciones finales corresponden al cierre de la optimización integral.
