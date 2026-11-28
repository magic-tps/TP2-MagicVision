# MagicVision 1.1.4: corrección del preprocesado

El redimensionado previo a la inferencia utilizaba un muestreo distinto de OpenCV y un redondeo diferente para dimensiones con fracción 0,5. El tensor final parecía correcto, pero ya recibía píxeles desplazados por ese primer paso.

La preparación de imagen y el letterbox comparten ahora el mismo redimensionado RGB bilineal de medio píxel, con redondeo al entero par para dimensiones. Las referencias independientes OpenCV incluyen una foto ADE original y patrones de prueba. En la foto, el error máximo frente al tensor OpenCV bajó de 24/255 a 1/255; el error medio pasó de 1,0086/255 a 0,0846/255. Las diferencias residuales de un nivel uint8 proceden del redondeo del interpolador.

Android reutiliza el buffer directo de entrada de 4.915.200 bytes en el trabajador de inferencia serial. No se afirma una ganancia de FPS ni ahorro equivalente de memoria residente: se evita volver a reservar ese buffer en cada fotograma.

No cambian los pesos del detector de 22 clases, el estimador de profundidad, OCR ni los contratos de voz. El segmentador semántico ADE150 continúa como experimento separado y no se incorpora a este APK.

Se implementó una variante experimental de asociación de objetos con movimiento observado, pero `CampusTracker.useMotionPrediction` permanece en `false` por defecto. Las comparaciones de secuencias MOT17 utilizan detecciones públicas DPM y anotaciones humanas de cajas/identidades; no son medidas de precisión de YOLO ni validación del campus. La variante dio resultados mixtos y no se promueve como mejora temporal global.

La evidencia y las referencias están en `magicvision_ml_improvement/reports/integral_optimization_20261118/`. Las pruebas se ejecutan en el host y se comprueba la compilación Kotlin y del APK. No hay un teléfono conectado por ADB: no se presentan mediciones físicas Android ni una validación de movilidad.
