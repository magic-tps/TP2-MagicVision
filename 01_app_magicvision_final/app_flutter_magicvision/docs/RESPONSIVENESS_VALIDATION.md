# Validación de MagicVision 1.1.1

Cambios: interfaz anterior de cámara con controles superpuestos; vista de cámara en vivo durante asistencia; estimaciones de distancia de YOLO26m Depth verificadas por procedencia; avisos automáticos breves con prioridad de riesgo y escalada inmediata de proximidad; menor coste de preparación de imagen; Depth omitido sólo si no existen objetos válidos en la misma captura.

## Modelos

Los grafos ONNX no se modificaron. Sólo se usan YOLO26m Campus22 y YOLO26m Depth.

| Archivo | SHA256 |
|---|---|
| best.onnx | 4054bf1fce3b2c56c3f3600d619115353f3077f6a3b636e4cd1cb13f01f25ab1 |
| yolo26m-depth.onnx | 5f4b0db1f2770f57ed306f09c1f8f076098151239020be2692fc0045d139ebad |

La estimación métrica se habilita sólo con la procedencia y escala global verificadas. No se ha calibrado la cámara real ni medido el error contra distancias físicas conocidas.

## Rendimiento

La rutina optimizada produjo exactamente el mismo tensor para la imagen de referencia: **0 bytes distintos**. Una muestra de 20 ejecuciones Dart JIT en Windows, incluyendo decode, redujo la mediana de 40,3445 a 21,955 ms. [Datos del microbenchmark](../tools/local_inference/artifacts/preprocess_microbench.json). Esta medición corresponde a preparación en PC, no a inferencia ni latencia del S25.

La APK anterior debug registró diez capturas locales consecutivas en el S25 SM_S938U1, con mediana total 2179,204 ms, YOLO 598,188 ms y Depth 777,700 ms. Cinco no contenían detecciones y aun así ejecutaban Depth. [Muestra previa agrupada](../tools/local_inference/artifacts/phone_latency_before.json). Son escenas no controladas y una muestra breve.

Para medir la versión nueva de forma comparable se usa la misma configuración debug/local/internal y se agrupan escenas con y sin detecciones. Si el teléfono permanece bloqueado, la mejora de latencia Android no se declara medida. Las pruebas de PC no permiten asegurar un porcentaje de mejora en el teléfono.

## Comprobaciones

`flutter analyze --no-pub`: sin observaciones. Suite completa: **117 pruebas aprobadas, 1 integración HTTP opt-in omitida, 0 fallos**. Compilación debug ARM64 local/internal aprobada e instalación con `adb install -r` correcta, preservando datos. El S25 continúa bloqueado; esta instalación no confirma inferencias nuevas ni audio audible.

El registro [tests_responsiveness.log](../tools/local_inference/artifacts/tests_responsiveness.log) contiene la suite vigente. Incluye estimaciones verificadas y no verificadas, distancia menor de un metro, escalada próxima inmediata, suavizado, prioridad de avisos, serialización de capturas, cancelación, Depth omitido con validación cruzada, reutilización del tensor y layouts de 320×740, 740×320 y 1024×768 con texto ampliado.

Seis pruebas de `SpeechSession` verifican que un reemplazo espere el evento de cancelación nativo aunque `stop` y el Future anterior ya hayan terminado, que dos reemplazos concurrentes compartan un único stop y sólo hable el más reciente, que stop descarte solicitudes pendientes, que se descarte una escena caducada durante la espera y que un evento faltante no provoque audio superpuesto. Los avisos críticos y habituales comparten historial para evitar repeticiones inmediatas.

La [vista de interfaz](../tools/local_inference/artifacts/magicvision_ui_preview.png) se generó con una imagen de prueba local. No es una captura del teléfono ni valida las predicciones del escenario mostrado; el texto de distancia es ilustrativo.

La cámara en vivo no muestra cajas antiguas sobre imágenes nuevas. Las cajas se conservan para la captura estática consultada con asistencia pausada.

## APK final

Release local/internal ARM64, versión **1.1.1+3**, compilada e instalada en el S25 con `adb install -r` sin borrar datos. Archivo: [MagicVision_1.1.1_YOLO26.apk](../../MagicVision_1.1.1_YOLO26.apk), 264.014.188 bytes (251,78 MiB).

SHA256: `e3a1cd439ec530957fcdb6b1174c939e8b7138fd0bc2fd6574c5fd99ba53e2c2`.

La inspección ZIP verifica exactamente los dos modelos anteriores, sus tamaños y hashes, y ninguna entrada LFM/Cactus. [Reporte del paquete](../tools/local_inference/artifacts/continuous_validation.json). Los hashes de los archivos fuente se mantuvieron durante la compilación: [registro](../tools/local_inference/artifacts/responsiveness_source_hashes.json).

El teléfono permanecía bloqueado al instalar y lanzar la aplicación; no se atribuyen a esta release inferencias nuevas, audio confirmado ni una reducción medida de latencia Android.

## Límites

Pendientes: precisión por clase, error métrico de Depth en cada cámara, validación audible del TTS y rendimiento sostenido con temperatura, memoria y energía. No se probaron SOS ni llamadas a contactos, ni se enviaron datos a terceros durante esta actualización.
