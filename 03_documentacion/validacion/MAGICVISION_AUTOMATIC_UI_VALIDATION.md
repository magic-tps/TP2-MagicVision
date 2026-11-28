# MagicVision: asistencia automatica e interfaz corregida

Fecha: 02/10/2026, America/Lima. Los registros del telefono usan UTC y aparecen como 03/10/2026.

## Resultado

La APK debug corregida esta compilada e instalada en el Samsung Galaxy S25 Ultra. La app inicia el analisis local automaticamente al preparar la camara, sin pulsar "Que ves". Los registros reales muestran capturas consecutivas con YOLO26m Campus22, Depth y CERM.

LFM y Cactus no estan en el codigo activo, dependencias ni paquete. No se reemplazo el detector por otro modelo: siguen las 22 clases del ultimo checkpoint Campus22.

Esta entrega corrige automatizacion e interfaz, no certifica precision del reconocimiento ni seguridad para caminar. La voz audible de esta APK y la reanudacion tras desbloquear siguen pendientes de confirmacion del usuario; la confirmacion de audio del 1 de octubre corresponde a la APK anterior.

## Cambios

- Inicio automatico en modo local; AWS sigue siendo una seleccion explicita y no se activa automaticamente.
- Camara interna predeterminada; la fuente USB sigue disponible mediante CAMERA_SOURCE=usb.
- Una captura y una inferencia en curso. El intervalo nominal es 1000 ms, pero se espera al procesamiento: no se encolan capturas ni se prometen 30 FPS.
- La narracion automatica no espera al TTS para comenzar la siguiente captura. Se evita solapar voces y consumir el cooldown de alertas mientras la voz esta ocupada.
- Se anuncian cambios del entorno; una escena estable se repite cada 12 segundos, salvo alertas priorizadas.
- La inicializacion de voz y microfono es independiente del inicio de camara y detector.
- "Que ves" sigue siendo una consulta opcional. Espera tambien la aplicacion del resultado en la UI, no solo el fin del servicio de inferencia.
- OCR y consultas manuales suspenden temporalmente la captura automatica, sin contarlas como errores.
- Contactos e historial pausan el bucle durante el dialogo y conservan la opcion de asistencia al cerrarlo.
- Segundo plano detiene capturas y voz; al volver se intenta reanudar si la asistencia permanece habilitada.
- Tres fallos consecutivos detienen el bucle y muestran un estado recuperable.
- Cada resultado visible conserva su propia imagen, detecciones y timestamp. Las cajas no se colocan sobre otra imagen.
- Caducidad de UI y narracion: cinco segundos desde la captura, no desde que termina la inferencia. El siguiente analisis no cancela la caducidad del resultado anterior.
- Cancelacion, desconexion, cambio de modo o caducidad limpian resultado y cajas.
- Se retiro el mensaje "Ruta despejada". No detectar objetos no confirma un camino libre.
- Las capturas automaticas no llenan el historial de comandos. No se guardan fotografias por defecto; los metadatos experimentales tienen retencion limitada.

## Interfaz

Se sustituyo la superposicion extensa sobre la camara por una pantalla con zonas separadas: cabecera MagicVision, estado, imagen, resultado y controles inferiores.

Los controles principales son "Que ves", "Pausar/Reanudar" y "Leer un texto". SOS permanece visible; contactos, historial, ubicacion, hora, fecha, ayuda y estado del modelo estan en el menu. Se conservan los flujos existentes.

Se muestran la hora de la captura, duracion YOLO, riesgo CERM, descripcion y recomendacion solo para el resultado vigente. Las etiquetas de objetos se traducen al espanol. No se muestra una confianza global inventada ni el identificador interno local_onnx como control de usuario.

Se verificaron disposiciones de 320x740, 740x320 y 1024x768 con escala de texto 2, camara disponible y desconectada; tambien controles a 320x740 con escala 1,6.

[Vista generada de la interfaz](01_app_magicvision_final/app_flutter_magicvision/tools/local_inference/artifacts/magicvision_ui_preview.png): utiliza una imagen local de prueba, no una foto extraida del telefono. Su texto y tiempo mostrado son datos de prueba.

## Modelos conservados

Detector: YOLO26m Campus22 FP32, 22 clases del checkpoint campus22_yolo26m_20260924T095615105578Z.

SHA256 best.pt original, sin cambios:

```text
d4ed426f5fd9f6e33556ace5378e9211871a5bad8e92d0606a136d72ca567f1a
```

SHA256 best.onnx activo, sin cambios:

```text
4054bf1fce3b2c56c3f3600d619115353f3077f6a3b636e4cd1cb13f01f25ab1
```

Clases ordenadas:

```text
person, car, motorcycle, bus, bicycle, stairs, pothole, pole,
traffic_sign, obstacle, trash_can, ramp, curb_step, door, glass_door,
chair, table_desk, backpack, construction_barrier, handrail, cone,
fire_extinguisher
```

El proyecto incorpora tambien YOLO26m Depth local FP32, de 88.385.057 bytes, que se conservo al trabajar sobre el estado actual del proyecto. Ambos modelos reciben el mismo tensor de captura. Depth no es LFM ni un modelo de lenguaje. Su hash ONNX es 5f4b0db1f2770f57ed306f09c1f8f076098151239020be2692fc0045d139ebad.

**No existe calibracion validada de la camara:** depth_calibrated=false y distance_m=null. La salida cruda no se anuncia como metros ni se toma como distancia exacta.

Los assets historicos LFM en disco y respaldos no se usan ni se empaquetan. No se eliminaron checkpoints originales ni datos del usuario.

## Verificacion

| Verificacion | Evidencia de esta version |
|---|---|
| flutter analyze | No issues found |
| Suite Flutter completa | 96 aprobados, 1 omitido, 0 fallos |
| Test omitido | Integracion HTTP opt-in; requiere iniciar backend real |
| Casos nuevos | Serializacion, repeticion sin clicks, voz ocupada, fallos recuperables y seis layouts con texto grande |
| Build debug local/internal | Correcto, Flutter ARM64 |
| Instalacion | adb install -r: Success, sin borrar datos |
| Contenido ZIP | 0 entradas LFM/Cactus/mobilevlm |
| Detector empaquetado | best.onnx, config y etiquetas Campus22 correctos |
| Inferencias reales consecutivas | Confirmadas en JSONL privado, sin pulsar el boton de consulta |
| Segundo plano / bloqueo | Se detuvo el analisis; registro cancelled y telefono Dozing |
| Pausa/reanudacion fisica | No concluyente: el telefono se bloqueo durante la prueba de botones |
| TTS audible de esta APK | Pendiente de confirmacion del usuario |
| Nueva prueba sin Internet | No realizada: airplane_mode_on=0, wifi_on=1 |

Muestra real de diez capturas consecutivas, 02/10/2026 19:03:31 a 19:03:51 hora Lima: todas status=success e inference_mode=local. YOLO entre 566,211 y 672,507 ms; Depth entre 704,918 y 851,939 ms; flujo completo entre 2037,366 y 2384,865 ms. Son observaciones de una muestra corta, no un benchmark ni FPS de la camara. Incluyen resultados sin detecciones y predicciones de objetos; no se compararon con anotaciones reales.

La muestra se tomo con el candidato inicial de esta version, SHA256 a0b71def6d7125281278189cc2583285934f31d0247b5da99c6c1443af251807, conservado en .android_tools/test_artifacts/magicvision_campus22_auto_initial_debug_arm64.apk. Despues se endurecio el manejo de errores de voz/dialogos y se cambio el tooltip a "Detener voz"; se repitieron analyze, 96 tests y build, y se instalo la APK final indicada abajo. No se cambiaron modelos ni el bucle de inferencia. El telefono bloqueado impidio repetir toda la prueba interactiva del candidato final.

La inferencia local no requiere enviar fotos a un servidor. En esta comprobacion se leyeron metadatos y semantica de controles por ADB; no se extrajeron fotos, contactos, GPS ni audio del telefono.

Logs de PC:

- [Tests Flutter](01_app_magicvision_final/app_flutter_magicvision/tools/local_inference/artifacts/automatic_ui_flutter_tests.log).
- [Compilacion](01_app_magicvision_final/app_flutter_magicvision/tools/local_inference/artifacts/automatic_ui_build.log).
- [Analizador](01_app_magicvision_final/app_flutter_magicvision/tools/local_inference/artifacts/automatic_ui_analyze.log).

## APK

Ruta: .android_tools/test_artifacts/magicvision_campus22_auto_debug_arm64.apk

Tamano: 348.371.641 bytes, aproximadamente 332,23 MiB. APK anterior: 1.745.015.553 bytes. La reduccion observada es de aproximadamente 80%; no equivale a una medicion de RAM.

SHA256:

```text
42bb1683d2f22f92d5862fb172beec2986e45e1586cca70fd0c721668c3ced89
```

Es una APK debug para prueba local, no una publicacion ni una entrega release validada.

## Reproducir

Desde la carpeta de la app:

```powershell
. '../../.android_tools/use_build_tools.ps1'
flutter pub get
flutter analyze
flutter test --timeout 30s --reporter expanded
flutter build apk --debug --target-platform android-arm64 --dart-define=INFERENCE_MODE=local --dart-define=CAMERA_SOURCE=internal --no-pub
```

Respaldo previo: `../../90_respaldos/respaldo_pre_auto_ui_20261002/`. Tambien se conservo un estado intermedio antes de integrar cambios concurrentes existentes.

## Pendiente

Confirmar audio y reanudacion en el telefono desbloqueado; probar OCR, contactos, SOS y USB fisicamente; evaluar calidad por clase con ground truth; calibrar Depth; medir memoria, energia, temperatura y estabilidad sostenida con protocolo. Las pruebas del 1 de octubre se conservan como evidencia historica y no se atribuyen a esta APK.
