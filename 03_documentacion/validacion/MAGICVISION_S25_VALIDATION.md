# MagicVision Campus22: validacion en Samsung S25 Ultra

Fecha: 2026-10-01. Este informe registra ejecuciones reales, no resultados estimados.

**Documento histórico:** la APK fue sustituida el 02/10/2026 por la versión sin LFM, con análisis automático e interfaz nueva. Consultar [la validación actual](MAGICVISION_AUTOMATIC_UI_VALIDATION.md). Los tiempos, memoria y confirmación de audio offline de este documento no se atribuyen a la nueva versión.

## 1. Resultado comprobado

Se prepararon las herramientas de compilacion, se compilo la APK debug con inferencia local y camara interna y se instalo en el Samsung conectado por USB. El smoke test nativo Android aprobo la carga del ONNX Campus22 FP32, dos inferencias y su paso por mapper/CERM sin Internet. Despues se restauro/abrio la APK normal: sus logs registran dos capturas reales completadas y el usuario confirmo escuchar el resultado offline.

Esto comprueba compatibilidad del runtime, flujo de camara a CERM y voz audible en esta prueba; no demuestra precision de las 22 clases ni seguridad para caminar.

| Verificacion | Resultado real |
|---|---|
| ADB autorizado | Dispositivo disponible, interfaz Samsung ADB |
| Telefono | Samsung SM-S938U1, Galaxy S25 Ultra |
| Sistema | Android 16, API 36 |
| ABI principal | arm64-v8a |
| Pagina de memoria observada | 4096 bytes; no se probaron paginas de 16 KiB |
| Conectividad durante el smoke test | Modo avion = 1, Wi-Fi = 0, confirmado tambien por el usuario |
| flutter analyze | No issues found |
| flutter test --reporter expanded | 87 aprobados, 1 omitido, sin fallos |
| Build debug para Flutter ARM64 | Aprobado, 766,8 segundos en la primera compilacion |
| Instalacion de APK normal | adb install -r: Success |
| Smoke test Android | 1 aprobado, sin fallos; dos inferencias reales con imagen sintetica |
| Camara interna y CERM | Dos capturas reales con status success en JSONL privado |
| Voz TTS offline | Confirmada por el usuario; no se grabo ni evaluo calidad de audio |
| Calidad del reconocimiento | No evaluada contra ground truth |
| Release / publicacion | No realizados |

El test omitido de la suite Flutter es la integracion opt-in con un servidor HTTP local que exige `LOCAL_INTEGRATION_URL`. No invalida el smoke test nativo ejecutado despues y no constituye una prueba AWS.

## 2. Herramientas instaladas

Con autorizacion expresa del usuario se descargaron herramientas oficiales y se aceptaron las licencias del SDK Android. No se descargaron modelos de inferencia.

| Herramienta | Version |
|---|---|
| Flutter | 3.35.3, revision a402d9a4376add5bc2d6b1e33e53edaae58c07f8 |
| Dart | 3.9.2 |
| Eclipse Temurin JDK | 21.0.12.1+1 |
| Android SDK platforms | 34, 35 y 36 |
| Android build-tools | 35.0.0 |
| NDK | 27.0.12077973 |
| CMake | 3.22.1 |
| ADB | 37.0.1 |
| Gradle wrapper | 8.12 |

Las herramientas son portables y estan en `.android_tools/`. No se cambio el PATH global de Windows. Android Studio no esta instalado; su aviso en `flutter doctor` no impidio el build por linea de comandos.

La descarga Java presento inicialmente un error PKIX. Se resolvio usando los certificados ROOT ya confiados por Windows en esta sesion, sin desactivar TLS ni importar certificados nuevos. La funcion desktop Windows de Flutter se desactivo para evitar exigir symlinks/modo desarrollador del PC; no se cambiaron ajustes de seguridad de Windows ni se eliminaron plataformas de la app.

Las rutas heredadas de `android/local.properties` se respaldaron y sustituyeron por rutas existentes. `flutter pub get` regenero `pubspec.lock` y los archivos de plugins, sin actualizar deliberadamente las dependencias fijadas. Se agregaron las dependencias SDK/transitivas de `integration_test`.

## 3. Cambios de codigo durante la preparacion

El analizador encontro cuatro observaciones que se corrigieron antes del build:

- Importacion redundante de `dart:typed_data` en `integration_test/local_onnx_android_test.dart`.
- Importacion redundante de `dart:typed_data` en `local_object_detection_service.dart`.
- Llaves en el guard de descarte de filas de `local_yolo_processing.dart`.
- Cast innecesario tras promocion de tipo en `VisionAnalysisService.initialize()`.

No se cambiaron pesos, umbrales, reglas CERM, providers ni el flujo AWS conservado. El respaldo de estos archivos, propiedades Android, lockfile, informes y APK debug historica esta en `../../90_respaldos/respaldo_pre_prueba_s25_20261001/`.

## 4. APK normal conservada

Ruta relativa a la raiz del proyecto:

```text
.android_tools/test_artifacts/magicvision_campus22_local_debug_arm64.apk
```

| Propiedad | Valor verificado |
|---|---|
| Paquete | com.example.mi_app |
| Variante | Debug, firma debug automatica del SDK; sin firma manual de distribucion |
| Configuracion | INFERENCE_MODE=local, CAMERA_SOURCE=internal |
| Tamano del archivo | 1.745.015.553 bytes, aproximadamente 1,625 GiB |
| SHA256 | f600e6dcf5fe0d069cf369b0c0f9245b01194c6f2cf8fb8f6f5ee3d5031017b9 |
| ONNX dentro de la APK | 81.731.115 bytes; SHA256 coincide con el artefacto validado |
| Configuracion dentro de la APK | Campus22, 22 clases y hash del checkpoint del 24/09 |

El tamano elevado se debe principalmente al VLM complementario ya empaquetado, con aproximadamente 2,1 GB de assets sin comprimir; no se elimino funcionalidad para reducir la APK. El build Flutter selecciona ARM64, pero el AAR de ONNX Runtime tambien aporta bibliotecas de armeabi-v7a y x86_64 al ZIP. No se afirma que el paquete contenga exclusivamente una ABI.

La APK normal se guardo antes de ejecutar `flutter test integration_test/...`: ese comando genera otra APK de prueba y puede reemplazar `build/app/outputs/flutter-apk/app-debug.apk`. Para abrir la aplicacion normal hay que reinstalar el archivo conservado, no asumir que la salida de build sigue siendo la APK normal.

Antes de esta instalacion el paquete no existia en el telefono. No se desinstalaron otras aplicaciones ni se borro almacenamiento del usuario. Las reinstalaciones usan `-r`.

## 5. Prueba nativa Android realmente ejecutada

Desde la carpeta de la app:

```powershell
. '..\..\.android_tools\use_build_tools.ps1'
flutter test integration_test/local_onnx_android_test.dart -d <DEVICE_ID> --dart-define=INFERENCE_MODE=local --dart-define=CAMERA_SOURCE=internal --no-pub --reporter expanded
```

Salida relevante:

```text
Running Gradle task 'assembleDebug'... 39,2s
Installing build\app\outputs\flutter-apk\app-debug.apk... 54,1s
00:00 +0: real Android Campus22 ONNX session runs offline and reuses model
00:02 +1: (tearDownAll)
00:02 +1: All tests passed!
```

La duracion mostrada por el runner NO es la latencia de una inferencia. El test no imprime las mediciones por fase y no se deducen FPS de esa salida.

El test valida:

1. Configuracion y lista ordenada de las 22 etiquetas.
2. Inicializacion del puente real Kotlin/ONNX Runtime y warmup; dos llamadas a readiness sobre el mismo servicio.
3. Dos inferencias CPU con un JPEG sintetico vacio de 640x360.
4. IDs/nombres validos para cualquier deteccion, dimensiones y hash de procedencia.
5. Provider CPUExecutionProvider y tiempo nativo no negativo.
6. Conversion a detecciones CERM y AnalysisResult con texto no vacio y fuente `local_onnx`.
7. Liberacion del detector al finalizar.

Una imagen vacia no exige detectar ninguna de las 22 clases. El texto CERM no vacio puede ser la respuesta de lista vacia. La prueba no ejecuta la pantalla normal, captura de camara, STT ni audio TTS, ni monitorea trafico de otras apps del sistema.

## 6. Integridad y privacidad

Checkpoint original activo:

```text
magicvision_ml_improvement/training/runs/campus22_yolo26m_20260924T095615105578Z/weights/best.pt
SHA256 d4ed426f5fd9f6e33556ace5378e9211871a5bad8e92d0606a136d72ca567f1a
```

ONNX activo, incluido tambien en la APK:

```text
01_app_magicvision_final/app_flutter_magicvision/assets/models/best.onnx
SHA256 4054bf1fce3b2c56c3f3600d619115353f3077f6a3b636e4cd1cb13f01f25ab1
```

Los hashes y clases se verificaron contra los archivos originales y contra el contenido descomprimido de la APK. No se uso AWS, Firebase, Hugging Face ni APIs de inferencia externas. No se extrajeron capturas reales del telefono para esta validacion. Los logs tecnicos se pueden revisar por ADB sin exportar JPEG ni datos de contactos/GPS.

## 7. Reproduccion

Desde la raiz:

```powershell
. '.\.android_tools\use_build_tools.ps1'
Set-Location '.\01_app_magicvision_final\app_flutter_magicvision'
flutter pub get
flutter analyze
flutter test --reporter expanded
flutter build apk --debug --target-platform android-arm64 --dart-define=INFERENCE_MODE=local --dart-define=CAMERA_SOURCE=internal --no-pub
```

Para restaurar y abrir la APK normal, desde la raiz:

```powershell
. '.\.android_tools\use_build_tools.ps1'
adb -s <DEVICE_ID> install -r '.\.android_tools\test_artifacts\magicvision_campus22_local_debug_arm64.apk'
adb -s <DEVICE_ID> shell am start -n com.example.mi_app/.MainActivity
```

Desbloquear el telefono, aceptar los permisos necesarios, mantener modo avion y Wi-Fi apagado, apuntar a un objeto y pulsar **Que ves**. Revisar las mediciones de la captura en el JSONL privado de la app. La prueba USB/Arducam requiere otro build con `CAMERA_SOURCE=usb` y la camara conectada.

## 8. Capturas reales y observaciones iniciales

Se consultaron solo campos tecnicos del JSONL privado por `run-as`, sin exportar imagenes. Los registros usan `internal_camera`, `local`, `onnxruntime`, `CPUExecutionProvider` y el hash del checkpoint Campus22 correcto. `network_latency_ms` y `cloud_inference_ms` son null en el flujo local.

| Campo | Captura 1 | Captura 2 |
|---|---:|---:|
| Timestamp UTC del log | 2026-10-01T23:16:06.696988Z | 2026-10-01T23:16:17.686977Z |
| capture_ms | 630,237 | 514,298 |
| preprocess_ms | 808,091 | 513,133 |
| inference_ms | 763,068281 | 717,291510 |
| postprocess_ms | 12,810 | 7,956 |
| cerm_ms | 7,653 | 4,403 |
| total_ms | 2522,615 | 1962,535 |
| Detecciones | 3 | 2 |
| IDs/etiquetas informados | person | person |
| Riesgo CERM | medio | medio |
| Status | success | success |

La etiqueta `person` es la prediccion registrada, no una confirmacion de acierto sobre la escena. Sin revisar/anotar la imagen no se afirma si cada caja corresponde a una persona real. El usuario confirmo que probo la app y escucho el resultado ante la solicitud de probar camara y voz manteniendo modo avion y Wi-Fi apagado. Los ajustes de conectividad se comprobaron de nuevo despues.

Entre ambas capturas hay un evento `cancelled` a las 23:16:13.841051Z, de 1754,415 ms. No se infiere su causa ni se considera una validacion exhaustiva de cancelacion/desconexion.

Una observacion posterior de `dumpsys meminfo com.example.mi_app` dio TOTAL PSS = 2.028.998 KiB (aproximadamente 1981,4 MiB), TOTAL RSS = 2.136.848 KiB y SWAP PSS = 92 KiB. Corresponde al proceso completo, incluyendo Flutter, camara, ONNX y servicios/VLM existentes, no a YOLO aislado ni al pico de RAM. No permite atribuir el consumo a un componente sin perfilarlo.

En esa consulta la bateria indicaba 31 %, temperatura 351 decimas de grado (35,1 C) y alimentacion USB activa. Es la temperatura de bateria reportada por Android, no la del SoC. La carga por USB y la falta de un protocolo repetido impiden estimar consumo energetico o calentamiento causado por YOLO.

Son dos observaciones de una APK debug bajo demanda, no un benchmark controlado ni mediciones de FPS. Las fases tampoco son sumandos disjuntos del total; este incluye scheduling, canales y persistencia del flujo existente.

## 9. Pendientes reales

- Ampliar escenas de camara interna; probar USB/Arducam, STT offline y cancelacion/desconexion de forma sistematica. La camara interna, CERM y TTS ya tienen evidencia inicial.
- Calidad por clase con objetos reales y anotaciones, especialmente bus, ramp y fire_extinguisher.
- Paridad del JPEG/interpolacion Dart contra el preprocesamiento de referencia Ultralytics/OpenCV; los tests de geometria no demuestran identidad bit a bit de los codecs.
- Latencias repetidas con condiciones controladas, RAM/CPU, temperatura, bateria y estabilidad sostenida. Las dos capturas y la observacion de memoria/bateria no sustituyen ese benchmark.
- Regresion fisica de OCR, contactos, SOS, ubicacion, historial y cancelacion. Algunas funciones externas requieren red o servicio celular por su propia naturaleza.
- Compatibilidad en dispositivos con paginas de 16 KiB, otros Android y cache antigua de modelos.
- Evaluacion de release y firma de distribucion, solo tras la validacion correspondiente; no se publico nada.

Informes complementarios: [inferencia local](MAGICVISION_LOCAL_INFERENCE_REPORT.md), [informe total](INFORME_TOTAL_PROYECTO_MAGICVISION.md), [equivalencia PC](01_app_magicvision_final/app_flutter_magicvision/PYTORCH_VS_ONNX_VALIDATION.md), [herramientas](.android_tools/README.md).
