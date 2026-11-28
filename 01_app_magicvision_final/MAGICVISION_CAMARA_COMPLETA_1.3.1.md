# MagicVision 1.3.1

Corrección de la pantalla de cámara del 21 de noviembre de 2026.

## Resultado

- Encabezado compacto en una sola barra.
- Cámara en un área propia, sin tarjetas, botones, degradados ni marcas encima del video.
- Franja inferior con una línea de descripción, Describir, Leer texto y pausa/reanudación.
- El detalle completo y los controles de voz se abren de forma explícita con el botón de expansión.
- Con texto grande, Describir ocupa una fila completa y Leer texto comparte otra con pausa para que las palabras no se partan.
- En horizontal, los controles quedan en un lateral, fuera de la cámara.

La vista usa `BoxFit.contain`: conserva la proporción y muestra todos los bordes del fotograma. Pueden aparecer franjas negras según la proporción de la cámara. Las cajas usan el mismo ajuste, de modo que conservan su alineación con la imagen.

En la prueba de 412×915, el área de cámara mide 412×749, equivalente al **81,86% de la altura**. Cabecera y controles no se superponen a esa área. Esta medida corresponde al layout de prueba, no a una medición del teléfono.

## Alcance

Se cambiaron `lib/ui/vision_workspace.dart`, la presentación de los tres `buildPreview` de cámara y el ajuste del overlay en `LiveDetectionPreview` de `lib/main.dart`. Las capturas, controladores, rotación, inferencia, OCR, voz, profundidad, seguimiento, modelos, etiquetas, umbrales y preferencias permanecen sin cambios.

La verificación compara 64 archivos protegidos byte a byte. En los otros tres archivos de cámara, comprueba que todo el código fuera de `buildPreview` sigue idéntico. En `main.dart` el único cambio respecto de 1.3.0 es el ajuste visual del overlay a `contain`. La función de geometría de cajas no cambió.

El APK 1.3.0 y un ZIP de sus fuentes se conservaron. Evidencia:
`../magicvision_ml_improvement/staging/camera_workspace_20261121/before.json` y `release_verification.json`.

## Pruebas

- 237 pruebas Flutter aprobadas; una integración remota TLS optativa omitida.
- Análisis Flutter sin incidencias.
- 4 pruebas JVM de Android aprobadas.
- Pruebas de fotograma completo en cámara persistente a 0°/90° y USB, alineación del overlay y conservación del montaje del preview.
- Pruebas de no superposición, texto ampliado, pantallas estrechas, horizontal, recortes del sistema y estabilidad del área de cámara al cambiar descripciones.
- APK release ARM64, identidad Android y firma comprobados.

Las capturas están en `../magicvision_ml_improvement/staging/android_detector4_candidate/app_flutter_magicvision/build/ui_review/clear_camera/`. Son widgets Flutter renderizados con una foto pública ADE y texto de ejemplo; no prueban cámara en vivo ni exactitud del modelo. `layout_metrics.json` conserva las medidas.

Al compilar no había un dispositivo ADB conectado. En una comprobación posterior del 21 de noviembre de 2026 se detectó el teléfono Samsung SM_S938U1 con la versión 1.3.0+8 aún instalada. Se actualizó correctamente a 1.3.1+9 y se abrió la aplicación. Las capturas reales del teléfono confirman el encabezado compacto, el panel inferior fuera del video y la cámara interna mostrando una escena real. Esta comprobación visual no constituye una evaluación de precisión del detector ni una validación de la cámara USB.

Evidencia del teléfono: `../magicvision_ml_improvement/staging/camera_workspace_20261121/device_review/installed_1.3.1_ready.png`. La actualización utilizó el mismo APK verificado; no fue necesario recompilar.

## APK

`MagicVision_1.3.1_CAMARA_COMPLETA.apk`, versión `1.3.1+9`, Android API24 o superior, ARM64.
Conserva el identificador `com.example.mi_app.dualmode` y la firma del proyecto para actualizar la versión anterior.

SHA256: `709e1504a13d7f239f593c643a9b5405a2ae5ba9c5acb478d3c15ab27b27bcae`.

## Instalar desde PowerShell

Con el teléfono autorizado y conectado:

```powershell
$adbMagicVision = "C:\Users\User\Desktop\Tomas\Tesis\.android_tools\sdk\platform-tools\adb.exe"
& $adbMagicVision -s R3CY90SRW1Z install -r "C:\Users\User\Desktop\Tomas\Tesis\01_app_magicvision_final\MagicVision_1.3.1_CAMARA_COMPLETA.apk"
if ($LASTEXITCODE -eq 0) {
    & $adbMagicVision -s R3CY90SRW1Z shell am start -n "com.example.mi_app.dualmode/com.example.mi_app.MainActivity"
}
```
