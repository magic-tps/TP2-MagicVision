# MagicVision 1.4.0 — segmentación real de cuatro clases

Integración del 21 de noviembre de 2026. APK ARM64, Android 7/API24 o superior, paquete `com.example.mi_app.dualmode`, versión `1.4.0+10`.

## Comportamiento

- **Modelo 1:** segmentación semántica de personas, tachos, escaleras y puertas. Pinta únicamente los píxeles predichos con color translúcido y contorno fino. Las cajas siguen siendo una referencia interna para las alertas y para aceptar las regiones; no se rellenan como sustituto de una máscara.
- **Modelo 2:** conserva la detección por cajas de 22 clases.
- En Modelo 1, «Contornos de segmentación» permite mostrar u ocultar las máscaras. Nombres y porcentajes siguen teniendo controles independientes. Se omiten etiquetas que se superponen.
- La cámara conserva el fotograma completo, el encabezado compacto y los controles fuera del video. El detalle muestra el tiempo de segmentación y el tiempo total del análisis.

## Modelo y procesamiento

Se integró el segmentador existente `priority4_x_sigmoid_v1`, sin otro entrenamiento ni incorporación de datos. Fue ajustado durante **12 épocas**, seleccionando la época 4, con máscaras humanas originales verificadas de ADE20K. El entrenamiento de 100 épocas pertenece al detector que también mantiene esta APK.

El segmentador YOLO26x-Sem FP32 recibe el mismo tensor RGB de 640×640 que el detector y Depth. Devuelve cuatro mapas de logits `[1,4,80,80]`. Se reconstruyen bilinealmente antes de sigmoid, se elimina el letterbox y se aplican los umbrales congelados `[0.8,0.1,0.1,0.1]`. La máscara usa una cuadrícula sin padding de hasta 640 píxeles, alineada con el fotograma orientado y su presentación `contain` o espejo frontal.

Las máscaras conservan únicamente los píxeles de la misma clase dentro de detecciones aceptadas por los filtros actuales. Esto limita la cobertura a los objetos confirmados por ambos modelos; puede omitir objetos que el detector no acepte. Es segmentación **semántica**, por lo que personas en contacto pueden compartir una región de clase; no constituye un nuevo modelo de segmentación por instancias.

El trabajo de decodificación se ejecuta fuera del hilo de interfaz. Las sesiones se reutilizan en Modelo 1 y el segmentador se libera al pasar a Modelo 2. Los cambios de modelo, errores, OCR y la caducidad de la captura invalidan las máscaras anteriores. Un fallo de segmentación se muestra como error, sin sustituirla silenciosamente por cajas.

No se modificaron los pesos, etiquetas, políticas de confianza ni umbrales de los detectores y Depth. Las fuentes estables de `app_flutter_magicvision` permanecen preservadas; la fuente activa de esta versión está en `../magicvision_ml_improvement/staging/android_detector4_candidate/app_flutter_magicvision`.

## Verificación

- **259 pruebas Flutter aprobadas**; una integración remota TLS optativa omitida.
- **11 pruebas JVM de la aplicación Android aprobadas**.
- `flutter analyze`: sin incidencias.
- Paridad exacta entre el decodificador Dart y la referencia PyTorch sobre **273 280 píxeles** de una salida real del ONNX. Esto comprueba el formato y las coordenadas, no una mejora de precisión.
- Pruebas de transparencia, huecos reales, contornos, espejo, letterbox, etiquetas, filtrado por clase y confianza, cancelación, cambios de modelo y recuperación.
- APK compilada, firma e identidad comprobadas. Los modelos anteriores empaquetados coinciden con sus hashes de 1.3.1, y el nuevo segmentador coincide con su exportación verificada.

Las capturas `../magicvision_ml_improvement/staging/android_detector4_candidate/app_flutter_magicvision/build/semantic_review/real_model_portrait.png` y `real_model_landscape.png` muestran una fotografía pública ADE20K con salidas reales de ambos modelos y la política de confianza desplegada, renderizadas por los widgets Flutter. **No son capturas de cámara en vivo ni una evaluación independiente de precisión.**

Al cerrar esta compilación ADB no detectaba un celular conectado. **Quedan pendientes la comprobación física de esta versión, la velocidad en el teléfono y la cámara USB.** El tiempo de inferencia de escritorio no se presenta como FPS del celular. La actualización de interfaz y el segmentador no prueban por sí solos mayor exactitud; la calidad del segmentador sigue siendo la de su validación previa.

## APK e instalación

Archivo: `MagicVision_1.4.0_SEGMENTACION.apk`.

SHA256: `f49f58d14964a28b640f3ba7350642798c96b7a8f9d0221cb7bb5143c472771d`.

Conecta el celular por USB, autoriza la depuración y ejecuta desde PowerShell:

```powershell
& "C:\Users\User\Desktop\Tomas\Tesis\01_app_magicvision_final\Instalar_MagicVision_Segmentacion.ps1"
```

El instalador verifica el checksum, actualiza sin borrar los datos, confirma `1.4.0+10` y abre la aplicación. Si hay varios dispositivos, añade `-DeviceId SERIAL`. Elige **Modelo 1** para ver la segmentación.

## Reproducir y revisar

```powershell
& "C:\Users\User\Desktop\Tomas\Tesis\magicvision_ml_improvement\scripts\build_dual_android.ps1" -RunChecks
```

Las pruebas nativas de la aplicación usan `android/gradlew.bat :app:testReleaseUnitTest`. La verificación del APK entregado se reproduce con `python magicvision_ml_improvement/scripts/verify_segmentation_android_release.py` desde la raíz de Tesis.

Evidencia: `../magicvision_ml_improvement/staging/segmentation_android_20261121/release_verification.json`. Respaldo previo: `sources_before_segmentation_1.3.1.zip` en esa misma carpeta. Las APK anteriores permanecen disponibles.
