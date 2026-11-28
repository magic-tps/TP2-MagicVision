# MagicVision Dual 1.2.0

APK: `MagicVision_1.2.0_DUAL.apk` (Android 7 o superior, ARM64; 273.902.081 bytes).
Se instala como **MagicVision Dual** con ID `com.example.mi_app.dualmode`, conservando la instalación anterior.

## Modelos y funcionamiento

- **Esencial · 4 clases**, seleccionado en el primer inicio: personas, tachos, escaleras y puertas. Usa el detector YOLO26M de cuatro salidas entrenado durante las 100 épocas completas y su mejor checkpoint.
- **Completo · 22 clases**: usa el detector original de la APK anterior, con sus pesos y política de confianza conservados.
- El selector aparece en la parte superior de la cámara. La elección se recuerda al reiniciar. Cada modo guarda sus propios filtros, umbrales personalizados y reducción de falsas alarmas; en el primer uso todas sus clases están habilitadas.
- El cambio pausa detección y voz, descarta resultados anteriores y carga el modelo solicitado. Si falla, intenta restaurar el anterior y comunica el problema. Solo hay un detector activo; Depth se comparte. OCR y controles de cámara se conservan.

La interfaz da prioridad a la cámara y a **¿Qué ves?**, **Pausar** y **Leer un texto**. Los ajustes de vista, cámara y último análisis están en **Más opciones**. Los filtros de Esencial solo muestran sus cuatro clases.

## Validación realizada

- 202 pruebas Flutter aprobadas; una integración remota optativa omitida porque esta APK usa inferencia local.
- Análisis Flutter sin incidencias y 4 pruebas JVM de Android aprobadas.
- Compilación release, firma, identidad Android y arquitectura ARM64 verificadas.
- Los SHA256 de ambos modelos, configuraciones, etiquetas y políticas dentro del APK coinciden con los archivos preparados. El detector de 22 clases conserva exactamente su ONNX original.
- Los 126 archivos de la app estable auditados y su APK 1.1.4 siguen intactos.
- No había un dispositivo conectado: **la cámara, el rendimiento, el consumo y TalkBack todavía requieren validación física**. Las capturas de revisión son fixtures de interfaz.

Los umbrales automáticos del modelo Esencial se seleccionaron maximizando F0.5 por clase en los candidatos de validación existentes: persona 0,60; tacho 0,40; escalera 0,625; puerta 0,30. F0.5 da mayor peso a precisión. Esta selección usa validación y no constituye una evaluación independiente de campus ni una garantía de detección. Ambos detectores son YOLO26M y su velocidad depende del teléfono.

## Código y recompilación

Código de esta versión:
`../magicvision_ml_improvement/staging/android_detector4_candidate/app_flutter_magicvision/`.

Desde `magicvision_ml_improvement`, ejecutar en PowerShell:

```powershell
.\scripts\build_dual_android.ps1 -RunChecks
```

El script usa el SDK local, ejecuta las pruebas y el análisis, y genera `build/app/outputs/flutter-apk/app-release.apk` dentro de esa app. Conserva la resolución de dependencias durante el build para regenerar correctamente el registro release de plugins después de las pruebas.

Procedencia: `../magicvision_ml_improvement/staging/android_detector4_candidate/dual_model_assets.json`.
Verificación final: `../magicvision_ml_improvement/staging/android_detector4_candidate/dual_release_verification.json`.
Capturas de interfaz: `../magicvision_ml_improvement/staging/android_detector4_candidate/app_flutter_magicvision/build/ui_review/`.

SHA256 del APK entregado:
`795c3cfbd417b9fdfdf8080057365286cb21b8926605bf2a628b4d55d0c07e51`.
