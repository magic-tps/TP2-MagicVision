# MagicVision 1.3.0

Rediseño implementado en Flutter el 21 de noviembre de 2026 siguiendo la referencia visual proporcionada.

## Entrega

- APK: `MagicVision_1.3.0_PREMIUM.apk`.
- Versión: `1.3.0+8`; Android API24 o superior, ARM64.
- Nombre visible: **MagicVision**.
- Identificador: `com.example.mi_app.dualmode`, conservado respecto de MagicVision Dual 1.2.0.
- Tamaño: 274.033.569 bytes, aproximadamente 274,03 MB decimales.
- SHA256: `7b370615d4ca841ca5f2555d9f9da05782fe5cc3799605c142625d74798734dc`.
- Compilación release firmada con el certificado local del proyecto. No se publicó ni instaló automáticamente en un teléfono.

## Interfaz implementada

La cámara real conserva su preview y geometría originales. Sobre ella se muestran un encabezado compacto y un panel inferior con superficies oscuras, transparencias discretas, bordes suaves y acento verde menta. No se reprodujeron el marco ni las barras ficticias del iPhone del mockup; la app respeta SafeArea y las barras de Android.

El encabezado muestra el ojo de MagicVision, el nombre, el estado real de asistencia y el selector. Los nombres visibles son **Modelo 1** con descripción **Asistencia esencial** y **Modelo 2** con **Exploración ampliada**. Sus IDs siguen siendo `essential` y `complete`, vinculados a los detectores reales `priority4` y `general22`. La pantalla principal no muestra cantidades de clases, categorías permanentes ni nombres ONNX o YOLO.

El panel **Tu entorno** recibe la descripción del análisis existente; admite expansión de textos largos y una transición breve de actualización. Sus acciones son **Describir entorno**, **Leer texto** y **Pausar/Reanudar**. En lectura aparecen **Leer de nuevo** y **Volver al entorno**. Leer texto llama al OCR existente; no introduce una respuesta fija.

La pausa muestra explícitamente su estado y no presenta la descripción anterior como actual. El último análisis se puede consultar de forma explícita. Los errores reales de inferencia siguen visibles y ofrecen reintentar con el callback existente. Un error del detector no oculta los resultados independientes del OCR.

El indicador de voz deriva de `SpeechToText.isListening`, el estado de reproducción y los mensajes reales del permiso: **Escuchando**, **Reproduciendo voz**, **Micrófono desactivado** o **Sin permiso de micrófono**. No se muestra permanentemente como activo.

Se renovaron también el selector de modelos, los ajustes agrupados en Reconocimiento y Voz y continuidad, la selección de cámara, el diálogo de reporte de errores y los controles avanzados de vista. Los demás diálogos reciben el tema compartido y conservan sus acciones.

## Componentes y archivos

Aplicación activa:
`../magicvision_ml_improvement/staging/android_detector4_candidate/app_flutter_magicvision/`.

Archivos de presentación:

| Archivo relativo a la app | Cambio |
| --- | --- |
| `lib/ui/magicvision_theme.dart` | Nuevo sistema de colores, tipografía Roboto, radios, espaciado, superficies, secciones, avisos, botones y movimiento reducido. |
| `lib/ui/vision_workspace.dart` | Cámara, encabezado, panel, controles y estados. Componentes `MagicVisionHeader`, `AssistanceStatus`, `CameraWorkspace`, `EnvironmentPanel`, `AssistanceControls` y `VoiceStatusIndicator`. |
| `lib/ui/detector_mode_sheet.dart` | Tarjetas de Modelo 1 y Modelo 2, selección activa, espera y error. |
| `lib/ui/assistance_settings_sheet.dart` | Ajustes agrupados, encabezado y superficies compartidas; mismos valores y callbacks. |
| `lib/ui/camera_settings_sheet.dart` | Selección, estados reales, actualización y perfiles existentes con la identidad nueva. |
| `lib/ui/detection_feedback_dialog.dart` | Presentación coherente con el nuevo tema. |
| `lib/main.dart` | Tema global, alias visibles de modelos, enlaces de botones al OCR existente y flags de presentación. |
| `pubspec.yaml` y `android/app/src/main/AndroidManifest.xml` | Versión y nombre visible del release. |

Pruebas nuevas y adaptadas:

- `test/premium_workspace_test.dart`: 17 pruebas nuevas de presentación, estados, callbacks, accesibilidad, movimiento reducido, conservación del preview y capturas.
- `test/dual_mode_ui_test.dart`, `test/vision_workspace_test.dart`, `test/widget_test.dart`: expectativas adaptadas al diseño y nombres nuevos; navegación hasta controles desplazables.
- Los archivos generados de versión de Android se actualizaron durante el build.

Se añadió `../magicvision_ml_improvement/scripts/verify_premium_redesign.py` para comprobar el alcance y los artefactos entregados.

## Funcionalidades y preservación verificadas

Antes de editar se inventariaron los flujos de cámara, inferencia, selección, OCR, Depth, seguimiento y voz. La suite de referencia tenía **202 pruebas aprobadas**, una integración remota optativa omitida y análisis limpio.

Se creó un ZIP verificable de **139 archivos fuente anteriores** en:
`../magicvision_ml_improvement/staging/premium_redesign_20261121/MagicVision_1.2.0_source_before_redesign.zip`.
Los ONNX originales se conservan con sus bytes exactos dentro del APK 1.2.0 existente; sus hashes también están registrados. El APK 1.2.0 no se sobrescribió.

La comprobación final confirma:

- **67 archivos protegidos sin cambios**, incluidos servicios y configuraciones, cámara, audio, Kotlin, pesos ONNX, etiquetas y políticas de confianza.
- Bytes de ambos detectores y Depth dentro del APK iguales a los anteriores, con el mismo mapeo de clases y contratos.
- Métodos críticos de inicio, pausa, análisis, OCR y TTS de `main.dart` iguales tras normalizar únicamente los finales de línea.
- `LiveDetectionPreview` y `DetectionPainter` conservados.
- Carga segura, cancelación, restauración ante fallos y preferencias por modo conservadas en el código protegido.
- El preview no se desmonta al expandir descripciones o actualizar únicamente la presentación, según prueba de ciclo de vida del widget.

No se entrenó, cuantizó ni modificó un modelo. La foto usada para revisar la interfaz no es un asset del flujo de cámara de producción.

## Resultado de pruebas

| Comprobación | Resultado |
| --- | --- |
| Suite completa Flutter | **219 aprobadas**, 1 integración remota TLS optativa omitida; el APK usa inferencia local. |
| `flutter analyze` | Sin incidencias. |
| Pruebas JVM Android | **4 aprobadas**, 0 fallos. |
| Compilación Kotlin y APK release | Correctas. |
| Identidad, actividad Android y ARM64 | Verificadas mediante `aapt`. |
| Firma del APK | Verificada mediante `apksigner`. |
| Integridad de modelos y código protegido | Verificada por SHA256 y comparación de fuentes. |
| Accesibilidad de widgets | `androidTapTargetGuideline`, `labeledTapTargetGuideline` y `textContrastGuideline` aprobadas. |
| Adaptación de pantalla | 320×640, 740×320 y 1024×768 con texto 2× e insets, además de casos existentes; sin overflow en las pruebas. |
| Estados y acciones | Ambos modos, cambio y error, pausa, OCR, micrófono, permisos simulados, textos largos y reintento comprobados como widgets y callbacks. |

Las guías consultadas fueron las de [pruebas de accesibilidad de Flutter](https://docs.flutter.dev/ui/accessibility/accessibility-testing) y [contraste mínimo de W3C](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum). Las pruebas automáticas no constituyen una certificación WCAG ni de movilidad.

Evidencia detallada:
`../magicvision_ml_improvement/staging/premium_redesign_20261121/release_verification.json`.
Los logs están en `tools/local_inference/artifacts/premium_*` dentro de la app activa.

## Capturas del código Flutter

Carpeta: `../magicvision_ml_improvement/staging/android_detector4_candidate/app_flutter_magicvision/build/ui_review/premium/`.

- `home.png`: pantalla principal.
- `selector.png`: tarjetas de selección de modelo.
- `model2.png`: Modelo 2 seleccionado.
- `paused.png`: pausa y acceso explícito a la última descripción.
- `reading.png`: presentación de lectura OCR.
- `camera_permission.png`: error de permiso y reconexión.
- `large_text.png`: texto ampliado.
- `settings.png`: ajustes.
- `camera_selector.png`: selección de cámara sin dispositivos disponibles.

Son capturas de los **widgets implementados**, renderizadas con entradas deterministas de QA. El fondo es la fotografía pública ADE `ADE_val_00000279`; las descripciones y el texto OCR son datos de ejemplo de las pruebas. **No acreditan cámara en vivo, predicciones ni OCR ejecutados sobre esa fotografía.** En producción se utiliza el proveedor real de cámara existente.

## Pendientes de comprobación física

No había dispositivo ADB conectado. Quedan pendientes TalkBack real, navegación por gestos, cámara interna y USB, rotación y espejo reales, inferencia de ambos ONNX en el teléfono, lectura OCR completa, TTS/STT, concesión y revocación reales de permisos, hápticos, bloqueo de pantalla, rendimiento, temperatura y batería.

El código y las integraciones se conservaron y las pruebas disponibles se ejecutaron. No se declara que estas funciones hayan sido probadas físicamente en este cierre.

## Recompilar

Desde `magicvision_ml_improvement`:

```powershell
.\scripts\build_dual_android.ps1 -RunChecks
```

El script conserva su nombre histórico y compila la aplicación activa, ahora versión 1.3.0. El resultado queda en `build/app/outputs/flutter-apk/app-release.apk` dentro de la app de staging. Después de ejecutar pruebas Flutter se debe permitir que el build regenere el registro release de plugins.
