# Cámaras dinámicas y visualización YOLO — MagicVision

**Estado documental: 05/11/2026.** La entrega vigente combina vídeo continuo con cuadros/clase/porcentaje del último análisis, orientación Camera2 corregida, clases persistentes, personas agrupadas y metros estimados. La APK debug se compiló/instaló y el último registro tiene 159 pruebas aprobadas y una omitida. La observación física de la última superposición, audio en reposo y USB siguen pendientes; los resultados de etapas anteriores se identifican en sus apartados. Informe íntegro: [auditoría en un solo Markdown](../../../docs/auditoria_magicvision/AUDITORIA_TECNICA_COMPLETA_MAGICVISION.md).

## Implementación entregada

MagicVision permite elegir la cámara durante la ejecución desde **Seleccionar cámara**, en la pantalla principal. El listado combina las cámaras expuestas por el plugin Android —trasera, frontal y externas del sistema— con dispositivos USB de clase vídeo/UVC enumerados por `UsbManager`. Cada dispositivo muestra nombre, tipo y disponibilidad; USB incluye VID/PID.

La selección se guarda en SharedPreferences. `CAMERA_SOURCE=internal|usb` sigue funcionando como preferencia inicial si el usuario todavía no ha guardado una cámara. Una preferencia desconectada muestra un mensaje para seleccionar otra; no activa silenciosamente una fuente diferente.

Los eventos USB attach/detach y los eventos de disponibilidad de CameraManager actualizan el catálogo. La lista también tiene un botón de actualización manual. Un dispositivo USB arbitrario no se considera cámara: el puente filtra interfaces/clase USB vídeo.

## Flujo de cambio de cámara

1. El selector pausa la asistencia continua.
2. Se cancela la operación anterior y se detiene la voz pendiente.
3. Se eliminan imagen, cajas y resultado de la cámara anterior.
4. Se espera que termine la operación de inferencia ya iniciada.
5. `SelectableCameraSource` cierra y libera la fuente anterior, conservando su propia identidad frente a `VisionAnalysisService`.
6. Se abre la nueva fuente y se guarda la preferencia.
7. El tracker y la política de narración se reinician. Solo una cámara lista permite capturar y reanudar el análisis al cerrar el selector.

Las sesiones ONNX del detector y Depth se reutilizan: no se recrea el servicio de inferencia para cambiar una cámara. Las generaciones de cancelación descartan una captura tardía de la fuente anterior. OCR también descarta una lectura pendiente si cambia la cámara.

## USB/UVC y Arducam

Se conserva `UsbCameraSource` y se amplía `UsbCameraBridge.kt`. La selección usa el nombre de dispositivo USB explícito; CameraHelper/USBMonitor solicita permiso a Android. La denegación, timeout o fallo de apertura se comunica en español.

Después de abrir el dispositivo, el puente consulta `supportedSizeList`: los tamaños y FPS provienen de la biblioteca UVC para ese dispositivo. Se admiten formatos anunciados MJPEG y vídeo sin comprimir/YUY2. El transporte nativo entrega NV21 al callback de captura, independientemente del formato UVC negociado.

El modo automático prioriza un tamaño eficiente de hasta 1280×720 entre los anunciados. El selector ofrece 640×480, 1280×720 y 1920×1080 solo si aparecen en las capacidades, además del máximo anunciado y del modo elegido. Se comprueba que el tamaño/formato/FPS solicitado pertenezca a las capacidades antes de aplicarlo. Un modo no disponible produce error; no se inventan capacidades 4K u 8 MP.

Una captura USB de alta resolución se reduce en NV21 antes de codificar JPEG, con lado mayor máximo de 1280. Así se evita codificar y decodificar un JPEG 4K completo para cada inferencia. El preview puede conservar la resolución USB elegida. La entrada neuronal permanece Float32 RGB NCHW `[1,3,640,640]`.

Al desconectar USB se cancela la captura pendiente y desaparecen los resultados. La app conserva la selección y ofrece elegir otra fuente o reconectar expresamente; no abre otra cámara USB por su cuenta.

**Pendiente físico:** probar la Arducam concreta con el teléfono, cable OTG, alimentación, permisos y modos anunciados. La compilación y los mocks no certifican compatibilidad física, resolución máxima ni FPS sostenido.

## Cámaras internas y resolución

En Android, `SelectableCameraSource._create` utiliza `PersistentInternalCameraSource`, conectada a `PersistentCameraBridge.kt` mediante MethodChannel/EventChannel. Camera2 abre el identificador seleccionado con una sesión continua YUV420 y un `SurfaceTexture` para el vídeo. `CameraCatalogBridge.internalModes` consulta los tamaños YUV420 anunciados. `InternalCameraSource` y sus perfiles del plugin se conservan como ruta de otras plataformas.

El puente Camera2 solicita el tamaño YUV420 elegido; el automático prefiere 1280×720. Si el dispositivo no admite la combinación de superficies, informa el fallo y permite elegir otro tamaño. La imagen solicitada se copia a NV21 y se reduce a un lado mayor de 1280 antes de entregar JPEG de calidad 95 o píxeles directos. El JPEG conserva únicamente la orientación EXIF añadida por la app. La compatibilidad de todos los modos anunciados y la equivalencia colorimétrica frente a la ruta anterior no están verificadas para cada cámara.

Las preferencias USB incluyen el dispositivo/puerto observado. Si Android le asigna otro identificador al reconectarlo o existen cámaras idénticas, puede requerirse seleccionar de nuevo; no se usa un número de serie privado para identificarlo.

## Cuadros, etiquetas y confianza

La misma respuesta YOLO alimenta asistencia auditiva y `DetectionPainter`. Cada objeto puede mostrar:

- bounding box;
- nombre en español;
- confianza real con un decimal: `confianza × 100`, por ejemplo `Persona 93.2 %`;
- color derivado del riesgo de `CampusRiskEngine`: rojo alto/crítico, ámbar medio y verde contextual/bajo.

Hay controles independientes para **cuadros**, **etiquetas** y **porcentajes**, tanto en el vídeo principal como en la captura inspeccionada. El vídeo permanece en movimiento con cualquier combinación de esos controles. El contador de objetos y los tiempos están en el panel existente, junto al riesgo y la recomendación. TTS, STT, OCR, navegación, SOS e historial permanecen integrados.

### Alineación espacial y temporal

La pantalla principal mantiene `CameraSource.buildPreview()` y superpone `LiveDetectionPreview` con los cuadros y porcentajes del último resultado vigente. Recibir un resultado actualiza la capa dibujada sin sustituir el vídeo por una foto. La hora de **Último análisis** identifica su referencia temporal: las cajas se actualizan por inferencia y no predicen dónde estará un objeto entre capturas. En particular, el movimiento de la cámara o del objeto puede desalinearlas durante ese intervalo. Se retiran al caducar el resultado, cambiar clases/fuente o invalidarse la captura.

**Ver captura con cuadros** sigue abriendo la captura exacta del resultado elegido, con alineación temporal estricta entre píxeles y cajas. La inspección pausa la asistencia hasta cerrar el diálogo.

Las cajas ya vienen sin letterbox y en la referencia orientada del JPEG. `detectionPreviewRect` usa `contain` para la inspección y `cover` para el recorte del vídeo. La cámara frontal refleja las coordenadas conforme a la vista previa; las etiquetas permanecen legibles. Al girar el dispositivo se recalcula el ajuste de la captura; no se aplica una segunda rotación EXIF. El helper también cubre matemáticamente cuartos de vuelta.

Cuando el resultado caduca, se desconecta la cámara o cambia de fuente, se retiran las cajas. La primera captura de la nueva fuente debe pasar la preparación y el contrato de inferencia existentes antes de aparecer.

## Tiempos de procesamiento

Los registros mantienen captura, preparación de imagen, detector, Depth, posprocesamiento y total. Se añaden `decode_ms` y `tensor_preprocess_ms` para distinguir decodificación/orientación de construcción del tensor. `AnalyzedCapture.timings` transporta los tiempos correlacionados a UI sin modificar el DTO ni los modelos.

El panel muestra detector, Depth y total cuando están disponibles. Los tiempos de preparación global contienen trabajo de sus subfases y no deben sumarse dos veces. El total representa procesamiento del ciclo, no duración TTS ni FPS de preview. No se realizó un benchmark nuevo de hardware.

## Archivos nuevos

| Ruta | Responsabilidad |
|---|---|
| `lib/camera/camera_catalog.dart` | Cámaras disponibles, tipos y modos. |
| `lib/camera/selectable_camera_source.dart` | Fuente estable intercambiable, persistencia y descarte de capturas antiguas. |
| `lib/ui/camera_settings_sheet.dart` | Selector accesible, disponibilidad y resolución. |
| `lib/ui/detection_geometry.dart` | Transformación de cajas y formato de confianza. |
| `android/app/src/main/kotlin/com/example/mi_app/CameraCatalogBridge.kt` | Enumeración Camera2/UsbManager y eventos de dispositivos. |
| `test/camera_selection_test.dart` | Catálogo, selección, persistencia, cambio, geometría y controles. |

## Archivos modificados

- `lib/main.dart`: selector, cambio de fuente, invalidación OCR y visualización YOLO.
- `lib/ui/vision_workspace.dart`: controles visibles, cámara, contador y tiempos.
- `lib/camera/internal_camera_source.dart`: dispositivo/perfil elegible.
- `lib/camera/usb_camera_source.dart`: dispositivo/modo solicitado y capacidades.
- `lib/core/services/inference_image_processor.dart`: tiempos de decodificación/tensor.
- `lib/core/services/vision_analysis_service.dart`: tiempos de captura correlacionados.
- `android/app/src/main/kotlin/com/example/mi_app/UsbCameraBridge.kt`: selección explícita, modos/FPS y reducción NV21.
- `android/app/src/main/kotlin/com/example/mi_app/MainActivity.kt`: registro/liberación del catálogo.
- `android/app/src/main/AndroidManifest.xml`: USB host opcional para permitir uso solo con cámaras internas.
- `test/usb_sources_test.dart`: argumentos y capacidades USB.

En la entrega inicial no se modificaron pesos ONNX/PT, datasets, taxonomía, contrato de integridad, umbral de detección ni reglas CERM. La actualización de precisión descrita al final refuerza las reglas de comunicación y riesgo. `pubspec.yaml` no necesita dependencias nuevas. La prueba de preview existente regenera su PNG habitual bajo `tools/local_inference/artifacts`.

## Comprobaciones esenciales de la entrega inicial

| Comprobación | Resultado |
|---|---|
| `flutter analyze --no-pub` | Sin issues. |
| `flutter test --no-pub --timeout 30s --reporter expanded` | 128 aprobadas, 1 omitida, 0 fallos en la ejecución final. |
| `:app:compileDebugKotlin -Ptarget-platform=android-arm64 --offline` | Compilación correcta. |
| Arducam física, 4K, FPS, reconexión real | Pendientes. |
| APK completa nueva e instalación | No realizadas en esta entrega; instrucciones abajo. |

La prueba omitida continúa siendo la integración remota opt-in que necesita servidor. La compilación genérica sin limitar ABI encontró artefactos Flutter de otras arquitecturas ausentes en caché; se compiló ARM64 usando los recursos existentes, sin descargar modelos ni dependencias nuevas. Un valor esperado de la prueba nueva de rotación se corrigió antes de la ejecución final.

## Compilar e instalar

Desde la raíz `C:\Users\User\Desktop\Tomas\Tesis`:

```powershell
. '.\.android_tools\use_build_tools.ps1'
Set-Location '.\01_app_magicvision_final\app_flutter_magicvision'
flutter build apk --debug --target-platform android-arm64 --dart-define=INFERENCE_MODE=local --no-pub
adb devices
adb install -r '.\build\app\outputs\flutter-apk\app-debug.apk'
adb shell am start -n com.example.mi_app/.MainActivity
```

No se necesita `CAMERA_SOURCE` para alternar cámaras. Si hay varios teléfonos, agregar `adb -s <ID>` en los comandos correspondientes.

## Comprobación manual breve

1. Abrir **Seleccionar cámara** y elegir trasera; después frontal.
2. Conectar la Arducam mediante OTG, elegir su entrada UVC y aceptar el permiso Android.
3. Revisar tamaños y FPS anunciados; comenzar con automático/1280×720 cuando exista.
4. Apuntar a un objeto Campus22 y observar nombre, caja y porcentaje de la captura analizada.
5. Probar los tres controles de visualización; desactivarlos todos para cámara fluida.
6. Desconectar USB: deben detenerse sus capturas y retirarse resultados; seleccionar otra fuente explícitamente.
7. Cerrar y abrir la app para comprobar preferencia; probar OCR y voz una vez con cada fuente.

## Actualización: precisión de las respuestas y controles de asistencia

La prioridad indicada por el usuario es comunicar información reciente y evitar respuestas que puedan interpretarse como confirmación de seguridad. Esta actualización mejora el comportamiento del programa; **no constituye una nueva medición de precisión del detector ni prueba prevención de accidentes**.

### Cambios en las respuestas

- **Distancias:** `distance_m` sigue reservado para calibración. Tras la petición de mostrar aproximaciones, los resultados marcados explícitamente `estimated` se comunican como **metros estimados**; los valores `uncalibrated` de escala no verificada no se convierten a metros. La cámara actual continúa sin calibración. Esta redacción sustituye la anterior «distancia sin confirmar» cuando existe una estimación métrica del modelo.
- **Evidencia geométrica:** una estimación lejana de Depth no puede rebajar el riesgo derivado de la geometría de un objeto. Antes la salvaguarda se limitaba a algunas configuraciones; ahora se aplica a todas las clases no contextuales.
- **Identificación incierta:** las detecciones con score menor de 0,55 se anuncian con “Posible…”. Es una regla de redacción, no una probabilidad calibrada. No se eliminan esas detecciones ni se retrasa una advertencia por esperar confirmaciones adicionales.
- **Peligros prioritarios:** las alertas altas, además de las críticas, pueden interrumpir una narración rutinaria. Se conservan deduplicación, cooldown y límite de alertas.
- **Peligro perdido de vista:** el siguiente mensaje indica que no puede confirmarse su desaparición. No conserva sus cajas ni sus distancias como si fueran observaciones actuales.
- **Resultado vacío:** se elimina lenguaje como “sin objetos peligrosos” y “entorno estable”. El estado indica entorno no confirmado.
- **Calidad de captura:** aparecen avisos de poca luz, sobreexposición o poco detalle visible. Son heurísticas de imagen; una pared uniforme puede activar el aviso de poco detalle. No bloquean detecciones ni producen un supuesto porcentaje de exactitud.

### Seguimiento más consistente

`CampusTracker` utiliza una asignación global que maximiza la suma de IoU entre observaciones actuales y tracks de la misma clase. Se conserva el umbral IoU 0,30 y la caducidad existente. Esto resuelve algunos casos ambiguos en los que el algoritmo codicioso elegía una pareja local y dejaba mal asignado el segundo objeto.

No es seguimiento aprendido ni elimina todos los cambios de identidad. No predice cajas para presentarlas como detecciones y no rellena distancias ausentes con resultados de otro fotograma.

### Ajustes guardados y voz

El menú **Ajustes de asistencia** permite:

- activar o desactivar vibración complementaria ante peligros prioritarios;
- elegir mensajes breves o detallados, manteniendo advertencias e incertidumbre;
- ajustar la velocidad TTS entre 0,35 y 0,65;
- activar expresamente la captura directa experimental.

Cuadros, etiquetas y porcentajes también se recuerdan entre aperturas. Las preferencias se guardan de forma serial para que pulsaciones rápidas no restauren un valor anterior.

Comandos nuevos:

| Comando | Acción |
|---|---|
| `usar cámara trasera` | Selecciona una trasera disponible. |
| `usar cámara frontal` | Selecciona una frontal disponible. |
| `usar cámara USB` / `usar Arducam` | Selecciona una UVC disponible. |
| `seleccionar cámara` | Abre el selector. |
| `ajustes de asistencia` | Abre los ajustes. |
| `mostrar/ocultar cuadros` | Cambia cuadros. |
| `mostrar/ocultar etiquetas` | Cambia nombres. |
| `mostrar/ocultar porcentajes` | Cambia scores visibles. |
| `activar/desactivar vibración` | Cambia respuesta háptica complementaria. |
| `respuestas breves/detalladas` | Cambia extensión de narración. |

Si hay varias cámaras del tipo solicitado, la app pide elegir una; si no existe, lo comunica. El cambio por voz utiliza la misma pausa, invalidación y liberación de recursos que el selector táctil.

### Perfiles por cámara

El selector ofrece **Equilibrado · 720p**, **Detalle · 1080p** y **Máxima anunciada** solo cuando hay capacidades correspondientes. Para un tamaño que anuncia varios FPS, se prefiere un modo de hasta 30 FPS cuando exista, sin afirmar que sean FPS de inferencia.

Cada cámara recuerda su modo. Volver a seleccionar una fuente restaura el perfil guardado en vez de borrarlo. En Android se solicita ahora el tamaño YUV420 mediante Camera2; la apertura de la combinación efectiva puede fallar y debe comprobarse en el dispositivo.

### Captura directa opcional

La opción está **desactivada por defecto** para conservar la ruta JPEG previamente utilizada. Su activación no cambia pesos, umbrales, forma del tensor ni la ejecución de Depth con detecciones válidas.

- Cámara interna: obtiene un nuevo fotograma del stream y copia sus planos, strides y orientación; no guarda una fotografía temporal para esta inferencia.
- USB: solicita NV21 al puente existente y lo reduce antes de transferirlo cuando corresponda, evitando codificar el JPEG de entrada.
- Preparación: admite YUV420, NV21 y BGRA, valida planos/dimensiones, aplica rotación y construye el mismo tensor RGB NCHW Float32 de 640×640 en un isolate.
- Visualización: todavía genera un JPEG reducido de salida para mostrar la captura exacta analizada. No es una ruta completamente libre de JPEG.
- Caducidad/cancelación: rechaza fotogramas antiguos o incompatibles, no mantiene una cola y no inicia un fallback JPEG después de una cancelación.
- Pausas: no solicita capturas de análisis durante las acciones que pausan detección. Con asistencia en segundo plano activa, continúa solicitando fotogramas al bloquear; sin ese servicio, Android suspende las cámaras al detenerse la actividad.

La conversión YUV usa la interpretación de rango limitado. **Antes de usar esta opción con una cámara concreta deben comprobarse colores, rotación y correspondencia de cajas físicamente.** No se declara paridad de precisión frente a JPEG ni mejora de latencia sin medición en dispositivo.

### Decisiones de rendimiento compatibles con la prioridad de precisión

No se implementó una política que salte Depth en cuadros con detecciones peligrosas, no se reutiliza un mapa de profundidad antiguo y no se eleva globalmente el umbral de confianza para aparentar menos errores. Tampoco se cuantizaron pesos ni se inició un reentrenamiento sin datos revisados. La ruta activa mantiene el detector y Depth completos con su contrato original.

### Archivos principales de esta actualización

| Archivo | Responsabilidad |
|---|---|
| `lib/camera/camera_pixel_frame.dart` | Fotograma propio, planos y orientación. |
| `lib/core/services/camera_pixel_decoder.dart` | Conversión y validación de formatos de cámara. |
| `lib/core/services/assistance_preferences.dart` | Ajustes persistentes. |
| `lib/core/services/assistance_commands.dart` | Intenciones explícitas de voz. |
| `lib/core/services/perception_quality.dart` | Diagnósticos heurísticos de imagen. |
| `lib/core/services/track_assignment.dart` | Asignación global de tracks por IoU. |
| `lib/ui/assistance_settings_sheet.dart` | Panel de ajustes. |
| `lib/main.dart` | Integración, alertas altas, vibración y comandos. |
| `lib/core/services/walking_assist.dart` | Salvaguarda geométrica y redacción de incertidumbre. |
| `lib/core/services/scene_narrator.dart` | Avisos cuando un peligro deja de verse. |
| `lib/core/services/inference_image_processor.dart` | Preparación compartida y calidad. |
| `lib/core/services/vision_analysis_service.dart` | Ruta directa opcional, freshness y trazabilidad. |
| `android/.../UsbCameraBridge.kt` | Captura NV21 opcional con timestamp. |

Se ampliaron las pruebas de formatos, colores básicos, orientación, buffers truncados, tensor, persistencia, comandos, asignación de tracks, pérdida de peligros, distancias estimadas y cancelación de captura directa. Las pruebas de software no sustituyen las pruebas físicas pendientes ni aportan una nueva métrica de exactitud del modelo.

### Resultado de las comprobaciones de esta actualización

| Comprobación | Resultado |
|---|---|
| `flutter analyze --no-pub` | Sin issues. |
| Suite Flutter final | **144 aprobadas, 1 omitida, 0 fallos**. |
| Kotlin Android ARM64 offline | Compilación correcta. |
| Prueba omitida | Integración remota opt-in que requiere servidor real. |
| Arducam, colorimetría/orientación del stream, TTS/hápticos físicos | Pendientes en el dispositivo. |
| Nueva APK completa / instalación | No ejecutadas en esta actualización. |
| Nueva medición de precisión del detector / prevención de accidentes | No realizada; no se declara mejora cuantitativa. |

Para usar los controles nuevos: abrir el menú de tres puntos y **Ajustes de asistencia**. Para mantener la ruta de captura previamente utilizada, dejar **Captura directa de fotogramas** desactivada. Los perfiles están en **Seleccionar cámara** y los comandos de voz se enumeran arriba.

## Actualización: vídeo continuo y asistencia con pantalla bloqueada (2026-11-05)

### Comportamiento y recorrido

1. Al abrir la app, se solicita el permiso de cámara y se inicializan la cámara elegida y los modelos locales. La pantalla principal conserva la textura de vídeo aunque cambie el resultado de inferencia.
2. **Mantener pantalla encendida**, activado por defecto en `AssistancePreferences`, aplica `FLAG_KEEP_SCREEN_ON` mientras la cámara está lista. Evita el apagado por inactividad dentro de la app; el botón físico continúa permitiendo bloquear el teléfono.
3. **Continuar con pantalla bloqueada**, también activado por defecto, inicia `AssistanceRuntimeService` desde la actividad visible cuando la asistencia continua está habilitada, inicializada y en modo peligro. El permiso de notificaciones se solicita por la interfaz habitual de Android.
4. El servicio publica **MagicVision: asistencia activa**, con acción **Detener**, y se declara de tipo `camera|microphone`; solicita el tipo micrófono únicamente si ese permiso está concedido. Mantiene un `PARTIAL_WAKE_LOCK` con timeout de una hora, renovado cada 30 minutos durante la sesión.
5. Al bloquear, `MainActivity.onStop` conserva las cámaras si el servicio sigue activo. Camera2 cambia a una sesión que tiene únicamente `ImageReader`; la superficie de vídeo USB se retira conservando el callback NV21. Así se evita depender de que Flutter consuma una textura que ya no se muestra. Al volver a la actividad se restaura el vídeo.
6. El bucle acepta la actividad visible **o** el servicio activo mediante `_canAssist`. Continúa con capturas nuevas, preprocesamiento, detector, Depth cuando corresponda, evaluación contextual y entrega a TTS. Mantiene sus límites de caducidad y cancelación. El lector Camera2 descarta los fotogramas sin solicitud y entrega uno reciente por petición, sin tomar una foto que detenga el vídeo.
7. La pantalla principal superpone cuadros del último análisis sobre el vídeo continuo. **Ver captura con cuadros** permite inspeccionar el resultado exacto con sus cajas y hora. Esta acción pausa la asistencia hasta cerrar el diálogo. Los controles de cuadros, etiquetas y porcentajes se aplican a ambas vistas.
8. Pausar la asistencia o abandonar el modo peligro detiene su servicio; se conserva la vista mientras la actividad sea visible. **Detener** desde la notificación deshabilita la asistencia continua, detiene voz/escucha y, si la actividad está oculta, suspende las cámaras. Cerrar la tarea o destruir el motor libera el servicio y el wake lock. No se configura arranque al encender el teléfono ni reinicio automático tras detener el proceso.

El servicio habilita la continuidad de una sesión iniciada con la app visible; no constituye un motor independiente que sobreviva a la destrucción de Flutter. El modo OCR no tiene una sesión de lectura continua con pantalla bloqueada. Las acciones que requieren pantalla, aplicaciones externas o desbloqueo conservan esas restricciones. Si Android rechaza el inicio del servicio, la interfaz muestra el error y no lo presenta como asistencia de fondo activa.

### Evidencia de implementación

| Ruta / función | Responsabilidad |
|---|---|
| `lib/main.dart`: `build`, `_showAnalyzedCapture` | Vídeo persistente e inspección anotada explícita. |
| `lib/main.dart`: `_canAssist`, `_syncRuntime`, `_runtimeChanged`, `didChangeAppLifecycleState` | Condiciones de continuidad, pausa y reacción a la notificación. |
| `lib/camera/persistent_internal_camera_source.dart` | Contrato Dart de cámara, textura sin congelar, capturas con invalidación por generación. |
| `android/app/src/main/kotlin/com/example/mi_app/PersistentCameraBridge.kt`: `configureSession`, `processFrame`, `setPreviewVisible` | Camera2 continua, copia de fotograma solicitado, sesión sin superficie visible al bloquear. |
| `android/app/src/main/kotlin/com/example/mi_app/UsbCameraBridge.kt`: `setPreviewVisible` | Retira/restaura la superficie UVC manteniendo el callback de capturas. |
| `android/app/src/main/kotlin/com/example/mi_app/AssistanceRuntimeService.kt` | Servicio en primer plano, notificación, parada y wake lock. |
| `android/app/src/main/kotlin/com/example/mi_app/AssistanceRuntimeBridge.kt` | Inicio desde actividad visible y confirmación de estado real mediante canales. |
| `android/app/src/main/AndroidManifest.xml` | Permisos FGS/cámara/micrófono, notificaciones y wake lock; servicio no exportado. |
| `lib/core/services/assistance_runtime.dart` | Serialización de configuración y errores; distingue servicio activo de solicitud fallida. |
| `lib/core/services/assistance_preferences.dart`, `lib/ui/assistance_settings_sheet.dart` | Ambos ajustes persistentes de pantalla. |
| `test/assistance_runtime_test.dart` | Persistencia, fallo del servicio, parada por notificación, textura conservada y captura tardía invalidada. |

### Comprobaciones y límites de la evidencia

| Comprobación | Resultado observado |
|---|---|
| Análisis Flutter | `flutter analyze --no-pub`: sin issues. |
| Suite Flutter | 149 aprobadas, una omitida por requerir el servidor remoto real; sin fallos en la ejecución completa. |
| APK local ARM64 debug | Compilada e instalada mediante actualización `adb install -r`; actividad iniciada correctamente. La versión final incluye la retirada de superficie USB y conserva la sesión sin preview ante cambios de configuración con la actividad oculta. |
| Permisos en el dispositivo | Cámara, micrófono y notificaciones concedidos; servicio observado con tipos `0xC0` (cámara y micrófono), notificación 4101. |
| Pantalla encendida | `dumpsys window` identifica la ventana MagicVision como `mHoldScreenWindow`. |
| Pantalla en reposo | `dumpsys power` mantuvo `mWakefulness=Dozing` al inicio y final de un intervalo de unos 14 segundos; wake lock de MagicVision activo. |
| Procesamiento durante ese reposo | Tres entradas nuevas `success` de `internal_camera:0`, con inicios UTC 18:43:23.853, 18:43:26.315 y 18:43:28.920. Captura: 137,226 / 166,771 / 154,029 ms; total de ciclo: 2447,826 / 2597,774 / 2556,461 ms. Evidencia en el JSONL privado de experimentos, consultando solamente campos técnicos. Son observaciones puntuales, no un benchmark ni una medida de exactitud. |
| Audio físico con pantalla bloqueada | La ruta de entrega a TTS permanece habilitada en código; audibilidad, comprensión y comandos STT no verificados por escucha independiente en esta prueba. |
| Arducam con pantalla bloqueada | Implementación preparada y compilada; prueba física pendiente con la cámara y alimentación concretas. |
| Duración prolongada y otros equipos | Consumo energético, calor, interrupciones de cámara, ahorro agresivo de fabricantes y estabilidad prolongada pendientes. |

La primera observación de reposo terminó con pantalla despierta y por ello se descartó como prueba de bloqueo. La evidencia anterior corresponde al intervalo posterior en que Android confirmó `Dozing` en ambos extremos. Una prueba inicial de Kotlin sin seleccionar ABI falló por no tener artefactos Flutter de otras ABI en caché; la APK se construyó para ARM64, correspondiente al teléfono. El primer ensayo del nuevo widget de textura se interrumpió al quedar esperando el canal en el reloj simulado; se corrigió el ensayo con `tester.runAsync` y luego pasó la suite completa.

La cámara activa y el wake lock requieren energía aunque el panel esté apagado. La acción de parada libera la sesión; la continuidad no está garantizada frente a forzar detención, revocar permisos, matar el proceso o restricciones del fabricante. Los pesos, umbrales, contrato neuronal y reglas de riesgo no cambian en esta actualización. El cambio de captura a Camera2/YUV no aporta por sí solo evidencia de mayor precisión ni equivalencia absoluta de color frente al proveedor anterior. Estas comprobaciones son de software y ciclo de vida; no validan movilidad segura ni prevención de accidentes.

Referencias de plataforma: [servicios en primer plano de cámara y micrófono](https://developer.android.com/develop/background-work/services/fgs/service-types), [mantener la pantalla encendida](https://developer.android.com/develop/background-work/background-tasks/awake/screen-on), [wake locks](https://developer.android.com/develop/background-work/background-tasks/awake/wakelock).

## Corrección de orientación, selección de clases y avisos de multitudes

### Cámara

Se corrigió la rotación adicional introducida en la primera entrega de cámara persistente. La superficie `SurfaceTexture` conectada directamente a Camera2 ya transporta la transformación del sensor, incluida la reflexión de la cámara frontal. La versión anterior aplicaba nuevamente la rotación del sensor en Dart y dimensionaba la textura como si todavía estuviese en coordenadas crudas; esto producía vídeo girado y proporciones incorrectas.

Ahora `PersistentCameraBridge.snapshot` distingue:

- `rotation_degrees`: orientación de los píxeles crudos, utilizada por NV21/JPEG e inferencia.
- `preview_rotation_degrees`: únicamente rotación de pantalla pendiente de aplicar a la textura.
- `preview_width` / `preview_height`: dimensiones base de la textura tras la orientación del sensor.

`PersistentInternalCameraSource.buildPreview` utiliza esos campos propios del vídeo, aplica `BoxFit.cover` conservando proporciones y no añade una segunda reflexión frontal. No cambia la orientación de captura ni el tensor de inferencia. `assistance_runtime_test.dart` comprueba que una textura de sensor a 90° permanezca sin giro adicional en pantalla vertical y que el cambio de pantalla se trate por separado.

Esta separación coincide con la [documentación Android sobre vista previa y rotación de texturas](https://developer.android.com/media/camera/camera2/camera-preview) y con el proveedor `surface_texture_rotated_preview.dart` de `camera_android_camerax` 0.7.2 instalado en el entorno. La corrección se refiere a la cámara interna Camera2; no impone orientación de sensor a una cámara UVC arbitraria.

### Clases elegidas por el usuario

El botón **Clases de detección: N/22** abre los ajustes con la lista de las 22 clases expandida. Cada casilla permite incluir o excluir su clase, incluyendo Personas; también hay **Activar todas** y **Desactivar todas**. Las exclusiones se guardan en `assistance_preferences_v1.excludedClasses`. El botón muestra el total activo y avisa «sin personas» cuando corresponde; si se excluyen todas, muestra 0/22.

El filtro se aplica **después de la inferencia y antes de CERM** en `VisionAnalysisService.analyzeCurrentFrame`. La misma respuesta filtrada alimenta `lastCapture`, cuadros, lista de objetos, análisis manual y seguimiento/avisos continuos. Cambiar la selección invalida el resultado en curso, borra la captura presentada y detiene el mensaje anterior. Las clases excluidas dejan de generar avisos, incluso si su riesgo era alto: se respeta la selección explícita del usuario.

El detector sigue calculando sus 22 salidas y Depth conserva la ejecución existente. Es un filtro funcional, no un reentrenamiento ni una optimización de la red. Los logs registran `excluded_class_ids`, `raw_detections_count` y el número de detecciones que pasan el filtro; no deben confundirse esos conteos con recall ni con cambios en las métricas originales del modelo.

Comandos admitidos: **desactivar personas**, **activar personas**, **ignorar personas**, **activar clase escalera**, **desactivar puerta de vidrio**, **seleccionar clases** y **clases de detección**. Las órdenes de cambio se reconocen como frases completas para evitar interpretar una narración casual como configuración.

### Personas y repetición de avisos

`groupedHazardMessages` reúne las personas actuales por dirección (izquierda, frente o derecha). En lugar de enumerar cada individuo, produce un mensaje como «Cuidado. Grupo de 3 personas al frente, la persona más cercana a unos 2 metros estimados». CERM manual y el narrador continuo usan la misma agrupación.

`CampusAlertManager` guarda los avisos de personas por **dirección**, sin depender de que el tracker conserve el mismo ID. Su cooldown es de **20 segundos** para una situación equivalente. El riesgo que aumenta o una reducción de distancia de al menos 1 m permiten un aviso antes del cooldown. Cada dirección produce como máximo un aviso de personas por selección. Las demás clases mantienen su política previa de 7 s y los límites existentes.

`SceneNarrator` también espacia la repetición estable de personas 20 s y excluye pequeñas fluctuaciones de su distancia redondeada de la firma de cambio. Conserva la prioridad para alertas nuevas/escaladas; los IDs nuevos de la misma multitud no bastan para repetir el aviso. Estas reglas reducen repetición en software, pero no son evidencia de carga cognitiva adecuada con usuarios reales.

### Distancia aproximada

`distance_wording.dart` expresa los valores válidos de `depth_status=estimated` como «a unos 2 metros estimados» o «a menos de un metro estimado», redondeando sin fingir precisión decimal. La UI identifica las distancias como aproximadas y sin calibración. Los helpers de narración manual utilizan la misma distinción.

Se mantiene la separación entre `distance_raw_m` del modelo y `distance_m` calibrado. No se generan metros a partir del área de una caja ni de valores remotos marcados `uncalibrated`. Si no existe una estimación válida, no se inventa una distancia. Una estimación lejana tampoco rebaja el riesgo que ya evidencia la geometría de un obstáculo cercano. El cambio expone una estimación que ya se calculaba; no aporta una validación nueva de error métrico ni de seguridad.

### Entrega y pruebas

- APK ARM64 local compilada e instalada como actualización, sin borrar datos.
- `flutter analyze --no-pub`: sin issues durante la implementación.
- Suite final: **159 aprobadas, una omitida, cero fallos**. La omitida sigue requiriendo servidor remoto real.
- `test/detection_controls_test.dart`: persistencia y órdenes de clases; filtrado antes de CERM/captura; invalidación al cambiar clases durante inferencia; agrupación de personas, IDs cambiantes, jitter, escalada inmediata y controles de interfaz.
- Se actualizaron las expectativas anteriores que exigían ocultar las distancias estimadas. Se conservan pruebas que impiden presentar profundidad de escala desconocida como metros y que preservan la salvaguarda geométrica de riesgo.
- Sin cambios en pesos, clases del modelo, dependencias, umbral de detección ni contrato de calibración.

Después de encender la pantalla se inspeccionó la vista real en el teléfono: la cámara trasera presenta la escena derecha, el botón de clases aparece y la descripción muestra metros estimados. También se observó el selector de clases en el dispositivo. Esto comprueba esa presentación concreta; no verifica todos los sensores, orientaciones, distancias ni la audibilidad física.

La revisión posterior del usuario indicó que necesitaba cuadros y porcentajes directamente en el vídeo. Se incorporó `LiveDetectionPreview` en `lib/main.dart` y `fit` en `DetectionPainter`: la cámara permanece montada y el pintor usa `BoxFit.cover`, actualizado con resultados vigentes y filtrados. El visor de captura exacta se conserva. `test/live_overlay_test.dart` comprueba que los cuadros con el score original aparecen sin reconstruir el elemento de cámara, que emplean el recorte del vídeo y que ocultarlos o quedarse sin detecciones conserva esa cámara.

La APK final con esa superposición se compiló e instaló correctamente. Su revisión visual posterior quedó pendiente porque el teléfono volvió a mostrar `NotificationShade` de bloqueo; no se capturó esa pantalla ni se presenta la prueba de widget como inspección física. Se conservaron las exclusiones de clases elegidas en el teléfono durante la revisión, sin restablecerlas. Los logs técnicos ya registran la selección aplicada; no se documenta como mejora de precisión del detector.

