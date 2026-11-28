# MagicVision 1.1.1: asistencia continua — revisión del 05/11/2026

La asistencia comienza al preparar la cámara y los dos modelos. Actualiza capturas mientras habla, anuncia objetos automáticamente y prioriza peligros. La pantalla recupera la cámara completa con paneles azul oscuro transparentes y controles superpuestos. Conserva **¿Qué ves?**, **Pausar/Reanudar**, OCR, voz, contactos, historial, ubicación y SOS.

Los avisos automáticos contienen como máximo dos entradas priorizadas; personas se agrupan por dirección. El cooldown de personas es 20 s por dirección, independiente del ID de seguimiento; para otras clases sigue en 7 s por track/clase. Aumento de riesgo o caída de rango ≥1 m permiten avisar antes. OCR y diálogos pausan el bucle. Con servicio activo iniciado desde la app visible, la sesión de peligro puede continuar en segundo plano; sin él se suspende.

La cámara Android usa Camera2 y permanece en vivo mientras `LiveDetectionPreview` actualiza cajas, nombres y porcentajes del último análisis vigente con recorte `cover`. La hora de análisis explicita el desfase; no se predicen posiciones entre capturas. El inspector conserva la foto exacta con `contain`. La UI/bucle usan cinco segundos de frescura, además del límite configurable de servicio de 15 s por defecto. Las capturas automáticas no llenan el historial ni guardan imágenes por defecto; los metadatos tienen retención limitada.

## Clases, ajustes y pantalla

**Clases de detección: N/22** permite activar/desactivar cada clase o todas. La selección se guarda y filtra antes de CERM, cuadros y avisos; el modelo no se reentrena ni reduce sus salidas. Por voz se admite «desactivar personas», «activar personas» y «seleccionar clases». Excluir una clase implica no recibir sus advertencias.

En **Ajustes de asistencia**, ambos controles de pantalla están activos por defecto. **Mantener pantalla encendida** evita apagado por inactividad con cámara lista; el bloqueo manual sigue disponible. **Continuar con pantalla bloqueada** usa `AssistanceRuntimeService`, con notificación/acción Detener y wake lock. Al ocultarse la actividad se retira el preview, conservando el lector de frames; al volver se restaura. No hay OCR continuo en reposo ni supervivencia garantizada a forzar detención/revocar permisos/cerrar la tarea.

También hay hápticos opcionales, velocidad 0,35–0,65, mensajes breves/detallados y captura directa experimental desactivada por defecto. Esta última convierte planos propios al mismo tensor; su color y orientación por cámara requieren comprobación física.

## Distancias aproximadas

Se conserva el detector YOLO26m Campus22 de 22 clases y el checkpoint existente YOLO26m Depth. No se añaden modelos ni se cambia su tamaño. LFM y Cactus están retirados de código activo, dependencias y APK.

El checkpoint Depth conserva una escala global preentrenada (`cal_a=1`, `cal_b=1.630859375`) aplicada dentro del grafo ONNX. [Ultralytics documenta la escala incluida en los pesos publicados y la calibración específica de cámara](https://docs.ultralytics.com/tasks/depth/#calibrating-the-depth-scale). La procedencia exacta y hashes están en [depth_estimate_provenance.json](../tools/local_inference/artifacts/depth_estimate_provenance.json).

La fusión local publica `depth_status=estimated` y conserva el valor en `distance_raw_m`. `Detection.approximateDistanceM` permite usarlo como estimación en voz, cajas y riesgo. `distance_m` permanece reservado a distancias con calibración de cámara; la salida remota `uncalibrated` no se convierte automáticamente en estimación métrica.

Ejemplo actual: «Cuidado. Obstáculo al frente, a unos 2 metros estimados». Por debajo de un metro: «a menos de un metro estimado», nunca «0 metros». `distance_wording.dart` exige procedencia válida; no inventa metros para una escala desconocida. El riesgo usa umbrales de 1, 2 y 4, posición/clase, conservando cualquier evidencia geométrica de mayor riesgo en clases no contextuales. No hay evaluación de error métrico del S25 ni de USB.

Depth se fusiona en regiones específicas por clase, excluyendo letterbox, filtrando valores inválidos, recortando percentiles 5–95 y tomando el percentil 25. Cada región utiliza hasta aproximadamente 4096 muestras regulares para reducir el coste de ordenar mapas grandes.

## Latencia

Ambas sesiones ONNX Runtime Android 1.23.2 CPU FP32 se reutilizan. Los dos modelos reciben el mismo tensor RGB 1×3×640×640 de la misma captura.

El procesamiento local comparte los píxeles ya decodificados y orientados: prepara el tensor y el JPEG de vista previa en un único isolate, sin volver a decodificar el JPEG intermedio. El letterbox usa acceso directo a bytes y Float32List; mantiene la interpolación y normalización existentes. La decodificación de detecciones y fusión Depth se realizan en un único isolate.

Android ejecuta Depth únicamente cuando el resultado de YOLO contiene alguna detección válida, con el mismo umbral, geometría y recorte que Dart. En escenas vacías devuelve `depth_skipped=true`, `depth_ms=0`; Dart comprueba que no haya detecciones sin mapa. Las capturas con objetos siguen ejecutando ambos modelos, sin reutilizar profundidad de otro frame.

Registro reciente: **159 pruebas aprobadas y una omitida**, analyze sin issues, APK debug ARM64 compilada/instalada. Se observó orientación trasera y una prueba puntual de tres inferencias nuevas con Android en `Dozing`; la última superposición física, audibilidad bloqueada y USB siguen pendientes. Detalle y límites: [cámaras y asistencia](MEJORA_CAMARAS_YOLO.md). [RESPONSIVENESS_VALIDATION.md](RESPONSIVENESS_VALIDATION.md) conserva mediciones anteriores, no una nueva evaluación de estas funciones.

## Ejecutar y compilar

```powershell
. '../../.android_tools/use_build_tools.ps1'
flutter pub get
flutter analyze --no-pub
flutter test --no-pub --reporter expanded
flutter build apk --debug --target-platform android-arm64 --dart-define=INFERENCE_MODE=local --no-pub
adb -d install -r .\build\app\outputs\flutter-apk\app-debug.apk
```

La cámara interna es la preferencia inicial; se cambia durante ejecución. `CAMERA_SOURCE=usb` sigue disponible como preferencia inicial si no existe selección guardada. Detección/Depth local no requieren red. AWS sigue como ruta opcional separada, sin nuevo despliegue. Esta edición documental no ejecuta los comandos anteriores; la última APK release de entrega no equivale al build debug actual.
