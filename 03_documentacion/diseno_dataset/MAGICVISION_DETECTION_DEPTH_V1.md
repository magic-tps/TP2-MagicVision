# MagicVision Detection + Depth V1

Implementación local del 22/09/2026. **El detector campus22 todavía no está entrenado y las distancias todavía no están calibradas con la cámara real.** El código y las pruebas de integración no acreditan el funcionamiento de la APK instalada ni del endpoint AWS remoto.

## Arquitectura implementada

```mermaid
flowchart TD
    A[Cámara USB o interna: captura identificada] --> B[JPEG orientado y reducido]
    B --> C[FastAPI / Lambda: v2/inference]
    C --> D[SageMaker: un proceso y un lock]
    D --> E[YOLO26m Detection campus22]
    D --> F[YOLO26m Depth preentrenado]
    E --> G[Fusión del mismo frame: ROI y percentiles]
    F --> G
    G --> H[Calibración de cámara o distancia métrica nula]
    H --> I[Flutter: tracking por sesión y cámara]
    I --> J[RiskEngine y orden de alertas]
    J --> K[Cooldown y TTS]
```

El detector y Depth reciben el mismo objeto de imagen RGB después de orientar el JPEG.
Se conservan request_id, frame_id, timestamp, camera_id, resolución y SHA256 de píxeles.
Una diferencia de identidad o tamaño se rechaza; no se estira un mapa de origen desconocido.
Lambda contrasta también el hash de los píxeles en los flujos síncrono y asíncrono.
Los trackers viven en Flutter por sesión; no se mezclan estados de usuarios en SageMaker.

## Contrato y dataset

Fuente: `magicvision_ml_improvement/configs/active_dataset.json` y `datasets/campus22_v1/class_mapping.json`.
Contrato `magicvision-campus22-v1`: IDs 0–21, con `trash_can=10`, `construction_barrier=18`,
`handrail=19`, `cone=20`, `fire_extinguisher=21`. Los 22 nombres y prioridades están en
`configs/detection_depth_policy.json`; `scripts/sync_campus22_contract.py` genera los archivos de backend y Dart.
La prueba de paridad contrasta estas copias contra el dataset activo.

Se corrigió el nombre previo `trash_bin` a `trash_can` sin alterar IDs, imágenes o cajas.
La API v1 acepta explícitamente el alias histórico en ID 10; v2 exige el nombre canónico.
Los datasets anteriores y sus checkpoints conservan sus contratos históricos.
Cables, pisos mojados y ascensores siguen excluidos del objetivo campus22.

Inventario candidato: **24.770 imágenes únicas, 24.773 registros y 82.541 cajas/propuestas**.
Auditoría completa: 0 errores de archivos/etiquetas y 0 errores de píxeles/hash; **541 registros
sin cajas**, **0 revisiones completas aprobadas**, **285 grupos con particiones de origen distintas**.
No se certificó que todas las instancias estén anotadas ni se resolvieron las particiones.
El intento de release canónico `datasets/campus22_release_depth_v1` contiene cero imágenes liberadas:
no existe todavía una división final apta para entrenamiento, validación o test.

Puertas: door 511 imágenes/715 cajas; glass_door 500/2.060 propuestas.
La muestra visual confirma casos acristalados dentro de door y fragmentación de puertas en cajas
derivadas de máscaras. Ver `reports/door_glass_door_visual_observations.md`.
Se creó un editor con 100 imágenes en `datasets/review_campus22_doors_v2/index.html`.
No se aprobaron ni inventaron anotaciones.

## Entrenamiento y evaluación preparados

Base descargada: `models/yolo26m.pt`, Detection, transferencia; Depth se mantiene separado.
Configuración inicial conservada: 640, 100 épocas, paciencia 20, batch 4, AdamW, semilla 42, AMP.
`training/campus22.py train` ejecuta el preflight antes de cargar GPU y no inicia épocas si falla.
Si el release es aprobado, `training/batch_probe.py` estima batch con margen de memoria; el entrenador
usa como máximo el batch configurado. El perfilador no garantiza un máximo universal.
**No se midió batch de entrenamiento ni se iniciaron épocas en este corte porque el release está bloqueado.**

Resume exige un `last.pt` campus22 y el mismo hash de manifiesto registrado al inicio del entrenamiento.
El checkpoint anterior de diez clases no se renombra a 22 clases ni sustituye automáticamente.
`evaluation/compare_campus22.py` prepara comparación en exactamente las mismas imágenes reservadas
a 640/768/960, con precision, recall, F1, AP50/AP50–95, FP/FN por clase, matriz completa y submatriz
door/glass_door/background. Su AP usa el protocolo de interpolación de 101 puntos documentado por
el evaluador; no se equipara a las métricas históricas de Ultralytics. Las clases no soportadas por
el detector anterior son carencias de cobertura. El test final se habilita expresamente después
de seleccionar configuración en validación. Las curvas de entrenamiento/validación las producirá
Ultralytics cuando realmente se entrene; hoy no existen curvas nuevas ni un nuevo best.pt.

## Depth, fusión y calibración

`backend/sagemaker/detection_depth.py` implementa DepthEstimator y UltralyticsDepthEstimator.
Se descargó y ejecutó realmente `yolo26m-depth.pt` con Ultralytics 8.4.159 en un entorno aislado.
El entorno anterior con 8.4.56 permanece intacto. No se entrenó Depth.
El peso se selecciona con `DEPTH_MODEL_PATH`; admite variantes n/s/m/l/x descargadas explícitamente.

Se validan forma H×W, resolución, NaN, infinitos, valores negativos y extremos.
Se excluyen valores fuera de 0,02–150 en la escala de salida y se registra la fracción válida.
La ROI se define dentro de cada caja normalizada: parte inferior central para contacto con el suelo,
franja inferior para stairs y zona central de la superficie para door/glass_door.
Se recortan percentiles 5–95 y outliers por MAD; se conservan p25 y p50, con p25 como configuración inicial.
No se calcula la media de toda la caja. Esta selección es una hipótesis inicial, no una distancia
al primer escalón ya validada experimentalmente. En vidrio el modelo puede estimar el fondo,
no la superficie transparente: se marca esa incertidumbre y se mantiene prioridad geométrica alta.

`distance_raw_m` conserva el nombre solicitado en el contrato, pero es una **salida cruda sin garantía
de metros reales**. `distance_m` solo se rellena si el perfil está validado y coincide en cámara,
modelo Depth, versión de política y resolución. La corrección usa exp(a·log(raw)+b).
La [documentación oficial de Depth](https://docs.ultralytics.com/tasks/depth/) describe la calibración
de escala; no se presupone precisión física por cargar un modelo preentrenado.

`scripts/calibrate_depth.py` exige mediciones reales identificadas, separa sesiones de ajuste y
validación, calcula MAE, RMSE, MAPE, bias y error absoluto mediano por clase y rango.
Un ajuste exitoso **no aprueba automáticamente** un perfil. La aprobación explícita debe identificar
el CSV por hash, revisor, evidencia y criterios de aceptación. La plantilla está vacía.
No hay perfiles validados para USB ni S25 Ultra; sus errores métricos son desconocidos.

## Tracking, riesgo y voz

Tracking por IoU y clase, con asociación uno a uno, vencimiento a 3 s y rechazo de frames repetidos
o fuera de orden. Cada track conserva cajas, confidencias, distancias, primera/última aparición y
último aviso en el cliente. Ventana inicial de cinco muestras; mediana móvil o EMA configurable.
`approaching` requiere tres muestras, al menos 800 ms y reducción de 0,4 m; no expresa velocidad
física ni distingue por sí solo movimiento del objeto del movimiento de la cámara.
Una distancia inválida limpia el historial métrico para no repetir datos antiguos.

CERM y modo caminar comparten CampusRiskEngine y la política generada. Los umbrales iniciales
son <1 m critical, <2 high, <4 medium; objetos contextuales se mantienen low.
El corredor central de la imagen es una aproximación geométrica, no una ruta reconstruida en 3D.
Puertas centrales grandes elevan prioridad incluso sin distancia; un extintor lateral no desplaza
una puerta de vidrio peligrosa. La confianza contribuye al orden, no certifica la seguridad.
TTS conserva decimales internamente y dice «aproximadamente 2 metros» o «menos de un metro».
Sin calibración, menciona clase y posición sin inventar metros. Se retiró la fórmula antigua
que convertía área/altura de caja en metros en la narración auxiliar.

AlertManager aplica cooldown inicial de 7 s por track/clase, permite aumentos de riesgo o reducción
sustancial de distancia, y entrega como máximo un peligro crítico y un segundo objeto por ciclo.
No se declara una ruta segura por ausencia de detecciones.

## API, AWS y Flutter

Se conserva `/v1/inference`, warmup, polling y cancelación. Nueva ruta `/v2/inference` multipart:
image, request_id, frame_id, timestamp y camera_id. La respuesta contiene las 22 clases, identidad,
profundidad cruda/calibrada, riesgos geométricos y tiempos medidos. El seguimiento temporal final,
suavizado y cooldown se calculan en Flutter; el servidor devuelve track_id nulo y approaching false
porque es independiente entre peticiones. No se presenta ese resultado del servidor como tracking.

SageMaker aloja ambos modelos en un proceso y serializa peticiones. La variante `Dockerfile.depth`
utiliza el entorno moderno de Depth y exige un checkpoint Detection campus22 auténtico.
La imagen histórica CU118 se conserva. La variante nueva no ha sido desplegada en AWS.
La evidencia de construcción y pruebas actual está en el reporte final; no reutilizar como evidencia
los archivos `docker-tested` de la entrega anterior.

Flutter soporta las 22 clases, parser v2, perfil de cámara, Depth y política común. El modo caminar
arranca desactivado; botón «Asistencia al caminar» o «activar asistencia» lo inicia y «detener asistencia»
lo detiene. Solo hay una captura/petición en vuelo, se descartan respuestas antiguas y se detiene al
entrar a OCR, desconectar cámara, salir de primer plano o acumular tres errores.
La preparación del endpoint se reutiliza durante la sesión y se invalida tras errores/desconexión.
El archivo de captura con consentimiento conserva detecciones, estimaciones y metadatos técnicos.

Configuración de compilación: `ENABLE_DETECTION_DEPTH=true` para v2; `CAMERA_SOURCE=internal`
para cámara interna, `usb` por defecto; `CAMERA_PROFILE_ID` distingue la cámara/lente real.
`WALKING_ANALYSIS_INTERVAL_MS` admite intervalos desde 200 ms, con 1000 ms inicial.
No se activa Depth contra el checkpoint anterior: el servidor rechaza esa incompatibilidad.

OCR sigue separado. VLM permanece como contexto y recibe evidencia del mismo frame de YOLO;
se filtran afirmaciones métricas, movimiento, ruta libre y estado de puerta antes de narrarlas.
Ese filtro lingüístico no demuestra ausencia universal de alucinaciones; el canal de alertas
de riesgo y metros usa datos estructurados, no texto del VLM.

## Rendimiento y límites

Se midieron seis imágenes locales con **el detector anterior de diez clases**, más Depth m,
sin calibración y sin HTTP. Promedio total: secuencial 124,10 ms, concurrente 96,21 ms.
Los recíprocos 8,06 y 10,39 son capacidad de procesamiento de esa prueba, no FPS de la app.
El modo concurrente no se habilitó en producción. Ver todos los tiempos y memoria en
`reports/detection_depth_benchmark.json` y su alcance explícito.

La frecuencia real depende de captura, red, endpoint frío, procesamiento, TTS y batería.
Intervalos objetivo de 1000/500/333/200 ms implican aproximadamente 60/120/180/300 solicitudes
de inferencia por minuto si se alcanzaran; son cálculos, no mediciones del teléfono. Async agrega
polling y operaciones S3. No se estimó precio monetario ni se aumentó uso de nube durante pruebas.

Faltan anotación completa, resolución de grupos, entrenamiento y evaluación del nuevo detector,
capturas físicas con distancia de referencia, calibración por cámara y recorrido real con batería/red.
El vidrio, la oclusión, la perspectiva y la asociación por IoU siguen siendo limitaciones importantes.

## Reproducción desde D:\Escritorio\Tesis

```powershell
$mvPython = 'magicvision_ml_improvement/.venv_depth/Scripts/python.exe'
& $mvPython magicvision_ml_improvement/scripts/sync_campus22_contract.py
& $mvPython magicvision_ml_improvement/training/campus22.py check
& $mvPython magicvision_ml_improvement/training/campus22.py train
# Solo después de revisar y aplicar decisiones a un manifiesto nuevo:
# & $mvPython magicvision_ml_improvement/training/campus22.py release --manifest <revisado.jsonl> --output <release_nuevo>
# & $mvPython magicvision_ml_improvement/training/campus22.py train --data <release_nuevo/data.yaml>
# & $mvPython magicvision_ml_improvement/training/campus22.py train --data <release_nuevo/data.yaml> --resume <run/weights/last.pt>
& $mvPython -m pytest magicvision_ml_improvement/tests 01_app_magicvision_final/app_flutter_magicvision/backend 01_app_magicvision_final/app_flutter_magicvision/scripts/aws -q
```

`check/train` devuelven un estado no exitoso deliberadamente mientras no haya release aprobado.
Para Flutter, ejecutar `flutter test --no-pub` y `flutter analyze --no-pub` desde la carpeta de la app.
La situación exacta de pruebas, Docker y bloqueos está en [el reporte de ejecución](magicvision_ml_improvement/reports/detection_depth_report.md).
