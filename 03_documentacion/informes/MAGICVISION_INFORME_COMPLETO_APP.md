# MagicVision: informe completo de la aplicación y del nuevo entrenamiento

> **Estado vigente, 05/11/2026:** consultar la [auditoría integrada actualizada](../../docs/auditoria_magicvision/AUDITORIA_TECNICA_COMPLETA_MAGICVISION.md). Incluye cámara seleccionable/orientada, overlay sin congelar vídeo, filtro persistente de clases, agrupación de personas, distancias estimadas y continuidad con pantalla bloqueada. Última suite registrada: 159 aprobadas y una omitida. Esta revisión no añade entrenamiento ni validación de precisión; el texto de los cortes anteriores se conserva como historia.

> **Actualización posterior, 01/10/2026:** este documento conserva el corte histórico del 22/09. Ahora se usa el checkpoint entrenado `campus22_yolo26m_20260924T095615105578Z`, con 22 clases reales, exportado a ONNX FP32 para el flujo local predeterminado. Se verificó equivalencia PyTorch/ONNX en 40 imágenes de PC; APK y prueba S25 Ultra siguen pendientes. La aprobación del release revisado de datos sigue siendo independiente. Ver [informe total actualizado](INFORME_TOTAL_PROYECTO_MAGICVISION.md) e [informe local con hashes y pruebas](MAGICVISION_LOCAL_INFERENCE_REPORT.md). Las frases históricas sobre entrenamiento bloqueado y ausencia de `best.pt` no describen el checkpoint posterior del 24/09.

> **Actualización técnica:** los apartados de este informe describen la revisión inicial.
> La integración posterior de campus22, Depth, tracking, API v2 y asistencia al caminar está en
> [MAGICVISION_DETECTION_DEPTH_V1.md](MAGICVISION_DETECTION_DEPTH_V1.md).
> El [reporte de ejecución](magicvision_ml_improvement/reports/detection_depth_report.md) distingue
> código probado, entrenamiento bloqueado y pruebas físicas pendientes. El nombre canónico de ID 10
> es ahora `trash_can`; `trash_bin` se conserva como alias explícito de compatibilidad v1.

**Continuación verificada (22/09/2026, hora de Lima):** 204 pruebas Python aprobadas;
Flutter: 69 aprobadas, 1 omitida y análisis estático sin incidencias. Se volvió a ejecutar
YOLO26m-depth preentrenado en la RTX 2070 Max-Q, con mapa 426 × 640 del mismo frame.
La prueba no calibra metros ni entrena Depth. Se corrigió el estado de error del lanzador
cuando el perfilado de batch rechaza la ejecución. YOLO26m campus22 permanece bloqueado
por falta de un release con anotaciones completas aprobadas; no hay un nuevo `best.pt`.
Los logs y resultados actuales están enlazados en el reporte de ejecución anterior.

**Corte: 22/09/2026.** Revisión del código local de `01_app_magicvision_final/app_flutter_magicvision`, del checkpoint disponible y del inventario de datos. No se inspeccionó la APK instalada en el S25 Ultra ni se comprobó el servicio AWS remoto. Una función implementada en esta carpeta no acredita que la versión instalada sea la misma.

## 1. Resultado de la decisión sobre categorías

Se retiraron **cable/extensión, piso mojado/derrame y ascensor** del contrato activo para el próximo entrenamiento. El nuevo contrato es **`magicvision-campus22-v1`, con 22 categorías**. Su configuración activa está en [active_dataset.json](magicvision_ml_improvement/configs/active_dataset.json).

El inventario resultante tiene **24.770 imágenes únicas, 24.773 registros y 82.541 cajas/propuestas geométricas**. Se excluyeron 541 imágenes cuyos únicos objetivos anotados o candidatos eran las clases retiradas y se retiraron 179 cajas de cables. Las imágenes conservadas figuran como reales en los manifiestos; no quedan las imágenes sintéticas de cables/derrames. Las fuentes y los inventarios V4/V5 permanecen como evidencia histórica.

Esto excluye categorías del nuevo detector; **no implica que esos objetos no existan en el entorno ni que la app pueda garantizar detectarlos como “obstáculo”**. Un generador visual podría mencionarlos si aparecen en una foto, pero no contarían como detecciones de las 22 clases de YOLO.

## 2. Qué es y para qué sirve la app

MagicVision es una aplicación de asistencia visual que combina cámara, detección de objetos, reglas de riesgo, descripción de escenas, lectura de texto y salida hablada en español. Incorpora comandos de voz, contactos, acceso a llamadas/mensajería, orientación mediante ubicación, historial y recordatorios.

La implementación principal está en Flutter/Dart, con integración Android para cámara USB y entrada de audio. `pubspec.yaml` declara versión `1.0.0+1` y Dart `^3.9.2`; el número de versión no identifica por sí solo qué APK está instalada.

**La detección actual se solicita por comando o botón.** `continuousAnalysis` está desactivado. La vista previa de cámara no significa que YOLO esté detectando obstáculos continuamente mientras la persona camina.

## 3. Arquitectura y flujo de una captura

```mermaid
flowchart TD
    U[Comando de voz o botón] --> C[Captura de cámara]
    C --> P[Orientación, escalado y JPEG]
    P --> A[API HTTPS y detector YOLO26m en AWS]
    A --> D[Clases, confianza y cajas normalizadas]
    D --> R[Reglas de riesgo CERM en Flutter]
    R --> S[Descripción, recomendación y acción]
    S --> V[Pantalla y voz TTS]
    P --> G[Generador visual opcional]
    D --> G
    G --> V
    C --> O[Lectura OCR con ML Kit]
    O --> V
```

El generador se invoca en la descripción visual explícita, después del análisis de detecciones. La ruta OCR captura su propia imagen. La app guarda identificadores de solicitud y comprueba la coherencia entre la imagen enviada y la respuesta.

## 4. Funciones disponibles en el código

| Función | Entrada y comportamiento | Resultado y límites |
|---|---|---|
| Cámara y vista previa | `UsbCameraSource` seleccionada en `main.dart` | Conexión, desconexión, captura y visualización. Existe `InternalCameraSource`, pero no está seleccionada en ese archivo. |
| Detección de objetos | Captura enviada al detector remoto | Etiqueta, confianza y caja por detección; representación sobre la captura. Requiere el endpoint configurado y conectividad. |
| Análisis de peligro | Clases y geometría de las cajas | Riesgo bajo/medio/alto, descripción, recomendación y acción sugerida. Son reglas, no un modelo entrenado de riesgo. |
| Descripción rápida | “Qué ves”, “qué hay”, “describe”, reconocimiento de entorno | Usa detecciones y CERM, con ubicación izquierda/frente/derecha. No necesita generación de texto para responder. |
| Descripción visual completa | Botón Visual o comando explícito de análisis visual | Añade contexto generado desde la misma captura y pistas YOLO. Depende de la disponibilidad del modelo visual y de la vigencia de la captura. |
| Lectura OCR | “Leer” activa el modo; “leer ahora” captura | Reconoce texto latino mediante ML Kit y lo lee con TTS. No se implementa traducción de documentos. |
| Comandos de voz | Reconocimiento de voz del sistema | Clasificación de comandos mediante normalización y reglas de texto. No es un agente conversacional general. |
| Voz de respuesta | Texto de análisis, OCR y otras acciones | TTS en español, repetición y parada de la voz. La disponibilidad de voces depende del dispositivo. |
| Hora y fecha | Comando de voz | Usa la fecha/hora del dispositivo. |
| Recordatorios y temporizadores | Mensaje y duración en español | Se programan con `Timer` en memoria; no son alarmas persistentes del sistema. No se garantiza su ejecución tras cerrar la app. |
| Contactos | Formulario o asistente de voz de nombre/número/SOS | Guarda contactos propios en preferencias locales; permite listar, eliminar y elegir contacto de emergencia. |
| Llamadas | Nombre de contacto | Abre la aplicación telefónica con un enlace `tel:`. No acredita que la llamada se haya conectado. |
| WhatsApp/SMS | Contacto y texto | Abre WhatsApp con texto preparado; si no puede abrirlo, intenta SMS. No confirma envío ni recepción. |
| SOS | Contacto de emergencia y ubicación disponible | Prepara un mensaje con enlace de ubicación y después abre la llamada. No es un despacho automático de emergencias. |
| Ubicación | GPS/permisos y geocodificación | Informa posición/dirección aproximada; maneja ubicación no disponible. |
| Orientación a un destino | Destino por voz | Geocodifica, calcula distancia y rumbo hacia el destino y da indicaciones periódicas. No calcula un recorrido interior libre de obstáculos. |
| Ruta externa | Destino activo | Abre Google Maps en modo peatonal. |
| Historial | Comandos y resultados del entorno | Conserva hasta 250 entradas en preferencias, permite consultar, exportar y borrar. |
| Registro experimental | Datos del procesamiento | JSONL con latencias, detecciones, riesgo y errores; permite investigar pérdidas entre etapas. |
| Captura para dataset | Opciones explícitas de investigación | Guarda original, JPEG enviado y metadatos permitidos cuando se configura; desactivada por defecto. |

Los botones/paneles incluyen estado de cámara, escucha y procesamiento; análisis del entorno; indicadores de riesgo y dirección; lectura; descripción visual y estado del modelo; contactos; SOS; historial y referencia de comandos. Las cajas de detección en pantalla se limpian a los dos segundos; esto no es seguimiento de objetos entre fotogramas.

## 5. Cámara, audio y preparación de imagen

La rama principal instancia **cámara USB** y consulta la disponibilidad de micrófono USB. Android decide la entrada usada por el reconocedor de voz: detectar un dispositivo USB no demuestra que el audio provenga de él. Existe una fuente interna de micrófono como alternativa del sistema.

`InternalCameraSource` usa la primera cámara trasera disponible y `ResolutionPreset.high`. No selecciona explícitamente la lente principal del S25 Ultra. La diferencia entre el código USB y la cámara interna reportada por el usuario sigue pendiente de contrastar con la APK.

La preparación de inferencia conserva la proporción, corrige la orientación y por defecto limita la imagen a **640 × 640, JPEG 80**. Una captura vertical puede terminar en 360 × 640. El detector no recibe necesariamente la resolución nominal del teléfono. La configuración permite probar tamaños mayores dentro de los límites de la API, pero no se cambió el valor operativo.

Hay estados de conexión, preparación del servicio, captura, carga, procesamiento, resultado, error y cancelación. La configuración predeterminada contempla 10 segundos para la petición ordinaria, hasta 15 minutos para preparación del servicio y una ventana de vigencia de resultados de 15 segundos. Estos son límites del código, no mediciones de latencia garantizadas.

## 6. Detección YOLO: entrada y salida

**Entrada:** JPEG de la captura y un identificador de solicitud. **Salida:** ancho/alto procesados, tiempo de inferencia, identificador, versión del modelo cuando está disponible y una lista de detecciones con `class_id`, `label`, `confidence` y `bbox` normalizada `left/top/right/bottom`.

El checkpoint inspeccionado es **YOLO26m de diez clases**, arquitectura `yolo26m.yaml`. Los contratos actuales de Flutter y Lambda admiten once nombres, incluido `trash_bin`, pero ese soporte de código no añade una categoría a los pesos de diez clases.

La configuración local del artefacto de referencia usa `imgsz=640`, confianza `0.30`, IoU `0.65` y máximo 100 detecciones. No se comprobó que el servicio remoto activo esté usando exactamente ese artefacto.

YOLO aporta clases y cajas. Esta ruta no calcula profundidad métrica, velocidad, trayectorias ni identidad persistente de las personas. La ausencia de detecciones no acredita ausencia de peligros.

## 7. Cómo se determina el riesgo y se redacta la respuesta

`RiskAssessmentService` opera sobre las detecciones recibidas. Las reglas actuales se diseñaron para las clases originales y `trash_bin`; aún no incluyen reglas específicas para todas las nuevas clases del campus.

| Concepto | Regla actual |
|---|---|
| Centro de imagen | Centro horizontal de la caja entre 0,35 y 0,65. |
| Zona inferior | Centro vertical ≥ 0,55 o borde inferior ≥ 0,68. |
| Zona de peligro | Coincidencia de centro e inferior. |
| Proximidad aproximada | Área normalizada ≥ 0,06 o borde inferior ≥ 0,70. No produce metros. |
| Riesgo alto | Escalera; hueco/obstáculo/tacho en zona de peligro; vehículo grande o central según área; o al menos dos detecciones que cumplen las reglas de peligro potencial. |
| Riesgo medio | Persona/bicicleta próxima según la heurística; poste central; señal; vehículo; hueco/obstáculo/tacho fuera de zona de peligro. |
| Riesgo bajo | No se cumple lo anterior. No equivale a “seguro”. |

Para vehículos, la regla alta usa área ≥ 0,18 o caja central con área ≥ 0,08. Para la narración espacial, el centro horizontal menor de 0,38 se expresa como izquierda, mayor de 0,62 como derecha y el resto como frente. Son umbrales diferentes de la zona central de riesgo.

La descripción enumera hasta cinco detecciones y avisa cuántos objetos adicionales hay. El resumen de objetos también agrupa cantidades por clase. La confianza mostrada es un promedio de hasta cinco detecciones ordenadas por prioridad; **no es la probabilidad de que el camino sea seguro**.

La salida incluye `riskLevel`, `description`, `recommendation`, `suggestedAction`, `detectedObjects`, `confidence`, `timestamp` y `source`. Si no hay detecciones, el texto aclara que eso no confirma un camino libre. No se estima “se está acercando” a partir de seguimiento temporal.

## 8. Generación de mensajes: input y output actuales

Hay dos mecanismos distintos:

1. **Mensaje rápido:** detecciones → reglas CERM → texto construido con plantillas, clase, posición y cantidades → TTS.
2. **Mensaje visual generado:** el JPEG exacto analizado por YOLO + instrucciones en español + resumen de las detecciones de esa captura → modelo visual → texto → combinación con el resultado CERM → TTS.

El prompt pide como máximo dos frases, priorizar posición y obstáculos, tratar las detecciones como indicios y no inventar distancia, movimiento, sentido de escaleras ni paso libre. Las instrucciones reducen ciertos errores, pero no garantizan que el generador no invente contenido.

El modelo local configurado es **LFM2-VL-1.6B mediante Cactus**. Si se define `MAGICVISION_VLM_ENDPOINT`, se utiliza el cliente remoto configurado para **LFM2.5-VL-450M**. No se verificó cuál está ejecutando la APK del usuario. El código contempla instalación, copia del modelo incluido, migración, calentamiento y consulta de estado. La especificación de assets del modelo local declara 694 archivos y unos 2,12 GB; es una declaración del código, no una nueva comprobación de la APK.

El resumen ya no aplica los antiguos umbrales extra de 0,65 para personas y 0,55 para otras clases: los mínimos adicionales están en cero y las detecciones ya vienen filtradas por el servidor. El VLM ahora recibe la misma imagen procesada; si el resultado pierde vigencia o se cancela, puede descartarse. La narración combina evidencia de YOLO con “Contexto visual”; ese texto generado no se convierte automáticamente en cajas o etiquetas del dataset.

## 9. Ubicación y navegación

Se implementan permisos, solicitud de GPS, recuperación condicionada de posición previa, geocodificación y búsqueda textual de destino. La orientación interna calcula distancia al destino y rumbo, usando la dirección de movimiento cuando es confiable o puntos cardinales como alternativa. Emite indicaciones con un intervalo mínimo de 12 segundos y considera llegada a la zona dentro de 18 metros.

**No hay un mapa interior de la universidad, localización por piso ni planificación de un camino accesible entre aulas.** La dirección al destino no prueba que exista un paso directo. Google Maps se abre como aplicación externa para una ruta peatonal. Esta función no sustituye la detección de obstáculos, que sigue siendo bajo demanda.

## 10. Backend, almacenamiento y comunicaciones

El proyecto contiene API FastAPI para Lambda y un servidor de inferencia Flask compatible con SageMaker. Hay soporte para inferencia directa y trabajos asíncronos, preparación del servicio, consulta de estado y cancelación. La app valida el esquema de respuesta, identificador, dimensiones y límites de las cajas. El servidor contrasta las etiquetas del paquete con las del checkpoint al cargarlo.

El cliente YOLO requiere una URL HTTPS en `API_BASE_URL`. No hay un detector YOLO local activo en el flujo principal inspeccionado. OCR y el VLM local pueden procesar localmente, pero el flujo actual de descripción visual completa solicita primero la detección remota; **la app completa no funciona íntegramente sin Internet**.

Contactos e historial se guardan en preferencias locales. Los registros experimentales usan `experiments/inference.jsonl` con rotación de aproximadamente 10 MB y un archivo anterior. Las imágenes de depuración se guardan solo si se activa esa opción. Las capturas temporales para OCR/VLM se eliminan al finalizar el consumidor.

El modo dataset exige `CAPTURE_DATASET`, confirmación de consentimiento y IDs válidos de sesión/recorrido; guarda hasta 100 capturas en la implementación actual. Elimina metadatos privados JPEG y conserva una lista limitada de campos. Esto no elimina rostros ni otros datos visibles en los píxeles. La app solicita cámara, micrófono, Internet y ubicación; el manifiesto Android de esta variante requiere USB host.

## 11. Las 22 categorías del próximo detector

Estos son **conteos del inventario candidato**, no del modelo entrenado ni de un split aprobado. Una imagen puede aparecer en varias filas y las cajas derivadas siguen requiriendo revisión.

| ID nuevo | Categoría | Imágenes con cajas | Cajas/propuestas |
|---:|---|---:|---:|
| 0 | Persona | 7.837 | 27.987 |
| 1 | Automóvil | 2.527 | 7.611 |
| 2 | Motocicleta | 1.104 | 2.065 |
| 3 | Bus | 1.106 | 1.802 |
| 4 | Bicicleta | 1.125 | 2.487 |
| 5 | Escalera | 2.476 | 2.995 |
| 6 | Hueco/bache | 4.546 | 9.173 |
| 7 | Poste | 616 | 1.020 |
| 8 | Señal de tránsito | 2.118 | 4.954 |
| 9 | Obstáculo genérico | 1.133 | 2.096 |
| 10 | Tacho de basura | 1.402 | 2.220 |
| 11 | Rampa | 129 | 143 |
| 12 | Desnivel/bordillo | 500 | 738 |
| 13 | Puerta | 511 | 715 |
| 14 | Puerta de vidrio | 500 | 2.060 |
| 15 | Silla | 617 | 3.058 |
| 16 | Mesa/escritorio | 731 | 1.590 |
| 17 | Mochila | 500 | 829 |
| 18 | Barrera de obra | 1.013 | 2.715 |
| 19 | Pasamanos | 400 | 633 |
| 20 | Cono | 1.218 | 5.337 |
| 21 | Extintor | 225 | 313 |

Los IDs 0–17 se conservaron; barrera cambió de 20 a 18, pasamanos de 21 a 19, cono de 23 a 20 y extintor de 24 a 21. Se remapearon las etiquetas en archivos nuevos: **no basta con borrar tres nombres de un YAML de 25 clases**. [Mapeo exacto](magicvision_ml_improvement/datasets/campus22_v1/class_mapping.json).

Quedan 541 registros sin cajas que requieren revisión, incluidos 69 candidatos de conos. No son negativos aprobados. Hay tres grupos heredados de duplicados exactos con variantes de anotación, y 285 grupos con particiones de origen distintas pendientes de resolver. Las fuentes conservan las condiciones de uso documentadas en [V4](../diseno_dataset/MAGICVISION_AMPLIACION_CAMPUS_V4.md) y [V5](../diseno_dataset/MAGICVISION_AMPLIACION_CAMPUS_V5.md); cambiar el número de clases no modifica esas condiciones.

## 12. Entrenamiento con YOLO26

**Sí: se preparó YOLO26m para las 22 categorías.** Se conserva esta familia y tamaño para comparar con el modelo anterior. La documentación oficial admite entrenamiento de YOLO26 sobre datasets propios; no demuestra que el nuevo dataset de MagicVision vaya a obtener una precisión específica. [Documentación YOLO26](https://docs.ultralytics.com/models/yolo26/).

La configuración inicial usa 640 píxeles, batch 4, hasta 100 épocas, paciencia 20, AdamW, semilla 42, AMP y aumentos moderados sin inversión vertical. Son parámetros iniciales; batch y latencia deben medirse durante entrenamiento. [Configuración](magicvision_ml_improvement/training/campus22_yolo26.yaml).

Se volvió a comprobar el entorno: **RTX 2070 Max-Q, aproximadamente 8 GiB VRAM, CUDA disponible, PyTorch 2.11.0+cu128 y Ultralytics 8.4.56**. No se cambió el entorno CUDA del backend AWS. [Auditoría de hardware](magicvision_ml_improvement/reports/campus22_hardware.json).

Se ejecutó una prueba de transferencia de diez a 22 clases: **756 tensores compatibles copiados y 12 inicializados**. No entrenó épocas ni guardó un checkpoint de producción. [Evidencia](magicvision_ml_improvement/reports/campus22_transfer_probe.json).

El comando de entrenamiento se ejecutó hasta su validación previa y se detuvo con **`ready: false`**: hay **0 imágenes aprobadas con cobertura completa**, y no se pudo liberar una división válida. La carpeta `campus22_release_v1` contiene el YAML y el reporte de esa comprobación, con cero imágenes liberadas; no es un dataset listo. [Resultado del intento](magicvision_ml_improvement/reports/campus22_training_preflight.json).

Para completar el entrenamiento faltan corrección de cajas y etiquetas omitidas, revisión de procedencia, resolución de grupos y una división con todas las clases representadas. Después deben medirse precision, recall y mAP por clase y latencia sobre imágenes reservadas; las capturas del S25 Ultra son necesarias para contrastar el problema original. No se debe seleccionar el modelo o umbrales usando el test final. [Validación de Ultralytics](https://docs.ultralytics.com/modes/val/).

## 13. Qué falta para llevar las 22 clases a la app

1. Completar la revisión y entrenar/evaluar el candidato YOLO26m de 22 clases.
2. Adaptar coordinadamente `detectionClassNames` en Flutter, `LABELS` de la API, etiquetas del paquete de inferencia, traducciones, resumen para voz y reglas CERM para las clases nuevas.
3. Empaquetar el checkpoint seleccionado y comprobar el contrato completo de respuesta. Los contratos actuales de once clases rechazarían parte de las detecciones nuevas.
4. Validar la cámara interna/lente, la APK y el endpoint que realmente usa el S25 Ultra, con capturas reales y registro de cada etapa.
5. Comparar el modelo anterior y el candidato en las mismas escenas reservadas antes de sustituir el servicio.

El aumento del dataset y la eliminación de tres clases no realizan estos cambios de despliegue automáticamente. Tampoco corrigen por sí solos los límites de resolución, iluminación o encuadre.

## 14. Verificación realizada y archivos entregados

Se comprobaron todas las etiquetas proyectadas a 22 clases y la existencia de sus imágenes: **0 errores**. La decodificación de píxeles se hereda de la auditoría V5; no se repitió una evaluación del detector sobre esas imágenes. Pasaron **91 pruebas automatizadas** del pipeline, incluidos remapeo, conservación de fuentes, editor de 22 clases, bloqueo de datos sin revisión y detección de cambios posteriores a una revisión. [Pruebas](magicvision_ml_improvement/reports/campus22_tests.xml).

No se ejecutó una nueva prueba integral en teléfono ni se recompiló una APK en esta tarea. Las métricas históricas de la época 50 del detector anterior (precision 0,68426 y recall 0,55655) no son resultados del dataset de 22 clases. Las nuevas métricas quedan pendientes del entrenamiento.

- [Inventario activo](magicvision_ml_improvement/datasets/campus22_v1/manifest.jsonl).
- [Calidad, exclusiones y conteos](magicvision_ml_improvement/datasets/campus22_v1/quality.json).
- [Distribución de clases](magicvision_ml_improvement/datasets/campus22_v1/distribution.csv).
- [Editor de 110 imágenes para las 22 clases](magicvision_ml_improvement/datasets/review_campus22_batch01/index.html), sin aprobaciones automáticas.
- [Procedimiento de revisión y entrenamiento](../diseno_dataset/MAGICVISION_CAMPUS22_ENTRENAMIENTO.md).

## 15. Fuentes principales del informe

Todos los enlaces siguientes apuntan al código inspeccionado:

- [Interfaz, comandos, OCR, VLM, contactos, navegación y recordatorios](01_app_magicvision_final/app_flutter_magicvision/lib/main.dart).
- [Coordinación de captura, inferencia y registros](01_app_magicvision_final/app_flutter_magicvision/lib/core/services/vision_analysis_service.dart).
- [Reglas CERM](01_app_magicvision_final/app_flutter_magicvision/lib/core/services/risk_assessment_service.dart) y [geometría de detecciones](01_app_magicvision_final/app_flutter_magicvision/lib/core/models/detection_result.dart).
- [Configuración de imagen y tiempos](01_app_magicvision_final/app_flutter_magicvision/lib/core/config/inference_image_config.dart).
- [Cliente AWS](01_app_magicvision_final/app_flutter_magicvision/lib/core/services/aws_object_detection_service.dart), [API](01_app_magicvision_final/app_flutter_magicvision/backend/lambda/api.py) y [servidor YOLO](01_app_magicvision_final/app_flutter_magicvision/backend/sagemaker/serve.py).
- [Capturas de investigación](01_app_magicvision_final/app_flutter_magicvision/lib/core/services/capture_archive.dart) y [registro experimental](01_app_magicvision_final/app_flutter_magicvision/lib/core/services/experimental_logger.dart).
- [Cámara interna alternativa](01_app_magicvision_final/app_flutter_magicvision/lib/camera/internal_camera_source.dart) y [entrada de audio](01_app_magicvision_final/app_flutter_magicvision/lib/audio/audio_input_source.dart).
