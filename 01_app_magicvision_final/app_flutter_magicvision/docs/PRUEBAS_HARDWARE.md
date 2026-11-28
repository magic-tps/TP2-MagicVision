# Protocolo de comprobación física — revisión del 05/11/2026

Este documento describe comprobaciones y su evidencia; **no afirma que toda la tabla se haya ejecutado**. Solo los casos AWS requieren API desplegada. El flujo local no necesita servidor. Pruebas unitarias y compilación no certifican compatibilidad UVC/UAC ni movilidad segura.

| Prueba | Resultado esperado |
|---|---|
| Arrancar sin Arducam | Cámara interna por defecto, salvo selección USB previamente guardada; en ese caso informa desconexión sin cambiar de fuente silenciosamente |
| Conectar OTG | Un permiso USB; preview local tras abrir UVC |
| Denegar permiso y reintentar | Error accesible y botón Reconectar; no bucle de diálogos |
| Desconectar/reconectar repetidamente | Libera interfaz/superficie; reabre sin reiniciar app |
| Fondo sin servicio activo | Cámara/voz suspendidas; reanudación conforme al estado y sin narrar resultados caducados |
| Bloqueo con FGS activo | Capturas nuevas mientras el panel está apagado; notificación/wake lock activos; comprobar audio por separado |
| Detener desde notificación | Detiene asistencia y cámaras ocultas, libera wake lock; no reinicio automático |
| Rotar o cambiar frontal/trasera | Vídeo derecho, sin espejo/rotación duplicados; captura e inferencia con referencia correcta |
| Recibir resultados sobre vídeo | Mantiene textura viva; cuadros/clase/porcentaje del último análisis con `cover`, hora visible e inspector exacto |
| Desactivar Personas | La selección se guarda y no hay personas en cuadros, resultados ni avisos; otras clases siguen funcionando |
| Activar Personas en una multitud | Mensaje agrupado por dirección; situación estable espaciada 20 s, escalada con prioridad |
| Cambiar clases durante inferencia | Descarta respuesta anterior y limpia cuadros/voz previos |
| Distancia estimada | Comunica metros estimados solo con procedencia válida; no inventa calibración |
| Pulsar Que ves varias veces | Una única captura/inferencia activa |
| Endpoint en cero instancias (solo AWS) | Anuncia preparación, mantiene UI disponible y captura solo después de estar listo |
| Cancelar durante preparación/consulta | Botón y «cancelar análisis» descartan el trabajo; no se narra una respuesta posterior |
| Captura supera la ventana | Servicio: límite configurable 15 s por defecto; bucle/UI: 5 s. Se descarta al exceder el límite correspondiente |
| Analizar una escena | JPEG reducido, mismo UUID en API/log, CERM/TTS/historial |
| Mover cámara mientras llega respuesta | Registrar desfase del overlay; no asumir seguimiento entre capturas. Inspector alineado con la foto exacta |
| Desconectar durante captura/subida | Descarta respuesta; error, nunca camino libre simulado |
| Modo avión, API lenta, HTTP 4xx/5xx | Error accesible, interfaz operativa, se puede reintentar |
| Captura sin objetos | Respuesta válida con lista vacía; regla original CERM |
| OCR | Captura de la fuente seleccionada, archivo temporal y eliminación al terminar; sin VLM activo |
| Micrófonos L/R | Comprobar enumeración Android y reconocimiento aislando acústicamente teléfono/USB |
| Desenchufar audio durante STT | Android recupera entrada predeterminada; comandos funcionan |
| SAVE_DEBUG_IMAGES=false | Solo JSONL; no JPEG persistentes de inferencia |
| SAVE_DEBUG_IMAGES=true | Se conserva JPEG reducido para experimento explícito |

El puente UVC consulta modos reales y en automático prefiere hasta 1280×720 cuando existen; puede abrir otro tamaño seleccionado. La captura de análisis se reduce a lado mayor 1280. Verificar montaje, formato y alimentación OTG; IMX219 no determina VID/PID ni compatibilidad del adaptador.

Android puede reconocer un micrófono UAC y enrutarlo automáticamente. `speech_to_text` no expone selección explícita de AudioDeviceInfo ni `EXTRA_AUDIO_SOURCE`; por tanto la enumeración USB no confirma el micrófono efectivo. Si el servicio de reconocimiento no usa ese dispositivo, se conserva el STT con la ruta predeterminada; no se fuerza una entrada abriendo otro AudioRecord. El fallback interno y la ruta real deben comprobarse en el modelo de teléfono/servicio de reconocimiento utilizado.

Registrar teléfono/API, modos, orientación, versiones/hashes y condiciones; añadir datos de infraestructura solo en AWS. UVC/ORT requieren una matriz de compatibilidad, incluidas páginas de memoria cuando corresponda. No registrar secretos, contactos, coordenadas ni capturas privadas en informes públicos.

## Evidencia disponible

- SM-S938U1/API 37: FGS cámara/micrófono y wake lock observados; tres inferencias nuevas en `Dozing`, intervalo corto, antes de los últimos cambios de clases/overlay.
- Orientación de cámara trasera observada derecha tras la corrección. Selector de clases observado; última superposición física aún pendiente por bloqueo.
- Último build debug ARM64 compilado/instalado; 159 pruebas aprobadas y una omitida. Los tests no verifican sonido, colorimetría física ni precisión.
- Pendientes: audio en reposo, STT, frontal/USB/giros completos, continuidad prolongada, energía/temperatura y estudios con usuarios.

Detalle trazable: [MEJORA_CAMARAS_YOLO.md](MEJORA_CAMARAS_YOLO.md). Esta actualización documental no ejecuta nuevas pruebas.
