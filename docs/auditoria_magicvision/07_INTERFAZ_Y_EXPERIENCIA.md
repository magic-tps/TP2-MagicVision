# Interfaz y experiencia de usuario

## 1. Estructura de pantallas

La aplicación usa una pantalla principal (`VisionWorkspace`) sobre la vista de cámara, con dos paneles adaptables:

1. Cabecera: MagicVision, modo/estado, micrófono/voz, botón SOS y menú.
2. Panel de resultado: “Tu entorno”, “Peligro detectado” o “Texto reconocido”; descripción, recomendación y navegación.
3. Acciones: “¿Qué ves?”/“Leer ahora”, “Pausar/Reanudar”, “Leer un texto”/“Volver al entorno”, Contactos e Historial.
4. Menú: comandos, contactos, historial, ajustes de asistencia, ubicación, hora, fecha y estado de modelos.
5. Paneles/diálogos: cámaras y perfiles, ajustes con 22 clases, captura analizada, contactos/SOS e historial/exportación.

Si la cámara no está lista, se muestra estado y “Reconectar cámara”. La UI cambia entre portrait/landscape mediante `LayoutBuilder` y fue probada en anchos pequeños/texto grande.

## 2. Recorrido principal

1. El usuario abre la app y concede cámara; luego puede conceder micrófono y ubicación cuando corresponda.
2. En modo local, la asistencia visual comienza automáticamente cuando cámara/modelos quedan listos.
3. La cámara permanece en vídeo al recibir resultados. Los cuadros/etiquetas/porcentajes corresponden al último análisis vigente, cuya hora se muestra; pueden desalinearse si se mueve cámara/objeto entre inferencias. **Ver captura con cuadros** abre los píxeles exactos analizados y pausa asistencia hasta cerrar.
4. Las alertas priorizadas se leen por TTS. El usuario puede silenciar, pausar o pedir “¿Qué ves?”.
5. “Leer un texto” cambia a OCR, pausa el bucle y lee el texto reconocido.
6. La voz permite pedir entorno, peligro, lectura, ubicación, ruta, contactos, llamadas, WhatsApp, SOS, fecha/hora, recordatorios y ayuda.
7. **Mantener pantalla encendida** evita apagado por inactividad con cámara lista. **Continuar con pantalla bloqueada** mantiene la asistencia continua en modo peligro mediante servicio/notificación iniciado con la app visible. Sin servicio activo, se suspenden cámaras/voz. La notificación permite detener la asistencia. Cerrar la tarea/forzar detención no conserva la sesión.
8. **Clases de detección: N/22** abre las casillas; las clases desactivadas se omiten de cuadros, resultados y avisos. Se guardan por instalación y pueden cambiarse por voz. Desactivar todas muestra 0/22; el detector mantiene su taxonomía original.

## 3. Estados visibles

| Estado | Respuesta de interfaz |
|---|---|
| Cámara desconectada/conectando/lista | Texto de estado y reconexión. |
| Preparando/enviando/esperando/procesando | Indicador “Observando/analizando”. |
| Resultado vigente | Vídeo con cuadros del último análisis; captura exacta disponible en inspector. |
| Resultado caducado/cancelado | Se limpian captura y cajas; no se narra tarde. |
| Modo lectura | Panel “Texto reconocido”, acción “Leer ahora”. |
| Riesgo alto | Panel/borde rojo y “Peligro detectado”. |
| Ruta activa | Destino/distancia compacta y botón detener. |
| Tres errores seguidos | Asistencia se pausa con instrucción de reanudar. |
| Clases filtradas | Total activo; «sin personas» si se excluye esa clase. |
| Distancia estimada | «Metros estimados» y aviso de aproximación sin calibración. |
| Error de servicio de fondo | Se muestra el error; no se afirma continuidad activa. |

## 4. Interacción por voz

`_listenForCommands` escucha en español con resultados parciales, hasta tres minutos y pausa de cinco segundos. La normalización retira acentos/variaciones para clasificar intención. Comandos implementados incluyen pausar/reanudar, cancelar voz/análisis, consulta de escena/peligro, OCR, ubicación/ruta/mapas, contactos/llamadas/SMS/WhatsApp, SOS, historial/resumen, hora/fecha/repetir, temporizador/recordatorio y ayuda.

Limitaciones:

Órdenes nuevas verificadas en el parser: `desactivar personas`, `activar personas`, `ignorar personas`, `activar clase escalera`, `seleccionar clases`, `clases de detección`; también selección de cámara, cuadros/etiquetas/porcentajes, vibración y mensajes breves/detallados. Las personas activas se agrupan por dirección y su repetición equivalente se espacia 20 s, sin impedir escaladas.

- “onDevice” no garantiza que el paquete de idioma offline exista.
- Ruido, reverberación y voz simultánea TTS/STT no tienen evaluación de campo.
- El parser es basado en reglas; frases no previstas pueden fallar.
- Los temporizadores/recordatorios no persisten tras cierre.

## 5. OCR

El usuario entra al modo lectura, apunta la cámara y activa “Leer ahora” o comando. ML Kit reconoce script latino y el resultado se muestra/lee. Si no hay texto o hay error, se informa. No se encontraron controles de idioma múltiple, selección de región, estabilización, autofocus guiado, corrección de inclinación explícita ni métrica de OCR.

## 6. Navegación y ubicación

La “navegación interna” resuelve un destino por geocodificación y calcula distancia/bearing en línea recta desde actualizaciones GPS. Anuncia cues aproximadamente cada 12 s, considera llegada a ≤18 m y avisa si la distancia aumenta >9 m. No consulta red peatonal, cruces, interiores, obstáculos ni instrucciones giro a giro. “Abrir ruta externa” delega a Google Maps/otra app.

Por tanto, es **orientación direccional experimental**, no navegación accesible certificada. GPS puede degradarse en interiores, edificios altos o campus con caminos no rectos.

## 7. Contactos y SOS

Los contactos pueden agregarse por diálogo o asistente de voz, marcarse como SOS, llamarse o abrirse en WhatsApp. El comando SOS obtiene ubicación, abre un mensaje de WhatsApp y después una URI telefónica. Android y las aplicaciones externas pueden requerir confirmación; el código no demuestra envío automático ni establecimiento de llamada. Sin contacto SOS, informa cómo registrar uno.

No debe describirse como servicio de emergencia garantizado. Depende de permisos, GPS, conectividad, SIM, WhatsApp/app telefónica y acción del usuario.

## 8. Accesibilidad observada

### Implementado

- TTS y STT; botones de al menos 48 px de alto en acciones principales.
- Tooltips en iconos, casillas de clase y textos de estado; falta revisar su uso completo con TalkBack.
- Diseño responsive y pruebas con escala de texto grande.
- Estados textuales además de color/icono.
- Acciones principales visibles y SOS destacado.
- Vibración opcional para peligros prioritarios, velocidad de voz 0,35–0,65 y mensajes breves/detallados persistentes.

### Parcial/no encontrado

- No se encontró auditoría TalkBack completa, orden de foco, roles/labels de todos los controles ni prueba con lector de pantalla real.
- No se encontró contraste WCAG medido ni edición libre de cooldowns. Hápticos/verbosidad sí están implementados, sin estudio de experiencia física con usuarios.
- No hay estudio de usabilidad con personas ciegas/baja visión.
- La vista depende considerablemente de superposición visual para usuarios con visión residual.

## 9. Fallas y recuperación

| Falla | Comportamiento encontrado |
|---|---|
| Permiso cámara denegado | No inicia visión; estado visible. |
| Cámara desconectada | Invalida resultado, anuncia desconexión y ofrece reconectar. |
| Modelo local falla al iniciar | Cámara queda disponible para OCR; detección no. |
| Captura/inferencia vieja | Se descarta, no llega a UI/TTS. |
| Tres fallos continuos | Loop se detiene y pide reanudar. |
| STT/TTS no disponible | Manejo por mensajes/estado; comportamiento por dispositivo NO VERIFICADO. |
| GPS/geocoding falla | Mensaje de imposibilidad; no inventa ubicación. |
| Aplicación externa ausente | `_openExternal` informa fallo. |
| Clase desactivada | Se omite por elección del usuario; se invalida la respuesta previa y no genera alertas. |
| Inicio de FGS rechazado | Mantiene error visible; requiere reactivar con app visible. |

La orientación trasera se comprobó visualmente en el teléfono tras separar la transformación de textura de la de captura. La última APK añadió después la superposición en vídeo: su presencia física quedó pendiente por bloqueo del teléfono, aunque compilación y prueba de widget pasaron. No se extiende esa observación a frontal, USB o todos los giros.

## 10. Funciones que requieren o pueden requerir conexión

| Función | Conectividad |
|---|---|
| YOLO+Depth+CERM local | No requiere Internet una vez instalada. |
| OCR ML Kit | Puede depender de disponibilidad del modelo del dispositivo; offline universal NO VERIFICADO. |
| STT/TTS | Depende de motores/paquetes instalados; offline NO GARANTIZADO. |
| Geocodificación | Frecuentemente requiere servicio/red; implementación del plugin. |
| GPS básico | No exige Internet, pero asistencia/precisión puede variar. |
| WhatsApp/SMS/llamada | Requiere app y conectividad/servicio adecuados. |
| Mapas externos | Generalmente red o mapas offline preinstalados. |
| Inferencia AWS | Sí, HTTPS. |

## 11. Limitaciones en situaciones reales

La cámara monocular puede fallar por oscuridad, glare, vidrio, lluvia, motion blur, oclusión, objetos pequeños y ángulos no representados. El detector solo conoce 22 clases; una ausencia de detección no significa paso libre. Depth no está calibrado. Alertas de ~2 s por ciclo en evidencia debug pueden llegar tarde para caminar. GPS no resuelve interiores ni rutas accesibles. La app debe considerarse apoyo experimental complementario, nunca sustituto de bastón, perro guía, entrenamiento de orientación/movilidad o juicio del usuario.

