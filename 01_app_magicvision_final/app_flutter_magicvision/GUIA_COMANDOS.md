# Guia de comandos de MagicVision

Actualizada el **5 de noviembre de 2026** contra `lib/main.dart` y `lib/core/services/assistance_commands.dart`. La ruta predeterminada ejecuta YOLO26m Campus22 y Depth localmente. Las órdenes nuevas de configuración se reconocen como frases completas; el reconocimiento hablado depende del motor e idioma del teléfono.

## Cámara, clases y ajustes

| Frase | Acción |
|---|---|
| `usar cámara trasera` / `usar cámara frontal` / `usar cámara USB` / `usar Arducam` | Selecciona una fuente disponible; si hay varias, pide elegir. |
| `seleccionar cámara` | Abre el catálogo de cámaras y perfiles. |
| `clases de detección` / `seleccionar clases` | Abre los ajustes con las 22 casillas expandidas. |
| `desactivar personas` / `ignorar personas` | Excluye personas de resultados, cuadros y avisos. |
| `activar personas` | Vuelve a incluirlas. |
| `activar clase escalera` / `desactivar puerta de vidrio` | Modifica esa clase; se admite el nombre español exacto. |
| `mostrar cuadros` / `ocultar cuadros` | Cambia rectángulos del vídeo y del inspector. |
| `mostrar etiquetas` / `ocultar etiquetas` | Cambia nombres. |
| `mostrar porcentajes` / `ocultar porcentajes` | Cambia scores del detector. |
| `activar vibración` / `desactivar vibración` | Cambia el complemento háptico. |
| `respuestas breves` / `respuestas detalladas` | Cambia la extensión conservando advertencias e incertidumbre. |
| `ajustes de asistencia` | Abre velocidad de voz, clases, pantalla y captura directa experimental. |
| `activar asistencia` / `reanudar asistencia` / `modo caminar` | Habilita asistencia continua. |
| `pausar asistencia` / `detener asistencia` | Pausa el bucle. |

También puedes tocar **Clases de detección: N/22** y desmarcar **Personas**. La selección se guarda y una clase excluida no avisa aunque pudiera ser peligrosa. Con personas activas se anuncian grupos por dirección, con 20 s para repetir una situación equivalente y excepción por escalada o acercamiento relevante.

Los dos ajustes de pantalla se cambian desde el panel. El botón de bloqueo puede apagar el panel sin detener una sesión cuyo servicio esté activo. La notificación **MagicVision: asistencia activa** permite **Detener**; cerrar la tarea/forzar detención no mantiene la sesión.

## Control de voz

Usa estos comandos cuando la app esta hablando o cuando quieres controlar la sesion:

- `alto`
- `cancelar`
- `silencio`
- `para`
- `detente`
- `repite`
- `comandos`
- `que puedes hacer`

`alto`, `cancelar` y `silencio` cortan la voz de la app. `repite` vuelve a decir la ultima lectura o respuesta importante.

## Vision rapida con YOLO26m

La asistencia continua usa la cámara seleccionada —interna o UVC— y los modelos ONNX locales. **¿Qué ves?** solicita una descripción manual. AWS es una alternativa explícita de compilación y no un requisito de la ruta local.

- `que ves`
- `que hay`
- `describe`
- `reconocer entorno`
- `reconocer alrededor`
- `ver peligro`
- `peligro`
- `bache`
- `hueco`
- `grieta`

Ejemplo de respuesta:

`Cuidado. Persona al frente, a unos 2 metros estimados.`

Es un ejemplo de redacción, no una medición. El panel identifica las distancias como aproximadas y sin calibración. Si no hay estimación válida, no se inventan metros. No detectar objetos no confirma un camino libre.

El modelo reconoce estas clases:

- `person`
- `car`
- `motorcycle`
- `bus`
- `bicycle`
- `stairs`
- `pothole`
- `pole`
- `traffic_sign`
- `obstacle`
- `trash_can`
- `ramp`
- `curb_step`
- `door`
- `glass_door`
- `chair`
- `table_desk`
- `backpack`
- `construction_barrier`
- `handrail`
- `cone`
- `fire_extinguisher`

Cuando presionas **¿Qué ves?**, se solicita una captura reciente, se ejecutan detector/Depth locales y se filtran las clases excluidas antes de CERM. El vídeo continúa; los cuadros y porcentajes pertenecen al último análisis, no a todos los frames del sensor. El inspector abre la imagen exacta y pausa asistencia hasta cerrar.

## Alcance de las descripciones

La descripción actual se construye con detecciones, Depth y reglas CERM. LFM/Cactus no están conectados ni empaquetados en el flujo vigente. Los archivos y guías anteriores de VLM son históricos; no se debe esperar una descarga o descripción generativa desde esas instrucciones.

## Lectura de texto

Usa estos comandos para OCR:

- `leer`
- `lectura`
- `leer ahora`
- `lee ahora`
- `capturar`
- `escanea`

Flujo recomendado:

1. Di `leer`.
2. Apunta al texto.
3. Di `leer ahora`.

## Ubicacion y rutas

Comandos para saber donde estas o iniciar una ruta:

- `dime donde estoy`
- `mi ubicacion`
- `donde estoy`
- `quiero ir a una farmacia`
- `guiame a Plaza de Armas`
- `como llegar al hospital`
- `abrir Maps`
- `abrir ruta en Maps`
- `cancelar ruta`

La app da rumbo y distancia en línea recta, no una ruta accesible giro a giro. `abrir Maps` delega en otra aplicación; no certifica exactitud, accesibilidad ni seguridad de esa ruta.

## Hora y fecha

- `que hora es`
- `hora`
- `que fecha es`
- `que dia es`

## Recordatorios y temporizadores

- `recuerdame tomar agua en diez minutos`
- `recordatorio medicina en una hora`
- `temporizador en cinco minutos`
- `alarma en diez minutos`
- `mis recordatorios`
- `recordatorios pendientes`
- `cancelar recordatorios`
- `que tengo guardado`

## Contactos y SOS

Primero guarda contactos:

- `quiero guardar contacto`
- `agrega contacto mama numero nueve ocho siete seis cinco cuatro tres dos uno`
- `agrega contacto papa numero 987654321`
- `mis contactos`
- `contacto SOS`

Flujo por voz recomendado para Peru:

1. Di `quiero guardar contacto`.
2. La app pregunta el nombre. Responde, por ejemplo: `mama`.
3. La app pregunta el numero. Di solo los 9 digitos del celular peruano, separados: `nueve ocho siete seis cinco cuatro tres dos uno`.
4. La app agrega automaticamente `+51`.
5. La app pregunta si sera SOS. Responde `si` o `no`.

Luego puedes llamar o escribir:

- `llamar a mama`
- `llamar a mama por WhatsApp`
- `mensaje a mama`
- `SOS`

`SOS` intenta usar tu contacto de emergencia si lo tienes guardado.

## Historial

- `historial`
- `ultimos comandos`
- `que tengo guardado`

El historial ayuda a revisar que frases entendio la app.

## Consejos para que entienda mejor

- Di comandos cortos: `analiza imagen`, `que ves`, `leer ahora`.
- Espera medio segundo despues de que la app termine de hablar.
- Evita hablar encima de la voz de la app salvo para decir `alto`, `cancelar` o `silencio`.
- La descripción depende de capturas/inferencia; no hay VLM local que descargar o preparar. Un modelo ocupado o una captura caducada pueden retrasar una respuesta; no se sustituye por una confirmación de paso libre.
- Si el reconocedor de voz falla mucho, instala o activa el idioma espanol offline en el teclado/reconocimiento de voz del telefono.
