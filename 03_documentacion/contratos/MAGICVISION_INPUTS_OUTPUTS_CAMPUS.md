# MagicVision: entradas y salidas en un entorno universitario

> Catálogo de la versión previa a la mejora. Las reglas y mensajes se modificaron posteriormente; estos ejemplos y su Excel no representan todas las salidas actuales. Consultar [MAGICVISION_MEJORA_MODELO_REPORTE.md](MAGICVISION_MEJORA_MODELO_REPORTE.md) para los cambios verificados.

Documento para revisión del profesor. Basado en el código disponible el 20/09/2026.

El INPUT actual del generador visual es una nueva imagen de cámara, instrucciones y un resumen textual de las detecciones recientes de YOLO. Su OUTPUT es texto de descripción. La aplicación combina después ese texto con el análisis de riesgo CERM y lo convierte a voz.

Se documentan las diez clases configuradas, las trece plantillas definidas en CERM (doce alcanzables con las clases y rangos normales), 42 casos de campus, estados de fallo y límites de cobertura. Las imágenes y las frases generativas posibles no forman una lista finita: esta es una cobertura por clases y ramas del programa con escenarios representativos, no un catálogo de todas las escenas o combinaciones físicas.

**Evidencia:** los casos son sintéticos. No se ha capturado ninguna imagen dentro de la universidad ni ejecutado YOLO, VLM o la app para producir estas filas. Los mensajes CERM se deducen de detecciones explícitas mediante el generador documental existente, cotejando sus plantillas con el código. Los textos VLM son ejemplos redactados para explicar qué podría producir; deben sustituirse por salidas observadas en una evaluación real.

El lugar (aula, biblioteca, patio) es contexto del ensayo. No es una variable que la aplicación envíe al generador, ni evidencia de que reconozca ese lugar.

## 1. Flujos actuales

| Flujo | INPUT | Detalle | OUTPUT |
| --- | --- | --- | --- |
| Modo rápido | Captura de cámara → YOLO → CERM | Clases, confianza y cajas normalizadas | Riesgo, descripción, recomendación y acción; voz con plantilla |
| Generador visual | Nueva imagen + prompt + resumen textual de YOLO reciente | No recibe bbox, riesgo, distancia ni acción de CERM como campos | Texto libre de descripción; máximo dos frases solicitado por prompt |
| Mensaje completo | Resultado CERM disponible + texto del generador | Se combinan después de generar | Confirmado por YOLO: … Objetos: … Recomendacion: … Contexto visual: … |
| Lectura OCR (separada) | Imagen capturada en modo lectura | Texto visible, si el OCR lo reconoce | Texto reconocido leído en voz alta; no usa el generador visual |

## 2. Todos los componentes de la entrada al generador

| Elemento | Comportamiento actual |
| --- | --- |
| Imagen | Nueva captura, enviada como ruta local o como imagen base64 al endpoint. No es necesariamente el mismo fotograma usado por YOLO. |
| Resumen de YOLO | Detecciones recientes (ventana de 2 s), filtradas por confianza; máximo tres tipos de objetos, ordenados por cantidad. No se envían coordenadas. |
| Umbrales del resumen | Persona ≥ 0.65; pothole/bache ≥ 0.30; las otras ocho clases configuradas ≥ 0.55. Son filtros del resumen VLM, no umbrales de las reglas CERM. |
| Modelo remoto | LiquidAI/LFM2.5-VL-450M; temperature 0.1, top_p 0.9, max_tokens 110. Requiere endpoint configurado. |
| Modelo local | LiquidAI/LFM2-VL-1.6B; temperature 0.2, topP 0.9, maxTokens 110. Requiere archivos y carga disponibles. |
| Prompt de sistema remoto | Eres una asistente visual para una persona con baja vision. Prioriza seguridad peatonal, obstaculos, personas, vehiculos, escaleras, huecos, postes y senales. Responde en espanol latino, natural, concreto y sin inventar. |
| Prompt de sistema local | Eres una asistente visual para una persona con baja vision. Describe solo lo que puedas inferir de la imagen. Responde en espanol latino con una frase corta y util. |
| Salida del modelo | Texto libre, limpiado de espacios y algunos prefijos. El máximo de dos frases es una instrucción, no una validación estricta; el límite de tokens puede truncar. |
| Qué sabe de la universidad | El prompt actual no identifica la universidad, pabellón, aula ni plano. Esos lugares son contexto del caso de prueba, no campos enviados al modelo. |

Prompt de usuario actual, con el resumen insertado al final:

```text
Describe esta escena para una persona con baja vision. El detector YOLO26m es la fuente confiable de objetos; no lo contradigas. Si agregas algo no confirmado por YOLO, dilo como posible y solo si es evidente. No inventes objetos, personas, vehiculos, huecos, escaleras ni senales. Responde en espanol latino, natural, seguro y en maximo dos frases. Prioriza ubicacion espacial, paso libre, obstaculos y accion peatonal. Si ves dos personas, empieza con "Veo dos personas" y luego ubica a cada una con izquierda, derecha o al frente. No expliques el analisis. {RESUMEN_YOLO}
```

Los ejemplos de resumen conservan el texto real del código: puede aparecer `2 persona`, `stairs`, `bicycle`, `pole`, `obstacle` o `traffic sign`. El resumen no traduce todas las clases ni pluraliza todas las etiquetas. El generador recibe ese texto y la imagen para redactar la descripción.

Entre clases con la misma cantidad no hay un criterio explícito de desempate. Puede variar el orden y, si hay más de tres tipos, qué clases empatadas entran en el resumen. Las filas muestran un orden posible; esta variación no cambia las reglas CERM.

## 3. Clases y reglas que determinan el resultado rápido

Las reglas de esta tabla suponen una única detección. En una escena con varios objetos se aplica la prioridad y la regla de múltiples peligros.

| Clase | Nombre | Riesgo si aparece sola |
| --- | --- | --- |
| person | Persona | Cerca: medio; resto: bajo |
| car | Auto | Área ≥ 0.18, o central y área ≥ 0.08: alto; resto: medio |
| motorcycle | Motocicleta | Misma regla de vehículos |
| bus | Bus | Misma regla de vehículos |
| bicycle | Bicicleta | Cerca: medio; resto: bajo |
| stairs | Escalera | Alto, cualquiera sea su posición o área |
| pothole | Hueco | Central e inferior: alto; resto: medio |
| pole | Poste | Central: medio; resto: bajo |
| traffic_sign | Señal de tránsito | Medio |
| obstacle | Obstáculo genérico | Central e inferior: alto; resto: medio |

| Concepto | Regla actual |
| --- | --- |
| Área | (right-left) × (bottom-top), con coordenadas entre 0 y 1 |
| Central CERM | 0.35 ≤ centroX ≤ 0.65 |
| Inferior CERM | centroY ≥ 0.55 o bottom ≥ 0.68 |
| Zona de peligro | Central e inferior a la vez |
| Cercanía CERM | Área ≥ 0.06 o bottom ≥ 0.70; no es distancia física medida |
| Varios peligros | Dos o más elementos potencialmente peligrosos → alto: escaleras, huecos/obstáculos inferiores o vehículos cercanos. Personas y bicicletas no se cuentan en esta condición. |
| Selección de mensaje | En riesgo alto/medio se usa el objeto con mayor puntaje: peso de clase×100 + peso de zona×10 + área + confianza. Puede ser distinto del objeto que activó la regla. |
| Pesos | Clase: hueco/obstáculo/escalera=5; vehículos=4; bicicleta/poste=3; persona/señal=2. Zona: peligro=3; solo central=1.5; otra=0. |
| Dirección en funciones auxiliares | centroX < 0.38: izquierda; > 0.62: derecha; resto: frente. No confundir estos límites con la zona central de CERM. No se envían en el resumen VLM. |

## 4. Matriz de escenarios dentro de la universidad

Cada fila presupone que YOLO entregó las detecciones numéricas del apartado 5, que siguen recientes cuando se arma el prompt, y que el modelo visual está listo si se solicita descripción completa. La escena visual tendría que concordar con esas detecciones para interpretar el ejemplo generativo. «Lejos» y «cerca» nombran tamaño/posición aparentes, no distancias reales.

La columna INPUT muestra únicamente la parte variable del prompt; el generador también recibe la imagen y las instrucciones del apartado 2. La columna OUTPUT rápido contiene la plantilla completa del código. La última columna es exclusivamente ilustrativa y NO la transcripción de una ejecución ni el mensaje completo final.

| ID | Lugar del ensayo | Escena supuesta | Resumen YOLO del INPUT VLM | Riesgo CERM | Plantilla | OUTPUT rápido actual | Ejemplo de OUTPUT VLM; no ejecutado |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U01 | Pasillo | Sin detecciones | El detector rapido no encontro objetos confiables todavia. | bajo | LOW_SAFE | El camino parece libre. Puedes avanzar lentamente con cuidado. Accion sugerida: Avanza con cuidado. | Se observa un pasillo sin obstáculos evidentes en la imagen. |
| U02 | Patio | Persona pequeña a la izquierda | El detector rapido ve: persona. | bajo | LOW_SAFE | El camino parece libre. Puedes avanzar lentamente con cuidado. Accion sugerida: Avanza con cuidado. | Veo una persona a la izquierda. |
| U03 | Pasillo | Persona pequeña al frente | El detector rapido ve: persona. | bajo | LOW_SAFE | El camino parece libre. Puedes avanzar lentamente con cuidado. Accion sugerida: Avanza con cuidado. | Veo una persona al frente. |
| U04 | Biblioteca | Persona pequeña a la derecha | El detector rapido ve: persona. | bajo | LOW_SAFE | El camino parece libre. Puedes avanzar lentamente con cuidado. Accion sugerida: Avanza con cuidado. | Veo una persona a la derecha. |
| U05 | Pasillo | Persona aparentemente cercana a la izquierda | El detector rapido ve: persona. | medio | M_PERSON | Se detecta una persona cerca. Avanza lentamente y manten distancia. Accion sugerida: Avanza con precaucion. | Veo una persona a la izquierda que parece cercana. |
| U06 | Acceso al aula | Persona aparentemente cercana al frente | El detector rapido ve: persona. | medio | M_PERSON | Se detecta una persona cerca. Avanza lentamente y manten distancia. Accion sugerida: Avanza con precaucion. | Veo una persona al frente que parece cercana. |
| U07 | Cafetería | Persona aparentemente cercana a la derecha | El detector rapido ve: persona. | medio | M_PERSON | Se detecta una persona cerca. Avanza lentamente y manten distancia. Accion sugerida: Avanza con precaucion. | Veo una persona a la derecha que parece cercana. |
| U08 | Pasillo | Dos personas, izquierda y derecha | El detector rapido ve: 2 persona. | medio | M_PERSON | Se detecta una persona cerca. Avanza lentamente y manten distancia. Accion sugerida: Avanza con precaucion. | Veo dos personas, una a la izquierda y otra a la derecha. |
| U09 | Patio | Tres personas | El detector rapido ve: 3 persona. | medio | M_PERSON | Se detecta una persona cerca. Avanza lentamente y manten distancia. Accion sugerida: Avanza con precaucion. | Veo tres personas repartidas a la izquierda, al frente y a la derecha. |
| U10 | Bicicletero | Bicicleta pequeña a un lado | El detector rapido ve: bicycle. | bajo | LOW_SAFE | El camino parece libre. Puedes avanzar lentamente con cuidado. Accion sugerida: Avanza con cuidado. | Veo una bicicleta a la derecha. |
| U11 | Sendero | Bicicleta aparentemente cercana a la izquierda | El detector rapido ve: bicycle. | medio | M_BICYCLE | Se detecta una bicicleta cerca. Mantente atento al movimiento lateral. Accion sugerida: Avanza con precaucion. | Veo una bicicleta a la izquierda que parece cercana. |
| U12 | Sendero | Bicicleta aparentemente cercana al frente | El detector rapido ve: bicycle. | medio | M_BICYCLE | Se detecta una bicicleta cerca. Mantente atento al movimiento lateral. Accion sugerida: Avanza con precaucion. | Veo una bicicleta al frente que parece cercana. |
| U13 | Sendero | Bicicleta aparentemente cercana a la derecha | El detector rapido ve: bicycle. | medio | M_BICYCLE | Se detecta una bicicleta cerca. Mantente atento al movimiento lateral. Accion sugerida: Avanza con precaucion. | Veo una bicicleta a la derecha que parece cercana. |
| U14 | Pabellón | Escalera pequeña a la izquierda | El detector rapido ve: stairs. | alto | H_STAIRS | Se detecta una posible escalera o desnivel. Avanza lentamente y usa apoyo. Accion sugerida: Avanza con precaucion. | Veo una posible escalera a la izquierda. |
| U15 | Pabellón | Escalera al frente | El detector rapido ve: stairs. | alto | H_STAIRS | Se detecta una posible escalera o desnivel. Avanza lentamente y usa apoyo. Accion sugerida: Avanza con precaucion. | Veo una posible escalera al frente. |
| U16 | Pabellón | Escalera pequeña a la derecha | El detector rapido ve: stairs. | alto | H_STAIRS | Se detecta una posible escalera o desnivel. Avanza lentamente y usa apoyo. Accion sugerida: Avanza con precaucion. | Veo una posible escalera a la derecha. |
| U17 | Patio | Hueco fuera de la zona inferior | El detector rapido ve: bache. | medio | M_GENERIC | Se detectan objetos en el entorno. Avanza lentamente con atencion. Accion sugerida: Avanza con cuidado. | Veo un posible hueco al frente. |
| U18 | Sendero | Hueco abajo a la izquierda | El detector rapido ve: bache. | medio | M_GENERIC | Se detectan objetos en el entorno. Avanza lentamente con atencion. Accion sugerida: Avanza con cuidado. | Veo un posible hueco a la izquierda. |
| U19 | Sendero | Hueco abajo al frente | El detector rapido ve: bache. | alto | H_POTHOLE | Se detecta un posible hueco en el camino. Detente y verifica antes de avanzar. Accion sugerida: Detente. | Veo un posible hueco al frente, en la parte inferior de la imagen. |
| U20 | Sendero | Hueco abajo a la derecha | El detector rapido ve: bache. | medio | M_GENERIC | Se detectan objetos en el entorno. Avanza lentamente con atencion. Accion sugerida: Avanza con cuidado. | Veo un posible hueco a la derecha. |
| U21 | Patio | Poste a la izquierda | El detector rapido ve: pole. | bajo | LOW_SAFE | El camino parece libre. Puedes avanzar lentamente con cuidado. Accion sugerida: Avanza con cuidado. | Veo un poste a la izquierda. |
| U22 | Patio | Poste centrado | El detector rapido ve: pole. | medio | M_POLE | Se detecta un poste cerca del centro. Corrige la trayectoria antes de avanzar. Accion sugerida: Desviate con cuidado. | Veo un poste al frente. |
| U23 | Patio | Poste a la derecha | El detector rapido ve: pole. | bajo | LOW_SAFE | El camino parece libre. Puedes avanzar lentamente con cuidado. Accion sugerida: Avanza con cuidado. | Veo un poste a la derecha. |
| U24 | Vía interna | Señal de tránsito | El detector rapido ve: traffic sign. | medio | M_SIGN | Se detecta una senal de transito. Usala como referencia y avanza con cuidado. Accion sugerida: Avanza con cuidado. | Veo una señal de tránsito a la derecha. |
| U25 | Pasillo | Obstáculo fuera de la zona inferior | El detector rapido ve: obstacle. | medio | M_GENERIC | Se detectan objetos en el entorno. Avanza lentamente con atencion. Accion sugerida: Avanza con cuidado. | Veo un obstáculo al frente. |
| U26 | Acceso al aula | Obstáculo abajo y centrado | El detector rapido ve: obstacle. | alto | H_OBSTACLE | Se detecta un obstaculo en la zona de paso. Detente y busca una ruta libre antes de avanzar. Accion sugerida: Detente. | Veo un obstáculo al frente, en la zona de paso. |
| U27 | Pasillo | Obstáculo abajo a la izquierda | El detector rapido ve: obstacle. | medio | M_GENERIC | Se detectan objetos en el entorno. Avanza lentamente con atencion. Accion sugerida: Avanza con cuidado. | Veo un obstáculo a la izquierda. |
| U28 | Estacionamiento | Auto pequeño a un lado | El detector rapido ve: auto. | medio | M_VEHICLE | Se detecta un vehiculo en el entorno. Mantente en zona segura y evita acercarte. Accion sugerida: Mantente en zona segura. | Veo un auto a la izquierda. |
| U29 | Estacionamiento | Auto centrado, área 0.12 | El detector rapido ve: auto. | alto | H_VEHICLE | Se detecta un vehiculo cerca. Evita avanzar hacia esa direccion. Accion sugerida: Mantente en zona segura. | Veo un auto al frente que parece cercano. |
| U30 | Estacionamiento | Auto lateral grande, área 0.26 | El detector rapido ve: auto. | alto | H_VEHICLE | Se detecta un vehiculo cerca. Evita avanzar hacia esa direccion. Accion sugerida: Mantente en zona segura. | Veo un auto a la derecha que ocupa gran parte de la imagen. |
| U31 | Vía interna | Motocicleta pequeña a un lado | El detector rapido ve: motocicleta. | medio | M_VEHICLE | Se detecta un vehiculo en el entorno. Mantente en zona segura y evita acercarte. Accion sugerida: Mantente en zona segura. | Veo una motocicleta a la derecha. |
| U32 | Vía interna | Motocicleta centrada, área 0.12 | El detector rapido ve: motocicleta. | alto | H_VEHICLE | Se detecta un vehiculo cerca. Evita avanzar hacia esa direccion. Accion sugerida: Mantente en zona segura. | Veo una motocicleta al frente que parece cercana. |
| U33 | Paradero interno | Bus pequeño a un lado | El detector rapido ve: autobus. | medio | M_VEHICLE | Se detecta un vehiculo en el entorno. Mantente en zona segura y evita acercarte. Accion sugerida: Mantente en zona segura. | Veo un autobús a la izquierda. |
| U34 | Paradero interno | Bus centrado, área 0.12 | El detector rapido ve: autobus. | alto | H_VEHICLE | Se detecta un vehiculo cerca. Evita avanzar hacia esa direccion. Accion sugerida: Mantente en zona segura. | Veo un autobús al frente que parece cercano. |
| U35 | Sendero | Dos huecos inferiores, uno a cada lado | El detector rapido ve: 2 bache. | alto | H_MULTI | Se detectan varios objetos peligrosos cerca. Detente y verifica el entorno antes de avanzar. Accion sugerida: Detente. | Veo dos posibles huecos, uno a la izquierda y otro a la derecha. |
| U36 | Pabellón | Escalera y persona | El detector rapido ve: stairs, persona. | alto | H_STAIRS | Se detecta una posible escalera o desnivel. Avanza lentamente y usa apoyo. Accion sugerida: Avanza con precaucion. | Veo una posible escalera al frente y una persona a la derecha. |
| U37 | Patio en mantenimiento | Hueco y obstáculo inferiores | El detector rapido ve: bache, obstacle. | alto | H_MULTI | Se detectan varios objetos peligrosos cerca. Detente y verifica el entorno antes de avanzar. Accion sugerida: Detente. | Veo un posible hueco a la izquierda y un obstáculo al frente. |
| U38 | Estacionamiento | Dos vehículos laterales aparentemente cercanos | El detector rapido ve: auto, motocicleta. | alto | H_MULTI | Se detectan varios objetos peligrosos cerca. Detente y verifica el entorno antes de avanzar. Accion sugerida: Detente. | Veo un auto a la izquierda y una motocicleta a la derecha. |
| U39 | Patio | Cuatro tipos: dos personas, bicicleta, señal y poste | El detector rapido ve: 2 persona, bicycle, traffic sign. | medio | M_POLE | Se detecta un poste cerca del centro. Corrige la trayectoria antes de avanzar. Accion sugerida: Desviate con cuidado. | Veo dos personas, una a la izquierda y otra a la derecha. También se observa un poste al frente. |
| U40 | Pasillo | Persona con confianza 0.60 | El detector rapido no encontro objetos confiables todavia. | medio | M_PERSON | Se detecta una persona cerca. Avanza lentamente y manten distancia. Accion sugerida: Avanza con precaucion. | Podría haber una persona al frente, si la imagen permite distinguirla. |
| U41 | Sendero | Hueco con confianza 0.40 | El detector rapido ve: bache. | alto | H_POTHOLE | Se detecta un posible hueco en el camino. Detente y verifica antes de avanzar. Accion sugerida: Detente. | Veo un posible hueco al frente. |
| U42 | Pasillo | Obstáculo con confianza 0.40 | El detector rapido no encontro objetos confiables todavia. | alto | H_OBSTACLE | Se detecta un obstaculo en la zona de paso. Detente y busca una ruta libre antes de avanzar. Accion sugerida: Detente. | Podría haber un obstáculo al frente, si resulta evidente en la imagen. |

## 5. Entradas numéricas para reproducir el análisis de cada caso

Estos son datos de detección para CERM, no el JSON enviado al VLM. Cada bbox usa el orden `[left, top, right, bottom]` con valores normalizados 0..1. La API real incorpora además `class_id` y metadatos; CERM usa etiqueta, confianza y rectángulo. Los conteos de peligros son internos: no equivalen a la cantidad de personas u objetos ni necesariamente se pronuncian.

| ID | Detecciones sintéticas; bbox=[left,top,right,bottom] | Objetos CERM | Conteo interno de peligros |
| --- | --- | --- | --- |
| U01 | [] | sin objetos peligrosos | 0 |
| U02 | [{"label": "person", "confidence": 0.9, "bbox": [0.1, 0.2, 0.2, 0.4]}] | person | 0 |
| U03 | [{"label": "person", "confidence": 0.9, "bbox": [0.45, 0.2, 0.55, 0.4]}] | person | 0 |
| U04 | [{"label": "person", "confidence": 0.9, "bbox": [0.8, 0.2, 0.9, 0.4]}] | person | 0 |
| U05 | [{"label": "person", "confidence": 0.9, "bbox": [0.05, 0.45, 0.3, 0.85]}] | person | 0 |
| U06 | [{"label": "person", "confidence": 0.9, "bbox": [0.35, 0.45, 0.65, 0.85]}] | person | 0 |
| U07 | [{"label": "person", "confidence": 0.9, "bbox": [0.7, 0.45, 0.95, 0.85]}] | person | 0 |
| U08 | [{"label": "person", "confidence": 0.9, "bbox": [0.05, 0.45, 0.3, 0.85]}, {"label": "person", "confidence": 0.9, "bbox": [0.7, 0.45, 0.95, 0.85]}] | person x2 | 0 |
| U09 | [{"label": "person", "confidence": 0.9, "bbox": [0.05, 0.45, 0.3, 0.85]}, {"label": "person", "confidence": 0.9, "bbox": [0.35, 0.45, 0.65, 0.85]}, {"label": "person", "confidence": 0.9, "bbox": [0.7, 0.45, 0.95, 0.85]}] | person x3 | 0 |
| U10 | [{"label": "bicycle", "confidence": 0.9, "bbox": [0.8, 0.2, 0.9, 0.4]}] | bicycle | 0 |
| U11 | [{"label": "bicycle", "confidence": 0.9, "bbox": [0.05, 0.45, 0.3, 0.85]}] | bicycle | 0 |
| U12 | [{"label": "bicycle", "confidence": 0.9, "bbox": [0.35, 0.45, 0.65, 0.85]}] | bicycle | 0 |
| U13 | [{"label": "bicycle", "confidence": 0.9, "bbox": [0.7, 0.45, 0.95, 0.85]}] | bicycle | 0 |
| U14 | [{"label": "stairs", "confidence": 0.9, "bbox": [0.1, 0.2, 0.2, 0.4]}] | stairs | 1 |
| U15 | [{"label": "stairs", "confidence": 0.9, "bbox": [0.35, 0.45, 0.65, 0.85]}] | stairs | 1 |
| U16 | [{"label": "stairs", "confidence": 0.9, "bbox": [0.8, 0.2, 0.9, 0.4]}] | stairs | 1 |
| U17 | [{"label": "pothole", "confidence": 0.9, "bbox": [0.45, 0.2, 0.55, 0.4]}] | pothole | 0 |
| U18 | [{"label": "pothole", "confidence": 0.9, "bbox": [0.05, 0.65, 0.25, 0.85]}] | pothole | 1 |
| U19 | [{"label": "pothole", "confidence": 0.9, "bbox": [0.4, 0.65, 0.6, 0.85]}] | pothole | 1 |
| U20 | [{"label": "pothole", "confidence": 0.9, "bbox": [0.75, 0.65, 0.95, 0.85]}] | pothole | 1 |
| U21 | [{"label": "pole", "confidence": 0.9, "bbox": [0.05, 0.45, 0.3, 0.85]}] | pole | 0 |
| U22 | [{"label": "pole", "confidence": 0.9, "bbox": [0.35, 0.45, 0.65, 0.85]}] | pole | 0 |
| U23 | [{"label": "pole", "confidence": 0.9, "bbox": [0.7, 0.45, 0.95, 0.85]}] | pole | 0 |
| U24 | [{"label": "traffic_sign", "confidence": 0.9, "bbox": [0.8, 0.2, 0.9, 0.4]}] | traffic_sign | 0 |
| U25 | [{"label": "obstacle", "confidence": 0.9, "bbox": [0.45, 0.2, 0.55, 0.4]}] | obstacle | 0 |
| U26 | [{"label": "obstacle", "confidence": 0.9, "bbox": [0.4, 0.65, 0.6, 0.85]}] | obstacle | 1 |
| U27 | [{"label": "obstacle", "confidence": 0.9, "bbox": [0.05, 0.65, 0.25, 0.85]}] | obstacle | 1 |
| U28 | [{"label": "car", "confidence": 0.9, "bbox": [0.1, 0.2, 0.2, 0.4]}] | car | 0 |
| U29 | [{"label": "car", "confidence": 0.9, "bbox": [0.35, 0.45, 0.65, 0.85]}] | car | 1 |
| U30 | [{"label": "car", "confidence": 0.9, "bbox": [0.6, 0.2, 1.0, 0.85]}] | car | 1 |
| U31 | [{"label": "motorcycle", "confidence": 0.9, "bbox": [0.8, 0.2, 0.9, 0.4]}] | motorcycle | 0 |
| U32 | [{"label": "motorcycle", "confidence": 0.9, "bbox": [0.35, 0.45, 0.65, 0.85]}] | motorcycle | 1 |
| U33 | [{"label": "bus", "confidence": 0.9, "bbox": [0.1, 0.2, 0.2, 0.4]}] | bus | 0 |
| U34 | [{"label": "bus", "confidence": 0.9, "bbox": [0.35, 0.45, 0.65, 0.85]}] | bus | 1 |
| U35 | [{"label": "pothole", "confidence": 0.9, "bbox": [0.05, 0.65, 0.25, 0.85]}, {"label": "pothole", "confidence": 0.9, "bbox": [0.75, 0.65, 0.95, 0.85]}] | pothole x2 | 2 |
| U36 | [{"label": "stairs", "confidence": 0.9, "bbox": [0.35, 0.45, 0.65, 0.85]}, {"label": "person", "confidence": 0.9, "bbox": [0.7, 0.45, 0.95, 0.85]}] | stairs, person | 1 |
| U37 | [{"label": "pothole", "confidence": 0.9, "bbox": [0.05, 0.65, 0.25, 0.85]}, {"label": "obstacle", "confidence": 0.9, "bbox": [0.4, 0.65, 0.6, 0.85]}] | obstacle, pothole | 2 |
| U38 | [{"label": "car", "confidence": 0.9, "bbox": [0.05, 0.45, 0.3, 0.85]}, {"label": "motorcycle", "confidence": 0.9, "bbox": [0.7, 0.45, 0.95, 0.85]}] | car, motorcycle | 2 |
| U39 | [{"label": "person", "confidence": 0.9, "bbox": [0.05, 0.45, 0.3, 0.85]}, {"label": "person", "confidence": 0.9, "bbox": [0.7, 0.45, 0.95, 0.85]}, {"label": "bicycle", "confidence": 0.9, "bbox": [0.1, 0.2, 0.2, 0.4]}, {"label": "traffic_sign", "confidence": 0.9, "bbox": [0.8, 0.2, 0.9, 0.4]}, {"label": "pole", "confidence": 0.95, "bbox": [0.45, 0.2, 0.55, 0.4]}] | person x2, pole, bicycle, traffic_sign | 0 |
| U40 | [{"label": "person", "confidence": 0.6, "bbox": [0.35, 0.45, 0.65, 0.85]}] | person | 0 |
| U41 | [{"label": "pothole", "confidence": 0.4, "bbox": [0.4, 0.65, 0.6, 0.85]}] | pothole | 1 |
| U42 | [{"label": "obstacle", "confidence": 0.4, "bbox": [0.4, 0.65, 0.6, 0.85]}] | obstacle | 1 |

## 6. Todas las plantillas de voz definidas en CERM

`speechText = descripción + recomendación + "Accion sugerida: " + acción`. El conteo de objetos y el nivel de riesgo son campos del resultado, pero no se insertan explícitamente en todas las frases habladas. El fallback alto H_GENERIC está definido como rama defensiva; no lo alcanza ninguna de las entradas normales con estas diez clases.

| ID | Riesgo | speechText literal | Alcance |
| --- | --- | --- | --- |
| LOW_SAFE | bajo | El camino parece libre. Puedes avanzar lentamente con cuidado. Accion sugerida: Avanza con cuidado. | Si |
| H_MULTI | alto | Se detectan varios objetos peligrosos cerca. Detente y verifica el entorno antes de avanzar. Accion sugerida: Detente. | Si |
| H_POTHOLE | alto | Se detecta un posible hueco en el camino. Detente y verifica antes de avanzar. Accion sugerida: Detente. | Si |
| H_STAIRS | alto | Se detecta una posible escalera o desnivel. Avanza lentamente y usa apoyo. Accion sugerida: Avanza con precaucion. | Si |
| H_OBSTACLE | alto | Se detecta un obstaculo en la zona de paso. Detente y busca una ruta libre antes de avanzar. Accion sugerida: Detente. | Si |
| H_VEHICLE | alto | Se detecta un vehiculo cerca. Evita avanzar hacia esa direccion. Accion sugerida: Mantente en zona segura. | Si |
| H_GENERIC | alto | Se detecta un riesgo cerca. Detente y verifica antes de avanzar. Accion sugerida: Detente. | No con YOLO normal; si por llamada directa fuera de rango |
| M_PERSON | medio | Se detecta una persona cerca. Avanza lentamente y manten distancia. Accion sugerida: Avanza con precaucion. | Si |
| M_BICYCLE | medio | Se detecta una bicicleta cerca. Mantente atento al movimiento lateral. Accion sugerida: Avanza con precaucion. | Si |
| M_POLE | medio | Se detecta un poste cerca del centro. Corrige la trayectoria antes de avanzar. Accion sugerida: Desviate con cuidado. | Si |
| M_SIGN | medio | Se detecta una senal de transito. Usala como referencia y avanza con cuidado. Accion sugerida: Avanza con cuidado. | Si |
| M_VEHICLE | medio | Se detecta un vehiculo en el entorno. Mantente en zona segura y evita acercarte. Accion sugerida: Mantente en zona segura. | Si |
| M_GENERIC | medio | Se detectan objetos en el entorno. Avanza lentamente con atencion. Accion sugerida: Avanza con cuidado. | Si |

## 7. Cómo se forma el mensaje completo

Ejemplo U19, suponiendo que el VLM devolviera el texto ilustrativo de esa fila:

```text
Confirmado por YOLO: Se detecta un posible hueco en el camino. Objetos: pothole. Recomendacion: Detente y verifica antes de avanzar. Contexto visual: Veo un posible hueco al frente, en la parte inferior de la imagen.
```

La expresión «Confirmado por YOLO» es el prefijo literal de la aplicación; no significa certeza absoluta. El generador no recibe el riesgo ni la recomendación de CERM en su prompt: se incorporan después al mensaje hablado. Si no hay análisis CERM, el ensamblado puede usar el resumen de detecciones; si tampoco existe, puede devolver solo la descripción generada. El mensaje combinado puede superar las dos frases pedidas al VLM.

## 8. Situaciones universitarias fuera de la cobertura específica

| Situación | Cobertura actual |
| --- | --- |
| Silla, mesa, mochila, tacho, banca | No son clases específicas del YOLO configurado. Pueden entrar como obstacle si el detector así los reconoce; no está garantizado. El VLM puede sugerirlos como posibles si son evidentes en la imagen. |
| Puerta, vidrio, rampa, ascensor | Sin clase específica ni regla dedicada. No afirmar detección fiable ni estado abierto/cerrado como capacidad validada. |
| Piso mojado, cable, derrame, humo | Sin clase específica ni regla dedicada; una descripción eventual del VLM no equivale a un detector validado para ese peligro. |
| Aula 302, biblioteca, laboratorio, baños | El generador no recibe mapa ni identificación del lugar. OCR separado puede leer un rótulo visible; eso no proporciona navegación interior. |
| Letrero SALIDA o EVACUACIÓN | traffic_sign no implica reconocimiento de cualquier rótulo universitario ni lectura de su contenido. Para leer texto existe el modo OCR. |
| Profesor, alumno o personal | YOLO detecta person, sin determinar identidad, función o pertenencia a la universidad. |
| Auto acercándose o persona cruzando | No se confirma movimiento con seguimiento temporal en este flujo. Cercanía aparente no demuestra aproximación. |
| Objeto a dos metros | Las funciones auxiliares estiman distancia con tamaño aparente sin calibración física; no es una medida validada ni un campo enviado al generador. |
| Ruta segura a izquierda o derecha | Sin mapa de transitabilidad que confirme una ruta alternativa libre. No atribuir esta garantía al generador. |
| Camino libre | La plantilla de riesgo bajo dice El camino parece libre incluso con determinadas detecciones presentes. Es la salida actual; no prueba ausencia real de peligros. |
| Imagen cambiante | YOLO y VLM pueden usar capturas distintas; los indicios YOLO pueden vencer a los 2 s. El modelo puede recibir imagen con resumen vacío o no coincidente temporalmente. |
| Fidelidad generativa | El prompt pide no inventar; el código filtra algunas respuestas poco útiles, pero no verifica semánticamente todas las afirmaciones. Ningún ejemplo VLM de este documento es una salida garantizada. |

## 9. Entradas vacías, fallos y disponibilidad

| Entrada o estado | Salida o comportamiento |
| --- | --- |
| YOLO sin detecciones | CERM entrega LOW_SAFE. Si se solicita VLM y está listo, usa imagen más El detector rapido no encontro objetos confiables todavia. |
| Detecciones bajo filtro VLM o vencidas | El resumen VLM queda vacío; esto no significa necesariamente que CERM no haya detectado objetos. |
| Solo consulta rápida | Se reproduce speechText de CERM; no se ejecuta generación visual. |
| Modelo visual no listo | Se ofrece/reproduce el resumen rápido y se prepara o instala el modelo según el estado. No hay descripción generada disponible en ese momento. |
| Generación vacía, error o desconexión durante VLM | La función devuelve null y no añade mensaje generativo; normalmente ya se emitió la respuesta rápida. La UI puede indicar Descripcion completa no disponible. |
| Respuesta VLM considerada poco útil | Se usa el texto de respaldo construido con el análisis/detecciones disponibles en groundedMobileVlmSpeech. |
| Sin cámara disponible | Se registra/indica Camara desconectada; no se obtiene un nuevo análisis válido. El anuncio de voz depende del flujo y del evento de conexión. |
| Error de red, respuesta inválida o captura caducada | No hay AnalysisResult válido nuevo. Se comunica el error correspondiente; no se convierte el fallo en lista vacía ni en riesgo bajo. |
| Imagen oscura, borrosa u objeto tapado | No hay una salida fija dedicada ni control explícito de calidad en este flujo. Puede producir omisiones, detecciones erróneas o texto incorrecto: debe comprobarse con capturas reales. |
| Solicitud concurrente o cancelada | El flujo puede devolver null o invalidar el resultado; no se genera una nueva descripción válida para esa solicitud. |
| OCR sin texto | En modo lectura: No encontre texto en la imagen. |

## 10. Qué falta para mostrar resultados reales al profesor

Para cada caso seleccionado: guardar la imagen usada por YOLO y la usada por el VLM, detecciones con sus tiempos, prompt efectivamente enviado, respuesta cruda del generador, mensaje final de voz y latencia. Registrar también lo observado en la escena para comparar conteo, ubicación, omisiones y afirmaciones sin respaldo. Actualmente esta matriz demuestra el contrato y las ramas del código; no acredita precisión, seguridad o latencia en el campus.

Ya existe un inventario más amplio de las combinaciones de reglas CERM en [CERM_entradas_salidas_y_nivel_de_detalle_FINAL.xlsx](CERM_entradas_salidas_y_nivel_de_detalle_FINAL.xlsx). Este documento lo complementa con la entrada del generador y escenas universitarias.

## 11. Trazabilidad

Fuentes relativas a `01_app_magicvision_final/app_flutter_magicvision`:

| Archivo relativo a la app | SHA256 |
| --- | --- |
| lib/main.dart | 32b279ac17387371ad41be6563b7d3a346e07c45014b80411e8098879d570e02 |
| lib/core/services/risk_assessment_service.dart | 5bdb27707f7e4482fa3c64ad08397bbd95980005396790301c73c02e7d8effba |
| lib/core/models/detection_result.dart | 932a14d37a5a9a073d4f367f0f4c7d2e52ad62be23316df51346ccc6baaedddc |
| lib/core/models/analysis_result.dart | a56b648ffc4071b66fa064accbb0f2b39dd53ae8c3c63532b11812d849fce244 |
| lib/core/services/vision_analysis_service.dart | 81582ca251307a59c9221fa67d2bc4b7af2f3a2ea9d9413e6c49992de8808a24 |
| assets/models/labels.txt | 8dfbc8cefe7053761bba5c2f26b14fde60217095c4e3cbb346f536507bee079c |

Reproducción: `python 01_app_magicvision_final/app_flutter_magicvision/tools/generate_campus_io_catalog.py`. El script genera este documento y el Excel compañero; no modifica el comportamiento de la aplicación.
