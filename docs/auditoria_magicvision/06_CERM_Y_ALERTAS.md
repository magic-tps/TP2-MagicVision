# CERM y sistema de alertas

## 1. Naturaleza y localización

CERM existe y está implementado principalmente en:

- `lib/core/config/campus_contract.dart`: política serializada.
- `lib/core/services/walking_assist.dart`: `CampusTracker`, `CampusRiskEngine`, `CampusAlertManager`, `WalkingAssistLoop`.
- `lib/core/services/risk_assessment_service.dart`: resultado manual agregado.
- `lib/core/services/scene_narrator.dart`: supresión y resumen de escena.
- `lib/core/services/cerm_detection_mapper.dart`: adaptación de DTO.
- `track_assignment.dart`: asignación global por IoU; `distance_wording.dart`: redacción de rango y procedencia.
- `VisionAnalysisService.setExcludedClasses`: política del usuario aplicada antes de llegar al motor.

Es un **motor heurístico determinista**, no un modelo aprendido. “CERM” no tiene checkpoint, entrenamiento ni métrica propia de clasificación encontrada.

## 2. Entradas y salidas

| Entrada | Uso |
|---|---|
| Clase/class ID | Prioridad y nombre español; asociación de tracks. |
| Confianza | Término pequeño del score de orden. |
| Bounding box normalizada | centro, dirección, área, borde inferior e IoU. |
| Rango aproximado | bandas de riesgo, suavizado y cambio de distancia. |
| Estado estimado/calibrado | evita mezclar escalas y protege evidencia geométrica. |
| Tiempo de captura | orden, caducidad, gaps, acercamiento y cooldown. |
| Persistencia/track ID | deduplicación temporal. |

Salidas: dirección (`left/center/right`), `inPath`, riesgo (`low/medium/high/critical`), score, distancia aproximada redondeada, estado de acercamiento y mensaje español. `RiskAssessmentService` transforma el riesgo máximo a `bajo/medio/alto` para UI.

## 3. Política exacta

### Dirección y geometría

- Izquierda si centro X `< 0,38`.
- Derecha si centro X `> 0,62`; lo demás es centro.
- `inPath=true` si dirección centro y `bbox.bottom ≥ 0,68`.
- Área grande: `≥0,18`; área cercana: `≥0,06`.

### Umbrales de rango

| Banda | Condición estricta |
|---|---:|
| `critical` | distancia `<1,0` |
| `high` | distancia `<2,0` |
| `medium` | distancia `<4,0` |
| `low` | distancia `≥4,0` o regla geométrica baja |

Una detección lateral nunca queda `critical`: se reduce a `high`. Para todas las clases no contextuales con rango estimado, si el riesgo geométrico calculado es mayor que el riesgo por distancia, se conserva el geométrico. Así no se rebaja una obstrucción por sobreestimar su rango. Puerta/puerta de vidrio central con área ≥0,18 se eleva a `high` si quedaría low/medium.

### Riesgo geométrico sin rango

```text
si stairs, o (inPath y prioridad critical/high) → high
si prioridad critical, o área ≥ 0,06             → medium
en otro caso                                      → low
```

Las clases contextuales permanecen `low`.

### Score de prioridad

```text
score = 100 × rank(risk)
      + bonus_prioridad       # contextual 0, medium 10, high 20, critical 30
      + 20 si centro
      + 10 si acercándose
      + confianza
      + 1/(1+distancia), si existe
```

`rank`: low=0, medium=1, high=2, critical=3. El score ordena alertas; no es una probabilidad ni un riesgo clínicamente calibrado.

## 4. Seguimiento temporal

`CampusTracker` crea IDs crecientes no reutilizados durante la sesión. `assignTracks` maximiza globalmente la suma de IoU entre detecciones y tracks de la misma clase, con umbral ≥0,30, sustituyendo la asociación codiciosa anterior. El track caduca tras 3.000 ms sin observación y conserva hasta 5 cajas/confianzas/rangos. La asignación global no añade predicción de movimiento ni garantiza identidad en oclusiones.

La distancia usa mediana móvil (`rolling_median`); también calcula EMA α=0,35, aunque la política selecciona mediana. Si una nueva medida cruza una banda más cercana, se usa inmediatamente para no retrasar el peligro. “Acercándose” exige al menos 3 muestras, tramo ≥800 ms y caída primera–última ≥0,4. Si cambia entre escala estimada y calibrada, limpia el historial para no mezclarlas.

Limitaciones: no usa velocidad física, optical flow, embeddings ni compensación por movimiento de cámara; puede cambiar IDs con oclusiones/cruces.

## 5. Duplicados, cooldown e histéresis

`CampusAlertManager` usa `(trackId,classId)` para clases generales y una memoria separada por dirección para personas. Conserva la última alerta hasta 60 s. Los IDs nuevos de personas en una misma dirección no generan por sí solos un aviso nuevo. Una alerta puede volver a emitirse antes del cooldown si:

- aumenta el rank de riesgo; o
- la distancia cae al menos 1,0 respecto de la última alerta.

En otro caso se suprime durante 7.000 ms, o **20.000 ms para personas** (`personCooldownMs`). Solo se toma una persona representativa por dirección en cada selección. Máximo dos alertas y una crítica por ciclo. `SceneNarrator` usa ventana mínima de 3 s y firma estable de 12 s en general, 20 s para personas; sus pequeños cambios de distancia redondeada no cambian esa firma. Alertas altas y críticas pueden interrumpir narración. Esto está probado en software, sin evaluación de carga cognitiva con usuarios.

## 6. Mensajes

Plantilla base:

```text
[Cuidado. ][Posible ]{clase o grupo de personas} {dirección}[, rango aproximado].
```

Se antepone «Cuidado» si rank ≥2 y «Posible» si el score es <0,55; esto no calibra una probabilidad. `distancePhrase` comunica una procedencia `estimated` como «a unos 2 metros estimados» o «a menos de un metro estimado», redondeando a metros enteros. `calibrated` conserva redacción aproximada sin etiqueta de modelo. No se atribuyen metros a profundidad de escala desconocida. Un resultado vacío aclara que no detectar objetos **no confirma que el camino esté libre**.

`groupedHazardMessages` produce un mensaje por dirección de personas y toma el rango actual más cercano con procedencia compatible. Ejemplo reconstruido, no medición: tres personas centrales con estimaciones 3,0 / 1,6 / 2,2 producen «Cuidado. Grupo de 3 personas al frente, la persona más cercana a unos 2 metros estimados». Se conservan las demás clases y sus prioridades.

Excluir una clase mediante ajustes/voz la elimina antes de CERM, cuadros, descripción y seguimiento, aunque fuera peligrosa. Los modelos siguen calculando sus salidas: el filtro no modifica pesos ni taxonomía. La interfaz muestra el total de clases activas y «sin personas» cuando corresponde.

## 7. Ejemplos reconstruidos con configuración real

Estos ejemplos son ejecuciones lógicas de las reglas, no escenas medidas ni resultados de un usuario.

### Escalera central sin rango

- Clase `stairs`, bbox centro X 0,50, bottom 0,90.
- Prioridad critical; `inPath=true`.
- Sin rango → riesgo geométrico `high`.
- Score mínimo aproximado: `200 + 30 + 20 + confianza`.
- Mensaje: “Cuidado. escaleras al frente.”

### Persona a 0,8 de rango estimado, lateral

- Clase `person`, prioridad high, centro X 0,20.
- Rango 0,8 cruza critical, pero por lateral se limita a `high`.
- Distancia hablada: «a menos de un metro estimado»; `distance_m` calibrado permanece nulo.

### Puerta de vidrio grande al frente

- Clase `glass_door`, área 0,20, centro.
- Aunque el rango sugiriese low/medium, regla específica la eleva a `high`.
- Esto es una heurística preventiva; no demuestra que el detector distinga vidrio en todas las condiciones.

### Repetición estable

- Mismo track/clase/riesgo y rango sin caída ≥1,0: se suprime 7 s; personas en la misma dirección, 20 s aunque cambie el ID.
- La firma estable de narración espera 12 s en general, 20 s para personas; escaladas conservan prioridad.

## 8. Diferencias entre riesgo manual y continuo

`RiskAssessmentService.assess()` crea peligros sin track/acercamiento, los evalúa, ordena y resume cinco. El bucle continuo añade tracking, suavizado y supresión. Ambos usan `CampusRiskEngine`, pero una consulta manual no tiene la misma evidencia temporal; por eso un texto manual no debe presentarse como alerta temporal equivalente.

## 9. Riesgos de diseño

| Riesgo | Impacto |
|---|---|
| Umbrales no calibrados con usuarios/escenas | Sobrealerta o silencio ante peligros reales. |
| Rango monocular no calibrado | Bandas métricas pueden no corresponder a metros físicos. |
| IoU sin modelo de movimiento | Cambios de ID siguen siendo posibles; para personas el cooldown por dirección reduce repetición por este motivo. |
| Clases excluidas expresamente | Sus objetos no generan avisos, incluso ante un riesgo alto. |
| Confianza casi no influye frente a rank×100 | Una detección apenas sobre 0,30 puede dominar por clase/geometría. |
| Clases contextuales siempre low | Puede omitir situaciones contextuales relevantes. |
| Máximo dos alertas | Reduce saturación, pero puede ocultar peligros simultáneos. |

## 10. Estado de validación

Las reglas tienen pruebas unitarias para umbrales, 22 clases, tracking, acercamiento, cooldown, una crítica por ciclo, profundidad estimada y narración. No se encontró ground truth de “riesgo correcto”, evaluación con expertos, estudio de comprensión de mensajes ni validación de movilidad. Estado: **IMPLEMENTACIÓN VERIFICADA; VALIDEZ HUMANA/OPERACIONAL NO VERIFICADA**.

