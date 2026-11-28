# Contribución académica, ODS y Student Outcomes

## 1. Lo demostrado y lo que aún es una hipótesis

| Dimensión | Demostrado por código/evidencia | Requiere evidencia adicional |
|---|---|---|
| Problema técnico | Integrar detección local, Depth, riesgo y voz en Android | Magnitud del problema en la población/campus objetivo |
| Solución | Prototipo funcional con 22 clases, OCR, TTS/STT y servicios auxiliares | Efectividad comparada frente a baseline/alternativas |
| Privacidad | Inferencia visual local predeterminada | Percepción de privacidad, cumplimiento y threat model completo |
| Accesibilidad | Controles, voz, layouts y Semantics parciales | Usabilidad TalkBack y con personas ciegas/baja visión |
| Calidad IA | Métricas agregadas y paridad ONNX | Ground truth íntegro, clases raras, campo y profundidad |
| Impacto educativo/social | Potencial de apoyo en campus | Participación, retención, autonomía o inclusión realmente medidas |
| Personalización de asistencia | Selección persistente de clases, agrupación de personas, velocidad/verbosidad y hápticos | Preferencias, carga cognitiva y riesgos de excluir clases evaluados con usuarios |
| Continuidad Android | Servicio de cámara y tres inferencias puntuales en reposo | Audio, batería, estabilidad prolongada, dispositivos/USB y beneficio real |

## 2. Problema y objetivos

No se encontró un documento autoritativo con la redacción formal de **problema de investigación, objetivo general, objetivos específicos e hipótesis**. Por tanto, no se atribuye una formulación inventada a la tesis. Como mapa para revisar con el autor:

- El código demuestra que es viable construir un prototipo Android que transforma percepción visual local en información auditiva contextual.
- Puede alinearse con un objetivo de diseño/implementación/evaluación técnica.
- No demuestra por sí mismo mejora de autonomía, seguridad, desempeño académico o inclusión.

Una defensa debe insertar la redacción oficial de la tesis y luego mapear cada objetivo a evidencia. Si el objetivo dice “mejorar movilidad” o “incrementar seguridad”, hace falta un diseño humano/operacional; métricas mAP y tests de software no bastan.

## 3. Diseño experimental que puede sostenerse

### Evidencia disponible

- Entrenamiento YOLO26m Campus22 con configuración y splits preservados.
- Métricas de validación por época.
- Exportación ONNX y paridad en 40 imágenes.
- Pipeline Android y pruebas unitarias/widget.
- Observaciones cortas en Galaxy S25 Ultra.
- Registro actual de 159 pruebas aprobadas, una omitida; instalación debug y orientación trasera observada. Son evidencia de ingeniería, no eficacia de movilidad.

### Diseño aún necesario

1. Preguntas/hipótesis explícitas y variables.
2. Baselines: detector anterior, modelo sin Depth/CERM, y/o configuraciones de alerta.
3. Holdout humano por clase y subgrupo sin fuga por sesión/fuente.
4. IC/bootstrap y análisis de falsos positivos/negativos críticos.
5. Evaluación de Depth con ground truth.
6. Benchmark Android repetido y controlado.
7. Estudio de accesibilidad/usuario con protocolo ético y acompañamiento.

## 4. ODS 10 — Reducción de las desigualdades

La meta pertinente es **10.2**: promover la inclusión social, económica y política de todas las personas, incluidas las personas con discapacidad. Fuente oficial: [Naciones Unidas, ODS 10](https://sdgs.un.org/goals/goal10).

MagicVision se relaciona **potencialmente** con 10.2 al investigar una herramienta de acceso contextual en campus. El código no mide el indicador 10.2.1 ni demuestra reducción de desigualdad. Para sostener contribución se necesitarían indicadores de acceso/participación, barreras reducidas, uso real, aceptabilidad y cobertura, desagregados y con diseño ético.

## 5. ODS 4 — Educación de calidad

Metas pertinentes:

- **4.3:** acceso igualitario a educación técnica, vocacional y superior.
- **4.5:** acceso igualitario para grupos vulnerables, incluidas personas con discapacidad.
- **4.a:** instalaciones educativas sensibles a discapacidad y entornos inclusivos/seguros, si el marco institucional la incorpora.

Fuente oficial: [Naciones Unidas, ODS 4](https://sdgs.un.org/goals/goal4).

El contexto universitario y las clases campus permiten argumentar relevancia para acceso al entorno educativo. No se encontraron datos de matrícula, permanencia, aprendizaje o acceso al campus atribuibles a MagicVision. La relación es de **alineación del propósito**, no de impacto comprobado.

## 6. ABET Computing Student Outcomes

Se usa como referencia la versión **2026–2027** de los criterios CAC. Fuente oficial: [ABET Criteria for Accrediting Computing Programs 2026–2027](https://www.abet.org/accreditation/accreditation-criteria/criteria-for-accrediting-computing-programs-2026-2027/).

| Outcome ABET | Evidencia posible en MagicVision | Brecha para demostrar logro estudiantil |
|---|---|---|
| 1. Analizar un problema complejo y aplicar principios de computación | Descomposición cámara→IA→riesgo→voz; análisis de datos y límites | Documento de requisitos, alternativas y razonamiento individual/equipo |
| 2. Diseñar, implementar y evaluar una solución | App Android, modelos, CERM, tests y artefactos | Evaluación contra requisitos medibles y usuarios; trazabilidad formal |
| 3. Comunicar eficazmente | Informes, diagramas, documentación y mensajes accesibles | Presentación/paper revisados y evidencia de comunicación a audiencias distintas |
| 4. Responsabilidad profesional, legal y ética | Privacidad local, advertencias, consentimiento de captura, licencias de datos | Evaluación ética formal, privacidad, sesgo, seguridad y protocolo humano |
| 5. Trabajo en equipo/liderazgo | NO VERIFICABLE desde código | Roles, contribuciones, decisiones, retrospectivas y evaluación de equipo |
| 6 CS. Aplicar teoría de CS y fundamentos de desarrollo | ML/CV, estructuras, concurrencia, arquitectura móvil, evaluación | Explicar fundamentos, complejidad, decisiones y comparación con alternativas |

El repositorio puede ser evidencia de producto, pero ABET evalúa resultados del estudiante/programa; no se infiere automáticamente autoría, liderazgo o dominio individual.

## 7. Contribución académica defendible

Una formulación prudente sería: integración y evaluación técnica preliminar de un pipeline local Android para detección contextual de elementos universitarios y generación de alertas auditivas, con contratos de frescura, privacidad y control temporal. La novedad no debe atribuirse a inventar YOLO, OCR o Depth, sino a su integración, taxonomía Campus22, CERM y decisiones de despliegue, siempre comparadas con literatura/alternativas.

## 8. Limitaciones del estudio a declarar

- Prototipo experimental y una plataforma móvil principal.
- Métricas agregadas sobre anotaciones mayormente heredadas.
- Clase sin evaluación retenida.
- Profundidad sin calibración ni error métrico.
- Pocas observaciones físicas y en debug.
- Ausencia de evaluación longitudinal/usuarios/OM.
- Dependencia de condiciones de cámara, motores de voz y servicios externos.
- No reemplaza ayudas de movilidad ni garantiza seguridad.

## 9. Evidencia necesaria para tesis/full paper

- Redacción oficial de problema, objetivos, hipótesis y alcance.
- Protocolo, aprobación ética y caracterización de participantes si hay estudio humano.
- Tabla por clase y matriz de confusión del modelo vigente.
- Ablation detector solo vs +Depth vs +tracking/CERM.
- Análisis de error cualitativo y cuantitativo.
- Repetibilidad con commits/hashes/entorno.
- Amenazas a validez interna, externa, de constructo y conclusión.

