# Roadmap técnico priorizado

Esta tabla describe trabajo **pendiente**, no funcionalidades ya entregadas. Cámara seleccionable, orientación, clases, agrupación de personas, ajustes y continuidad con pantalla bloqueada ya se implementaron; todavía requieren validación de campo. P0 bloquea afirmaciones de eficacia; P1 una beta investigativa; P2 mejora ingeniería.

| Mejora | Problema actual | Evidencia | Propuesta | Beneficio esperado | Dificultad | Prioridad | Validación necesaria |
|---|---|---|---|---|---|---|---|
| Definir claims y protocolo de seguridad | Riesgo de presentar apoyo como garantía | H01/H09 | Especificar uso previsto, exclusiones, hazard analysis y stop criteria con comité ético/OM | Comunicación responsable | Media | P0 | Revisión ética, legal y de expertos |
| Completar ground truth Campus22 | 23.228 anotaciones heredadas | preflight | Revisar estratificadamente imágenes y cajas críticas; registrar acuerdo interanotador | Métricas defendibles | Alta | P0 | Auditoría de etiquetas y muestreo independiente |
| Holdout completo por clase | Extintor ausente y clases raras | preflight | Crear test separado por sesión/fuente, con todas las clases y negativos verificados | Evaluación por clase | Alta | P0 | P/R/AP e IC por clase/subgrupo |
| Evaluar/calibrar Depth | No hay error métrico | `camera_calibration=null` | Dataset de distancias por dispositivo/altura/óptica; comparar MAE/AbsRel; decidir si calibrar o eliminar lenguaje métrico | Riesgo consistente | Alta | P0 | Ground truth láser/cinta, múltiples escenas y teléfonos |
| Benchmark Android release | Solo muestras debug cortas | artefactos S25 | Protocolo ≥30 min, warm/cold, p50/p95/p99, RAM/CPU/batería/temperatura, varios dispositivos | Presupuesto real de latencia/energía | Media | P0 | Scripts y condiciones repetibles |
| Validación con usuarios segura | No existe evidencia UX real | búsqueda | Estudio por fases: laboratorio estático → recorridos controlados con acompañamiento; consentimiento y accesibilidad | Comprensión/carga/valor real | Alta | P0 | Comité ético, OM, métricas humanas; nunca usar app sola |
| Cuantización evaluada | 170 MB FP32 y latencia alta | modelos/config | Probar INT8 estático/dinámico o FP16 solo si ORT/provider lo soporta; calibración representativa | Menor RAM/latencia | Media-Alta | P1 | Paridad, AP por clase, Depth error, benchmark móvil |
| Optimizar Depth condicional | Depth domina tiempo | latencias | Mantener skip sin detección; evaluar frecuencia adaptativa/ROI o modelo menor con criterios de riesgo | Menor latencia/energía | Media | P1 | No degradar recall de alertas ni error de rango |
| Evaluar y robustecer tracking | Asignación global IoU sin movimiento | `CampusTracker`; `assignTracks` | Usar la asignación actual como baseline y comparar motion/Kalman o tracker liviano | Menos ID switches/duplicados | Media | P1 | MOTA/IDF1/ID switches en secuencias campus |
| Calibrar CERM | Umbrales heurísticos | contrato | Dataset de escenarios anotados por expertos; análisis de sensibilidad y ablation | Prioridad más defendible | Alta | P1 | Recall de peligros, tasa de alertas y carga cognitiva |
| Resolver contrato NMS | Config ambigua | model config | Inspeccionar grafo/export; documentar supresión o agregar NMS probado | Evitar duplicados | Baja-Media | P1 | Fixtures con cajas solapadas y paridad |
| Modularizar `main.dart` | Acoplamiento alto | archivo principal | Extraer controllers de voz, navegación, contactos, OCR y lifecycle; interfaces inyectables | Mantenibilidad/testabilidad | Media | P1 | Regresión vigente de 159 pruebas más nuevas pruebas de contratos |
| Endurecer release Android | Firma debug/cleartext | Gradle/Manifest | Keystore seguro fuera del repo, cleartext false, shrink con reglas, SBOM y pipeline firmado | Distribución segura | Media | P1 | Build release, firma, ML Kit/ORT, pruebas SCA |
| Mejorar almacenamiento privado | SharedPreferences sensible | contactos/historial | Minimización, borrado, consentimiento, cifrado con Keystore cuando aplique | Privacidad | Media | P1 | Threat model y pruebas de migración |
| Autenticar ruta AWS | CIDR sin identidad | template/client | Si se conserva: auth de corta duración, WAF/quotas, no secretos embebidos; o retirar de build local | Menos abuso/exposición | Alta | P1 | Pen test, IAM least privilege, logs sin PII |
| Accesibilidad sistemática | TalkBack/contraste no auditados | UI/tests; hápticos/verbosidad ya configurables | Revisar Semantics, foco, contraste y uso de clases/pantalla por voz | Uso más inclusivo | Media | P1 | TalkBack, Accessibility Scanner y usuarios |
| Matriz de dispositivos | Evidencia puntual de un teléfono | docs | Gamas distintas desde minSdk 24, incluyendo API 37 observado, formatos de página y cámaras/idiomas | Compatibilidad real | Alta | P1 | Suite física automatizada |
| Navegación responsable | Bearing recto puede engañar | navegación | Reetiquetar como orientación; usar proveedor de rutas accesibles solo con datos fiables y advertencias | Menos interpretación errónea | Alta | P1 | Evaluación de rutas, interiores y fallos |
| Gobernanza de repositorio | 57 GiB/duplicados | inventario | Git/LFS/DVC o registry; separar datos/modelos/builds; manifiesto de release con hashes | Reproducibilidad | Media | P2 | Reconstrucción limpia desde snapshot |
| Política de dependencias | 75 upgrades disponibles | salida Flutter | Renovate/Dependabot, ventanas de actualización y pruebas por plugin | Soporte/seguridad | Media | P2 | Analyze, tests, build y dispositivo |
| CI integral | Evidencia dispersa | logs/XML | Pipeline determinista Flutter+Python+hashes+APK smoke; artefactos versionados | Menos regresiones | Media | P2 | Ejecución limpia y repetible |
| Validar overlay y todas las cámaras | Última superposición física pendiente | `LiveDetectionPreview`; orientación observada solo en trasera | Comprobar porcentajes, `cover`, frontal, giros, modos y movimiento; medir desfase | Correspondencia visual documentada | Media | P1 | Escenas controladas y comparación con captura exacta |
| Medir alertas en multitudes | Cooldown de personas 20 s es heurístico | `CampusAlertManager`; `groupedHazardMessages` | Comparar agrupación/selección con casos anotados y evaluación ética de carga | Menos repetición sin ocultar escaladas | Media-Alta | P1 | Avisos/min, recall de peligros, comprensión y preferencias |
| Caracterizar pantalla bloqueada | Solo tres ciclos puntuales comprobados | FGS/wake lock y `Dozing` | Ensayos sostenidos con bloqueo, audio, USB/OTG, revocación y cierre | Continuidad y energía reproducibles | Media | P1 | Matriz de teléfonos, temperatura, batería, recuperación y cese real |

## Orden recomendado

### Etapa 1 — validez antes de optimización

Claims, ética, ground truth, holdout, profundidad y benchmark. No reentrenar todavía por inercia: primero determinar si la limitación proviene de datos, taxonomía, umbral, dominio o arquitectura.

### Etapa 2 — modelo y alertas

Solo si la evaluación confirma brechas: balancear/revisar clases, reentrenar con diseño controlado, comparar baseline vs candidato, calibrar umbral y CERM. Reentrenar está justificado si la revisión demuestra falsos negativos sistemáticos, clases raras insuficientes o domain shift; no por el simple deseo de una cifra mayor.

### Etapa 3 — dispositivo y producto

Optimización ORT/cuántica, tracking, accesibilidad, privacidad, release y matriz Android. Toda optimización debe conservar exactitud/seguridad por clase.

### Etapa 4 — estudio humano

Pruebas escalonadas con acompañamiento profesional, nunca movilidad autónoma basada solo en el prototipo. Definir resultados como comprensión, carga, tiempo de respuesta y utilidad percibida, no “seguridad garantizada”.

## Criterios mínimos de salida de una beta investigativa

- Holdout humano y completo, con resultados por clase/subgrupo.
- Depth calibrada/evaluada o mensajes sin metros.
- Latencia p95 y estabilidad sostenida aceptadas por protocolo.
- TalkBack/contraste y flujo sin visión verificados.
- Firma release, privacidad y threat model cerrados.
- Protocolo ético aprobado y disclaimers claros.
- Cero afirmaciones de camino libre o reemplazo de ayudas primarias.

