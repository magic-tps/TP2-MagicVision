# Problemas, limitaciones y análisis crítico

## 1. Criterio de severidad

- **Crítica:** puede causar daño, exposición grave o invalidez de resultados si se despliega sin corregir.
- **Alta:** bloquea producción/tesis concluyente o afecta fuertemente seguridad, precisión o disponibilidad.
- **Media:** degrada mantenibilidad, rendimiento o confiabilidad; requiere planificación.
- **Baja:** deuda/claridad sin impacto inmediato demostrado.

## 2. Hallazgos priorizados

| ID | Severidad | Hallazgo | Evidencia | Impacto |
|---|---|---|---|---|
| H01 | CRÍTICA para uso de movilidad autónoma | No existe evidencia para garantizar camino libre o movilidad segura | Mensaje vacío de `RiskAssessmentService`; ausencia de estudio con usuarios | Falso sentido de seguridad si se comunica mal. |
| H02 | ALTA | Profundidad sin calibración de cámara | `depth_config.json`: `uncalibrated`, `camera_calibration:null` | Umbrales “métricos” pueden no corresponder a distancia física. |
| H03 | ALTA | Dataset/holdout no plenamente revisado | 998 human-reviewed vs 23.228 inherited; preflight | Métricas pueden estar sesgadas por omisiones/errores heredados. |
| H04 | ALTA | `fire_extinguisher` no evaluable en val/test | `missing_classes_by_split` | No se puede defender calidad de las 22 clases. |
| H05 | ALTA | Recall agregado 0,44303 y mAP50-95 0,26854 | `results.csv`, época 78 | Riesgo de falsos negativos; insuficiente para seguridad. |
| H06 | ALTA | Latencia móvil corta ~2,18 s/ciclo en APK debug histórica | `phone_latency_before.json` | Alertas potencialmente tardías; no hay benchmark release actual. |
| H07 | ALTA | Release firmado con clave debug | `android/app/build.gradle.kts` | No apto para distribución segura/Play Store. |
| H08 | ALTA si AWS se publica | API restringida por IP, sin autenticación de identidad en cliente | `template.yaml` ResourcePolicy CIDR; cliente solo `Accept` | IP compartida/NAT no identifica usuario; exposición/abuso si política cambia. |
| H09 | ALTA | Evaluación con usuarios/OM/accesibilidad no encontrada | búsqueda en docs/tests | No sustenta utilidad, comprensión ni seguridad humana. |
| H10 | MEDIA-ALTA | `usesCleartextTraffic=true` | Manifest | Permite tráfico HTTP de otros componentes aunque AWS exija HTTPS. |
| H11 | MEDIA | Contrato NMS ambiguo | `nms_in_graph=false`, `requires_nms=false`, IoU no usado | Posibles duplicados si la salida exportada no los resuelve. |
| H12 | MEDIA | Tracking por IoU sin modelo de movimiento | `CampusTracker`; `assignTracks` global | Puede cambiar IDs ante oclusión/cruces; la deduplicación por dirección mitiga repetición de personas. |
| H13 | MEDIA | CERM no calibrado con evidencia humana | umbrales fijos en `campus_contract.dart` | Sobrealerta, fatiga o priorización inadecuada. |
| H14 | MEDIA | `main.dart` concentra demasiadas responsabilidades | Miles de líneas, múltiples dominios y overlay | Cambios frágiles, pruebas y ownership difíciles. |
| H15 | MEDIA | Ruta navegación no es routing peatonal | bearing/distancia en `main.dart` | Instrucciones pueden ignorar edificios, cruces o barreras. |
| H16 | MEDIA | SOS es mediado, no entrega garantizada | `_triggerSos` abre apps externas | Puede fallar sin app/red/confirmación. |
| H17 | MEDIA | Persistencia sensible no cifrada explícitamente | SharedPreferences contactos/historial | Riesgo en dispositivo comprometido/backups/exportación. |
| H18 | MEDIA | Repositorio enorme y sin raíz Git verificada | inventario 57,16 GiB; no `.git` raíz | Reproducibilidad, versionado y revisión dificultados. |
| H19 | MEDIA | Assets VLM huérfanos ~2,12 GB | `assets/mobilevlm`, no `pubspec` | Confusión, copias y almacenamiento innecesario. |
| H20 | MEDIA | 75 paquetes tienen versiones posteriores incompatibles | salida reproducida de `flutter` | Riesgo futuro de soporte/seguridad; actualización no trivial. |
| H21 | RESUELTO EN CÓDIGO | USB host dejó de ser obligatorio | Manifest `required=false` | La ausencia de USB host no excluye por ese requisito; hardware USB real pendiente. |
| H22 | MEDIA | No hay fallback local/remoto | `ObjectDetectionFactory` | Una falla deja la ruta sin alternativa. |
| H23 | BAJA-MEDIA | Release sin minify/shrink | Gradle | APK y superficie mayores; se desactivó por compatibilidad ML Kit. |
| H24 | BAJA-MEDIA | Descripción `pubspec` genérica | “A new Flutter project.” | Baja calidad de metadatos y mantenibilidad. |
| H25 | MEDIA-ALTA | Cuadros en vídeo con desfase entre capturas | `LiveDetectionPreview`; hora de último análisis; ventana 5 s | Movimiento puede desalinear cajas; el inspector exacto permite contrastarlas. |
| H26 | MEDIA-ALTA | Exclusión voluntaria de clases | `setExcludedClasses`; casillas y voz | Una clase excluida deja de avisar aunque fuera peligrosa; UI debe comunicar la selección. |
| H27 | MEDIA | Continuidad de fondo limitada por proceso/fabricante | FGS, wake lock, `onTaskRemoved` | Cámara/CPU activas consumen energía; pruebas prolongadas y USB en reposo pendientes. |
| H28 | CORREGIDO; MATRIZ FÍSICA PENDIENTE | Doble rotación del preview Camera2 | Separación `preview_rotation_degrees` / `rotation_degrees` | Trasera observada derecha; frontal/USB/giros no validados en conjunto. |

## 3. Riesgos de percepción

- Objetos fuera de 22 clases son invisibles al detector.
- Cajas pequeñas, ocluidas, borrosas, a contraluz o fuera del dominio pueden omitirse.
- Vidrio es especialmente sensible a reflejos/transparencia; el código reconoce incertidumbre, pero no hay benchmark específico final.
- Escalera, bache y bordillo necesitan diversidad de geometrías/cámaras; métricas agregadas ocultan el desempeño crítico.
- Una confianza >0,30 puede activar una prioridad alta; CERM pondera clase/geometría mucho más que confianza.
- No se encontró detección explícita de superficie mojada, cable o ascensor; fueron excluidos de Campus22.

## 4. Rendimiento y energía

Los dos modelos son FP32/CPU y pesan ~170 MB. El ciclo captura, decodifica, crea tensor, cruza MethodChannel, ejecuta detector y opcionalmente Depth. La evidencia debug muestra que Depth es más lento que el detector. No hay perfil sostenido release, por lo que no se sabe si la asistencia mantiene latencia aceptable, consumo o temperatura durante uso real. Ejecutar continuamente cámara+dos ONNX+TTS/GPS puede ser energéticamente costoso; esto es una inferencia arquitectónica, no una medición.

## 5. Concurrencia y ciclo de vida

Fortalezas: una operación por vez, generaciones de cancelación, descarte de stale, filtro que invalida resultados y servicio explícito de continuidad en fondo. Sin FGS, background suspende cámara/voz. Riesgos restantes:

- callbacks de plugins nativos y lifecycle pueden variar entre fabricantes;
- cerrar cámara/ORT durante detach o background requiere pruebas stress físicas;
- un ciclo >5 s caduca aunque termine correctamente;
- speech, diálogo, navegación y cámara comparten un `State` grande;
- no se probaron rotación, low-memory kill y reanudación prolongada en matriz de dispositivos.

## 6. Privacidad y seguridad

### Positivo

- Inferencia local por defecto; imágenes no se guardan por defecto.
- Captura de dataset requiere flags y consentimiento; sanea metadatos y limita 100.
- Hash/tamaño de modelos verificados; backend limita tamaño/tipos y no devuelve imágenes en jobs.
- AWS usa HTTPS y recurso de API con CIDR whitelist; SageMaker tiene network isolation.

### Pendiente

- El Manifest permite cleartext global.
- Contactos/historial no usan almacenamiento cifrado explícito.
- Falta política de privacidad/retención visible en app.
- CIDR no equivale a autenticación/autorización por usuario.
- No se verificó SAST/SCA, SBOM, firma release, Play Integrity ni gestión de vulnerabilidades.
- Logs y exports pueden contener texto sensible; deben tener esquema de minimización y borrado.

## 7. Deuda y duplicación

El workspace conserva builds, caches, venvs, toolchains, modelos base, modelos activos, artefactos legacy, copias consolidadas y backups. Esto ofrece trazabilidad, pero dificulta saber qué es autoritativo. Hay contratos similares en Dart/Python/JSON; informes históricos con cifras válidas para versiones distintas; dos rutas de inferencia; y lógica de UI/dominio en `main.dart`. Se necesita un manifiesto de release por commit/hash y almacenamiento externo para binarios/datasets.

## 8. Qué impide producción

1. No existe definición/aceptación de riesgo de uso.
2. No hay validación robusta de exactitud crítica ni profundidad.
3. No hay estudio con población objetivo y profesionales.
4. Latencia/energía/estabilidad release no están caracterizadas.
5. Firma, seguridad, privacidad y cumplimiento de distribución incompletos.
6. Navegación/SOS no son servicios garantizados.
7. Falta monitoreo de fallos y proceso de actualización segura del modelo.

## 9. Fortalezas técnicas

- Contratos estrictos de hash/shape/clases/freshness.
- Inferencia local y privacidad por defecto.
- Separación `distanceM` calibrada vs estimada.
- Cancelación y correlación cuidadosas.
- Mensaje explícito de que ausencia de detección no confirma seguridad.
- Pruebas extensas de software y artefactos de paridad.
- Pipeline ML con procedencia, preflight y advertencias honestas.

