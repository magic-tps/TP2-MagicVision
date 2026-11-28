# Guía para sustentación

## 1. Tesis técnica central

MagicVision demuestra la factibilidad de ejecutar en Android una cadena local de percepción y asistencia: cámara → YOLO26m Campus22 → profundidad monocular estimada → tracking/CERM → interfaz y voz. El aporte demostrable es la integración y trazabilidad del prototipo; no es una certificación de movilidad segura.

## 2. Guion recomendado de 12 diapositivas

1. Problema y población, usando evidencia académica externa a incorporar.
2. Alcance y claims: apoyo experimental, no reemplazo de ayudas.
3. Requisitos: privacidad local, frescura, respuesta auditiva y campus.
4. Arquitectura extremo a extremo.
5. Dataset/taxonomía Campus22 y procedencia.
6. Detector y exportación ONNX.
7. Depth y su limitación de calibración.
8. CERM, tracking y supresión de alertas.
9. App/UX: OCR, voz, navegación, contactos/SOS.
10. Pruebas y métricas, separando reproducido/documentado/no disponible.
11. Limitaciones y riesgos.
12. Roadmap experimental y contribución ODS/ABET.

## 3. Flujo resumido para explicar oralmente

“La app restaura la cámara elegida y carga dos sesiones ONNX CPU. Solicita un frame reciente JPEG o píxeles directos opcionales, prepara RGB letterbox 640 por 640 y ejecuta Campus22; con detecciones válidas, ejecuta Depth sobre el mismo tensor. Excluye las clases elegidas antes de CERM y seguimiento. El tracker usa asignación global por clase e IoU; CERM aplica reglas. Personas se agrupan por dirección, se priorizan máximo dos avisos y TTS anuncia distancias como estimadas. El vídeo permanece en movimiento con cuadros del último análisis; el inspector muestra la foto exacta. Un servicio iniciado visible permite continuar en reposo. Cambios de clases, cancelación, desconexión y caducidad invalidan resultados.”

## 4. Cifras que pueden citarse

- 22 clases Campus22.
- 24.226 imágenes experimentales: 16.570/5.238/2.418.
- 998 revisadas explícitamente y 23.228 heredadas.
- Mejor época 78: P 0,57324; R 0,44303; mAP50 0,45257; mAP50-95 0,26854.
- ONNX detector 81.731.115 bytes; Depth 88.385.057 bytes.
- Paridad: 40 imágenes y 89/89 detecciones, no exactitud.
- Regresión vigente registrada: 159 tests aprobados, uno omitido; analyze limpio. No se reejecutó para editar documentación.
- Muestra móvil histórica: ~2,18 s mediana/ciclo debug; no FPS estable.

Siempre mencionar la fuente y limitación junto a la cifra.

## 5. Cifras/afirmaciones que no deben hacerse

- “Detecta todos los obstáculos” o “camino seguro/despejado”.
- “La profundidad mide metros exactos”.
- “Funciona a 30 FPS” o “1 FPS” sin benchmark actual.
- “Tiene 95 % de precisión” si no existe esa métrica.
- Usar métricas del modelo histórico de 10 clases como Campus22.
- “Validado con personas ciegas” o “clínicamente validado”.
- “SOS llama/envía automáticamente” sin explicar mediación externa.
- “Navegación giro a giro” para el bearing directo.
- “AWS está desplegado” sin evidencia operativa.

## 6. Preguntas probables y respuestas trazables

### ¿Por qué YOLO26m?

El repositorio conserva el run y exportación del modelo m; el compromiso buscado fue capacidad frente a una variante pequeña. Sin embargo, no hay comparación móvil final n/s/m para Campus22, por lo que no se afirma que sea óptimo.

### ¿CERM es inteligencia artificial?

Es lógica contextual heurística sobre salidas de modelos. La IA aprendida está en detector/Depth/OCR/STT; CERM codifica reglas, tracking y prioridades auditables.

### ¿Cómo evitan alertas repetidas?

Asignación global por IoU; clave track+clase y 7 s para clases generales. Personas se agrupan/deduplican por dirección durante 20 s, aunque cambie el ID. Aumento de riesgo o caída ≥1 m permiten aviso anticipado. Máximo dos avisos/ciclo; no se ha evaluado formalmente carga cognitiva.

### ¿Por qué Depth no es una distancia real?

El modelo da escala preentrenada, pero `camera_calibration` es nula y las unidades se declaran no calibradas. Se usa como estimación aproximada y necesita evaluación física.

### ¿Funciona sin Internet?

El núcleo YOLO+Depth+CERM local sí. OCR/STT/TTS dependen de recursos instalados; geocoding/mapas/WhatsApp/AWS pueden requerir red.

### ¿Qué se validó en teléfono?

Hay evidencia histórica y observaciones puntuales nuevas en SM-S938U1/API 37: instalación debug, orientación trasera y tres inferencias nuevas en `Dozing`. El último overlay quedó pendiente de observación física al bloquearse el teléfono; audio en reposo, USB, exactitud y estabilidad prolongada no se deducen de esas comprobaciones.

### ¿Qué significa desactivar personas u otra clase?

Se filtran sus detecciones antes de CERM, cuadros y avisos; el modelo conserva sus 22 clases. La elección se guarda y puede hacerse por voz. Una clase excluida no advertirá peligros de ese tipo.

### ¿Los cuadros siguen objetos en tiempo real?

Se actualizan con cada análisis vigente mientras el vídeo continúa. No se predice el movimiento entre capturas, por lo que puede haber desfase; la foto del inspector sí conserva la correspondencia exacta con las cajas.

### ¿Qué pasa si no detecta nada?

La app dice que no se detectaron objetos, pero explícitamente aclara que esto no confirma camino libre.

### ¿Principal limitación?

Falta de ground truth plenamente revisado y evaluación humana/operacional; además, Depth no calibrada y latencia móvil por caracterizar.

### ¿Contribución académica?

Integración local trazable de percepción, contexto temporal y alerta auditiva para un dominio universitario; su impacto social aún es hipótesis a evaluar.

## 7. Demostración segura

- Usar una escena de mesa controlada, sin caminar.
- Mostrar versión/hash/configuración.
- Ejecutar detección, OCR y pausa/reanudación.
- Aclarar que las cajas son predicciones.
- Tener plan B con video/logs si falla hardware.
- No activar SOS hacia un contacto real sin coordinación.
- No pedir a una persona con discapacidad que dependa del prototipo.

## 8. Evidencias para anexos

| Evidencia | Ruta |
|---|---|
| Código app | `01_app_magicvision_final/app_flutter_magicvision/lib` |
| Config modelo | `assets/models/model_config.json`, `depth_config.json` |
| CERM | `lib/core/config/campus_contract.dart` y `walking_assist.dart` |
| Métricas | `training/runs/.../results.csv` |
| Preflight | `reports/campus22_full_existing_preflight.json` |
| Paridad | `tools/local_inference/artifacts/validation.json` |
| Rendimiento | `phone_latency_before.json`; documentos S25 |
| Tests | `test/`, `integration_test/`, reportes XML |
| Inventario | `03_documentacion/INVENTARIO_MAESTRO_COMPLETO.md` |

## 9. Glosario

| Término | Definición en este proyecto |
|---|---|
| Campus22 | Taxonomía ordenada de 22 clases para contexto universitario. |
| YOLO26m | Variante de detector registrada por la configuración/Ultralytics. |
| ONNX | Formato de intercambio usado para despliegue móvil. |
| ORT | ONNX Runtime Android. |
| Letterbox | Redimensionado conservando aspecto con padding. |
| Bounding box | Rectángulo normalizado de una detección. |
| CERM | Motor contextual heurístico de riesgo y mensajes. |
| IoU | Intersección sobre unión usada para asociar cajas. |
| NMS | Supresión de cajas duplicadas; no se encontró etapa explícita local. |
| Depth monocular | Estimación de profundidad desde una sola imagen. |
| TTS/STT | Texto a voz / voz a texto. |
| OCR | Reconocimiento óptico de caracteres. |
| mAP50 / mAP50-95 | Métricas de detección a umbrales IoU; no son “seguridad”. |
| Paridad | Similitud entre implementación PyTorch y ONNX, no calidad ground truth. |
| Ground truth | Anotación de referencia validada para evaluación. |
| Freshness | Edad máxima aceptada de una captura/resultado. |

## 10. Datos faltantes antes de cerrar tesis/paper

1. Problema, objetivo e hipótesis oficiales.
2. Matriz de requisitos y trazabilidad.
3. Holdout completamente revisado y resultados por clase.
4. Error de Depth con protocolo físico.
5. Benchmark release sostenido y multidispositivo.
6. Análisis de falsos negativos críticos.
7. Estudio de accesibilidad/usuario con aprobación ética.
8. Baselines y ablations.
9. Versión Git/DOI/manifiesto reproducible.
10. Amenazas a validez y declaración de datos/licencias.

## 11. Checklist de coherencia final

- Modelo activo: Campus22 de 22 clases, no legacy 10.
- Ruta default: local, no AWS.
- Distancia: estimada/no calibrada.
- CERM: reglas, no red neuronal.
- Tests: software, no validación humana.
- Teléfono: separar evidencia histórica, observaciones puntuales del 05/11 y verificaciones físicas pendientes de la última APK.
- ODS: alineación potencial, no impacto medido.
- ABET: evidencia de proyecto, no logro automático del outcome.

