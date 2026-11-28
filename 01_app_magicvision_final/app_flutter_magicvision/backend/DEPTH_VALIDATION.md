# Validación local del cambio — 28/09/2026

## Alcance

Backend existente de diez clases; sin despliegue, cambios AWS ni modificación del
checkpoint original. Entorno de ejecución preparado en
`C:/Users/User/Desktop/Tomas/Tesis/.venv_depth_cu118`: Python 3.11.16,
PyTorch 2.7.1+cu118, Torchvision 0.22.1+cu118, CUDA 11.8, Ultralytics 8.4.159,
Windows y NVIDIA GeForce RTX 4070. `uv pip check` no encontró incompatibilidades.
Este entorno local no es Docker/Linux ni Tesla T4.

## Compatibilidad del detector

Se ejecutó el handler JPEG real con Ultralytics 8.4.56, guardando su respuesta, y
se repitió con 8.4.159 sobre los mismos bytes y la misma versión PyTorch/CUDA.
Imágenes del split test existente:

| Imagen | Detecciones en ambas versiones | Máxima diferencia absoluta en confianza/coordenadas normalizadas |
|---|---:|---:|
| coco_filtered_000000000872.jpg | 1 | 0.00002350 |
| coco_filtered_000000000885.jpg | 5 | 0.00049406 |
| coco_filtered_000000002006.jpg | 3 | 0.00006020 |

La selección predeterminada de cabezal en 8.4.159 inicialmente cambió las detecciones.
Se corrigió fijando `nms=False`, equivalente al modo anterior de YOLO26. Tras la
corrección coinciden clases, cantidades y estructura, con pequeñas diferencias
numéricas; **no se afirma igualdad bit a bit entre versiones ni equivalencia de
precisión en todo el dataset**. Activar S o M conservó exactamente las detecciones
del detector solo dentro de 8.4.159 en estas tres imágenes.

SHA256 del `best.pt` original antes y después:

```text
704361e5746e23160b95976d342484d250a7931fabbbe798dd1d4e48d269367f
```

El Dockerfile histórico mantiene 8.4.56. `ENABLE_DEPTH=false` conserva los campos
anteriores; el rollback completo conserva además la versión histórica.

## Pruebas ejecutadas

- **134 pruebas pasaron** en `backend` y `scripts/aws/tests`, con dos advertencias
  de deprecación de dependencias del cliente de pruebas FastAPI/Starlette.
- S y M cargaron ambos modelos y procesaron las tres imágenes con conexiones de
  socket bloqueadas durante inicialización e inferencia. Se verificaron distancias
  finitas/positivas o null y conservación de las detecciones. Esto prueba inferencia
  local sin descargas, no que las distancias sean físicamente correctas.
- S ejecutó una imagen real en CPU con `MODEL_DEVICE=cpu`. La selección `auto` sin
  CUDA se cubre en las pruebas unitarias del runtime.
- El artefacto nuevo pasó `verify_container.py` sobre el runtime local CUDA 11.8:
  carga, etiquetas, warm-up, `/ping`, JPEG válido y rechazo de MIME/JPEG/tamaño
  inválidos. No se ejecutó dentro de Docker: Docker no está instalado aquí.
- La evaluación de distancias tiene pruebas con datos sintéticos de cálculo y
  asociación; **no se generó un MAE/RMSE experimental de distancia física**.

## Benchmark local realmente medido

Una imagen fija, `coco_filtered_000000000885.jpg`, tres warm-ups adicionales y
20 inferencias medidas por variante. Ejecución secuencial por procesos separados,
detector 640, Depth 768, FP32. No incluye red ni cold start. No comparar directamente
con los aproximadamente 1.46 s del endpoint AWS: hardware y alcance son distintos.

| Métrica | Depth S | Depth M |
|---|---:|---:|
| Detector, mediana ms | 7.340 | 7.635 |
| Depth, mediana ms | 8.305 | 9.560 |
| Fusión, mediana ms | 1.690 | 1.675 |
| Total, mediana ms | 19.305 | 20.825 |
| Total, promedio ms | 19.276 | 20.890 |
| Total, p95 ms | 20.021 | 21.975 |
| FPS aproximado, inverso del promedio | 51.88 | 47.87 |
| Pico VRAM asignada por PyTorch, MiB | 365.99 | 457.10 |
| Pico VRAM reservada por PyTorch, MiB | 428.00 | 580.00 |

Son mediciones pequeñas de funcionamiento y rendimiento local, no un estudio de
precisión, una recomendación definitiva de modelo ni FPS de la aplicación.
No se sondeó utilización GPU en esta corrida; el script admite hacerlo opcionalmente.

Evidencia JSON con muestras: [S](artifacts/depth-validation/benchmark-s.json),
[M](artifacts/depth-validation/benchmark-m.json),
[baseline 8.4.56](artifacts/depth-validation/detector-8.4.56.json),
[comparación 8.4.159](artifacts/depth-validation/detector-8.4.159.json),
[smoke S](artifacts/depth-validation/smoke-s.json),
[smoke M](artifacts/depth-validation/smoke-m.json),
[CPU](artifacts/depth-validation/smoke-cpu.json),
[artefacto](artifacts/depth-validation/artifact-runtime.json).
`artifacts/` está ignorado por Git; estos archivos están disponibles en este workspace.

## Archivos del cambio

| Archivo | Cambio |
|---|---|
| `sagemaker/serve.py` | Carga única opcional, inferencia sobre la misma imagen, fusión, tiempos, compatibilidad del cabezal |
| `sagemaker/object_depth.py` (nuevo) | Adaptador verificado, validación de pesos locales, ROI/mediana y extensión por clase |
| `lambda/schema.py` | Validación y serialización de campos opcionales sin introducirlos en respuestas antiguas |
| `sagemaker/requirements-depth.txt` (nuevo) | Ultralytics 8.4.159 y dependencias del servidor |
| `sagemaker/Dockerfile.depth` | Sustituye CUDA 12.8 experimental por el stack 11.8 y activa el nuevo flag |
| `sagemaker/Dockerfile` | Incluye el módulo auxiliar; conserva versiones históricas |
| `sagemaker/.dockerignore` | Permite copiar los archivos nuevos en el build |
| `package_model.py` | Incluye uno o varios pesos Depth locales en un artefacto nuevo |
| `sagemaker/verify_container.py` | Verifica artefactos con Depth y arranque combinado |
| `depth_cli.py` (nuevo) | Reutiliza el handler real para herramientas locales |
| `benchmark_depth.py` (nuevo) | Warm-up separado, 20 iteraciones, tiempos, FPS, VRAM y telemetría opcional |
| `validate_distance.py` (nuevo) | CSV, errores, cobertura y rechazo de asociaciones ambiguas |
| `test_object_depth.py` (nuevo) | ROI, datos inválidos, null, flags, carga única, API sync/async y cálculo de errores |
| `../scripts/aws/workflow.py` | Añade el módulo nuevo a la huella de fuentes de la imagen histórica |
| `../README.md`, `README.md` (nuevo), `DEPTH_VALIDATION.md` (nuevo) | Uso, compatibilidad, limitaciones y evidencia |
| `../.gitignore` | Excluye el entorno local propuesto en la guía |

Pesos preparados en `artifacts/depth-model/`. Nuevo archivo
`artifacts/model-depth.tar.gz`: contiene best.pt, labels.txt, config.json y Depth S/M.
No se sobrescribió `artifacts/model.tar.gz`. Hash del nuevo tar:
`3df92da9fd1a96325731072a2218583d3563e29473f5c6fdeb5d73dbd6c40bf9`.

Pendiente: build Docker y prueba offline sobre Linux/T4, benchmark representativo
en AWS y distancias conocidas capturadas con Samsung S25 Ultra. La salida métrica
no constituye una medición de seguridad certificada.
