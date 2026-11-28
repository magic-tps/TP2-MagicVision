# Backend MagicVision: detector actual + Depth opcional

Estado de las pruebas y lista de archivos: [validación local](DEPTH_VALIDATION.md).

## Flujo y compatibilidad

```text
Flutter -> API Gateway -> Lambda (lambda/api.py) -> SageMaker (sagemaker/serve.py)
 JPEG multipart             v1 sync o async         un proceso, un lock
                                                       |
                                             JPEG orientado una vez
                                                /            \
                                            best.pt      YOLO26 Depth
                                                \            /
                                             cajas + mapa H x W
                                                       |
                                      ROI inferior-central + mediana -> JSON
```

`/v1/inference` recibe multipart `image` y opcionalmente `request_id` (UUID).
SageMaker recibe el JPEG binario en `/invocations`, `Content-Type: image/jpeg`.
Se conservan límite de 2 MiB, dimensiones de hasta 1280 por eje, orientación EXIF,
labels, confianza, parámetros del detector y cajas **normalizadas** con
`left/top/right/bottom`. No se convierten las cajas públicas a píxeles ni se
renombra `label`. Lambda valida y conserva los campos nuevos tanto en sync como
en los resultados del polling async. No hay cambios de API Gateway, API keys,
credenciales, escalado, Flutter ni recursos AWS.

Se cargan los modelos una vez antes de abrir el servidor. El log incluye versiones,
device, checkpoint, tiempos de carga con warm-up y memoria GPU asignada/reservada.
Un lock serializa los dos modelos por petición. La imagen RGB ya orientada se pasa
a ambos; cada predictor hace su propio preprocesamiento. Depth se ejecuta una vez
incluso si no hay detecciones. No se usa FP16, TTA ni concurrencia entre modelos.
Ultralytics protege `predict` mediante su modo de inferencia; el adaptador Depth
también usa explícitamente `torch.inference_mode()`.

## Soporte comprobado

Se inspeccionaron los wheels publicados de **8.4.56, 8.4.103 y 8.4.104** y el código
local de **8.4.159**. Las primeras dos versiones no contienen la tarea `depth` ni
`DepthMap`; **8.4.104 es la primera versión con YOLO26 Depth**
([release oficial](https://github.com/ultralytics/ultralytics/releases/tag/v8.4.104)).

La API real usada es:

```python
model = YOLO(str(existing_local_path), task='depth')
result = model.predict(image, imgsz=768, device=device, quantize=None)[0]
depth_map = result.depth.data.detach().float().cpu().numpy()
```

`DepthMap.data` contiene un tensor H×W. El predictor elimina el letterbox y escala
a la imagen original; se comprueba la forma y se rechaza un mapa desalineado.
Fuentes: [Results 8.4.159](https://github.com/ultralytics/ultralytics/blob/v8.4.159/ultralytics/engine/results.py),
[predictor 8.4.159](https://github.com/ultralytics/ultralytics/blob/v8.4.159/ultralytics/models/yolo/depth/predict.py)
y [documentación Depth](https://docs.ultralytics.com/tasks/depth/).

Se fija **8.4.159** en `sagemaker/requirements-depth.txt`: es la revisión inspeccionada
del entorno Depth existente e incluye las correcciones posteriores de alineación
del predictor. No se afirma que 8.4.159 sea el mínimo histórico. El mínimo de API
no garantiza compatibilidad con cualquier checkpoint posterior.

Se encontró otro cambio de compatibilidad: 8.4.159 usa NMS externo por defecto,
mientras que este YOLO26 en 8.4.56 usaba su cabezal one-to-one sin NMS. Sin corregirlo,
la prueba real cambió las detecciones. `serve.py` fija **`nms=False`** tanto en el
warm-up como en cada predicción para conservar el modo anterior. Este argumento
ya era válido y tenía ese valor por defecto en 8.4.56; no altera los pesos.
En 8.4.159 la precisión se selecciona con `quantize=None` (FP32); `half=False`
sigue aceptado pero está deprecado y produciría una advertencia por petición.

La imagen histórica `Dockerfile` y `requirements.txt` mantienen **8.4.56**.
`Dockerfile.depth` corrige la receta experimental anterior que instalaba CUDA 12.8:
ahora ambas recetas fijan **torch 2.7.1+cu118 / torchvision 0.22.1+cu118**, resuelven
dependencias con `constraints-cu118.txt`, ejecutan `pip check` y comprueban CUDA 11.8.
No se reutilizan los reportes Docker antiguos como evidencia de esta modificación.

## Configuración

| Variable | Valor | Efecto |
|---|---|---|
| `ENABLE_DEPTH` | `false` por defecto en Python/imagen histórica | No carga ni ejecuta Depth; mismo JSON anterior |
| `ENABLE_DEPTH` | `true` por defecto en Dockerfile.depth | Añade estimaciones y tiempos |
| `DEPTH_MODEL` | `yolo26s-depth.pt` por defecto; también `yolo26m-depth.pt` | Nombre relativo al directorio de best.pt o ruta absoluta local |
| `MODEL_PATH` | `/opt/ml/model/best.pt` | Detector existente, con labels.txt y config.json a su lado |
| `MODEL_DEVICE` | `auto` en Python; `cuda` en Docker | `auto` usa CUDA si está disponible, en caso contrario CPU; `cpu` fuerza CPU |

`MODEL_DEVICE=cuda` conserva el error explícito si CUDA no está disponible.
`ENABLE_DEPTH=false` funciona también en la imagen Depth, aunque el cambio de versión
de Ultralytics merece comprobarse en imágenes reales. Para rollback de runtime
completo, usar la imagen histórica 8.4.56 y el artefacto anterior.

`ENABLE_DETECTION_DEPTH` es el flag **anterior de Campus22/v2**. No activarlo junto
con `ENABLE_DEPTH`: se rechaza la combinación. Este trabajo conserva sus clases,
políticas y calibración por separado. El detector original solo reconoce:
person, car, motorcycle, bus, bicycle, stairs, pothole, pole, traffic_sign, obstacle.
Añadir Depth no añade puertas a esas diez clases.

## Preparar el entorno y los pesos

También puedes preparar los pesos desde el repositorio privado mediante la sección
[Model storage — Hugging Face Hub](#model-storage--hugging-face-hub). El servidor
sigue usando los mismos archivos locales.

Comandos PowerShell desde la raíz de la app `01_app_magicvision_final/app_flutter_magicvision`.
Requiere Python 3.11; no instalar torch 2.7.1 en Python 3.14.

```powershell
py -3.11 -m venv backend/.venv-depth
$python = (Resolve-Path backend/.venv-depth/Scripts/python.exe).Path
& $python -m pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118 --index-url https://download.pytorch.org/whl/cu118
& $python -m pip install -r backend/sagemaker/requirements-depth.txt -c backend/sagemaker/constraints-cu118.txt
& $python -m pip check
```

Obtener pesos **explícitamente antes de ejecutar**. Si ya están preparados en
`backend/artifacts/depth-model`, saltar las descargas y la extracción. No sustituir
el `best.pt` original ni un artefacto existente.

```powershell
New-Item -ItemType Directory -Force backend/artifacts/depth-weights | Out-Null
Invoke-WebRequest 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-depth.pt' -OutFile backend/artifacts/depth-weights/yolo26s-depth.pt
Invoke-WebRequest 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m-depth.pt' -OutFile backend/artifacts/depth-weights/yolo26m-depth.pt
& $python backend/package_model.py --weights runs/detect/modelo_final_yolo26m_80e_640_b8/weights/best.pt --labels ml/configs/classes.txt --depth-weights backend/artifacts/depth-weights/yolo26s-depth.pt --depth-weights backend/artifacts/depth-weights/yolo26m-depth.pt --output backend/artifacts/model-depth.tar.gz
New-Item -ItemType Directory backend/artifacts/depth-model | Out-Null
tar -xzf backend/artifacts/model-depth.tar.gz -C backend/artifacts/depth-model
```

El empaquetador comprueba tarea de Depth, nombres únicos y etiquetas del detector;
rechaza sobreescribir un archivo de salida. El contenedor usa estos archivos locales
montados en `/opt/ml/model`; SageMaker los extrae allí desde ModelDataUrl antes del
inicio. Nunca se llama a YOLO con un peso Depth ausente: el startup falla con la ruta
y un mensaje claro. `YOLO_AUTOINSTALL=false` evita instalación implícita de librerías.
No hay descarga automática de pesos en inferencia.

## Servidor local e imagen de prueba

```powershell
$env:MODEL_PATH = (Resolve-Path backend/artifacts/depth-model/best.pt).Path
$env:MODEL_DEVICE = 'auto'
$env:ENABLE_DEPTH = 'true'
$env:DEPTH_MODEL = 'yolo26s-depth.pt'
$env:YOLO_AUTOINSTALL = 'false'
& $python backend/sagemaker/serve.py
```

En otra terminal, usar un JPEG válido de hasta 1280×1280 y 2 MiB:

```powershell
curl.exe http://localhost:8080/ping
curl.exe -X POST http://localhost:8080/invocations -H 'Content-Type: image/jpeg' --data-binary '@backend/artifacts/aws/test.jpg'
```

Request a la API pública ya configurada (ejemplo; no se crea ni modifica esa API):

```powershell
curl.exe -X POST 'https://TU_API/v1/inference' -F 'image=@escena.jpg;type=image/jpeg' -F 'request_id=123e4567-e89b-42d3-a456-426614174000'
```

En modo async retorna HTTP 202 con job_id; consultar `GET /v1/inference/{job_id}`
hasta HTTP 200. El resultado final usa la misma estructura ampliada. El warm-up
prepara ambos modelos cuando Depth está habilitado.

Ejemplo **ilustrativo, no medición** del resultado final de Lambda:

```json
{
  "request_id": "123e4567-e89b-42d3-a456-426614174000",
  "processing_time_ms": 1600.0,
  "image_width": 640,
  "image_height": 480,
  "model_version": "sha256-del-best-pt",
  "detections": [{
    "class_id": 5,
    "label": "stairs",
    "confidence": 0.91,
    "bbox": {"left": 0.2, "top": 0.1, "right": 0.8, "bottom": 0.95},
    "distance_m": 1.74
  }],
  "inference": {"detector_ms": 1400.0, "depth_ms": 190.0, "fusion_ms": 1.0, "total_ms": 1600.0}
}
```

Sin píxeles válidos se devuelve `"distance_m": null`. Sin detecciones: `[]`.
Con Depth desactivado no se añaden `distance_m` ni `inference`. SageMaker no añade
request_id al JSON de v1; Lambda conserva la correlación como antes.

## Fusión y tiempos

`estimate_object_distance(depth_map, bbox)` recibe coordenadas **xyxy en píxeles**
sobre el mapa alineado. Toma x=35–65%, y=60–90%, recorta a los límites de la imagen,
elimina NaN/Inf/valores <=0 y >150 m, y calcula la mediana. El umbral de 150 m es un
filtro inicial de plausibilidad, no un alcance de precisión. El método devuelve
None si la caja o su región no es válida. `estimate_distance_for_class` permite
añadir después reglas evaluadas para escaleras, puertas u otras clases.

`detector_ms` incluye predict y sincronización CUDA; `depth_ms`, predict y la copia
única del mapa a CPU; `fusion_ms`, conversión de detecciones y fusión. `total_ms`
incluye decodificación, espera del lock y las etapas anteriores, hasta antes de
serializar JSON. No incluye red, API Gateway, S3/polling ni cold start. Por eso los
componentes pueden no sumar exactamente total_ms. Fallos del modelo completo
siguen retornando 500; profundidad inválida de un objeto produce null y no elimina
las demás detecciones.

## Benchmark S frente a M

Desde `backend`, con los pesos preparados en `artifacts/depth-model`:

```powershell
& $python benchmark_depth.py --model yolo26s-depth.pt --image artifacts/aws/test.jpg --output artifacts/benchmark-s.json
& $python benchmark_depth.py --model yolo26m-depth.pt --image artifacts/aws/test.jpg --output artifacts/benchmark-m.json
```

También admite `--model-dir`, `--device cpu|cuda|auto`, `--warmup 3`, `--iterations 20`
y `--gpu-utilization`. Se cargan una vez ambos modelos, se hace el warm-up y luego
20 peticiones secuenciales al handler real local. Reporta mediana, promedio, p95
por etapa, FPS aproximado (1000/promedio total), pico VRAM asignada y reservada por
PyTorch, versiones, GPU, hashes de imagen/modelo y muestras individuales. El tiempo
`local_request` añade Flask/serialización. Los sondeos opcionales de nvidia-smi se
hacen entre peticiones: son diagnósticos del dispositivo, no un perfil exacto de
cada kernel. La memoria reportada no representa toda la memoria usada por el driver.

Usar la misma imagen, resolución, hardware y parámetros para S/M. Repetir con
imágenes representativas en Tesla T4; los tiempos de otra GPU no se extrapolan a
AWS. El script separa carga/warm-up de medición. Una imagen sintética sirve para
verificar funcionamiento, no exactitud ni latencia representativa del recorrido.

## Validación con distancias conocidas

Crear un CSV con imágenes reales de la cámara/lente/configuración que se usará.
`class_name` debe coincidir con `label` del modelo; para este best.pt usar nombres
canónicos en inglés (`obstacle`, `stairs`, `person`), no traducciones inventadas:

```csv
image,true_distance_m,class_name
test_050.jpg,0.5,obstacle
test_100.jpg,1.0,obstacle
test_150.jpg,1.5,stairs
test_200.jpg,2.0,stairs
test_300.jpg,3.0,person
test_500.jpg,5.0,person
```

```powershell
& $python validate_distance.py --csv mediciones.csv --model yolo26s-depth.pt --output artifacts/distancias-s.csv
& $python validate_distance.py --csv mediciones.csv --model yolo26m-depth.pt --output artifacts/distancias-m.csv
```

Las rutas de imagen son relativas al CSV, o a `--image-root`. Se infiere una vez
por imagen única. Debe existir una sola detección de la clase medida. Varias
detecciones se marcan `ambiguous_multiple_objects`, sin escoger automáticamente
la de mayor confianza. Se registran también falta de detección, imagen ausente o
profundidad inválida. El CSV resultante contiene referencia, predicción, error
absoluto, error porcentual, clase y estado. El archivo `.metrics.json` contiene
MAE, RMSE, error absoluto mediano y cobertura; las métricas excluyen filas sin
predicción y se informa cuántas se excluyeron. Si no hay pares válidos son null.
No se han inventado imágenes medidas ni errores métricos.

## Model storage — Hugging Face Hub

Repositorio privado de modelos: `magia1709/magicvision-models`, tipo `model`.
Hugging Face almacena/versiona los archivos; no ejecuta inferencia para MagicVision.
`download_models.py` es una herramienta separada de preparación: no se importa en
`serve.py`, no se ejecuta al arrancar el contenedor ni en ninguna petición.

Instalar únicamente la dependencia opcional en el entorno existente, desde la raíz
de la app:

```powershell
python -m pip install -r backend/requirements-hub.txt
```

Ese archivo fija `huggingface_hub==1.6.0`; no incluye PyTorch, Torchvision ni
Ultralytics. Los requirements y Dockerfiles de inferencia no cambian por esta
integración. Para verificar Depth se necesita el entorno existente 8.4.159 descrito
arriba; el smoke test solo abre checkpoints en CPU y comprueba tarea, etiquetas y
configuración, sin inferencia ni entrenamiento.

Usar un token de solo lectura autorizado para el repositorio privado. Ejemplo
PowerShell: **`hf_xxxxxxxxx` es un placeholder**, nunca un token real:

```powershell
$env:HF_TOKEN = "hf_xxxxxxxxx"
$env:HF_MODEL_REPO = "magia1709/magicvision-models"
$env:MODEL_CACHE_DIR = "backend/artifacts/depth-model"
python backend/download_models.py --all --verify
```

Para introducir el valor real sin dejarlo en el historial, puedes usar la interfaz
de Windows «Editar las variables de entorno de esta cuenta», añadir una variable
de usuario `HF_TOKEN` y abrir una nueva terminal. En una terminal ya abierta puedes
importarla sin imprimirla:

```powershell
$env:HF_TOKEN = [Environment]::GetEnvironmentVariable('HF_TOKEN', 'User')
```

No añadir credenciales a `.env` versionados, código, notebooks, README, Dockerfiles,
config.json, scripts, tests ni logs. El script lee exclusivamente
`os.environ.get("HF_TOKEN")`; no tiene token por defecto ni usa automáticamente
un login guardado por `hf auth login`. No se incrusta en la imagen Docker.

| Variable | Valor por defecto |
|---|---|
| `HF_MODEL_REPO` | `magia1709/magicvision-models` |
| `HF_TOKEN` | Ninguno; obligatorio para consultar/descargar el repo privado |
| `MODEL_CACHE_DIR` | `backend/artifacts/depth-model`, resuelto desde el archivo del script |

Si se proporciona un MODEL_CACHE_DIR relativo, se resuelve desde el directorio de
ejecución. Esa variable solo configura la preparación: no modifica MODEL_PATH ni
la lógica de búsqueda existente en el servidor.

Descarga selectiva:

```powershell
python backend/download_models.py                  # Todos, igual a --all
python backend/download_models.py --detector-only  # best.pt, config.json, labels.txt
python backend/download_models.py --depth s        # Solo yolo26s-depth.pt
python backend/download_models.py --depth m        # Solo yolo26m-depth.pt
python backend/download_models.py --all --verify
```

Con HF_TOKEN, el script consulta `HfApi.model_info(files_metadata=True)`, muestra
los **nombres reales** del Hub y fija todas las descargas al SHA del commit devuelto.
Puede seleccionarse una rama, tag o commit mediante `--revision`. No se deducen
nombres a partir de traducciones de Chrome. Si falta alguno, muestra la diferencia
y se detiene antes de reemplazar archivos. Si efectivamente están guardados con
otros nombres, mapearlos **explícitamente** después de revisar la lista; por ejemplo:

```powershell
# Solo si la API confirma que el nombre remoto es realmente mejor.pt:
python backend/download_models.py --detector-only --map best.pt=mejor.pt
```

Se puede repetir `--map LOCAL=REMOTE`; los nombres locales siguen siendo los del
backend actual. No existe traducción ni renombrado automático.

Los pesos LFS se comparan con su SHA256 remoto. Para archivos Git ordinarios, como
config.json/labels.txt, se compara el identificador Git blob (SHA1 con cabecera),
que no debe confundirse con SHA256. En ambos casos se calcula y muestra el SHA256
local real. Si el contenido coincide, no se descarga otra vez. Si falta metadata
de hash, el SDK obtiene el archivo en caché para comparar sus bytes.

Una versión local distinta produce:

```text
Local model differs from Hugging Face version. Use --force to replace it.
```

Solo tras revisar esa diferencia, usar `--force` para autorizar el reemplazo de los
archivos seleccionados. Esta protección aplica también a config.json, labels.txt
y Depth. Las descargas se preparan en caché/staging y se verifican antes de publicar;
fallos de descarga o de carga del checkpoint no reemplazan el best.pt existente.
No ejecutar sincronizaciones ni arrancar el servidor simultáneamente mientras se
publican varios archivos. El `best.pt` original de `runs/` nunca se toca.

El resultado normal queda así:

```text
backend/artifacts/depth-model/
  best.pt
  config.json
  labels.txt
  yolo26s-depth.pt
  yolo26m-depth.pt
  model_manifest.json
  .hf-cache/                  # Caché del SDK, sin credenciales
```

El manifest registra repositorio, commit remoto real, hora UTC, nombres remotos,
tamaños y SHA256 calculados. Describe **solo la selección sincronizada en esa
ejecución**; una descarga parcial no atribuye otros archivos a la misma revisión.
`downloaded_at` es null si no se instalaron archivos nuevos; `synced_at` conserva la
hora de comprobación. No se escribe un manifest de procedencia remota inventada
en modo exclusivamente local.

Si HF_TOKEN falta y todos los archivos seleccionados existen, se usan localmente
y se indica que **no se comprobaron nombres/revisión remotos**. `--verify` también
funciona así. Si faltan archivos y no hay token, el error es:

```text
HF_TOKEN is required to download models from private Hugging Face repository.
```

`--local-only --verify` nunca contacta con Hugging Face, incluso si hay token.
`--check-remote` exige autenticación y comparación remota aunque existan los pesos.
En un equipo desconectado, el servidor arranca con los pesos locales sin ejecutar
ninguna de estas herramientas y sin requerir HF_TOKEN.

Arranque después de preparar los modelos:

```powershell
$env:MODEL_PATH = (Resolve-Path backend/artifacts/depth-model/best.pt).Path
$env:MODEL_DEVICE = 'auto'
$env:ENABLE_DEPTH = 'true'
$env:DEPTH_MODEL = 'yolo26s-depth.pt'
python backend/sagemaker/serve.py
# Para M, detener el servidor, cambiar DEPTH_MODEL a yolo26m-depth.pt y arrancar.
```

SageMaker mantiene la preparación previa y runtime offline:

```text
HF Hub privado -> download_models.py -> archivos locales
 -> package_model.py -> nuevo model-depth.tar.gz -> SageMaker /opt/ml/model
 -> carga única -> inferencias sin acceso al Hub
```

Usar el empaquetador existente con las rutas descargadas y un nombre de salida
nuevo para conservar cualquier artefacto anterior:

```powershell
python backend/package_model.py --weights backend/artifacts/depth-model/best.pt --labels backend/artifacts/depth-model/labels.txt --depth-weights backend/artifacts/depth-model/yolo26s-depth.pt --depth-weights backend/artifacts/depth-model/yolo26m-depth.pt --output backend/artifacts/model-depth-hub.tar.gz
```

El empaquetador conserva su comportamiento actual: genera config.json con sus
parámetros CLI (640, confidence .30, iou .65, max_det 100 por defecto). Coinciden con
el config.json actual. Si el repositorio cambia esa configuración, revisarla y
adaptar la preparación explícitamente; no se cambia la inferencia silenciosamente.
El token y el manifest no se incluyen en el artefacto de serving.

`backend/artifacts/`, copias de checkpoints bajo `backend/` y tar de modelos quedan
ignorados por Git. No se añadieron reglas globales para config.json/labels.txt ni
para los checkpoints originales de entrenamiento. Si eliges un MODEL_CACHE_DIR
fuera de esos directorios, ignora también ese directorio antes de versionar.

Pruebas sin Internet: `python -m pytest backend/test_download_models.py -q`.
La suite simula metadata y descargas del SDK; no utiliza tokens reales.

## Docker y validación sin desplegar

Desde la raíz de la app:

```powershell
docker build -f backend/sagemaker/Dockerfile.depth -t magicvision-depth:cu118 backend/sagemaker
$models = (Resolve-Path backend/artifacts/depth-model).Path
docker run --rm --gpus all -p 8080:8080 --mount "type=bind,source=$models,target=/opt/ml/model,readonly" -e ENABLE_DEPTH=true -e DEPTH_MODEL=yolo26s-depth.pt magicvision-depth:cu118
```

Para CPU omitir `--gpus all` y añadir `-e MODEL_DEVICE=cpu`. Para M cambiar únicamente
DEPTH_MODEL. Los pesos se montan de solo lectura y ya deben existir; no se descargan
en runtime. Para comprobar ausencia de dependencia de red, repetir el smoke con
`--network none` y `docker exec`, o usar `verify_container.py` dentro del contenedor:

```powershell
$artifacts = (Resolve-Path backend/artifacts).Path
docker run --rm --network none --gpus all --mount "type=bind,source=$artifacts,target=/artifacts,readonly" --entrypoint python magicvision-depth:cu118 /opt/program/verify_container.py --artifact /artifacts/model-depth.tar.gz --device cuda
```

`scripts/aws/` conserva el despliegue histórico y su artefacto de tres archivos;
su validador rechaza intencionalmente sustituir ese artefacto por otro distinto.
La variante Depth produce **otro** tar y otra imagen para revisión y posterior
despliegue manual; no ejecutar los scripts de despliegue para publicar este cambio
sin adaptar explícitamente esos identificadores. No se han modificado recursos AWS.
Al integrar posteriormente, actualizar también el paquete Lambda para aceptar
los campos opcionales; el Lambda antiguo usa `extra='forbid'` y los rechazaría.

Pruebas locales desde la raíz de la app:

```powershell
& $python -m pip install -r backend/requirements-test.txt
& $python -m pytest backend scripts/aws/tests -q
```

## Límites pendientes

- La profundidad monocular es una estimación y puede tener error de escala. Los
  pesos preentrenados emiten profundidad métrica estimada, pero hay que validarla
  con la cámara real **Samsung S25 Ultra**, lente, zoom, orientación y resolución.
- `distance_m` no debe considerarse una medición de seguridad certificada. Todavía
  debe evaluarse en situaciones reales; no acredita una ruta libre ni segura.
- Escaleras tienen varios planos; la ROI no garantiza medir el primer escalón.
  Vidrio, reflejos, oclusiones, suelo visible dentro de la caja y objetos pequeños
  pueden producir distancias incorrectas. Las reglas por clase quedan pendientes
  de evidencia; no se incorporó calibración artificial.
- Un mapa de profundidad representa profundidad de superficies en la imagen;
  no es por sí solo una medición geométrica certificada de distancia de caminata.
- El benchmark local no mide cold start AWS ni la latencia total del teléfono.
  Falta validar imagen Docker/Linux en T4 y medir el error físico con referencias.
