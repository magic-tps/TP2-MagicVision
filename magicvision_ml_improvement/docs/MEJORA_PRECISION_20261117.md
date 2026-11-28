# Mejora de precisión de MagicVision — 17 de noviembre de 2026

La versión 1.1.2 añade confianza por clase, perfiles de uso y reportes manuales
de errores. Mantiene los pesos actuales de 22 clases. Los candidatos reducidos
están preparados, pero todavía no se entrenaron: el control de datos identifica
la cobertura que falta antes de comenzar.

APK entregada: [`MagicVision_1.1.2_PRECISION.apk`](../../01_app_magicvision_final/MagicVision_1.1.2_PRECISION.apk),
ARM64, versión 1.1.2 / código 4. SHA-256:
`8c3a8893a0240abef8c1373c89a5009f69c03b224d7e5cf11c05c494f44abe62`.

Verificaciones finales: análisis Flutter sin incidencias, **167 pruebas Flutter
aprobadas y una omitida**, **43 pruebas Python aprobadas**, revisión visual de
ajustes/formulario con texto ampliado y verificación del contenido de la APK.
La omitida es la integración remota optativa que requiere servidor explícito.
No había teléfono conectado: instalación, cámara física, voz y recorridos con
esta APK permanecen pendientes. Evidencia: `reports/precision_20261117/`.

## Compilar y verificar la APK

Desde la raíz del workspace:

```powershell
. .android_tools/use_build_tools.ps1
$ErrorActionPreference = 'Continue'
Set-Location 01_app_magicvision_final/app_flutter_magicvision
flutter build apk --release --target-platform android-arm64 --dart-define=INFERENCE_MODE=local
```

Usar la regeneración normal de herramientas de plataforma al compilar. En este
SDK, `--no-pub` conserva el registro de plugins que dejan las pruebas e incluye
`integration_test` en el registrador Java, aunque la variante release lo excluye
de sus dependencias; esa combinación impide compilar. Se corrigió regenerando
los archivos de plataforma, sin editar el registrador generado ni añadir plugins
de pruebas a la app. Las dependencias se verificaron previamente con
`flutter pub get --offline --enforce-lockfile`.

El verificador `tools/local_inference/verify_precision_apk.py` comprueba los
hashes de ambos ONNX, etiquetas, configuración y correspondencia entre la
política de confianza y el checkpoint. La compilación y estas verificaciones no
sustituyen la prueba en el teléfono.

## Resultado medido y su costo

Se volvieron a inferir las **5.238 imágenes de validación** con el checkpoint
actual, CUDA, entrada 640, predicciones guardadas desde 0,001 y salida máxima de
300. Se compararon 0,30 / 0,45 / 0,55 / 0,65 / 0,75 / 0,85. El conteo reproduce
el límite de 100 detecciones y la frontera estricta Float32 del filtro de la app.

La selección maximiza F0,5 por clase, con al menos 30 anotaciones y 10 verdaderos
positivos, conservando como mínimo el 80 % del recall de esa clase a 0,30. Con
soporte insuficiente conserva 0,30. Es una política **provisional**, elegida sobre
esta validación; no es una evaluación independiente ni una calibración de
probabilidades.

Comparación sobre las **mismas 18 clases activas** del perfil Campus:

| Medida | Umbral original | Confianza por clase |
|---|---:|---:|
| Verdaderos positivos | 9.284 | 8.151 |
| Falsos positivos | 6.180 | 3.919 |
| Precisión micro | 60,0 % | 67,5 % |
| Recall micro | 52,3 % | 45,9 % |

Los falsos positivos bajan **36,6 %** y se conserva el **87,8 %** de los verdaderos
positivos anteriores. Esta mejora de precisión tiene un costo real en omisiones.
Estas cifras usan anotaciones mayoritariamente heredadas: una detección sin caja
de referencia también puede señalar una etiqueta faltante. No son resultados de
recorridos del teléfono. Tampoco deben compararse directamente con el 57,3 %
agregado de otra ejecución/protocolo registrado en el entrenamiento.

Ejemplos: personas pasan de P=0,586 / R=0,574 a P=0,669 / R=0,489; escaleras de
P=0,640 / R=0,603 a P=0,789 / R=0,515. Los informes completos están en
[`../reports/precision_20261117/baseline_val/COMPARACION.md`](../reports/precision_20261117/baseline_val/COMPARACION.md)
y `threshold_comparison.json`; el resumen sobre las mismas clases está en
`same_classes_summary.json`.

## Uso de la app

En **Ajustes de asistencia**:

- **Campus y exteriores:** 18 clases activas; conserva vehículos. Pospone señales,
  obstáculo genérico, pasamanos y extintores. Estas categorías se pueden reactivar.
- **Interiores:** 14 clases activas; añade la exclusión de autos, motos, buses y
  bicicletas. Cambiar al salir a accesos vehiculares.
- **Todas las clases** y **Personalizado** permiten recuperar o elegir la cobertura.
- **Reducir falsas detecciones** activa los umbrales medidos por clase. Apagarlo
  vuelve al filtro original de 0,30; el perfil de clases continúa elegido.
- Cada clase activa permite un umbral manual o el valor automático. La app guarda
  las preferencias y conserva las selecciones personalizadas de instalaciones
  anteriores. Un cambio invalida las cajas y avisos anteriores.

Los porcentajes de las cajas siguen siendo confianza del detector, no exactitud
medida. Depth no cambia. El filtro se aplica antes de CERM, cuadros y voz, y el
registro conserva también las detecciones previas al filtro.

## Guardar los errores del teléfono

1. Abrir **Ver captura con cuadros → Reportar detección incorrecta**.
2. Elegir objeto inventado, clase equivocada u objeto omitido; marcar las
   detecciones implicadas y describir qué había realmente.
3. Asignar una sesión o recorrido; usar nombres diferentes en recorridos nuevos.
4. Pulsar **Guardar foto para revisar**. Guarda el fotograma exacto y los resultados
   en almacenamiento privado, elimina metadatos privados JPEG y limita a 200
   capturas. La captura se guarda únicamente por esta acción explícita.
5. **Compartir captura** exporta dos archivos con el mismo identificador único,
   `.jpg` y `.json`. Guardar los dos en una carpeta dedicada del PC.

Importar una carpeta de reportes con el Python que funciona en esta máquina:

```powershell
.venv_depth_cu118/Scripts/python.exe magicvision_ml_improvement/scripts/precision_review.py import --folder RUTA_REPORTES --output magicvision_ml_improvement/datasets/campus_phone_review_v1
```

El importador conserva grupos por sesión y cajas como propuestas para corregir.
Un reporte de falsa detección **no convierte toda la imagen en un negativo**.
Después de revisar, separar sesiones completas entre train/val/test. Las
capturas de evaluación permanecen reservadas; no incorporarlas al entrenamiento.

## Revisión preparada

- Ejecutar [`REVISAR_FALSAS_DETECCIONES.cmd`](../../REVISAR_FALSAS_DETECCIONES.cmd):
  120 imágenes de validación con posibles falsas detecciones o etiquetas faltantes.
  Editor en `http://127.0.0.1:8787` y galería con predicciones rojas en
  `http://127.0.0.1:8787/ERRORES.html`. Corregirlas mejora la referencia de
  evaluación; permanecen en validación.
- Ejecutar [`REVISAR_DATOS_PARA_REENTRENAR.cmd`](../../REVISAR_DATOS_PARA_REENTRENAR.cmd):
  57 imágenes priorizadas, 48 de train y 9 de test, en `http://127.0.0.1:8788`.
  Revisar todas las clases, corregir cajas y registrar decisiones explícitas.
  Las imágenes de test se revisan por integridad de anotación; no se usan para
  elegir umbrales, aumentos ni checkpoints.

Los servidores son locales y guardan las modificaciones del editor. No se
iniciaron servidores permanentes ni se aprobó ninguna imagen automáticamente.

## Modelos reducidos

Configuración: `configs/precision_reduced_v1.json`.

| Candidato | Clases | Imágenes | Train / val / test |
|---|---:|---:|---:|
| `campus17_reviewed_20261117` | 17 | 998 | 672 / 189 / 137 |
| `indoor13_reviewed_20261117` | 13 | 998 | 672 / 189 / 137 |

Ambos eliminan `traffic_sign`, `obstacle`, `handrail` y `fire_extinguisher`, y
proyectan `door` y `glass_door` a una sola clase `door`. Interiores elimina además
los cuatro tipos de vehículo. El modelo nuevo perderá la distinción de puertas
de vidrio. La aplicación actual conserva sus 22 IDs y todavía distingue ambas.

Los datasets nuevos conservan las particiones y la evidencia de las 998 revisiones
anteriores. Las imágenes se enlazan para ahorrar espacio y **no deben editarse**;
las etiquetas proyectadas son archivos independientes. No se modificó el dataset
original ni se aprobaron las 23.228 imágenes heredadas restantes.

Los controles actuales detectan:

- Conos: 23 imágenes train revisadas; faltan al menos 27 para el mínimo de 50.
- Barreras: 47 imágenes train revisadas; faltan al menos 3.
- Barreras: faltan ejemplos revisados en test; el lote incluye candidatos de esa
  partición. Conos tiene solo una imagen revisada en test y también debe ampliarse.

El lote de 57 imágenes incluye margen para rechazos. El mínimo de 50 es un control
de preparación, no garantía de rendimiento. Todavía faltan escenas reales del
teléfono reservadas para verificar si corrige los errores reportados.

Después de revisar el lote, aplicar y combinar sus correcciones:

```powershell
.venv_depth_cu118/Scripts/python.exe magicvision_ml_improvement/scripts/review_dataset.py apply --package magicvision_ml_improvement/datasets/precision_release_gaps_20261117/editor --output magicvision_ml_improvement/datasets/precision_gaps_applied_v1
.venv_depth_cu118/Scripts/python.exe magicvision_ml_improvement/scripts/precision_review.py merge --corrections magicvision_ml_improvement/datasets/precision_gaps_applied_v1/manifest.jsonl --output magicvision_ml_improvement/datasets/campus22_precision_reviewed_v2.jsonl
.venv_depth_cu118/Scripts/python.exe magicvision_ml_improvement/scripts/prepare_precision_data.py prepare --manifest magicvision_ml_improvement/datasets/campus22_precision_reviewed_v2.jsonl --variant campus --output magicvision_ml_improvement/datasets/campus17_reviewed_v2
.venv_depth_cu118/Scripts/python.exe magicvision_ml_improvement/scripts/prepare_precision_data.py train --data magicvision_ml_improvement/datasets/campus17_reviewed_v2/data.yaml
```

`train` vuelve a comprobar hashes, cobertura, particiones y revisiones antes de
cargar la GPU. Parte de YOLO26m base y escribe un run nuevo; no sustituye pesos
de la app. Para interiores, preparar otra carpeta con `--variant indoors`.

La base de comparación de 189 imágenes ya está calculada en
`reports/precision_20261117/campus17_baseline_final/comparison.json`. Indica
`candidate_evaluated=false`: proyectar clases del modelo anterior no demuestra
una mejora por reentrenamiento. Con pesos nuevos:

```powershell
.venv_depth_cu118/Scripts/python.exe magicvision_ml_improvement/evaluation/compare_precision_models.py --baseline-evaluation magicvision_ml_improvement/reports/precision_20261117/baseline_val --data magicvision_ml_improvement/datasets/campus17_reviewed_v2/data.yaml --candidate RUTA_BEST_PT --output magicvision_ml_improvement/reports/campus17_candidate_comparison_v1
```

La comparación exige los mismos hashes de imágenes de validación, la misma
referencia corregida y el contrato de clases del candidato. Reporta TP/FP/FN,
precisión y recall por clase a los mismos umbrales. Después de elegir candidato y
umbrales, efectuar una evaluación final con test y recorridos reservados. Adaptar
el contrato de exportación y consumidores antes de empaquetar pesos de 17/13
clases; no reemplazar `best.onnx` de 22 clases directamente.

## Reproducción de la evaluación actual

```powershell
.venv_depth_cu118/Scripts/python.exe magicvision_ml_improvement/evaluation/precision_workflow.py run --weights magicvision_ml_improvement/training/runs/campus22_yolo26m_20260924T095615105578Z/weights/best.pt --data magicvision_ml_improvement/datasets/campus22_full_existing_v1/data.yaml --output magicvision_ml_improvement/reports/precision_next_validation
```

Los resultados no se sobrescriben. `--policy RUTA_JSON` exporta una política para
el mismo hash de checkpoint, únicamente después de una validación completa.
Repetir la evaluación con capturas revisadas y representativas del teléfono
antes de presentar estos ajustes como validados en el campus.
