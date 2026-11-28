# Estructura limpia del proyecto

El workspace organiza la app, el trabajo de ML, el material del paper, la documentación y los respaldos históricos:

```text
C:\Users\User\Desktop\Tomas\Tesis
  01_app_magicvision_final\
    app_flutter_magicvision\
  02_paper_metricas_modelo_final\
  03_documentacion\
  04_entregables\
  05_modelos_base\
  90_respaldos\
  91_herramientas\
  magicvision_ml_improvement\
```

## App final

En VS Code, editar y ejecutar los archivos dentro de `01_app_magicvision_final/app_flutter_magicvision/`. Por ejemplo, el punto de entrada es [lib/main.dart](01_app_magicvision_final/app_flutter_magicvision/lib/main.dart).

Las copias históricas están reunidas en `90_respaldos/`; no son proyectos preparados para ejecutarse. Pueden contener un `pubspec.yaml` anterior sin dependencias resueltas ni assets completos. [.vscode/settings.json](.vscode/settings.json) excluye toda esa carpeta del análisis de Dart mediante la [configuración de Dart Code](https://dartcode.org/docs/settings/#dartanalysisexcludedfolders). Si el editor conserva diagnósticos anteriores, cerrar las pestañas del respaldo y ejecutar **Dart: Restart Analysis Server** desde la paleta de comandos (`Ctrl+Shift+P`).

Ruta:

```text
01_app_magicvision_final\app_flutter_magicvision
```

AquÍ está la app Flutter. Su detector usa ahora YOLO26m completo mediante inferencia cloud en AWS SageMaker.

```text
Arducam USB UVC -> Android -> JPEG reducido -> API HTTPS -> SageMaker
 -> detecciones JSON -> CERM -> TTS
```

El modelo completo se conserva en `runs/detect/modelo_final_yolo26m_80e_640_b8/weights/best.pt` dentro del proyecto. `backend/package_model.py` genera el artefacto para S3. El antiguo TFLite se conserva en `ml/legacy_exports/`; no se empaqueta ni se carga en la app.

Configuración y despliegue: `README.md` y `docs/aws-deployment.md` dentro de la app. Informe de cambios iniciales: `docs/MIGRACION_AWS_UVC.md`. Código/configuración anteriores: `90_respaldos/respaldo_pre_migracion_cloud/` en este workspace.

La integración de SageMaker **Asynchronous Inference**, Docker CUDA y escalado a cero está en `scripts/aws/` y `docs/aws-deployment.md`. Flutter y la API ya implementan preparación antes de capturar, trabajos, consulta, cancelación y caducidad de la escena. Consultar [validación funcional](01_app_magicvision_final/app_flutter_magicvision/docs/VALIDACION_FUNCIONAL_ASYNC.md) para distinguir pruebas locales de recursos AWS y hardware realmente comprobados. `docs/AWS_DEPLOYMENT.md` conserva la receta síncrona histórica.

## Dataset final

Ruta:

```text
01_app_magicvision_final\app_flutter_magicvision\ml\datasets\dataset_final_magicvision
```

Se conservaron solo los splits usados para entrenamiento/evaluacion:

```text
images/train
images/val
images/test
labels/train
labels/val
labels/test
```

Las carpetas crudas, intermedias y `images/all` / `labels/all` fueron eliminadas porque duplicaban datos o pertenecian a preparacion previa.

## Entrenamiento final

Ruta:

```text
01_app_magicvision_final\app_flutter_magicvision\runs\detect\modelo_final_yolo26m_80e_640_b8
```

Metricas reportadas:

```text
mAP50:    0.587
mAP50-95: 0.353
Precision: 0.683
Recall:    0.558
```

Valores exactos en `results.csv`, epoca 50:

```text
mAP50:    0.58750
mAP50-95: 0.35306
Precision: 0.68426
Recall:    0.55655
```

## Material para paper

Ruta:

```text
02_paper_metricas_modelo_final
```

Incluye resumen de metricas, CSV de respaldo, captions y figuras listas para insertar en el paper.

## Eliminado por limpieza

Se eliminaron:

- `Entrenamiento`: intentos anteriores con otro modelo/dataset.
- `Intento 2`: intento anterior de road hazards.
- Runs antiguos dentro de `runs/detect`.
- Datasets crudos e intermedios dentro de `ml/datasets`.
- ZIPs de descarga en `ml/downloads`.
- `build`, `.dart_tool`, `.mobilevlm-cache`, `android/.gradle`, `android/.kotlin`.
- Modelos base sueltos de la raíz. Los pesos conservados están reunidos en `05_modelos_base/` o en `magicvision_ml_improvement/models/`.
- TFLites antiguos fuera de `assets/models`.
- Capturas/XML de pruebas visuales antiguas.


## Evidencia histórica

El Excel CERM y las métricas del paper se conservan sin alteración. Sus referencias a la arquitectura anterior no describen el nuevo flujo UVC/cloud. Consultar el informe de migración y validación de la app.
