# MagicVision — índice del proyecto

## Versión Android 1.5.1

La [APK para Android ARM64](01_app_magicvision_final/MagicVision_1.5.1_AVISOS_RAPIDOS.apk) incluye el modo de cuatro clases, el detector de 22 clases, la segmentación y el módulo de profundidad. Puedes comprobar la descarga con su [SHA-256](01_app_magicvision_final/MagicVision_1.5.1_AVISOS_RAPIDOS.apk.sha256).

- [Código Flutter y Android de la versión 1.5.1](magicvision_ml_improvement/staging/android_detector4_candidate/app_flutter_magicvision/) y [backend de inferencia](01_app_magicvision_final/app_flutter_magicvision/backend/).
- [Scripts de entrenamiento](magicvision_ml_improvement/training/), [evaluación](magicvision_ml_improvement/evaluation/) y [fuentes de datos en APA 7](04_entregables/Fuentes_de_datos_MagicVision_APA7.txt).
- [Métricas y figuras del paper](02_paper_metricas_modelo_final/) e [informe general](magicvision_ml_improvement/output/pdf/MagicVision_Informe_General_20261121.pdf).

La APK y los pesos ONNX y PyTorch se distribuyen con Git LFS. En una copia local del repositorio, ejecuta `git lfs install` y `git lfs pull` para descargar los binarios. Para compilar, entra en la carpeta del código Flutter de la versión 1.5.1 y ejecuta `flutter pub get` y `flutter build apk --release --target-platform android-arm64`. Las [versiones de las herramientas Android](.android_tools/README.md) están documentadas.

El índice que sigue describe también el espacio de trabajo de la tesis. Los datasets, el historial de entrenamientos y las versiones anteriores de la APK se conservan localmente.

Este directorio contiene la aplicación móvil, el trabajo de machine learning, el
material del paper y la evidencia técnica de la tesis. La raíz conserva solamente
los proyectos activos y los puntos de entrada que se ejecutan directamente.

## Carpetas principales

| Ruta | Contenido |
| --- | --- |
| `01_app_magicvision_final/` | Aplicación Flutter y APK finales. |
| `02_paper_metricas_modelo_final/` | Métricas, figuras y datos preparados para el paper. |
| `03_documentacion/` | Informes, contratos, validaciones y entrega documental consolidada. |
| `04_entregables/` | Paquetes listos para distribución o despliegue. |
| `05_modelos_base/` | Pesos base que no forman parte de los modelos activos de la app. |
| `magicvision_ml_improvement/` | Datos, entrenamiento, evaluación y reportes de ML activos. |
| `90_respaldos/` | Copias históricas; no deben editarse ni ejecutarse como proyecto principal. |
| `91_herramientas/` | Configuración auxiliar y lanzadores anteriores. |

Las carpetas ocultas `.venv_*`, `.android_tools`, `.campus22_packages` y
`.local_onnx_packages` son entornos o herramientas locales. Se mantienen en su
ruta original porque pueden contener referencias absolutas.

## Puntos de entrada

- [Optimización integral y resultados del 18/11/2026](magicvision_ml_improvement/docs/OPTIMIZACION_INTEGRAL_20261118.md): comparación de modelos, cinco entrenamientos locales, calibración, ONNX, vídeo y decisiones de integración.
- APK candidato con preprocesado corregido: [MagicVision 1.1.4](01_app_magicvision_final/MagicVision_1.1.4_PREPROCESADO.apk). Conserva los modelos anteriores y no se ha probado físicamente en un teléfono.
- Segmentación de investigación: [X con mayor mIoU](magicvision_ml_improvement/models/integral_x_ade150/MODEL_CARD.md), [L a 768](magicvision_ml_improvement/models/integral_l_ade150_768/MODEL_CARD.md) y [L a 640 con filtro de tachos calibrado](magicvision_ml_improvement/models/integral_l_ade150/MODEL_CARD.md), separados del detector Android.
- [Preparación inicial de datos verificados](magicvision_ml_improvement/docs/DATOS_VERIFICADOS_20261118.md): historial de las primeras 14.336 fotografías y los dos candidatos anteriores rechazados; seguido por la misión integral enlazada arriba.
- Verificación de segmentaciones originales: `ENTRENAR_SEGMENTACION_VERIFICADA.cmd --check` y `ENTRENAR_TACHOS_VERIFICADOS.cmd --check`.
- APK con el perfil de personas, tachos, escaleras y puertas: [MagicVision 1.1.3](01_app_magicvision_final/MagicVision_1.1.3_PRIORIDADES.apk).
- [Segmentación de las cuatro prioridades](magicvision_ml_improvement/docs/SEGMENTACION_PRIORIDADES_20261117.md): máscaras públicas, entrenamientos, comparación por clase y automatización de personas, tachos, escaleras y puertas.
- Propuestas automáticas para inspección: `SEGMENTAR_PRIORIDADES.cmd`. Galería: `VER_SEGMENTACION_PRIORITARIA.cmd`. Su salida está excluida de los entrenamientos verificados.
- [Mejora de precisión del 17/11/2026](magicvision_ml_improvement/docs/MEJORA_PRECISION_20261117.md): confianza por clase, perfiles, reportes de errores y candidatos reducidos.
- Revisión de posibles falsas detecciones: `REVISAR_FALSAS_DETECCIONES.cmd`.
- Revisión del lote necesario para reentrenar: `REVISAR_DATOS_PARA_REENTRENAR.cmd`.

- Aplicación: `01_app_magicvision_final/app_flutter_magicvision/`
- Entrenamiento verificado: `ENTRENAR_SEGMENTACION_VERIFICADA.cmd` y `ENTRENAR_TACHOS_VERIFICADOS.cmd`, con `--output` a una carpeta nueva.
- El entrenamiento anterior `ENTRENAR_CAMPUS22.cmd` está bloqueado por incluir etiquetas heredadas no verificadas.
- Instrucciones vigentes: [datos y entrenamiento verificados](magicvision_ml_improvement/docs/DATOS_VERIFICADOS_20261118.md). `COMO_ENTRENAR_CAMPUS22.md` documenta la etapa anterior.
- Descripción detallada de la estructura: `LEEME_ESTRUCTURA.md`

## Documentación

- [Auditoría completa actualizada en un solo Markdown](docs/auditoria_magicvision/AUDITORIA_TECNICA_COMPLETA_MAGICVISION.md): funcionamiento real, arquitectura, modelos, alertas, métricas, limitaciones y sustentación; revisión del 5 de noviembre de 2026.
- [Cambios recientes de cámara y asistencia](01_app_magicvision_final/app_flutter_magicvision/docs/MEJORA_CAMARAS_YOLO.md): vídeo continuo con cuadros/porcentajes, selección de clases, personas agrupadas, distancia estimada y pantalla bloqueada.
- `03_documentacion/INVENTARIO_MAESTRO_COMPLETO.md`: inventario exhaustivo y descripción total de cada carpeta y archivo del workspace.
- `03_documentacion/informes/`: estado técnico e informes de evolución.
- `03_documentacion/diseno_dataset/`: diseño del dataset, clases y entrenamiento.
- `03_documentacion/validacion/`: validaciones de interfaz y dispositivo.
- `03_documentacion/contratos/`: entradas, salidas y matrices CERM.
- `03_documentacion/consolidado/`: informe maestro y entrega documental completa.
- `03_documentacion/administracion/`: notas de respaldo y gestión de acceso.

