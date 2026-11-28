# Entrenamiento de las cuatro clases

Este flujo entrena segmentación de `person`, `trash_can`, `stairs` y `door` con **exactamente cuatro salidas sigmoid independientes**. El fondo es ausencia de los cuatro objetos: supervisa cuatro ceros y no agrega un quinto canal.

El conjunto `datasets/verified_priority4_sigmoid_v1` deriva exclusivamente de las máscaras humanas originales de ADE20K verificadas contra el archivo oficial. Conserva 20119 imágenes de entrenamiento, incluidas 11250 sin objetos prioritarios, y 577 de validación. Las 463 de test y 946 de validación negativa quedan fuera del entrenamiento. El benchmark externo de 580/463 imágenes permanece intacto. Se usan cero propuestas automáticas, pseudomáscaras, correcciones del asistente o imágenes de campus.

| Valor PNG | Supervisión |
| --- | --- |
| `0` | Fondo conocido: cuatro objetivos negativos |
| `1` | `person` |
| `2` | `trash_can` |
| `3` | `stairs` |
| `4` | `door` |
| `255` | Desconocido: excluido de la pérdida |

Se parte de `models/semantic_preparation/yolo26x-sem-ade20k.pt`, un modelo X preentrenado para 150 clases. Se conservan sus características y se sustituyen los clasificadores finales principal y auxiliar por cuatro salidas, inicializadas a partir de los pesos ADE. Es ajuste de un modelo preentrenado. La primera época actualiza solo esos clasificadores; las 11 restantes ajustan el cuello y decodificador desde el índice 10. Con `--freeze-before 10`, las capas de índices menores que 10 permanecen congeladas. Las estadísticas BatchNorm también se conservan congeladas.

Desde la raíz de `magicvision_ml_improvement`, en PowerShell:

```powershell
& ..\.venv_depth_cu118\Scripts\python.exe training/four_class_train.py --help

$runUtc = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
$runId = [Guid]::NewGuid().ToString('N').Substring(0, 8)
& ..\.venv_depth_cu118\Scripts\python.exe training/four_class_train.py `
  --data datasets/verified_priority4_sigmoid_v1/dataset.yaml `
  --pretrained models/semantic_preparation/yolo26x-sem-ade20k.pt `
  --output "training/semantic_runs/priority4_x_sigmoid_${runUtc}_${runId}" `
  --epochs 12 --head-epochs 1 --freeze-before 10 `
  --batch 8 --imgsz 640 --workers 6 --seed 20261119
```

También puede ejecutarse `ENTRENAR_4_CLASES.cmd`; crea una ruta nueva con fecha UTC e identificador único y acepta argumentos adicionales. El entrenamiento requiere CUDA; `--help` no inicia entrenamiento. Antes de entrenar, el script verifica las imágenes y máscaras originales, las máscaras derivadas, la política y los hashes. El proceso usa todas las imágenes de train una vez por época y elige el mejor checkpoint por mIoU de las cuatro clases sobre las 577 imágenes de val.

Cada ejecución escribe `config.json`, `status.json`, `history.json` y `weights/best.pt` / `weights/last.pt` en su propia carpeta. Al terminar escribe `result.json`. El programa rechaza carpetas de salida existentes; los checkpoints anteriores y el preentrenado permanecen intactos. Este documento describe el procedimiento y no presenta resultados del nuevo entrenamiento.
