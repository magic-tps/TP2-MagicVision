# Contrato futuro de percepción semántica

No se modificó `LocalInferenceBridge.kt`, Flutter ni modelos activos. El adaptador de referencia está en `tools/semantic_preparation/mobile_contract.py`; no forma parte del APK. Debe validarse contra el modelo ONNX elegido antes de portarlo a Kotlin.

## Entrada y salida

| Elemento | Contrato candidato |
|---|---|
| Imagen de cámara | uint8 RGB HWC; resolver rotación, espejo y crop antes de inferencia |
| Tensor YOLO | FP32 `[1,3,640,640]`, NCHW, RGB, valores /255; sin media/desviación ImageNet |
| Letterbox | mantener relación de aspecto, padding RGB 114, registrar escala y bordes exactos |
| Salida semántica | logits FP32 `[1,C,Hout,Wout]`; ningún tensor de cajas/instancias |
| Checkpoint Cityscapes actual | 19 canales; no son los 11 IDs MagicVision |
| Modelo futuro ajustado | 11 canales según taxonomía aprobada; comprobar metadatos/hash antes de interpretar |
| Máscara final | uint8 HxW con IDs 0–10 y 255 para ignore/incertidumbre explícita |
| Métricas semánticas | mIoU/IoU por clase/pixel accuracy; separar de mAP del detector |

Inspección local con Ultralytics 8.4.56: forward PyTorch de YOLO26n-sem con entrada `[1,3,640,640]` devuelve `[1,19,80,80]`. `SemanticSegment.forward` interpola logits a resolución de entrada en exportaciones ONNX, por lo que la salida esperada de ese export es `[1,19,640,640]`. **No se ejecutó export ONNX**; estos son datos observados de PyTorch y del código instalado, no metadatos de un ONNX generado. Al ajustar C=11 se debe verificar nuevamente.

Decodificar: comprobar forma/dtype/clases, interpolar logits continuos cuando haga falta, retirar padding con la transformación registrada, argmax entre canales y restaurar el mapa a la cámara con nearest-neighbor. Nunca interpolar IDs de clases con bilinear. Aplicar después la transformación inversa de rotación/espejo/crop hacia el overlay. El adaptador de referencia define geometría; no afirma paridad numérica bit a bit entre PIL, OpenCV, PyTorch y Android. El futuro runtime debe probar igualdad del mapa o diferencias de borde toleradas frente al predictor de referencia.

Para SegFormer el contrato cambia: processor RGB, resize y normalización específicos del snapshot; no reutilizar /255 sin media/desviación. Su salida habitual es logits a 1/4 de resolución. Los contratos deben almacenarse junto a cada checkpoint/export y no inferirse por el nombre.

## Exportación y Android

La [API oficial semántica](https://docs.ultralytics.com/tasks/semantic) admite ONNX. Configuración preparada: batch1, 640², opset17, FP32, tamaño fijo, sin simplify, en semantic_train_config.yaml. Dependencias ONNX no estaban presentes en .venv_campus22; no se instalaron paquetes ni se exportó un modelo durante esta preparación.

Según [ORT Mobile](https://onnxruntime.ai/docs/tutorials/mobile/), la elección del paquete, operadores y proveedor de ejecución se comprueba sobre el grafo real. [NNAPI](https://onnxruntime.ai/docs/execution-providers/NNAPI-ExecutionProvider.html) soporta un subconjunto y puede particionar el grafo. Exportar con éxito no certifica compatibilidad ni rendimiento Android.

Verificaciones pendientes: `onnx.checker`, inferencia ORT CPU vs PyTorch, inspección de Conv/Resize/Concat/Sigmoid/Mul y atributos de Resize, soporte de cada operador/opset en el paquete Android, fallback CPU/NNAPI/XNNPACK, memoria máxima, calentamiento, latencia sostenida, concurrencia con detector/profundidad, temperatura y batería en teléfono real. NMS no pertenece a este modelo semántico. La aplicación ya usa ORT para otros modelos, pero eso no demuestra soporte del nuevo grafo.

Estimación aritmética **no medida** para FP32/640²: entrada 4,69 MiB; logits densos C11 17,19 MiB, C19 29,69 MiB; mapa uint8 0,39 MiB. Son buffers aislados, no RAM pico. Excluyen activaciones, pesos, copias JNI, optimizaciones y proveedores. Checkpoint local YOLO26n-sem: 3.487.283 bytes en disco; no equivale a memoria residente ni tamaño final ONNX. No hay mediciones Android de este modelo.

Contrato de resultado para el futuro puente: `frame_id`, `captured_at`, `model_id`, `checkpoint_sha256`, `taxonomy_version`, `taxonomy_sha256`, `source_width/height`, `input_width/height`, `scale`, `pad_left/top`, `rotation`, `mirrored`, `class_map`, `ignore_id=255`, `inference_duration_ms` solo cuando medido. No convertir mapas a distancias o rutas seguras sin validación adicional.
