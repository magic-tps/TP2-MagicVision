# MagicVision: cuatro clases sigmoid

Modelo X ajustado durante 12 épocas con máscaras humanas originales ADE20K verificadas. Orden: `person`, `trash_can`, `stairs`, `door`. Fondo implícito; GT255 ignorado. Ambos clasificadores finales tienen cuatro salidas. Checkpoint elegido: época 4.

Fuente: `C:\Users\User\Desktop\Tomas\Tesis\magicvision_ml_improvement\models\semantic_preparation\yolo26x-sem-ade20k.pt`; SHA-256 `aa51833f1aa5dc73b378d7ba99f914ef9fa82e434cb23d7b1705dd24bd33b621`. La licencia de la fuente es AGPL-3.0; se conserva su texto local en [LICENSE](LICENSE). Consulte esa licencia y la procedencia original para las condiciones de uso.

ONNX FP32: RGB NCHW /255, letterbox114, 640×640; cuatro logits a escala 1/8. Reconstruir logits, aplicar sigmoid y umbrales; escoger la mayor probabilidad aceptada o fondo0. Umbrales validados: `{"person": 0.8, "trash_can": 0.1, "stairs": 0.1, "door": 0.1}`.

Validación580: mIoU cruda0,5=58,06%; calibrada=59,61%. Validación577 se solapa con580 y se usó para elegir checkpoint y umbrales: no es test independiente. Sin evaluación de campus, integración Android ni mediciones de teléfono.

[Informe completo](../../docs/ENTRENAMIENTO_4_CLASES_20261119.md) · [Inventario SHA-256](artifact_checksums.json).
