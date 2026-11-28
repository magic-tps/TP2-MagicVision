# Informe de inferencia local MagicVision

El informe completo esta en la raiz del workspace:

[MAGICVISION_LOCAL_INFERENCE_REPORT.md](../../MAGICVISION_LOCAL_INFERENCE_REPORT.md)

El modelo activo es el ultimo YOLO26m Campus22, con 22 clases reales. La exportacion FP32 y la comparacion de 40 imagenes estan verificadas en PC. Tras preparar las herramientas autorizadas, analyze paso, la suite Flutter obtuvo 87 aprobados y 1 omitido, la APK debug se compilo/instalo y el smoke Android paso sin Internet. Dos capturas reales/CERM y TTS audible tienen evidencia inicial, sin evaluar precision por clase.

[Prueba fisica y mediciones iniciales S25 Ultra](../../03_documentacion/validacion/MAGICVISION_S25_VALIDATION.md)

[Resultados PyTorch vs ONNX](PYTORCH_VS_ONNX_VALIDATION.md)
