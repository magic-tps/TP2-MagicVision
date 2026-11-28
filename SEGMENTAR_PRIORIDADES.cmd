@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
set "PYTHON_EXE=%PROJECT_ROOT%.venv_depth_cu118\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
  echo No se encontro el entorno local de Python con CUDA.
  exit /b 1
)
"%PYTHON_EXE%" "%PROJECT_ROOT%magicvision_ml_improvement\tools\semantic_preparation\priority_auto.py" generate --weights "%PROJECT_ROOT%magicvision_ml_improvement\configs\priority4_consensus_v1.json" --policy "%PROJECT_ROOT%magicvision_ml_improvement\reports\priority4_public_evaluation\consensus_v1_pixel_policy.json" --output "%PROJECT_ROOT%magicvision_ml_improvement\datasets\magicvision_priority4_auto_v2" --batch 4
exit /b %errorlevel%
