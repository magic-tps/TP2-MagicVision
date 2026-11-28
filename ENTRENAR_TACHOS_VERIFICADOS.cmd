@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
set "PYTHON_EXE=%PROJECT_ROOT%.venv_depth_cu118\Scripts\python.exe"
if not exist "%PYTHON_EXE%" exit /b 1
echo Solo poligonos LVIS humanos completos y negativos confirmados.
"%PYTHON_EXE%" "%PROJECT_ROOT%magicvision_ml_improvement\training\verified_trash_train.py" --data "%PROJECT_ROOT%magicvision_ml_improvement\datasets\verified_trash_train_v1\dataset.yaml" %*
exit /b %errorlevel%
