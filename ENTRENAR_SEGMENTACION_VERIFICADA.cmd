@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
set "PYTHON_EXE=%PROJECT_ROOT%.venv_depth_cu118\Scripts\python.exe"
if not exist "%PYTHON_EXE%" exit /b 1
echo Solo mascaras humanas originales verificadas. Sin propuestas automaticas.
"%PYTHON_EXE%" "%PROJECT_ROOT%magicvision_ml_improvement\training\integral_train.py" --data "%PROJECT_ROOT%magicvision_ml_improvement\datasets\verified_ade150_replay_v2\dataset.yaml" %*
exit /b %errorlevel%
