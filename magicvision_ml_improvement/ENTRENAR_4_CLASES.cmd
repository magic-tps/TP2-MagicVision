@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "FOUR_CLASS_PYTHON=%~dp0..\.venv_depth_cu118\Scripts\python.exe"
if not exist "%FOUR_CLASS_PYTHON%" (
    echo No se encontro Python: "%FOUR_CLASS_PYTHON%"
    exit /b 1
)
for /f "usebackq delims=" %%R in (`powershell -NoProfile -Command "[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ') + '_' + [Guid]::NewGuid().ToString('N').Substring(0,8)"`) do set "FOUR_CLASS_RUN=%%R"
if not defined FOUR_CLASS_RUN (
    echo No se pudo generar el identificador UTC de la ejecucion.
    exit /b 1
)
set "FOUR_CLASS_OUTPUT=%~dp0training\semantic_runs\priority4_x_sigmoid_%FOUR_CLASS_RUN%"
"%FOUR_CLASS_PYTHON%" "%~dp0training\four_class_train.py" --output "%FOUR_CLASS_OUTPUT%" %*
exit /b %ERRORLEVEL%
