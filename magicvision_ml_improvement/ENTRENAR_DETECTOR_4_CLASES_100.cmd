@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "DETECTOR_100_PYTHON=%~dp0..\.venv_depth_cu118\Scripts\python.exe"
set "DETECTOR_100_ENTRY=%~dp0training\four_class_detector_train100.py"
if not exist "%DETECTOR_100_PYTHON%" (
    echo No se encontro Python: "%DETECTOR_100_PYTHON%"
    set "DETECTOR_100_EXIT=1"
    goto :finished
)
if not exist "%DETECTOR_100_ENTRY%" (
    echo No se encontro el programa: "%DETECTOR_100_ENTRY%"
    set "DETECTOR_100_EXIT=1"
    goto :finished
)
"%DETECTOR_100_PYTHON%" -u "%DETECTOR_100_ENTRY%" train %*
set "DETECTOR_100_EXIT=%ERRORLEVEL%"
:finished
echo.
echo Codigo de salida: %DETECTOR_100_EXIT%
echo Instrucciones: docs\EJECUTAR_DETECTOR_4_CLASES_100.md
if "%~1"=="" if not "%MAGICVISION_NO_PAUSE%"=="1" pause
exit /b %DETECTOR_100_EXIT%
