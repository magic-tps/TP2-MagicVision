@echo off
setlocal EnableExtensions DisableDelayedExpansion
if not exist "%~dp0magicvision_ml_improvement\ENTRENAR_DETECTOR_4_CLASES_100.cmd" (
    echo No se encontro magicvision_ml_improvement\ENTRENAR_DETECTOR_4_CLASES_100.cmd
    if "%~1"=="" if not "%MAGICVISION_NO_PAUSE%"=="1" pause
    exit /b 1
)
rem The target changes to its own directory and preserves its exit code.
"%~dp0magicvision_ml_improvement\ENTRENAR_DETECTOR_4_CLASES_100.cmd" %*
