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
if "%~1"=="" (
    echo Uso: %~nx0 "training\runs\NOMBRE_DE_LA_CORRIDA" [opciones]
    echo Consulta: %~nx0 --help
    set "DETECTOR_100_EXIT=2"
    goto :finished
)
if /i "%~1"=="--help" goto :help
rem Python preserves the first run path and every remaining argument separately.
rem SHIFT does not change %%*, so no CMD argument string is rebuilt here.
"%DETECTOR_100_PYTHON%" -u -c "import runpy,sys; entry=sys.argv[1]; run=sys.argv[2]; sys.argv=[entry,'resume','--output',run,*sys.argv[3:]]; runpy.run_path(entry,run_name='__main__')" "%DETECTOR_100_ENTRY%" %*
set "DETECTOR_100_EXIT=%ERRORLEVEL%"
goto :finished
:help
"%DETECTOR_100_PYTHON%" -u "%DETECTOR_100_ENTRY%" resume --help
set "DETECTOR_100_EXIT=%ERRORLEVEL%"
:finished
echo.
echo Codigo de salida: %DETECTOR_100_EXIT%
echo Instrucciones: docs\EJECUTAR_DETECTOR_4_CLASES_100.md
if "%~1"=="" if not "%MAGICVISION_NO_PAUSE%"=="1" pause
exit /b %DETECTOR_100_EXIT%
