@echo off
setlocal
set "GALLERY=%~dp0magicvision_ml_improvement\datasets\magicvision_priority4_auto_v2\index.html"
if not exist "%GALLERY%" (
  echo La galeria se crea al terminar SEGMENTAR_PRIORIDADES.cmd.
  exit /b 1
)
start "" "%GALLERY%"
