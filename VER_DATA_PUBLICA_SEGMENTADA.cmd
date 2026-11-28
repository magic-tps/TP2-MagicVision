@echo off
setlocal
set "GALLERY=%~dp0magicvision_ml_improvement\datasets\priority4_public_v2\public_samples\index.html"
if not exist "%GALLERY%" exit /b 1
start "" "%GALLERY%"
