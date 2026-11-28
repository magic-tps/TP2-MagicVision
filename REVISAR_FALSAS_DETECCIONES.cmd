@echo off
setlocal
cd /d "%~dp0"
echo Abre http://127.0.0.1:8787 en el navegador.
echo Galeria del modelo: http://127.0.0.1:8787/ERRORES.html
echo Cierra esta ventana para detener la revision.
".venv_depth_cu118\Scripts\python.exe" magicvision_ml_improvement/scripts/review_dataset.py serve --package magicvision_ml_improvement/datasets/precision_errors_20261117/editor --port 8787
pause
