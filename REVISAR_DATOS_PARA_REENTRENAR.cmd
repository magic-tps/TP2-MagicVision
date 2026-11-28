@echo off
setlocal
cd /d "%~dp0"
echo Abre http://127.0.0.1:8788 en el navegador.
echo Revisa las 57 imagenes de conos y barreras. Se conservan sus particiones.
echo Cierra esta ventana para detener la revision.
".venv_depth_cu118\Scripts\python.exe" magicvision_ml_improvement/scripts/review_dataset.py serve --package magicvision_ml_improvement/datasets/precision_release_gaps_20261117/editor --port 8788
pause
