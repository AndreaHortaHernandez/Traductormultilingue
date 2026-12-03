@echo off
rem Doble clic: identifica las fotos de la carpeta fotos_profe y abre los resultados.
chcp 65001 > nul
cd /d "%~dp0"
python identificar.py fotos_profe --guardar fotos_profe_resultados
echo.
start "" "fotos_profe_resultados"
pause
