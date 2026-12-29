@echo off
setlocal
pushd "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "PY=%USERPROFILE%\FruitVeg\.venv\Scripts\python.exe"
if exist "%PY%" goto run
set "PY=%USERPROFILE%\ai312\Scripts\python.exe"
if exist "%PY%" goto run
set "PY=python"
:run
"%PY%" -I -X utf8 build.py --both --from "." --out "dist"
if errorlevel 1 goto done
explorer.exe /select,"%CD%\dist\FruitVeg_Complete.zip"
:done
popd
pause
endlocal
