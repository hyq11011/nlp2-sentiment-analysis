@echo off
setlocal
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
set PORT=8765
if not "%~1"=="" set PORT=%~1
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if exist ".venv/bin/python" set "PY=.venv/bin/python"
if not defined PY (
    for /d %%d in ("..\*") do (
        if not defined PY if exist "%%d\venv\Scripts\python.exe" set "PY=%%d\venv\Scripts\python.exe"
    )
)
if not defined PY (
    where py >nul 2>nul
    if not errorlevel 1 set "PY=py -3"
)
if not defined PY if exist "..\venv\Scripts\python.exe" set "PY=..\venv\Scripts\python.exe"
if not defined PY (
    echo [ERROR] No Python found. Run setup_training.cmd first,
    echo         or: python demo.py --port %PORT%
    pause
    exit /b 1
)
if not exist "outputs\training\full\best_model.pt" (
    echo [WARN] outputs\training\full\best_model.pt not found.
    echo        Run: python train_sentiment.py --mode full --device auto
    echo.
)
echo Python : %PY%
echo Demo   : http://127.0.0.1:%PORT%/
%PY% demo.py --port %PORT% --open
pause
