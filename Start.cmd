@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    uv venv --python 3.11 .venv || goto fail
)
if not exist .venv\ul-ready (
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt || goto fail
    echo ready>.venv\ul-ready
)
if not exist web\dist\index.html (
    pushd web
    call npm ci --no-fund || goto fail
    call npm run build || goto fail
    popd
)
echo UniverseLab - http://127.0.0.1:8765 - Press Ctrl+C to stop
.venv\Scripts\python.exe -m lab --open
if errorlevel 1 goto fail
exit /b 0
:fail
echo Start failed. Check Python via uv, Node.js 22.12+, and port 8765.
pause
exit /b 1
