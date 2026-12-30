@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" tools\resume.py
) else (
    start "" notepad.exe "docs\PROGRESS.md"
    exit /b 0
)
pause
