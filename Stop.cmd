@echo off
setlocal
cd /d "%~dp0"
if not defined UNIVERSELAB_DATA set "UNIVERSELAB_DATA=%CD%\data"
if exist "%UNIVERSELAB_DATA%\lab.sqlite3" echo stop>"%UNIVERSELAB_DATA%\.stop"
