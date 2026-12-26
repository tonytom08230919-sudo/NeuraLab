@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Please run setup.ps1 to prepare NeuraLab.
  pause
  exit /b 1
)
start "NeuraLab" "%~dp0.venv\Scripts\pythonw.exe" -X utf8 -m neuralab %*
