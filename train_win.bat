@echo off
setlocal
cd /d "%~dp0"
title AiDraw - Training

if not exist ".venv\Scripts\python.exe" goto no_venv

".venv\Scripts\python.exe" train.py
pause
exit /b 0

:no_venv
echo ERROR: Virtual environment not found. Run setup_win.bat first.
pause
exit /b 1
