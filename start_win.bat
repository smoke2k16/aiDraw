@echo off
setlocal
cd /d "%~dp0"
title AiDraw - Server

if not exist ".venv\Scripts\python.exe" goto no_venv
if not exist "digit_gru.pt" goto no_model

start "" http://127.0.0.1:5000
".venv\Scripts\python.exe" app.py
pause
exit /b 0

:no_venv
echo ERROR: Virtual environment not found. Run setup_win.bat first.
pause
exit /b 1

:no_model
echo ERROR: Model digit_gru.pt not found. Run train_win.bat first.
pause
exit /b 1
