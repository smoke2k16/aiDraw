@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo   AiDraw - Setup (Windows)
echo ==========================================

set "PY_CMD="
where py >nul 2>nul
if not errorlevel 1 (
    py -3.12 -c "import sys" >nul 2>nul
    if not errorlevel 1 set "PY_CMD=py -3.12"
)
if "%PY_CMD%"=="" (
    python -c "import sys" >nul 2>nul
    if not errorlevel 1 set "PY_CMD=python"
)

if "%PY_CMD%"=="" goto no_python

if exist ".venv\Scripts\python.exe" goto venv_ready

echo Creating virtual environment .venv...
%PY_CMD% -m venv .venv
if errorlevel 1 goto venv_error

:venv_ready
call ".venv\Scripts\activate.bat"
if errorlevel 1 goto install_error

echo Upgrading pip...
python -m pip install --upgrade pip
if errorlevel 1 goto install_error

echo Installing dependencies from requirements.txt...
python -m pip install -r requirements.txt
if errorlevel 1 goto install_error

echo.
echo Setup complete! Run train_win.bat first, then start_win.bat.
pause
exit /b 0

:no_python
echo ERROR: Python 3.12 was not found.
echo Install Python 3.12 x64 from https://www.python.org/downloads/
echo Make sure to check "Add Python to PATH".
pause
exit /b 1

:venv_error
echo ERROR: Failed to create virtual environment .venv.
pause
exit /b 1

:install_error
echo ERROR: Failed to install dependencies.
pause
exit /b 1
