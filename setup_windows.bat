@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv
  if errorlevel 1 (
    echo Failed to create the virtual environment. Install Python 3.10+ first.
    pause
    exit /b 1
  )
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip install -e .
if errorlevel 1 (
  echo Dependency installation failed. See the output above.
  pause
  exit /b 1
)
echo.
echo SceneWeaver is installed. Run start_studio.bat to launch it.
pause
