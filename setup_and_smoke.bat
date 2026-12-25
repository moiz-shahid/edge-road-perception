@echo off
REM Double-click this file (Windows). It creates a private Python environment in this folder,
REM installs the packages, checks them, and runs the whole pipeline once on synthetic images (CPU).
REM Nothing outside this folder is changed. Expect a large download (PyTorch) the first time.
cd /d "%~dp0"

where py >nul 2>&1
if %errorlevel%==0 (set "PY=py -3") else (set "PY=python")

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating the Python environment in .venv ...
    %PY% -m venv .venv
    if errorlevel 1 goto :nopython
)
call ".venv\Scripts\activate.bat"

echo [2/4] Installing packages (this can take a while) ...
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 goto :failed

echo [3/4] Checking the installation ...
python run.py doctor

echo [4/4] Running the pipeline check on synthetic images ...
python run.py all --preset smoke
if errorlevel 1 goto :failed

echo.
echo Finished. Open work\smoke\report\index.html
echo Failed items, if any, are listed at the end of that report and in work\smoke\results\status.json
pause
exit /b 0

:nopython
echo.
echo Python was not found. Install Python 3.10-3.12 from https://www.python.org/downloads/
echo (tick "Add python.exe to PATH" in the installer), then double-click this file again.
pause
exit /b 1

:failed
echo.
echo Something failed. The error is above; a copy of a crash is saved in last_error.txt
pause
exit /b 1
