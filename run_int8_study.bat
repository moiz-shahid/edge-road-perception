@echo off
REM Double-click after setup_and_smoke.bat has finished (CPU only, roughly 10-15 minutes).
REM 1) compares INT8 recipes at the 640 input size  2) rebuilds the smoke models with the new default INT8 recipe
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup_and_smoke.bat first.
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"
echo [1/3] INT8 recipes at 640 ...
python tools\int8_study.py --preset smoke --imgsz 640
echo [2/3] Re-exporting the smoke models with the new INT8 recipe ...
python run.py export --preset smoke --force
echo [3/3] Re-measuring ...
python run.py evaluate --preset smoke --force
python run.py bench --preset smoke --force
python run.py codesign --preset smoke
python run.py report --preset smoke
echo.
echo Finished. Results: work\smoke\int8_study\ and work\smoke\report\index.html
pause
