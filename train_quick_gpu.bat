@echo off
REM Training PC, after setup_gpu.bat has finished and BDD100K is downloaded. Double-click this file,
REM or drag the BDD100K folder onto it. It trains and evaluates the "quick" experiment on the GPU and
REM then packs the results into work\quick_pi.zip - the one file to take back to the laptop.
REM Safe to interrupt: double-click again and it continues with whatever is not finished yet.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup_gpu.bat first.
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"

REM If training stops with "CUDA out of memory" (8 GB cards), change the next line to:
REM     set "EXTRA=--set train.batch=8"
set "EXTRA="

set "BDD=%~1"
if not defined BDD set /p "BDD=Paste the BDD100K folder (the one that contains images and labels) and press Enter: "
if not defined BDD goto :nodata
set "BDD=%BDD:"=%"
if "%BDD:~-1%"=="\" set "BDD=%BDD:~0,-1%"
if not exist "%BDD%\" goto :nodata

echo [1/2] Training, exporting and evaluating (a few hours) ...
python run.py all --preset quick --bdd-root "%BDD%" --device 0 %EXTRA%
if errorlevel 1 goto :failed

echo [2/2] Packing the results ...
python run.py pack --preset quick --n-images 300
if errorlevel 1 goto :failed

echo.
echo Finished.
echo   Report made on this PC :  work\quick\report\index.html
echo   File to take home      :  work\quick_pi.zip
pause
exit /b 0

:nodata
echo.
echo That folder was not found. Paste the folder you unzipped BDD100K into, for example D:\bdd100k
echo See GPU_PC_STEPS.txt, step 3.
pause
exit /b 1

:failed
echo.
echo Something failed. The error is above; a copy of a crash is saved in last_error.txt
echo Finished parts are kept. Double-click this file again to continue.
pause
exit /b 1
