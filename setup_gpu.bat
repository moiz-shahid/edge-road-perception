@echo off
REM For a PC with an NVIDIA graphics card (training PC). Double-click this file.
REM It creates a private Python environment in this folder, installs the GPU build of PyTorch and the
REM other packages, checks that the graphics card really computes, and runs the short pipeline check
REM on the GPU. Nothing outside this folder is changed. Needs internet (several GB the first time).
REM Only requirement: Python 3.12 from https://www.python.org/downloads/ ("Add python.exe to PATH" ticked).
cd /d "%~dp0"

echo [1/6] Looking for the NVIDIA graphics card ...
where nvidia-smi >nul 2>&1
if errorlevel 1 goto :nodriver
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

set "PY="
py -3.12 -c "import sys" >nul 2>&1 && set "PY=py -3.12"
if not defined PY py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"
if not defined PY goto :nopython

if not exist ".venv\Scripts\python.exe" (
    echo [2/6] Creating the Python environment in .venv ...
    %PY% -m venv .venv
    if errorlevel 1 goto :nopython
)
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip

python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
if errorlevel 1 (
    echo [3/6] Installing the GPU build of PyTorch - a download of several GB ...
    pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
    if errorlevel 1 goto :failed
) else (
    echo [3/6] GPU build of PyTorch is already installed.
)

echo [4/6] Installing the other packages ...
pip install -r requirements.txt
if errorlevel 1 goto :failed

echo [5/6] Checking that the graphics card computes ...
python -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'; x=torch.randn(1,3,64,64,device='cuda'); y=torch.nn.Conv2d(3,8,3).cuda()(x); print('GPU OK:', torch.cuda.get_device_name(0), '- torch', torch.__version__, '- memory GB', round(torch.cuda.get_device_properties(0).total_memory/2**30,1))"
if errorlevel 1 goto :nogpu
python run.py doctor

echo [6/6] Running the pipeline check on synthetic images, on the GPU ...
python run.py all --preset smoke --device 0 --work-dir work\smoke_gpu
if errorlevel 1 goto :failed

echo.
echo Setup finished. The check report is work\smoke_gpu\report\index.html
echo Next: download BDD100K (see GPU_PC_STEPS.txt), then double-click train_quick_gpu.bat
pause
exit /b 0

:nodriver
echo.
echo nvidia-smi was not found, so the NVIDIA driver is missing or this PC has no NVIDIA card.
echo Install the driver from https://www.nvidia.com/drivers and double-click this file again.
pause
exit /b 1

:nopython
echo.
echo Python was not found. Install Python 3.12 from https://www.python.org/downloads/
echo (tick "Add python.exe to PATH" in the installer), then double-click this file again.
pause
exit /b 1

:nogpu
echo.
echo PyTorch is installed but cannot use the graphics card. The message above says why.
echo Usual fixes: update the NVIDIA driver; use Python 3.12; then delete the .venv folder and run this again.
echo The current install command for your card is shown at https://pytorch.org/get-started/locally/
pause
exit /b 1

:failed
echo.
echo Something failed. The error is above; a copy of a crash is saved in last_error.txt
pause
exit /b 1
