@echo off
REM Double-click to show the demo with the trained models (the bundle in work\quick_pi).
REM It opens full screen:  q = quit,  space = pause,  f = window / full screen.
REM Video: drag a video file onto this file, or keep one named road.mp4 next to the project folder.
REM For the analysis view (three models + magnified small objects) run:  demo.bat detail
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup_and_smoke.bat first.
    pause
    exit /b 1
)
REM the full bundle if it is there (work\quick_pi), otherwise the four demo models that ship with the project
set "PRESET=work\quick_pi\pi.yaml"
if not exist "%PRESET%" set "PRESET=bundle\quick_demo\demo.yaml"
set "EXTRA="
set "SRC=%~1"
if /i "%SRC%"=="detail" (
    set "EXTRA=--detail"
    set "SRC="
)
if not defined SRC if exist "..\road.mp4" set "SRC=..\road.mp4"
if defined SRC (
    ".venv\Scripts\python.exe" run.py demo --preset "%PRESET%" --source "%SRC%" %EXTRA%
) else (
    ".venv\Scripts\python.exe" run.py demo --preset "%PRESET%" %EXTRA%
)
if errorlevel 1 pause
