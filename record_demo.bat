@echo off
REM Double-click to record the demo as a video file. No window opens; it takes a few minutes.
REM Result: demo_video.mp4 in this folder (1920x1080, same speed as the source video).
REM Video source: drag a video file onto this file, or keep one named road.mp4 next to the project folder.
REM For the analysis view (three models + magnified small objects) run:  record_demo.bat detail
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
set "OUT=demo_video.mp4"
set "SRC=%~1"
if /i "%SRC%"=="detail" (
    set "EXTRA=--detail"
    set "OUT=demo_video_detail.mp4"
    set "SRC="
)
if not defined SRC if exist "..\road.mp4" set "SRC=..\road.mp4"
if not defined SRC (
    echo No video found. Drag a video file onto record_demo.bat, or put road.mp4 next to the project folder.
    pause
    exit /b 1
)
echo Recording %OUT% from %SRC% ... close other programs for steadier timings.
".venv\Scripts\python.exe" run.py demo --preset "%PRESET%" --source "%SRC%" --no-show --save "%OUT%" %EXTRA%
if errorlevel 1 (
    echo.
    echo Recording failed. The error is above.
    pause
    exit /b 1
)
echo.
echo Saved: %cd%\%OUT%
pause
