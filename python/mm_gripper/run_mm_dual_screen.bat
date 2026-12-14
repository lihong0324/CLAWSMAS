@echo off
rem Windows dual screen: screen 1 = Isaac Sim gripper scene, screen 2 = front camera + full HUD.
rem   python\mm_gripper\run_mm_dual_screen.bat [--dry-run | --list-monitors] [usb | mouse | camera source]
rem   MM_SIM_MONITOR / MM_CAMERA_MONITOR: primary / secondary / number (from 1) / name (DISPLAY1 ...)
rem   MM_SIM_GEOMETRY / MM_CAMERA_GEOMETRY: manual WIDTHxHEIGHT+X+Y (set both)
setlocal EnableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
set "HERE=%~dp0"
if "%MM_PYTHON%"=="" set "MM_PYTHON=%USERPROFILE%\anaconda3\envs\mm_game\python.exe"
set "SRC=usb"
set "DRY_RUN=0"
set "LIST=0"
:args
if "%~1"=="" goto args_done
if /i "%~1"=="--dry-run" (set "DRY_RUN=1") else if /i "%~1"=="--list-monitors" (set "LIST=1") else (set "SRC=%~1")
shift
goto args
:args_done

if "%LIST%"=="1" (
    "%MM_PYTHON%" "%HERE%display_layout.py" --list
    exit /b !errorlevel!
)

rem Settings saved with setx are not seen by terminals opened before (e.g. inside VS Code): read them from the registry.
if "%MM_SIM_MONITOR%"=="" for /f "tokens=2,*" %%A in ('reg query HKCU\Environment /v MM_SIM_MONITOR 2^>nul ^| find "MM_SIM_MONITOR"') do set "MM_SIM_MONITOR=%%B"
if "%MM_CAMERA_MONITOR%"=="" for /f "tokens=2,*" %%A in ('reg query HKCU\Environment /v MM_CAMERA_MONITOR 2^>nul ^| find "MM_CAMERA_MONITOR"') do set "MM_CAMERA_MONITOR=%%B"
if "%MM_SIM_MONITOR%"=="" set "MM_SIM_MONITOR=primary"
if "%MM_CAMERA_MONITOR%"=="" set "MM_CAMERA_MONITOR=secondary"
set "LAYOUT_ARGS=--sim-monitor %MM_SIM_MONITOR% --camera-monitor %MM_CAMERA_MONITOR%"
if not "%MM_SIM_GEOMETRY%%MM_CAMERA_GEOMETRY%"=="" set "LAYOUT_ARGS=--sim-geometry %MM_SIM_GEOMETRY% --camera-geometry %MM_CAMERA_GEOMETRY%"

rem Validate the layout first; if detection fails, start nothing.
set "SIM_GEO="
set "CAM_GEO="
for /f "usebackq delims=" %%L in (`""%MM_PYTHON%" "%HERE%display_layout.py" %LAYOUT_ARGS%"`) do (
    if not defined SIM_GEO (set "SIM_GEO=%%L") else set "CAM_GEO=%%L"
)
if not defined CAM_GEO (
    echo Monitor layout failed ^(see message above^). Use --list-monitors, or set MM_SIM_GEOMETRY and MM_CAMERA_GEOMETRY.
    exit /b 2
)

set "ISAAC_ARGS=%ISAAC_ARGS% --dashboard --window-geometry %SIM_GEO% --fullscreen"
set "MM_ARGS=%MM_ARGS% --ui dashboard --mode play --window-geometry %CAM_GEO% --fullscreen"
echo Isaac Sim scene: %SIM_GEO%  ^(F11 toggles fullscreen^)
echo Camera + HUD:    %CAM_GEO%  ^(source %SRC%, F toggles fullscreen, Q quits^)
if "%DRY_RUN%"=="1" (
    echo ISAAC_ARGS=%ISAAC_ARGS%
    echo MM_ARGS=%MM_ARGS%
    exit /b 0
)
call "%HERE%run_mm_gripper.bat" %SRC%
endlocal
