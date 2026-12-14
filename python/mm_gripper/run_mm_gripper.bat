@echo off
rem Windows one-click launcher: Isaac Sim side (launch_mm_gripper.py) + gesture / camera side (gesture_controller.py)
rem
rem   python\mm_gripper\run_mm_gripper.bat              first webcam (device 0)
rem   python\mm_gripper\run_mm_gripper.bat 1            another webcam (device 1)
rem   python\mm_gripper\run_mm_gripper.bat 192.168.1.23 DroidCam over Wi-Fi
rem   python\mm_gripper\run_mm_gripper.bat mouse        no camera: simulate hands with the mouse
rem   python\mm_gripper\run_mm_gripper.bat gamepad      no camera: PS5 controller (see gamepad.py)
rem
rem Environment variables (optional):
rem   ISAAC_SIM_DIR  Isaac Sim folder        (default C:\isaac-sim-5.1)
rem   MM_PYTHON      gesture-side python     (default %USERPROFILE%\anaconda3\envs\mm_game\python.exe)
rem   MM_ARGS        extra args for gesture_controller.py, e.g. "--backend yolo"
rem   ISAAC_ARGS     extra args for launch_mm_gripper.py, e.g. "--game-view"
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "HERE=%~dp0"
set "SRC=%~1"
if "%SRC%"=="" set "SRC=auto"
if "%ISAAC_SIM_DIR%"=="" set "ISAAC_SIM_DIR=C:\isaac-sim-5.1"
if "%MM_PYTHON%"=="" set "MM_PYTHON=%USERPROFILE%\anaconda3\envs\mm_game\python.exe"

if not exist "%MM_PYTHON%" (
    echo Cannot find gesture python: %MM_PYTHON%  ^(create the conda env mm_game, or set MM_PYTHON^)
    exit /b 1
)
if not exist "%ISAAC_SIM_DIR%\python.bat" (
    echo Cannot find Isaac Sim: %ISAAC_SIM_DIR%\python.bat  ^(set ISAAC_SIM_DIR^)
    exit /b 1
)

rem Isaac Sim's python must not run inside a conda env: clear conda variables for the Isaac window
start "Isaac Sim (CLAWSMAS)" /min cmd /c "set CONDA_PREFIX=& set CONDA_DEFAULT_ENV=& set CONDA_SHLVL=& set PYTHONPATH=& set PYTHONHOME=& "%ISAAC_SIM_DIR%\python.bat" "%HERE%launch_mm_gripper.py" %ISAAC_ARGS%"

echo Isaac Sim is starting in another window; the gesture side waits until Isaac responds...
cd /d "%HERE%"
"%MM_PYTHON%" gesture_controller.py --source %SRC% %MM_ARGS%
endlocal
