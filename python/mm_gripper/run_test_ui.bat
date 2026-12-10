@echo off
rem CLAWSMAS test panel (single-screen testing on Windows)
setlocal
set "PYTHONUTF8=1"
if "%MM_PYTHON%"=="" set "MM_PYTHON=%USERPROFILE%\anaconda3\envs\mm_game\python.exe"
if not exist "%MM_PYTHON%" (
    echo Cannot find gesture python: %MM_PYTHON%  ^(create the conda env mm_game, or set MM_PYTHON^)
    pause
    exit /b 1
)
set "PYW=%MM_PYTHON:python.exe=pythonw.exe%"
if not exist "%PYW%" set "PYW=%MM_PYTHON%"
start "" "%PYW%" "%~dp0test_launcher.py"
endlocal
