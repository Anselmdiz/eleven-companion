@echo off
setlocal
title Eleven Companion DEV
cd /d "%~dp0..\app" || exit /b 1
set "CONFIG=%LOCALAPPDATA%\Eleven Companion\config.toml"
if not exist "%CONFIG%" (
    echo No config found at "%CONFIG%". Install Eleven Companion before running DEV.
    pause
    exit /b 1
)
rem Keep CUDA discovery local to this process.
set "NVIDIA=%CD%\.venv\Lib\site-packages\nvidia"
set "PATH=%NVIDIA%\cublas\bin;%NVIDIA%\cudnn\bin;%NVIDIA%\cuda_nvrtc\bin;%PATH%"
rem Default: no console window (logs are in %LOCALAPPDATA%\Eleven Companion\logs\jarvis.log).
rem "dev.bat --console" keeps this window and shows the messages live.
if /i not "%~1"=="--console" (
    start "" ".venv\Scripts\pythonw.exe" -m jarvis.main --config "%CONFIG%" %*
    exit /b 0
)
shift
".venv\Scripts\python.exe" -m jarvis.main --config "%CONFIG%"
if errorlevel 1 (
    echo Eleven Companion DEV could not start. Check the output above.
    pause
    exit /b 1
)
exit /b 0
