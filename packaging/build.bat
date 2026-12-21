@echo off
rem Builds dist\ElevenCompanionSetup.exe. Run once on the Windows PC, from anywhere:  packaging\build.bat
rem Option: build.bat debug  -> exe with a console window (first test build).
rem Steps: Python 3.12 check, venv, pip, PyInstaller, Inno Setup (iscc).
setlocal
set JARVIS_DEBUG=0
if /i "%~1"=="debug" set JARVIS_DEBUG=1
if "%JARVIS_DEBUG%"=="1" echo Debug build with console enabled.
cd /d "%~dp0.."
set ROOT=%CD%
set VENV=%ROOT%\app\.venv

rem --- 1. Python 3.12
py -3.12 --version >nul 2>&1
if errorlevel 1 (
  echo Python 3.12 is missing. Install it and run build.bat again.
  echo   winget install --id Python.Python.3.12 -e
  goto :fail
)

rem --- 2. venv + dependencies
if not exist "%VENV%\Scripts\python.exe" (
  py -3.12 -m venv "%VENV%" || goto :fail
)
"%VENV%\Scripts\python.exe" -m pip install --upgrade pip || goto :fail
"%VENV%\Scripts\python.exe" -m pip install -r "%ROOT%\app\requirements.txt" -c "%ROOT%\app\constraints.txt" || goto :fail

rem --- 3. PyInstaller (one folder: build\pyi-dist\Eleven Companion)
"%VENV%\Scripts\python.exe" -m PyInstaller "%ROOT%\packaging\jarvis.spec" --noconfirm --clean ^
  --distpath "%ROOT%\build\pyi-dist" --workpath "%ROOT%\build\pyi-work" || goto :fail

rem --- 4. Inno Setup (iscc)
set ISCC=
where iscc >nul 2>&1 && set ISCC=iscc
if not defined ISCC if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not defined ISCC if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not defined ISCC if exist "%ProgramFiles%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if not defined ISCC (
  echo Inno Setup is missing. Install it and run build.bat again.
  echo   winget install --id JRSoftware.InnoSetup -e
  goto :fail
)
"%ISCC%" "%ROOT%\packaging\setup.iss" || goto :fail

echo.
echo Built %ROOT%\dist\ElevenCompanionSetup.exe
pause
endlocal
exit /b 0

:fail
echo.
echo Build failed. Check the output above.
pause
endlocal
exit /b 1
