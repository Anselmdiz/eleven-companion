@echo off
rem Eleven Companion diagnostic: run with FFXI and Discord open. Review diag-report.txt locally.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set PY=.venv\Scripts\python.exe) else (set PY=python)
%PY% -m diag.diagnose %*
echo.
echo Report saved to %~dp0diag-report.txt
pause
