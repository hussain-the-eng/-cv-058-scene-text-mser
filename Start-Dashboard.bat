@echo off
setlocal
cd /d "%~dp0"
title CV-058 Scene Text Lab
if not exist work mkdir work
set "LOG=%~dp0work\launcher.log"
set "PY=%~dp0work\cv058-venv\Scripts\python.exe"
echo launcher started %date% %time% > "%LOG%"

call :check
if not errorlevel 1 goto run

echo Repairing the project environment...
"%PY%" -m pip install -r requirements.txt
call :check
if not errorlevel 1 goto run

echo Creating a new environment in .venv ...
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" py -3 -m venv .venv >> "%LOG%" 2>&1
if not exist "%PY%" python -m venv .venv >> "%LOG%" 2>&1
if not exist "%PY%" "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m venv .venv >> "%LOG%" 2>&1
if not exist "%PY%" goto fail
"%PY%" -m pip install -r requirements.txt
call :check
if errorlevel 1 goto fail

:run
"%PY%" -c "import matplotlib" >nul 2>&1
if not errorlevel 1 echo matplotlib ok >> "%LOG%"
if errorlevel 1 start "Installing matplotlib" /min "%PY%" -m pip install -r requirements.txt --log "%~dp0work\pip.log"
echo starting server with %PY% >> "%LOG%"
echo.
echo Dashboard address: http://127.0.0.1:8765/
echo Keep this window open while you use it.
"%PY%" -m src.dashboard
echo server exited with code %errorlevel% >> "%LOG%"
pause
exit /b

:check
"%PY%" -c "import cv2, numpy; print('cv2', cv2.__version__, 'numpy', numpy.__version__)" >> "%LOG%" 2>&1
exit /b %errorlevel%

:fail
echo setup failed >> "%LOG%"
echo.
echo Setup did not finish. Send the file work\launcher.log to get help.
pause
exit /b 1
