@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title Meeting Bot - Installer

rem ASCII only in this file: cmd decodes .bat with the *system* code page, so
rem Chinese text here would garble on non-Chinese Windows. All Chinese guidance
rem comes from the Python steps below (they set UTF-8 themselves).

echo ============================================================
echo   Meeting Bot - one-click installer
echo   ~3-5 min (deps ~250MB + models ~260MB)
echo ============================================================
echo.

rem ---------- 1/6 locate Python 3.12 ----------
set "PY="
py -3.12 -V >nul 2>&1
if not errorlevel 1 set "PY=py -3.12"
if not defined PY (
    python -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,12) else 1)" >nul 2>&1
    if not errorlevel 1 set "PY=python"
)
if not defined PY (
    py -3.11 -V >nul 2>&1
    if not errorlevel 1 set "PY=py -3.11"
)
if defined PY goto HAVE_PY

echo [1/6] Python 3.12 not found - trying winget ...
where winget >nul 2>&1
if errorlevel 1 goto NO_PY
winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements
py -3.12 -V >nul 2>&1
if errorlevel 1 goto NO_PY
set "PY=py -3.12"
goto HAVE_PY

:NO_PY
echo.
echo [X] Python 3.12 missing. Please install it manually
echo     (tick "Add python.exe to PATH" during setup):
echo     https://www.python.org/downloads/release/python-3128/
echo.
pause
exit /b 1

:HAVE_PY
echo [1/6] Python:
%PY% -V

rem ---------- 2/6 venv ----------
if exist ".venv\Scripts\python.exe" goto HAVE_VENV
echo [2/6] Creating virtualenv .venv ...
%PY% -m venv .venv
if errorlevel 1 goto VENV_FAIL
goto VENV_OK

:VENV_FAIL
echo [X] failed to create .venv (disk / permission?)
pause
exit /b 1

:HAVE_VENV
echo [2/6] .venv exists, skip

:VENV_OK
echo [3/6] Installing dependencies (~1GB) ...
.venv\Scripts\python -m pip install --upgrade pip >nul 2>&1
if not exist "wheels\" goto DEPS_ONLINE
echo       offline wheel bundle found: wheels\ (no network needed)
.venv\Scripts\pip install --no-index --find-links wheels -r requirements.txt
if errorlevel 1 goto DEPS_FAIL
goto DEPS_OK

:DEPS_ONLINE
echo       trying Tsinghua mirror first ...
.venv\Scripts\pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if not errorlevel 1 goto DEPS_OK
echo       mirror failed, retrying with default index ...
.venv\Scripts\pip install -r requirements.txt
if errorlevel 1 goto DEPS_FAIL
goto DEPS_OK

:DEPS_FAIL
echo.
echo [X] dependency install failed - check your network / proxy.
pause
exit /b 1

:DEPS_OK
rem ---------- 4/6 first-time config (API keys) ----------
if exist ".env" goto HAVE_ENV
echo.
echo [4/6] First-time setup (API keys, stored in Windows Credential Manager)
.venv\Scripts\python setup_env.py
if errorlevel 1 goto CFG_FAIL
goto HAVE_ENV

:CFG_FAIL
echo.
echo [X] setup not saved (no translation key?). Run this installer again.
pause
exit /b 1

:HAVE_ENV
rem ---------- 5/6 models ----------
echo.
echo [5/6] Preparing models ...
if not exist "models-seed\" goto MODELS_FETCH
echo       models-seed\ found: copying (no download needed)
if exist "models-seed\sense-voice" xcopy /E /I /Y /Q "models-seed\sense-voice" "models\sense-voice" >nul
if exist "models-seed\speaker-embedding" xcopy /E /I /Y /Q "models-seed\speaker-embedding" "models\speaker-embedding" >nul
if exist "models-seed\silero-vad" xcopy /E /I /Y /Q "models-seed\silero-vad" "models\silero-vad" >nul
echo       models ready
goto MODELS_OK

:MODELS_FETCH
.venv\Scripts\python scripts\fetch_models.py
goto MODELS_OK

:MODELS_OK
rem ---------- 6/6 desktop shortcut ----------
echo.
echo [6/6] Creating desktop shortcut ...
.venv\Scripts\python install_shortcut.py

echo.
echo ============================================================
echo   Done. A "Meeting Bot" shortcut is on your Desktop.
echo   Double-click it, click Start, and watch the subtitles.
echo   (Read 使用说明.txt for details - open with Notepad.)
echo ============================================================
pause
exit /b 0
