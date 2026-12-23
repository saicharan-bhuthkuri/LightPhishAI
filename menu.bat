@echo off
setlocal EnableExtensions

cd /d "%~dp0"

if /I "%~1"=="--help" goto :show_help
if /I "%~1"=="-h" goto :show_help

REM --- Prefer .venv Python, then system Python 3.9+ ---
set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "PY_EXE="
set "PY_ARG="

if exist "%VENV_PY%" (
    set "PY_EXE=%VENV_PY%"
) else (
    call :probe_python "py" "-3"
    call :probe_python "python" ""
    call :probe_python "python3" ""
    if not defined PY_EXE (
        for /d %%D in ("%LOCALAPPDATA%\Python\pythoncore-3.*") do (
            if exist "%%~fD\python.exe" call :probe_python "%%~fD\python.exe" ""
        )
    )
    if not defined PY_EXE (
        for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
            if exist "%%~fD\python.exe" call :probe_python "%%~fD\python.exe" ""
        )
    )
)

if defined PY_EXE (
    if exist "%~dp0scripts\menu_cli.py" (
        set "PYTHONUTF8=1"
        if defined PY_ARG (
            "%PY_EXE%" %PY_ARG% "%~dp0scripts\menu_cli.py" %*
        ) else (
            "%PY_EXE%" "%~dp0scripts\menu_cli.py" %*
        )
        exit /b %ERRORLEVEL%
    )
)

REM --- Pure-batch fallback if Python 3.9+ is not installed yet ---
echo [WARN] Python 3.9+ not found; using basic fallback menu.
echo [INFO] Select install.bat after installing Python to enable full descriptions.
goto :fallback_menu

:show_help
echo Usage: menu.bat [--list] [--help]
echo.
echo Interactive menu that automatically discovers and runs all project .bat scripts.
echo   --list  Print detected .bat scripts with descriptions and exit
echo   --help  Show this message
exit /b 0

:fallback_menu
setlocal EnableDelayedExpansion
:fb_scan
set "COUNT=0"
for /r "%~dp0" %%F in (*.bat) do (
    set "FPATH=%%~fF"
    set "FNAME=%%~nxF"
    set "SKIP=0"
    if /I "!FNAME!"=="menu.bat" set "SKIP=1"
    echo "!FPATH!" | findstr /I "\\\.git\\ \\\.venv\\ \\venv\\ \\env\\ \\backups\\ \\logs\\ \\dist\\ \\build\\" >nul
    if not errorlevel 1 set "SKIP=1"
    if "!SKIP!"=="0" (
        set /a COUNT+=1
        set "ITEM_!COUNT!=!FPATH!"
    )
)

echo.
echo ============================================================
echo   LightPhishAI - Fallback Batch Menu
echo ============================================================
if "!COUNT!"=="0" (
    echo   [WARN] No runnable .bat files found.
) else (
    for /l %%I in (1,1,!COUNT!) do (
        echo   [%%I] !ITEM_%%I!
    )
)
echo ------------------------------------------------------------
echo   [R] Refresh menu
echo   [Q] Quit / Exit
echo ============================================================
set "CHOICE="
set /p "CHOICE=Select an option: "
if not defined CHOICE (
    echo [WARN] Empty input. Please enter a number, R, or Q.
    goto :fb_scan
)
if /I "!CHOICE!"=="Q" exit /b 0
if "!CHOICE!"=="0" exit /b 0
if /I "!CHOICE!"=="R" goto :fb_scan

set "SELECTED=!ITEM_%CHOICE%!"
if not defined SELECTED (
    echo [ERROR] Invalid selection: !CHOICE!
    goto :fb_scan
)
echo [INFO] Executing: !SELECTED!
call "!SELECTED!"
echo [INFO] Finished with exit code %ERRORLEVEL%.
pause
goto :fb_scan

:probe_python
if defined PY_EXE exit /b 0
set "CAND=%~1"
set "CAND_ARG=%~2"
if defined CAND_ARG (
    "%CAND%" %CAND_ARG% -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
) else (
    "%CAND%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
)
if not errorlevel 1 (
    set "PY_EXE=%CAND%"
    set "PY_ARG=%CAND_ARG%"
)
exit /b 0
