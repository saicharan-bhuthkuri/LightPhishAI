@echo off
setlocal EnableExtensions

for %%I in ("%~dp0..\..") do set "ROOT_DIR=%%~fI"

if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"

set "NO_PAUSE=0"
set "SHOW_HELP=0"
set "DO_APPLY=0"
set "HAS_ERR=0"

:parse_args
if "%~1"=="" goto :args_done
if /I "%~1"=="--apply" (
    set "DO_APPLY=1"
    shift
    goto :parse_args
)
if /I "%~1"=="--check" (
    set "DO_APPLY=0"
    shift
    goto :parse_args
)
if /I "%~1"=="--no-pause" (
    set "NO_PAUSE=1"
    shift
    goto :parse_args
)
if /I "%~1"=="--help" (
    set "SHOW_HELP=1"
    shift
    goto :parse_args
)
if /I "%~1"=="-h" (
    set "SHOW_HELP=1"
    shift
    goto :parse_args
)
echo [ERROR] Unknown option: %~1
set "HAS_ERR=1"
shift
goto :parse_args

:args_done
if "%HAS_ERR%"=="1" goto :show_help_err
if "%SHOW_HELP%"=="1" goto :show_help

if not exist "%ROOT_DIR%\logs" mkdir "%ROOT_DIR%\logs" >nul 2>&1
set "LOG_FILE=%ROOT_DIR%\logs\update.log"
echo ==== [%DATE% %TIME%] update.bat apply=%DO_APPLY% ====>>"%LOG_FILE%"

echo ============================================================
echo   LightPhishAI - Dependency Updater
echo ============================================================
echo.

call :resolve_python
if not defined PY_EXE (
    echo [ERROR] Python 3.9+ not found. Run install.bat first.
    echo [%DATE% %TIME%] [ERROR] Python not found>>"%LOG_FILE%"
    goto :finish_err
)

if "%DO_APPLY%"=="1" (
    call :run_py "%ROOT_DIR%\scripts\env_tools.py" update --apply
    if errorlevel 1 (
        echo [ERROR] Dependency update failed. Check network access and logs\update.log.
        echo [%DATE% %TIME%] [ERROR] update failed>>"%LOG_FILE%"
        goto :finish_err
    )
    echo [%DATE% %TIME%] [SUCCESS] update.bat completed>>"%LOG_FILE%"
    echo.
    echo [SUCCESS] Safe minor/patch updates applied and verified.
    goto :finish_ok
)

call :run_py "%ROOT_DIR%\scripts\env_tools.py" update
echo [%DATE% %TIME%] [OK] check-only mode completed>>"%LOG_FILE%"
goto :finish_ok

:show_help
echo Usage: update.bat [--check] [--apply] [--no-pause]
echo.
echo Checks outdated packages (default) or upgrades core packages within their current major version.
echo   --check     List outdated packages without modifying anything (default)
echo   --apply     Upgrade core packages safely without crossing major versions
echo   --no-pause  Exit without waiting for a keypress
goto :finish_ok

:show_help_err
echo Usage: update.bat [--check] [--apply] [--no-pause]
goto :finish_err

:resolve_python
set "VENV_PY=%ROOT_DIR%\.venv\Scripts\python.exe"
set "PY_EXE="
set "PY_ARG="
if exist "%VENV_PY%" (
    set "PY_EXE=%VENV_PY%"
    exit /b 0
)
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
exit /b 0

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

:run_py
if defined PY_ARG (
    "%PY_EXE%" %PY_ARG% %*
) else (
    "%PY_EXE%" %*
)
exit /b %ERRORLEVEL%

:finish_ok
if "%NO_PAUSE%"=="0" pause
exit /b 0

:finish_err
if "%NO_PAUSE%"=="0" pause
exit /b 1
