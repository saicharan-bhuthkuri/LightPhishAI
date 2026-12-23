@echo off
setlocal EnableExtensions

for %%I in ("%~dp0..\..") do set "ROOT_DIR=%%~fI"

if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"

set "NO_PAUSE=0"
set "SHOW_HELP=0"
set "HAS_ERR=0"

:parse_args
if "%~1"=="" goto :args_done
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
set "LOG_FILE=%ROOT_DIR%\logs\check.log"
echo ==== [%DATE% %TIME%] check.bat started ====>>"%LOG_FILE%"

echo ============================================================
echo   LightPhishAI - System and Environment Check
echo ============================================================
echo.

set "FAILURES=0"

echo [INFO] Checking required project files...
for %%F in ("pyproject.toml" "requirements.txt" "pyrightconfig.json" "data\toy_data.csv" "scripts\run_demo.py" "tests\test_smoke.py") do (
    if exist "%ROOT_DIR%\%%~F" (
        echo [OK] Found %%~F
    ) else (
        echo [ERROR] Missing required file: %%~F
        echo [%DATE% %TIME%] [ERROR] Missing %%~F>>"%LOG_FILE%"
        set "FAILURES=1"
    )
)

echo.
echo [INFO] Checking Python interpreter...
call :resolve_python
if not defined PY_EXE (
    echo [ERROR] Python 3.9+ not found. Run install.bat.
    echo [%DATE% %TIME%] [ERROR] Python not found>>"%LOG_FILE%"
    goto :finish_err
)

if exist "%ROOT_DIR%\.venv\Scripts\python.exe" (
    echo [OK] Environment: .venv
) else (
    echo [WARN] Environment: system Python - recommended: run install.bat to create .venv
)

call :run_py "%ROOT_DIR%\scripts\env_tools.py" check
if errorlevel 1 (
    echo [ERROR] One or more required core packages are missing.
    echo [%DATE% %TIME%] [ERROR] Missing core packages>>"%LOG_FILE%"
    set "FAILURES=1"
)

echo.
echo [INFO] Checking dependency consistency (pip check)...
call :run_py -m pip check
if errorlevel 1 (
    echo [WARN] pip check reported dependency conflicts.
    echo [%DATE% %TIME%] [WARN] pip check failed>>"%LOG_FILE%"
    set "FAILURES=1"
) else (
    echo [OK] No dependency conflicts reported.
)

call :run_py "%ROOT_DIR%\scripts\env_tools.py" has-module pip_audit >nul 2>&1
if not errorlevel 1 (
    echo.
    echo [INFO] Running vulnerability scan - pip-audit...
    call :run_py -m pip_audit
    if errorlevel 1 (
        echo [WARN] pip-audit reported vulnerabilities or could not connect.
    )
) else (
    echo.
    echo [SKIP] pip-audit not installed; skipping vulnerability scan - install with: pip install pip-audit
)

echo.
if "%FAILURES%"=="1" (
    echo [FAILED] Environment check found issues. See details above.
    echo [%DATE% %TIME%] [FAILED] check.bat found issues>>"%LOG_FILE%"
    goto :finish_err
)

echo [SUCCESS] All required checks passed.
echo [%DATE% %TIME%] [SUCCESS] check.bat passed>>"%LOG_FILE%"
goto :finish_ok

:show_help
echo Usage: check.bat [--no-pause]
echo.
echo Verifies required files, Python version, core/optional packages, pip check, and optional pip-audit.
echo   --no-pause  Exit without waiting for a keypress
goto :finish_ok

:show_help_err
echo Usage: check.bat [--no-pause]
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
