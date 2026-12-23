@echo off
setlocal EnableExtensions

for %%I in ("%~dp0..\..") do set "ROOT_DIR=%%~fI"

if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"

set "NO_PAUSE=0"
set "SHOW_HELP=0"
set "DO_CLEAN=0"
set "HAS_ERR=0"

:parse_args
if "%~1"=="" goto :args_done
if /I "%~1"=="--clean" (
    set "DO_CLEAN=1"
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
set "LOG_FILE=%ROOT_DIR%\logs\build.log"
echo ==== [%DATE% %TIME%] build.bat started ====>>"%LOG_FILE%"

echo ============================================================
echo   LightPhishAI - Build and Package
echo ============================================================
echo.

if not exist "%ROOT_DIR%\pyproject.toml" (
    echo [ERROR] Missing required configuration file: pyproject.toml
    echo [%DATE% %TIME%] [ERROR] Missing pyproject.toml>>"%LOG_FILE%"
    goto :finish_err
)

call :resolve_python
if not defined PY_EXE (
    echo [ERROR] Python 3.9+ not found. Run install.bat first.
    echo [%DATE% %TIME%] [ERROR] Python not found>>"%LOG_FILE%"
    goto :finish_err
)

if "%DO_CLEAN%"=="1" (
    echo [INFO] Cleaning previous build directories...
    if exist "%ROOT_DIR%\build" rmdir /s /q "%ROOT_DIR%\build"
    if exist "%ROOT_DIR%\dist" rmdir /s /q "%ROOT_DIR%\dist"
    for /d %%D in ("%ROOT_DIR%\src\*.egg-info" "%ROOT_DIR%\*.egg-info") do (
        if exist "%%~fD" rmdir /s /q "%%~fD"
    )
)

echo [INFO] Step 1/2: Compiling Python bytecode...
call :run_py -m compileall -q src scripts tests
if errorlevel 1 (
    echo [ERROR] Bytecode compilation failed.
    echo [%DATE% %TIME%] [ERROR] compileall failed>>"%LOG_FILE%"
    goto :finish_err
)
echo [OK] Bytecode compilation passed.

echo [INFO] Step 2/2: Building wheel package into dist\ ...
if not exist "%ROOT_DIR%\dist" mkdir "%ROOT_DIR%\dist" >nul 2>&1

call :run_py -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('build') else 1)" >nul 2>&1
if not errorlevel 1 (
    call :run_py -m build --wheel --outdir dist
) else (
    echo [INFO] Module 'build' not installed; using pip wheel --no-deps --no-build-isolation...
    call :run_py -m pip wheel . --no-deps --no-build-isolation -w dist
)
if errorlevel 1 (
    echo [ERROR] Wheel build failed. Ensure setuptools is installed - run install.bat.
    echo [%DATE% %TIME%] [ERROR] wheel build failed>>"%LOG_FILE%"
    goto :finish_err
)

echo.
echo [OK] Built artifacts in dist\:
dir /b "%ROOT_DIR%\dist"
echo [%DATE% %TIME%] [SUCCESS] build.bat completed>>"%LOG_FILE%"
echo.
echo [SUCCESS] Build completed successfully.
goto :finish_ok

:show_help
echo Usage: build.bat [--clean] [--no-pause]
echo.
echo Compiles Python bytecode and builds a LightPhishAI wheel under dist\.
echo   --clean     Remove build\, dist\, and *.egg-info\ before building
echo   --no-pause  Exit without waiting for a keypress
goto :finish_ok

:show_help_err
echo Usage: build.bat [--clean] [--no-pause]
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
