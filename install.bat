@echo off
setlocal EnableExtensions

cd /d "%~dp0"

set "INSTALL_ONNX=0"
set "INSTALL_EXPLAIN=0"
set "INSTALL_EDA=0"
set "NO_PAUSE=0"
set "SHOW_HELP=0"
set "HAS_ERR=0"

:parse_args
if "%~1"=="" goto :args_done
if /I "%~1"=="--all" (
    set "INSTALL_ONNX=1"
    set "INSTALL_EXPLAIN=1"
    set "INSTALL_EDA=1"
    shift
    goto :parse_args
)
if /I "%~1"=="--onnx" (
    set "INSTALL_ONNX=1"
    shift
    goto :parse_args
)
if /I "%~1"=="--explain" (
    set "INSTALL_EXPLAIN=1"
    shift
    goto :parse_args
)
if /I "%~1"=="--eda" (
    set "INSTALL_EDA=1"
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

if not exist "%~dp0logs" mkdir "%~dp0logs" >nul 2>&1
set "LOG_FILE=%~dp0logs\install.log"
echo ==== [%DATE% %TIME%] install.bat started ====>>"%LOG_FILE%"

echo ============================================================
echo   LightPhishAI - Windows Installer
echo ============================================================
echo.

if not exist "%~dp0pyproject.toml" (
    echo [ERROR] Missing required configuration file: pyproject.toml
    echo [%DATE% %TIME%] [ERROR] Missing pyproject.toml>>"%LOG_FILE%"
    goto :finish_err
)

REM --- Step 1: Locate a real Python 3.9+ interpreter ---
set "SYS_PY="
set "SYS_PY_ARG="

call :probe_python "py" "-3"
call :probe_python "python" ""
call :probe_python "python3" ""

if not defined SYS_PY (
    for /d %%D in ("%LOCALAPPDATA%\Python\pythoncore-3.*") do (
        if exist "%%~fD\python.exe" call :probe_python "%%~fD\python.exe" ""
    )
)
if not defined SYS_PY (
    for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
        if exist "%%~fD\python.exe" call :probe_python "%%~fD\python.exe" ""
    )
)

if not defined SYS_PY (
    echo [ERROR] Python 3.9 or newer was not found on this machine.
    echo [INFO] Install Python from https://www.python.org/downloads/windows/
    echo [INFO] Check "Add python.exe to PATH" during installation, then re-run install.bat.
    echo [%DATE% %TIME%] [ERROR] Python 3.9+ not found>>"%LOG_FILE%"
    goto :finish_err
)

if defined SYS_PY_ARG (
    echo [OK] Using Python launcher: %SYS_PY% %SYS_PY_ARG%
    echo [%DATE% %TIME%] [OK] Python: %SYS_PY% %SYS_PY_ARG%>>"%LOG_FILE%"
) else (
    echo [OK] Using Python executable: %SYS_PY%
    echo [%DATE% %TIME%] [OK] Python: %SYS_PY%>>"%LOG_FILE%"
)

REM --- Step 2: Create virtual environment if missing ---
set "VENV_DIR=%~dp0.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

if exist "%VENV_PY%" (
    echo [SKIP] Virtual environment already exists at .venv
    echo [%DATE% %TIME%] [SKIP] .venv exists>>"%LOG_FILE%"
) else (
    echo [INFO] Creating virtual environment at .venv ...
    if defined SYS_PY_ARG (
        "%SYS_PY%" %SYS_PY_ARG% -m venv "%VENV_DIR%"
    ) else (
        "%SYS_PY%" -m venv "%VENV_DIR%"
    )
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment at .venv
        echo [%DATE% %TIME%] [ERROR] venv creation failed>>"%LOG_FILE%"
        goto :finish_err
    )
    echo [OK] Virtual environment created.
    echo [%DATE% %TIME%] [OK] .venv created>>"%LOG_FILE%"
)

REM --- Step 3: Verify pip inside .venv ---
"%VENV_PY%" -m pip --version >nul 2>&1
if errorlevel 1 (
    echo [INFO] Bootstrapping pip inside .venv ...
    "%VENV_PY%" -m ensurepip --upgrade
    if errorlevel 1 (
        echo [ERROR] Failed to bootstrap pip inside .venv
        echo [%DATE% %TIME%] [ERROR] ensurepip failed>>"%LOG_FILE%"
        goto :finish_err
    )
)

REM --- Step 4: Install missing core dependencies ---
echo.
echo [INFO] Checking core dependencies...
set "PKG_FAILED=0"
call :ensure_pkg torch "torch" "torch>=2.0"
call :ensure_pkg numpy "numpy" "numpy>=1.24"
call :ensure_pkg pandas "pandas" "pandas>=2.0"
call :ensure_pkg PIL "pillow" "pillow>=10.0"
call :ensure_pkg sklearn "scikit-learn" "scikit-learn>=1.3"
if "%PKG_FAILED%"=="1" goto :finish_err

REM --- Step 5: Install optional extras if requested ---
if "%INSTALL_ONNX%"=="1" (
    echo.
    echo [INFO] Checking ONNX extras...
    call :ensure_pkg onnx "onnx" "onnx>=1.15"
    call :ensure_pkg onnxruntime "onnxruntime" "onnxruntime>=1.17"
    if "%PKG_FAILED%"=="1" goto :finish_err
)

if "%INSTALL_EXPLAIN%"=="1" (
    echo.
    echo [INFO] Checking explainability extras...
    call :ensure_pkg shap "shap" "shap>=0.45"
    call :ensure_pkg lime "lime" "lime>=0.2"
    call :ensure_pkg matplotlib "matplotlib" "matplotlib>=3.7"
    call :ensure_pkg openpyxl "openpyxl" "openpyxl>=3.1"
    if "%PKG_FAILED%"=="1" goto :finish_err
)

if "%INSTALL_EDA%"=="1" (
    echo.
    echo [INFO] Checking EDA extras...
    call :ensure_pkg matplotlib "matplotlib" "matplotlib>=3.7"
    call :ensure_pkg seaborn "seaborn" "seaborn>=0.13"
    call :ensure_pkg openpyxl "openpyxl" "openpyxl>=3.1"
    "%VENV_PY%" -c "import sys; sys.exit(0 if sys.version_info < (3, 14) else 1)" >nul 2>&1
    if errorlevel 1 (
        echo [SKIP] ydata-profiling requires Python below 3.14; built-in HTML EDA report will be used instead.
        echo [%DATE% %TIME%] [SKIP] ydata-profiling unsupported on Python 3.14+>>"%LOG_FILE%"
    ) else (
        call :ensure_pkg ydata_profiling "ydata-profiling" "ydata-profiling>=4.6"
        if "%PKG_FAILED%"=="1" goto :finish_err
    )
)

REM --- Step 6: Ensure local lightphishai package is editable-installed ---
echo.
echo [INFO] Checking local lightphishai package...
"%VENV_PY%" -c "import importlib.util, pathlib, sys; spec = importlib.util.find_spec('lightphishai'); expected = (pathlib.Path(r'%~dp0src') / 'lightphishai' / '__init__.py').resolve(); ok = spec is not None and spec.origin is not None and pathlib.Path(spec.origin).resolve() == expected; sys.exit(0 if ok else 1)" >nul 2>&1
if errorlevel 1 (
    call :ensure_pkg setuptools "setuptools" "setuptools>=68"
    if "%PKG_FAILED%"=="1" goto :finish_err
    echo [INFO] Installing LightPhishAI in editable mode...
    "%VENV_PY%" -m pip install -e . --no-build-isolation --no-deps
    if errorlevel 1 (
        echo [WARN] Editable install without build isolation failed; retrying...
        "%VENV_PY%" -m pip install -e . --no-deps
        if errorlevel 1 (
            echo [ERROR] Failed to install local lightphishai package.
            echo [%DATE% %TIME%] [ERROR] editable install failed>>"%LOG_FILE%"
            goto :finish_err
        )
    )
    echo [OK] LightPhishAI installed in editable mode.
    echo [%DATE% %TIME%] [OK] editable install completed>>"%LOG_FILE%"
) else (
    echo [SKIP] Local lightphishai package is already installed from src\.
    echo [%DATE% %TIME%] [SKIP] editable package already linked>>"%LOG_FILE%"
)

echo.
echo ============================================================
echo   [SUCCESS] Setup complete! Run run.bat to start the demo.
echo ============================================================
echo [%DATE% %TIME%] [SUCCESS] install.bat completed>>"%LOG_FILE%"
goto :finish_ok

:show_help
echo Usage: install.bat [--all] [--onnx] [--explain] [--eda] [--no-pause]
echo.
echo Installs only missing LightPhishAI dependencies into .venv.
echo   --all       Install all optional extras (onnx, explain, eda)
echo   --onnx      Install ONNX export and verification packages
echo   --explain   Install SHAP/LIME explainability packages
echo   --eda       Install EDA report packages (ydata-profiling skipped on Python 3.14+)
echo   --no-pause  Exit without waiting for a keypress
goto :finish_ok

:show_help_err
echo Usage: install.bat [--all] [--onnx] [--explain] [--eda] [--no-pause]
goto :finish_err

:probe_python
if defined SYS_PY exit /b 0
set "CAND=%~1"
set "CAND_ARG=%~2"
if defined CAND_ARG (
    "%CAND%" %CAND_ARG% -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
) else (
    "%CAND%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
)
if not errorlevel 1 (
    set "SYS_PY=%CAND%"
    set "SYS_PY_ARG=%CAND_ARG%"
)
exit /b 0

:ensure_pkg
set "MOD_NAME=%~1"
set "DISPLAY_NAME=%~2"
set "PIP_SPEC=%~3"
"%VENV_PY%" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(sys.argv[1]) else 1)" "%MOD_NAME%" >nul 2>&1
if not errorlevel 1 (
    echo [SKIP] %DISPLAY_NAME% already installed - %MOD_NAME% found.
    echo [%DATE% %TIME%] [SKIP] %DISPLAY_NAME%>>"%LOG_FILE%"
    exit /b 0
)
echo [INFO] Installing missing package: %DISPLAY_NAME% ...
"%VENV_PY%" -m pip install "%PIP_SPEC%"
if errorlevel 1 (
    echo [ERROR] Failed to install %DISPLAY_NAME%. Check your internet connection or Python compatibility.
    echo [%DATE% %TIME%] [ERROR] failed to install %DISPLAY_NAME%>>"%LOG_FILE%"
    set "PKG_FAILED=1"
    exit /b 1
)
echo [OK] Installed %DISPLAY_NAME%.
echo [%DATE% %TIME%] [OK] installed %DISPLAY_NAME%>>"%LOG_FILE%"
exit /b 0

:finish_ok
if "%NO_PAUSE%"=="0" pause
exit /b 0

:finish_err
echo.
echo [FAILED] Installation did not complete. See the error message above.
if "%NO_PAUSE%"=="0" pause
exit /b 1
