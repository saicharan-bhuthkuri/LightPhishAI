@echo off
setlocal EnableExtensions

cd /d "%~dp0"

set "NO_PAUSE=0"
set "SHOW_HELP=0"
set "MODE="
set "EXTRA_ARGS="

:parse_args
if "%~1"=="" goto :args_done
if /I "%~1"=="--no-pause" (
    set "NO_PAUSE=1"
    shift
    goto :parse_args
)
if not defined MODE (
    if /I "%~1"=="help" (
        set "SHOW_HELP=1"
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
    set "MODE=%~1"
    shift
    goto :parse_args
)
if defined EXTRA_ARGS (
    set "EXTRA_ARGS=%EXTRA_ARGS% "%~1""
) else (
    set "EXTRA_ARGS="%~1""
)
shift
goto :parse_args

:args_done
if "%SHOW_HELP%"=="1" goto :show_help
if not defined MODE set "MODE=demo"

if not exist "%~dp0logs" mkdir "%~dp0logs" >nul 2>&1
set "LOG_FILE=%~dp0logs\run.log"
echo ==== [%DATE% %TIME%] run.bat mode=%MODE% ====>>"%LOG_FILE%"

echo ============================================================
echo   LightPhishAI - Runner (mode: %MODE%)
echo ============================================================
echo.

REM --- Step 1: Resolve Python environment ---
set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "PY_EXE="
set "PY_ARG="

if exist "%VENV_PY%" (
    set "PY_EXE=%VENV_PY%"
    echo [OK] Using virtual environment: .venv
) else (
    echo [INFO] Virtual environment .venv not found. Checking system Python...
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
    if not defined PY_EXE (
        echo [ERROR] No Python 3.9+ environment found.
        echo [INFO] Please run install.bat first.
        echo [%DATE% %TIME%] [ERROR] Python 3.9+ not found>>"%LOG_FILE%"
        goto :finish_err
    )
)
if not exist "%VENV_PY%" (
    if defined PY_ARG (
        echo [WARN] Running with system Python: %PY_EXE% %PY_ARG%
    ) else (
        echo [WARN] Running with system Python: %PY_EXE%
    )
)

REM --- Step 2: Check core packages before launching ---
call :run_py -c "import importlib.util, sys; missing=[m for m in ('torch','numpy','pandas','PIL','sklearn') if importlib.util.find_spec(m) is None]; print(', '.join(missing)) if missing else None; sys.exit(1 if missing else 0)" > "%TEMP%\lp_missing_deps.txt" 2>&1
if errorlevel 1 (
    echo [ERROR] Missing required core packages:
    type "%TEMP%\lp_missing_deps.txt"
    echo [%DATE% %TIME%] [ERROR] Missing core packages>>"%LOG_FILE%"
    del /q "%TEMP%\lp_missing_deps.txt" >nul 2>&1
    echo [INFO] Run install.bat to install missing dependencies automatically.
    goto :finish_err
)
del /q "%TEMP%\lp_missing_deps.txt" >nul 2>&1

REM --- Step 3: Configure runtime environment ---
set "PYTHONUTF8=1"
set "PYTHONPATH=%~dp0src"

REM --- Step 4: Dispatch requested mode ---
if /I "%MODE%"=="demo" (
    if not exist "%~dp0data\toy_data.csv" (
        echo [ERROR] Missing dataset file: data\toy_data.csv
        goto :finish_err
    )
    echo [INFO] Running LightPhishAI demo...
    call :run_py "scripts\run_demo.py"
    goto :check_exit
)

if /I "%MODE%"=="test" (
    echo [INFO] Running smoke test suite...
    call :run_py -m unittest discover -s tests -v
    goto :check_exit
)

if /I "%MODE%"=="train" (
    echo [INFO] Running training pipeline...
    call :run_py -m lightphishai.training.train %EXTRA_ARGS%
    goto :check_exit
)

if /I "%MODE%"=="benchmark" (
    echo [INFO] Running benchmark...
    call :run_py -m lightphishai.inference.benchmark %EXTRA_ARGS%
    goto :check_exit
)

if /I "%MODE%"=="export" (
    echo [INFO] Exporting model to ONNX...
    call :run_py -m lightphishai.export.export_onnx %EXTRA_ARGS%
    goto :check_exit
)

if /I "%MODE%"=="verify" (
    echo [INFO] Verifying ONNX model...
    call :run_py -m lightphishai.export.verify %EXTRA_ARGS%
    goto :check_exit
)

if /I "%MODE%"=="eda" (
    echo [INFO] Generating EDA report...
    call :run_py -m lightphishai.analysis.eda_report %EXTRA_ARGS%
    goto :check_exit
)

if /I "%MODE%"=="explain" (
    echo [INFO] Running SHAP/LIME explainability...
    call :run_py -m lightphishai.analysis.explain_shap_lime %EXTRA_ARGS%
    goto :check_exit
)

echo [ERROR] Unknown mode: %MODE%
echo [INFO] Run "run.bat help" to see available modes.
echo [%DATE% %TIME%] [ERROR] Unknown mode %MODE%>>"%LOG_FILE%"
goto :finish_err

:show_help
echo Usage: run.bat [mode] [options] [--no-pause]
echo.
echo Configures environment and runs demo, test, train, benchmark, export, verify, eda, or explain modes.
echo.
echo Modes:
echo   demo        Run quickstart demo (default; trains 2 epochs on data\toy_data.csv)
echo   test        Run unit and smoke tests (tests\test_smoke.py)
echo   train       Run training CLI (lightphishai.training.train)
echo   benchmark   Run size and latency benchmark (lightphishai.inference.benchmark)
echo   export      Export PyTorch checkpoint to ONNX (lightphishai.export.export_onnx)
echo   verify      Verify ONNX model (lightphishai.export.verify)
echo   eda         Generate EDA report (lightphishai.analysis.eda_report)
echo   explain     Run SHAP/LIME explainability (lightphishai.analysis.explain_shap_lime)
echo   help        Show this message
echo.
echo Examples:
echo   run.bat
echo   run.bat test
echo   run.bat train --csv data\toy_data.csv --epochs 5 --save artifacts\models\model.pt
echo   run.bat benchmark --ckpt artifacts\models\lightphishai_demo.pt --runs 20 --warmup 5
goto :finish_ok

:check_exit
if errorlevel 1 (
    echo.
    echo [ERROR] Mode "%MODE%" exited with a non-zero error code.
    echo [%DATE% %TIME%] [ERROR] mode=%MODE% failed>>"%LOG_FILE%"
    goto :finish_err
)
echo.
echo [SUCCESS] Mode "%MODE%" completed successfully.
echo [%DATE% %TIME%] [SUCCESS] mode=%MODE% completed>>"%LOG_FILE%"
goto :finish_ok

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
