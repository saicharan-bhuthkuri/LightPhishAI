@echo off
setlocal EnableExtensions

for %%I in ("%~dp0..\..") do set "ROOT_DIR=%%~fI"

if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"

set "NO_PAUSE=0"
set "SHOW_HELP=0"
set "DRY_RUN=0"
set "CLEAN_LOGS=0"
set "HAS_ERR=0"

:parse_args
if "%~1"=="" goto :args_done
if /I "%~1"=="--dry-run" (
    set "DRY_RUN=1"
    shift
    goto :parse_args
)
if /I "%~1"=="--logs" (
    set "CLEAN_LOGS=1"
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

echo ============================================================
echo   LightPhishAI - Safe Cleanup
echo ============================================================
if "%DRY_RUN%"=="1" echo [INFO] DRY RUN - no files will be deleted.
echo [INFO] Preserves: src\, data\, artifacts\, backups\, docs\, .venv\
echo.

call :remove_dir "%ROOT_DIR%\__pycache__"
call :remove_dir "%ROOT_DIR%\build"
call :remove_dir "%ROOT_DIR%\dist"
call :remove_dir "%ROOT_DIR%\.pytest_cache"

for /d %%D in ("%ROOT_DIR%\*.egg-info" "%ROOT_DIR%\src\*.egg-info") do (
    if exist "%%~fD" call :remove_dir "%%~fD"
)

for /d /r "%ROOT_DIR%\src" %%D in (__pycache__) do (
    if exist "%%~fD" call :remove_dir "%%~fD"
)
for /d /r "%ROOT_DIR%\scripts" %%D in (__pycache__) do (
    if exist "%%~fD" call :remove_dir "%%~fD"
)
for /d /r "%ROOT_DIR%\tests" %%D in (__pycache__) do (
    if exist "%%~fD" call :remove_dir "%%~fD"
)

if "%CLEAN_LOGS%"=="1" (
    call :remove_dir "%ROOT_DIR%\logs"
) else (
    if "%DRY_RUN%"=="0" (
        if not exist "%ROOT_DIR%\logs" mkdir "%ROOT_DIR%\logs" >nul 2>&1
        echo [%DATE% %TIME%] [SUCCESS] clean.bat completed>>"%ROOT_DIR%\logs\clean.log"
    )
)

echo.
echo [SUCCESS] Cleanup complete.
goto :finish_ok

:show_help
echo Usage: clean.bat [--dry-run] [--logs] [--no-pause]
echo.
echo Safely removes caches and temporary build outputs (build\, dist\, *.egg-info\, __pycache__\).
echo Never deletes src\, data\, artifacts\, backups\, docs\, or .venv\.
echo   --dry-run   Show what would be deleted without removing anything
echo   --logs      Also remove the logs\ directory
echo   --no-pause  Exit without waiting for a keypress
goto :finish_ok

:show_help_err
echo Usage: clean.bat [--dry-run] [--logs] [--no-pause]
goto :finish_err

:remove_dir
set "TARGET=%~1"
if not exist "%TARGET%" exit /b 0
if "%DRY_RUN%"=="1" (
    echo [DRY-RUN] Would remove: %TARGET%
    exit /b 0
)
rmdir /s /q "%TARGET%"
if errorlevel 1 (
    echo [WARN] Could not fully remove: %TARGET%
    exit /b 0
)
echo [REMOVED] %TARGET%
exit /b 0

:finish_ok
if "%NO_PAUSE%"=="0" pause
exit /b 0

:finish_err
if "%NO_PAUSE%"=="0" pause
exit /b 1
