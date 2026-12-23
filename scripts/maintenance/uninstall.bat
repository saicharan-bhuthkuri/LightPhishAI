@echo off
setlocal EnableExtensions

for %%I in ("%~dp0..\..") do set "ROOT_DIR=%%~fI"

if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"
cd /d "%ROOT_DIR%"

set "NO_PAUSE=0"
set "SHOW_HELP=0"
set "DRY_RUN=0"
set "CONFIRMED=0"
set "REMOVE_LOGS=0"
set "HAS_ERR=0"

:parse_args
if "%~1"=="" goto :args_done
if /I "%~1"=="--dry-run" (
    set "DRY_RUN=1"
    shift
    goto :parse_args
)
if /I "%~1"=="--yes" (
    set "CONFIRMED=1"
    shift
    goto :parse_args
)
if /I "%~1"=="--logs" (
    set "REMOVE_LOGS=1"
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
echo   LightPhishAI - Safe Uninstall
echo ============================================================
echo [INFO] Targets: .venv\, build\, dist\, *.egg-info\, __pycache__\
if "%REMOVE_LOGS%"=="1" echo [INFO] Also targeting: logs\
echo [INFO] Preserves: src\, scripts\, tests\, data\, artifacts\, backups\, docs\
echo.

if "%DRY_RUN%"=="1" (
    echo [INFO] DRY RUN - no files will be deleted.
    goto :do_remove
)

if "%CONFIRMED%"=="0" (
    set /p "ANS=Remove generated environment and build files? [y/N]: "
    if /I not "%ANS%"=="Y" (
        echo [INFO] Uninstall cancelled by user.
        goto :finish_ok
    )
)

:do_remove
call :remove_dir "%ROOT_DIR%\.venv"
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

if "%REMOVE_LOGS%"=="1" call :remove_dir "%ROOT_DIR%\logs"

echo.
echo [SUCCESS] Uninstall complete. Source code, datasets, artifacts, and backups were preserved.
goto :finish_ok

:show_help
echo Usage: uninstall.bat [--dry-run] [--yes] [--logs] [--no-pause]
echo.
echo Safely removes .venv\, build\, dist\, *.egg-info\, and __pycache__\.
echo Never deletes src\, data\, artifacts\, backups\, or docs\.
echo   --dry-run   Preview removals without deleting anything
echo   --yes       Skip interactive confirmation prompt
echo   --logs      Also remove logs\
echo   --no-pause  Exit without waiting for a keypress
goto :finish_ok

:show_help_err
echo Usage: uninstall.bat [--dry-run] [--yes] [--logs] [--no-pause]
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
