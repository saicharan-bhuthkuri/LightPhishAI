# Installation

## Prerequisites

- **OS:** Windows 10/11 (batch scripts) or macOS/Linux (manual setup)
- **Python:** 3.9 or newer (tested on Python `3.14.3`)
- **Disk space:** ~1–2 GB recommended (PyTorch CPU wheels + `.venv`)
- **Network:** Required on first install only; training and inference run fully offline once installed.
- **Privileges:** No administrator rights required.

Install Python on Windows from https://www.python.org/downloads/windows/ and enable **Add python.exe to PATH**.

## Option A — Automated Windows Setup (`install.bat`)

Run from Explorer or any terminal (works from any working directory):

```bat
install.bat                 :: Core dependencies + editable install into .venv
install.bat --onnx          :: Add ONNX export & verification packages
install.bat --explain       :: Add SHAP & LIME explainability packages
install.bat --eda           :: Add EDA report packages (includes ydata-profiling)
install.bat --all           :: Add all optional extras
install.bat --no-pause      :: Non-interactive exit (for scripts/CI)
```

What `install.bat` does:
1. Validates `pyproject.toml` exists.
2. Finds a real Python 3.9+ interpreter (`py -3`, `python`, `python3`, `%LOCALAPPDATA%\Python\pythoncore-3.*`, `%LOCALAPPDATA%\Programs\Python\Python3*`).
3. Creates `.venv` only if missing and bootstraps `pip` if absent.
4. Checks each package with `importlib.util.find_spec` and installs only missing ones.
5. Installs `lightphishai` in editable mode from `src/` if not already linked there.
6. Writes execution logs to `logs\install.log`.

## Option B — Manual Setup (All Platforms)

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

To install using `requirements.txt` instead of PEP 517 metadata:

```bash
pip install -r requirements.txt
pip install -e . --no-build-isolation --no-deps
```

Optional extras:

```bash
pip install -e ".[onnx]"
pip install -e ".[explain]"
pip install -e ".[eda]"
```

## Verify the Installation

```bat
scripts\maintenance\check.bat
run.bat test
```

See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) if Python or any package fails to install.
