# Troubleshooting

| Symptom / Error | Likely Cause | Solution |
| --- | --- | --- |
| `python.exe failed to run` / WindowsApps stub | Microsoft Store alias shadows Python on PATH | Install Python 3.9+ from python.org with **Add python.exe to PATH** enabled, then run `install.bat`. |
| `FileNotFoundError` for `data/toy_data.csv` or images | Working directory or moved dataset | Run via `run.bat` (auto-`cd`s to repo root) or pass `--csv path\to\file.csv`. |
| `RuntimeWarning: Image not found ... using black placeholder` | CSV `image_path` does not exist locally | Ensure image files exist at the CSV path, relative to repo root, or under `<csv_dir>/images/`. |
| `ModuleNotFoundError: No module named 'lightphishai'` | Package not installed editable and `src/` not on `PYTHONPATH` | Run `install.bat`, `pip install -e . --no-build-isolation --no-deps`, or set `PYTHONPATH=src`. |
| `OnnxExporterError: Module onnx is not installed!` | Optional ONNX extra not installed | Run `install.bat --onnx` or `pip install -e ".[onnx]"`. |
| `ImportError: Explainability requires 'shap', 'lime', and 'openpyxl'` | Optional explainability extra not installed | Run `install.bat --explain` or `pip install -e ".[explain]"`. |
| `ydata-profiling` fails to install on Python 3.14+ (`Requires-Python <3.14`) | `ydata-profiling` (`<=4.18.4`) does not yet support Python 3.14 | Expected on Python 3.14+. `pyproject.toml` marks it `python_version < '3.14'`, `install.bat --eda` skips it automatically, and `run.bat eda` generates `EDA_Report.md` with separate PNG charts by default (plus optional `--html`). On Python 3.9–3.13, `install.bat --eda` installs `ydata-profiling` for interactive `--html` profiling. |
| `RuntimeWarning: Checkpoint does not contain a saved metadata 'scaler'` | Loading legacy `artifacts/models/model.pt` | Retrain with `run.bat train` (or pass a fitted `MinMaxScaler` to `predict(..., scaler=...)`). |
| `The system cannot find the batch label specified` | `.bat` file saved with Unix LF (`\n`) endings | Convert `.bat` files to Windows CRLF (`\r\n`). |
| `RuntimeWarning: ... found in sys.modules after import of package` | Eager imports in a subpackage `__init__.py` | Fixed in `0.2.0` via lazy `__getattr__` exports; ensure local edits keep subpackage imports lazy. |
| Stale red squiggles in VS Code / Antigravity Problems panel | Cached language server state after file moves/config changes | Run **Pyrefly: Restart Client** from the Command Palette and close tabs for deleted files. |
| `UnicodeEncodeError` on Windows console | Non-UTF-8 `cp1252` code page | Use `run.bat` (sets `PYTHONUTF8=1`) or set `PYTHONUTF8=1` in your shell. |
| `Windows fatal exception: code 0xc000001d` in `torch/nn/modules/rnn.py` (`bf16` CPU) | Host Windows CPU lacks instruction support used by PyTorch's native `bfloat16` GRU kernel | Use `float32` (default) or `float16` on Windows CPU. `scripts/check_numerics.py` isolates `bf16` CPU GRU probing in a subprocess and skips gracefully on `0xc000001d`. |
| `pip` install fails behind proxy/offline | No internet connectivity | Install wheels offline via `pip install --no-index --find-links=<wheel_dir> -r requirements.txt`. |
