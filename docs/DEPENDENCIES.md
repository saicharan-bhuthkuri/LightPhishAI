# Dependencies

Runtime requirement: **Python >= 3.9** (tested on **Python 3.14.3**, Windows 11/10).

## Core Dependencies (`requirements.txt` / `[project].dependencies`)

| Package | Constraint | Audited Local Version | Purpose |
| --- | --- | --- | --- |
| `torch` | `>=2.0` | `2.9.1` (`+cpu`) | Neural network layers, training, checkpointing, ONNX export |
| `numpy` | `>=1.24` | `2.4.3` | Array operations, scaling, latency statistics |
| `pandas` | `>=2.0` | `3.0.1` | CSV dataset loading and EDA summary statistics |
| `pillow` | `>=10.0` | `12.1.1` | RGB screenshot loading and resizing (`224x224`) |
| `scikit-learn` | `>=1.3` | `1.8.0` | Stratified split and evaluation metrics (`accuracy`, `precision`, `recall`, `f1`, `roc_auc`) |

## Optional Extras (`pyproject.toml`)

| Extra | Package | Constraint | Audited Local Version | Used By |
| --- | --- | --- | --- | --- |
| `onnx` | `onnx` | `>=1.15` | not installed | `export_onnx.py`, `verify.py` |
| `onnx` | `onnxruntime` | `>=1.17` | not installed | `verify.py` |
| `explain` | `shap` | `>=0.45` | not installed | `explain_shap_lime.py` |
| `explain` | `lime` | `>=0.2` | not installed | `explain_shap_lime.py` |
| `explain`, `eda` | `matplotlib` | `>=3.7` | `3.10.8` | `explain_shap_lime.py`, `eda_report.py` |
| `explain`, `eda` | `openpyxl` | `>=3.1` | `3.1.5` | Excel output in `explain_shap_lime.py`, `eda_report.py` |
| `eda` | `seaborn` | `>=0.13` | `0.13.2` | Missing-values heatmap in `eda_report.py` |
| `eda` | `ydata-profiling` | `>=4.6` | not installed | Optional interactive HTML report in `eda_report.py` |

## Build & Maintenance Tooling

| Package | Audited Local Version | Notes |
| --- | --- | --- |
| `setuptools` | `80.9.0` | PEP 517 build backend (`setuptools.build_meta`) |
| `pip` | `26.0.1` | Package installer and `pip wheel` fallback in `build.bat` |
| `build` | not installed | Optional; `build.bat` falls back to `pip wheel --no-deps --no-build-isolation` |
| `pip-audit` | not installed | Optional; `check.bat` runs vulnerability scan when installed |

## Compatibility & Upgrade Policy

- Deprecated `pandas_profiling` was replaced with `ydata-profiling`.
- `update.bat` checks outdated packages by default (`--check`); `--apply` restricts upgrades to the **current major version** (`>=current,<major+1`) and runs `pip check` afterward.
- Run `check.bat` after any upgrade to verify versions, dependency consistency, and (when `pip-audit` is installed) known vulnerabilities.
