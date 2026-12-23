# Security

## Implemented Safeguards

- **Safe checkpoint loading:** Every `torch.load()` call passes `weights_only=True` (`infer.py`, `export_onnx.py`, `explain_shap_lime.py`, `test_smoke.py`).
- **No hardcoded secrets or credentials:** The repository contains no API keys, passwords, tokens, `eval()`, `exec()`, `pickle`, or unsafe shell invocations.
- **No network calls at runtime:** Training, inference, and benchmarking run completely offline.
- **Safe cleanup and uninstall:** `clean.bat` and `uninstall.bat` target only generated directories (`build/`, `dist/`, `*.egg-info/`, `__pycache__/`, `.venv/`, optional `logs/`) and never delete `src/`, `data/`, `artifacts/`, `backups/`, or `docs/`.
- **Least privilege:** None of the scripts require administrator privileges.
- **`.gitignore` protections:** `.env`, `logs/`, `backups/`, and `*.log` are excluded from version control; `.env.example` contains only non-sensitive runtime variables.

## Trust Boundaries & Caveats

- **Untrusted CSVs / `image_path`:** `resolve_image_path()` allows absolute paths and paths relative to the repo root to support local research datasets. Do not feed untrusted user-supplied CSV files into a multi-tenant service without restricting `image_path` to a sandboxed directory.
- **Untrusted model files:** Only load `.pt` and `.onnx` files from trusted sources even when `weights_only=True` is set.
- **Vulnerability scanning:** `pip-audit` is not pre-installed in this environment; install it (`pip install pip-audit`) and run `check.bat` periodically to check installed wheels for known CVEs.
- **Synthetic dataset:** Do not deploy a model trained solely on `data/toy_data.csv` for real-world phishing protection.

## Reporting a Security Issue

If you discover a vulnerability in this repository:
1. Avoid opening a public issue containing exploit details or sensitive data.
2. Report privately to the repository maintainer with steps to reproduce, affected file/version, and suggested mitigation.
