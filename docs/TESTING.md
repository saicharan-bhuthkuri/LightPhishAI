# Testing & Validation

## Automated Smoke Suite (`tests/test_smoke.py`)

Uses Python's built-in `unittest` (no extra test runner required):
- `test_tokenizer_fit_encode_pad_and_truncate`
- `test_scaler_round_trip` (including `to_dict()` / `from_dict()` and single-sample transform)
- `test_text_encoder_masks_padding` (verifies all-pad input returns zeros and outputs stay finite)
- `test_model_forward_shapes_and_attention_weights` (verifies shapes and attention sum = `1.0`)
- `test_dataset_loads_real_images_without_warning` (verifies non-black images and zero warnings)
- `test_train_infer_and_benchmark_round_trip` (1-epoch train → checkpoint keys → `load_model` → `predict` → `benchmark_model`)

## Commands

```bat
run.bat test --no-pause                           :: Run unittest suite
scripts\maintenance\check.bat --no-pause          :: Check files, Python, versions & pip check
scripts\maintenance\build.bat --clean --no-pause  :: Compile bytecode & build wheel into dist\
pyrefly check --min-severity info                 :: Static type check (requires Pyrefly CLI)
```

## Latest Verified Results (2026-12-23, Python 3.14.3 / Windows)

| Check | Result |
| --- | --- |
| `pyrefly check --min-severity info` | `INFO 0 errors` (0 warnings) |
| `run.bat test --no-pause` | `Ran 6 tests` — **OK**, zero warnings |
| `run.bat --no-pause` (demo) | Epoch 2 `val_loss=0.6377 val_acc=1.000 val_f1=1.000 val_auc=1.000`, saved `artifacts\models\lightphishai_demo.pt` |
| `run.bat benchmark --runs 2 --warmup 1 --no-pause` | `365,764` params, `1.417 MB`, clean output (no `runpy` warning) |
| `check.bat --no-pause` (from `%TEMP%`) | Exit `0`, all required files & core deps OK, `pip check`: no broken requirements |
| `build.bat --clean --no-pause` | Exit `0`, built `dist\lightphishai-0.2.0-py3-none-any.whl` (`24,597` bytes) |
| `update.bat --check --no-pause` | Exit `0` (check-only mode) |
| `backup.bat --no-pause` | Exit `0`, archived `120` files (`4182.7 KB`) |
| `uninstall.bat --dry-run --no-pause` | Exit `0`, previewed generated targets only |
| `clean.bat --no-pause` | Exit `0`, removed `build/`, `dist/`, `*.egg-info/`, `__pycache__/` |
| `install.bat --help --no-pause` / `--bogus --no-pause` | Exit `0` / error exit `1` |
| `run.bat badmode --no-pause` | Error exit `1` |

## Known Untested Paths in This Environment

- Fresh online `install.bat` downloads into a brand-new `.venv` (sandbox has no network access).
- End-to-end execution of `export_onnx.py`, `verify.py`, `explain_shap_lime.py`, and `ydata_profiling` HTML generation (optional packages are not installed locally).
- `pip-audit` vulnerability scanning (not installed locally).
