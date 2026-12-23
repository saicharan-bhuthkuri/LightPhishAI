# Changelog

All notable project changes follow a [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) style structure. For granular engineering entries and test logs, see [log.md](log.md).

## [0.3.0] - 2026-12-23

### Added
- `DSConvBlock` (depthwise-separable convolution with residual skips) and `SEBlock` (Squeeze-and-Excitation channel attention) in `src/lightphishai/models/encoders.py`.
- Masked Conv1d (`kernel=3`) residual n-gram stem and masked mean+max pooling in `TextEncoderTiny`.
- Residual `LayerNorm` + `GELU` blocks in `MetadataEncoderMLP` and `ClassifierHead`.
- `LayerNorm` projection balancing, temperature scaling (`fusion_temp=1.5`), and training-time modality dropout (`modality_dropout=0.2`) in `AttentionFusion`.
- `ARCH_VERSION = "v2"` and `model_config` persistence in checkpoints and ONNX `.meta.json`.
- `AdamW`, `CosineAnnealingLR`, gradient clipping (`max_norm=1.0`), optional `--label_smoothing`, attention-entropy regularization (`--entropy_lambda=0.05`), and `val_entropy` (`val_H`) logging in `training/train.py`.
- Optional `clip_range` in `MinMaxScaler.transform()` (`(-1.0, 2.0)` default in inference) and `predict_batch()` in `inference/infer.py`.
- Per-module parameter breakdown, `weights_mb`, and `p50_ms` in `inference/benchmark.py`.
- Reproducible paper experiment suite (`paper/run_experiments.py`, `paper/experiment_results.json`) and 22-reference rewritten IEEE paper (`paper/main.typ`, `paper/main.pdf`).

### Changed
- Replaced `BatchNorm2d` with `GroupNorm(8, C)` in `ImageEncoderLite` after 3-seed ablations exposed tiny-batch running-stat failure (`img_only` loss `1.1463` → `0.0562`, acc `0.528` → `1.000`).
- Reduced total parameters by 32.7% (`365,764` → `246,308`), image encoder by 73.6% (`258,048` → `68,128`), and checkpoint size to `0.971 MB` (`0.940 MB` fp32 weights).
- Updated `tests/test_smoke.py` to 7 unit/integration tests covering compact parameter budget, modality dropout determinism, scaler clipping, and `predict_batch()` parity.
- Regenerated `artifacts/models/lightphishai_demo.pt` (`v2`, Epoch 2 `val_loss=0.2981`, `val_acc=1.000`, `val_H=1.085`).

### Fixed
- `v0.2.0` attention collapse onto synthetic screenshots (`w_img = 0.9999`, `H < 0.001` nats) → balanced attention (`w = [0.323, 0.368, 0.309]`, `H = 1.038 ± 0.038` nats).
- Removed 3 unnecessary `float()` casts in `models/network.py`.

## [0.2.0] - 2026-12-23

### Added
- Standard `src/` package layout (`data`, `models`, `training`, `inference`, `export`, `analysis`, `utils`), `scripts/`, `artifacts/`, `docs/`, and `tests/`.
- Windows automation suite (`install.bat`, `run.bat`, `build.bat`, `clean.bat`, `update.bat`, `check.bat`, `backup.bat`, `uninstall.bat`) with CRLF line endings and execution logs under `logs/`.
- Maintenance helper CLI (`scripts/env_tools.py`) for dependency auditing, safe minor/patch updates, and timestamped zip backups.
- Packaging and tooling files: `requirements.txt`, `pyproject.toml` (with `onnx`, `explain`, `eda` extras and Pyright/Pyrefly configs), `pyrightconfig.json`, `.gitignore`, `.env.example`.
- Smoke and integration test suite (`tests/test_smoke.py`).
- Model size and CPU latency benchmark (`src/lightphishai/inference/benchmark.py`) returning a typed `BenchmarkStats` dataclass.
- Companion `.meta.json` export alongside ONNX models (`export_onnx.py`) and finiteness/weight-sum validation (`verify.py`).
- Full project documentation suite (`INSTALLATION.md`, `USAGE.md`, `ARCHITECTURE.md`, `API.md`, `CONFIGURATION.md`, `DEPENDENCIES.md`, `TESTING.md`, `DEPLOYMENT.md`, `SECURITY.md`, `TROUBLESHOOTING.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `log.md`, `FAQ.md`, `ROADMAP.md`).

### Changed
- `train.py`: switched to stratified train/val split before fitting tokenizer/scaler, added `EvalMetrics` dataclass, precision/recall/F1/ROC-AUC logging, best-checkpoint saving, `--patience` early stopping, reproducible seeding, and ASCII-safe log tags.
- `dataset.py`: added serializable `MinMaxScaler.to_dict()` / `from_dict()`, `resolve_image_path()`, missing-image `RuntimeWarning`, NaN/column checks, and covariant `Mapping` typing on `from_dict()`.
- `encoders.py`: applied masked mean-pooling in `TextEncoderTiny` so `<pad>` tokens are excluded.
- `infer.py`: fixed package imports, attached typed `meta_scaler`/`meta_cols` on `LightPhishAI`, and applied scaling automatically in `predict()`.
- `explain_shap_lime.py`: switched to checkpoint `MinMaxScaler` and conditioned attributions on the selected sample's real URL and screenshot instead of all-zero dummy tensors.
- `data/toy_data.csv`: updated 60 image paths from `/mnt/data/LightPhishAI/...` to repo-relative `data/images/img_X.png`.
- Converted `lightphishai/__init__.py` and subpackage `__init__.py` files (`training`, `inference`, `export`, `analysis`) to lazy `__getattr__` exports.

### Fixed
- Hardcoded author paths (`C:/Users/avula/...`) across `dataset.py`, `train.py`, `verify.py`, `explain_shap_lime.py`, and `eda_report.py`.
- Import-time execution of 30-epoch training and blocking `plt.show()` inside `dataset.py`.
- `torch.tensor(img, dtype=torch.float32)` PyTorch copy warning in `dataset.py`.
- All Pyrefly / Pyright diagnostics (`bad-override-param-name`, `bad-argument-type`, `unnecessary-type-conversion`, undeclared attributes, optional imports, and `Optional[float]` comparison).
- Deprecated `pandas_profiling` import and invalid space-containing module name (`eda report.py` → `eda_report.py`).
- `cmd.exe` LF label-seek bug and `--help --no-pause` / `%PY_EXE%` expansion issues in `.bat` scripts.
- `runpy` `RuntimeWarning` when launching subpackage CLIs via `python -m`.

### Removed
- Old flat `lightphishai/` directory and root `main_demo.py` (reorganized into `src/lightphishai/` and `scripts/run_demo.py`).
- `lightphishai/eda report.py` (replaced by `src/lightphishai/analysis/eda_report.py`).
- Unused duplicate `URLEncoder`, `ImageEncoder`, `MetadataEncoder`, `PhishNet`, and `collate_fn` from `dataset.py`.
- Unused imports and redundant `int()`/`str()` conversions across source modules.

### Security
- Enforced `weights_only=True` on every `torch.load()` call.
- Added `.env.example` (no credentials) and updated `.gitignore` to exclude `.env`, `logs/`, `backups/`, and `*.log`.
- Scoped `clean.bat` and `uninstall.bat` strictly to generated caches/environments (never touching `src/`, `data/`, `artifacts/`, or `backups/`).

## [0.1.0] - Initial Reference Implementation

### Added
- Original `LightPhishAI` multimodal reference implementation (URL BiGRU surrogate, lightweight CNN, metadata MLP, attention fusion, training/inference/ONNX scripts, `data/toy_data.csv`, pre-generated EDA reports, and saved `.pt`/`.onnx` artifacts).
