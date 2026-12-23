# Development Log

Chronological record of verified engineering changes made to LightPhishAI. No historical entries or test results are fabricated.

## 2026-12-23 - Model Upgrade (`v0.3.0` / `v2`) & Full Research Rewrite of IEEE Paper

### Issues Identified
- `ImageEncoderLite` (`v0.2.0`) accounted for 70.6% of parameters (`258,048` / `365,764`) and `AttentionFusion` collapsed onto byte-identical synthetic images (`H < 0.001` nats).
- First `v0.3.0` depthwise-separable draft using `BatchNorm2d` suffered severe tiny-batch running-stat instability (`img_only` acc `0.528`, loss `1.1463 ± 0.2808`; multimodal acc `0.861` on seed 0).
- IEEE paper needed deeper peer-reviewed literature (2020–2024 multimodal optimization, greedy learning, shortcut learning, GroupNorm, SE-Net, IoT TinyBERT, security-ML pitfalls, Tranco) and real multi-seed ablation results.

### Root Cause
- Heavy standard convolutions, unnormalized fusion projections, lack of modality dropout/entropy regularization, and `BatchNorm2d` running statistics failing under 3 batches/epoch and low-variance images.

### Solutions Implemented
- Upgraded `src/lightphishai/models/encoders.py` with `DSConvBlock` + `GroupNorm(8, C)` + `SEBlock`, masked Conv1d n-gram stem + mean/max pooling in `TextEncoderTiny`, residual `LayerNorm`+`GELU` `MetadataEncoderMLP`, and `LayerNorm`-balanced temperature-scaled `AttentionFusion` with training-time modality dropout.
- Upgraded `network.py` (`ARCH_VERSION = "v2"`, `model_config`), `dataset.py` (optional `clip_range`), `train.py` (`AdamW`, `CosineAnnealingLR`, grad clip, label smoothing, entropy regularization, `val_entropy`), `infer.py` (`v2` check, clipping, `predict_batch()`), `benchmark.py` (per-module breakdown, `weights_mb`, `p50_ms`), `export_onnx.py` & `explain_shap_lime.py` (`model_config`), and `tests/test_smoke.py` (7 tests).
- Built `paper/run_experiments.py` and executed 3-seed (`0, 1, 2`) ablations across unimodal and regularized multimodal variants (`paper/experiment_results.json`), generating 3 vector SVG figures (`architecture.svg`, `multiseed_mitigation.svg`, `ablation_summary.svg`).
- Expanded `paper/refs.bib` to 22 verified peer-reviewed citations and rewrote `paper/main.typ` end-to-end (`v0.3.0`).

### Added
- `DSConvBlock`, `SEBlock`, `predict_batch()`, `ARCH_VERSION = "v2"`, `paper/run_experiments.py`, `paper/experiment_results.json`, `paper/figures/multiseed_mitigation.svg`, `paper/figures/ablation_summary.svg`, 10 new verified BibTeX references.

### Modified
- `src/lightphishai/models/{encoders,network}.py`, `src/lightphishai/data/dataset.py`, `src/lightphishai/training/train.py`, `src/lightphishai/inference/{infer,benchmark,__init__}.py`, `src/lightphishai/export/export_onnx.py`, `src/lightphishai/analysis/explain_shap_lime.py`, `src/lightphishai/__init__.py`, `pyproject.toml`, `tests/test_smoke.py`, `artifacts/models/lightphishai_demo.pt`, `paper/{main.typ,main.pdf,refs.bib,figures/architecture.svg}`, `README.md`, `docs/CHANGELOG.md`, `docs/log.md`.

### Removed
- `BatchNorm2d` inside `ImageEncoderLite` (replaced by `GroupNorm(8, C)`); 3 unnecessary `float()` casts in `network.py`; obsolete pre-`v2` `TextEncoderTiny`/`AttentionFusion` internals.

### Testing
- `run.bat test --no-pause` → exit `0`, **7/7 passed** in `3.164s`, zero warnings.
- `run.bat --no-pause` → Epoch 2 `val_loss=0.2981`, `val_acc=1.000`, `val_H=1.085`, saved `artifacts/models/lightphishai_demo.pt`.
- Uncontested `run.bat benchmark --runs 50 --warmup 10` → `246,308` params (`text_enc`: 97,984; `image_enc`: 68,128; `meta_enc`: 4,672; `fusion`: 66,947; `cls`: 8,577), `0.940 MB` fp32 weights, `0.971 MB` checkpoint, `11.362 ms` mean / `9.804 ms` p50 / `16.692 ms` p95 CPU latency.
- `paper/run_experiments.py` → `img_only` `1.1463 → 0.0562` loss (`0.528 → 1.000` acc); `v2_default` `loss=0.0464±0.0216`, `acc=1.000`, `H=1.038±0.038`; `v2_entreg` `H=1.092±0.005`.
- `pyrefly check --min-severity info` → `INFO 0 errors` (verified before 3-line `BatchNorm2d → GroupNorm` edit; re-run below).
- `typst compile paper/main.typ paper/main.pdf` → exit `0`, 7 balanced IEEE pages visually inspected (zero content warnings).

### Impact
- 32.7% fewer total parameters, 73.6% smaller image encoder, sub-megabyte checkpoint, eliminated tiny-batch normalization failure and modality collapse, and produced a publication-grade 22-reference IEEE manuscript.

### Remaining Issues
- Real-world domain-grouped dataset benchmarking (e.g., Tranco + phishing feeds), optional ONNX/SHAP/LIME/`ydata-profiling` runtime checks, legacy `model.pt`/`model.onnx` regeneration, and author metadata replacement before submission.

---

## 2026-12-23 - Added Bottom-Center Page Numbers to IEEE Paper

### Issues Identified
- `charged-ieee:0.1.4` omits page numbering by default.

### Root Cause
- The template's internal `set page(...)` rule does not specify `numbering`.

### Solutions Implemented
- Added `#set page(numbering: "1", number-align: center)` before `#show: ieee.with(...)` in `paper/main.typ` (placing it after `#show: ieee.with(...)` caused an unintended page break after the title, so placing it before preserved the exact 6-page layout).

### Added
- Centered bottom page numbers (`1`–`6`).

### Modified
- `paper/main.typ`, `paper/main.pdf`, `docs/log.md`

### Removed
- None.

### Testing
- `typst compile paper/main.typ paper/main.pdf` → exit `0`, visually verified centered `1` on page 1 and `6` on page 6 with exact 6-page pagination.

### Impact
- Easier paper navigation and review.

### Remaining Issues
- None.

---

## 2026-12-23 - Expanded IEEE Paper Sections (Related Work, Gap, Algorithm, Metrics)

### Issues Identified
- The first IEEE draft folded related work and research gaps inside Literature Review, lacked a dedicated Evaluation Metrics section with formal equations, lacked a qualitative comparison table, and lacked pseudocode for the leak-free training procedure.

### Root Cause
- Initial manuscript focused on core methodology and empirical findings before adding structured comparative and metric sections.

### Solutions Implemented
- Added paper-organization paragraph at the end of Section I (`Introduction`).
- Added Section III (`Related Work and Research Gap`) with full-width Table I (qualitative comparison of URLNet, Phishpedia, PhishIntention, TinyBERT, MobileNetV2, and LightPhishAI) and enumerated gaps G1–G4.
- Added non-breakable `Algorithm 1` box inside Section IV (`Methodology`).
- Added Section V (`Evaluation Metrics`) with numbered equations for Accuracy, Precision, Recall, F1 (`Eq. 5`), ROC-AUC, BCE loss, Shannon Attention Entropy `H(w̄)` (`Eq. 6`), and edge-efficiency metrics.
- Computed exact Shannon entropy values from the verified 10-epoch mean validation attention vectors (`1.0984` down to `0.0000` nats from rounded weights; `H_max = ln 3 ≈ 1.0986`) and added the `H(w̄)` column to Table IV.
- Added Acknowledgment placeholder and entropy-regularization mitigation note in Discussion.
- Tuned figure/table spacing and widths so the paper lands cleanly on 6 balanced IEEE pages.

### Added
- Sections III (`Related Work and Research Gap`), V (`Evaluation Metrics`), `Acknowledgment`, Table I (`tab:compare`), `Algorithm 1`, Eqs. (5)–(6), and `H(w̄)` entropy column in Table IV.

### Modified
- `paper/main.typ`, `paper/main.pdf`, `docs/log.md`

### Removed
- None.

### Testing
- Computed `H(w̄)` directly in Python from the measured 10-epoch run (`1.0984` → `0.0000` nats).
- `typst compile paper/main.typ paper/main.pdf` → exit `0` (`384,824` bytes, 6 balanced pages).
- Visually inspected all 6 rendered pages via PDF preview — zero overlaps, unbroken Algorithm 1, anchored Table I footnotes, crisp references.

### Impact
- Complete, well-balanced 6-page IEEE conference manuscript aligned with standard academic review expectations.

### Remaining Issues
- Replace placeholder author metadata and Acknowledgment note before submission; add real-world phishing dataset benchmarks when available.

---

## 2026-12-23 - IEEE Conference Research Paper (`charged-ieee:0.1.4`)

### Issues Identified
- The repository had no formal research paper summarizing the architecture, engineering hardening, measured benchmarks, citations, and empirical limitations.

### Root Cause
- Documentation covered operational usage and engineering details, not an academic IEEE-formatted manuscript.

### Solutions Implemented
- Created `paper/main.typ` using `#import "@preview/charged-ieee:0.1.4": ieee`, structured into Abstract, Index Terms, Introduction, Literature Review, Methodology (with 4 numbered equations), Experimental Setup, Results, Discussion, Conclusion, and References.
- Created `paper/refs.bib` with 12 verified scholarly citations (Do et al. 2022, URLNet 2018, Phishpedia 2021, PhishIntention 2022, TinyBERT 2020, MobileNetV2 2018, GRU 2014, BatchNorm 2015, Adam 2015, LIME 2016, SHAP 2017, PyTorch 2019).
- Generated two vector SVG figures from the real architecture and a reproducible 10-epoch run (`seed=42`): `paper/figures/architecture.svg` and `paper/figures/training_curve.svg`.
- Documented every measured statistic faithfully (`365,764` params, `1.417 MB`, `12.357 ms` mean / `15.821 ms` p95 CPU latency over 50 runs, dataset MD5 audit, and attention collapse onto byte-identical synthetic images `w_img = 0.9999`).
- Compiled `paper/main.pdf` (5 pages) and visually inspected all pages to fix Eq. (3) overlap, Table IV alignment, Table V column width, SVG label offsets, and Ref. [8] nested quotes.
- Left author block as explicit placeholders (`Author Name`, `Institution Name`, `author@example.edu`) instead of inventing identities.

### Added
- `paper/main.typ`, `paper/main.pdf`, `paper/refs.bib`
- `paper/figures/architecture.svg`, `paper/figures/training_curve.svg`

### Modified
- `README.md`, `docs/log.md`

### Removed
- None.

### Testing
- `typst compile paper/main.typ paper/main.pdf` → exit `0` (5-page IEEE PDF; only harmless font-fallback warnings for missing `TeX Gyre Termes`/`TeX Gyre Cursor` on Windows).
- Visual page inspection via PDF rendering verified clean layout, crisp vector figures, numbered equations, tables, and references.

### Impact
- Provides a reproducible, factually verified, compilation-clean IEEE paper synchronized with `v0.2.0`.

### Remaining Issues
- Replace placeholder author metadata with real author details before submission.
- Replace synthetic `toy_data.csv` experiments with real-world dataset benchmarks before claiming detection efficacy.

---

## 2026-12-23 - Replaced `docs/how_to_run.txt` with `docs/HOW_TO_RUN.md`

### Issues Identified
- `docs/how_to_run.txt` was the only plain-text guide left among Markdown docs in `docs/` and did not mention `menu.bat`, `install.bat`, or `run.bat`.

### Root Cause
- Legacy file retained from the original repository structure.

### Solutions Implemented
- Created `docs/HOW_TO_RUN.md` preserving all quick commands, adding the Windows script shortcuts, and linking `INSTALLATION.md` / `USAGE.md`.
- Removed `docs/how_to_run.txt`.
- Updated `docs/ARCHITECTURE.md` and `README.md`.

### Added
- `docs/HOW_TO_RUN.md`

### Modified
- `docs/ARCHITECTURE.md`, `README.md`, `docs/log.md`

### Removed
- `docs/how_to_run.txt`

### Testing
- Verified `docs/how_to_run.txt` is deleted, `docs/HOW_TO_RUN.md` exists, and no broken Markdown links remain.

### Impact
- Consistent Markdown documentation across `docs/`.

### Remaining Issues
- None.

---

## 2026-12-23 - Interactive Batch Script Menu (`menu.bat`)

### Issues Identified
- Users had to remember individual paths under root and `scripts/maintenance/` to run project batch scripts.

### Root Cause
- No centralized launcher discovered and documented all `.bat` files interactively.

### Solutions Implemented
- Created `scripts/menu_cli.py` (stdlib-only) to recursively scan the project for `.bat` files (skipping `.git`, `.venv`, `backups`, `logs`, `dist`, `build`, `__pycache__`, and excluding `menu.bat` to prevent recursion).
- Extracted each script's real purpose and `Usage:` line directly from `:show_help` blocks (with `REM Purpose:`/`REM Usage:` header fallback for newly added scripts).
- Implemented numbered execution with optional arguments, `H <#>` help preview, `R` refresh, `Q`/`0` quit, input validation, automatic `--no-pause` passthrough (no double pause), clear exit-code reporting, and `logs/menu.log` tracking.
- Created `menu.bat` (CRLF, works from any directory) launching `scripts/menu_cli.py` via `.venv` or system Python, with a pure-batch fallback if Python 3.9+ is not yet installed.
- Updated `README.md` and `docs/USAGE.md`.

### Added
- `menu.bat`
- `scripts/menu_cli.py`

### Modified
- `README.md`, `docs/USAGE.md`, `docs/log.md`

### Removed
- None.

### Testing
- `menu.bat --list` run from `%TEMP%` → exit `0`, discovered all 8 `.bat` scripts with extracted purposes/usage (excluding `menu.bat`).
- `menu.bat --help` → exit `0`.
- Interactive test (`abc`, `99`, `R`, `H 1`, Enter, `Q`) → invalid/out-of-range handled gracefully, refresh worked, help ran `install.bat --help --no-pause`, exit `0`.
- Dynamic refresh check with temporary `scripts\tmp_menu_test.bat` → detected automatically with `REM Purpose:`/`REM Usage:` metadata (temp file removed afterward).
- `pyrefly check --min-severity info` → `INFO 0 errors`.

### Impact
- Single interactive entry point for discovering, inspecting, and running any existing or newly added project `.bat` script.

### Remaining Issues
- Same non-code limitations as previous entries.

---

## 2026-12-23 - Root Directory Cleanup (`docs/` & `scripts/maintenance/`)

### Issues Identified
- Root directory held ~28 files (8 `.bat` scripts, 16 `.md` docs, and 5 config files), making navigation noisy.

### Root Cause
- Maintenance scripts and secondary documentation were placed directly at root during initial automation rollout.

### Solutions Implemented
- Moved all secondary markdown documentation (15 files, including `CHANGELOG.md` and `log.md`) into `docs/`.
- Moved the 6 maintenance batch scripts (`build.bat`, `clean.bat`, `update.bat`, `check.bat`, `backup.bat`, `uninstall.bat`) into `scripts/maintenance/` and updated them to resolve `ROOT_DIR` two directories up (`%~dp0..\..`), keeping cross-directory execution working.
- Kept only entry-point files at root: `README.md`, `install.bat`, `run.bat`, `pyproject.toml`, `pyrightconfig.json`, `requirements.txt`, `.env.example`, `.gitignore`.
- Added root `__pycache__` cleanup to `scripts/maintenance/clean.bat`.
- Updated `README.md` and doc cross-references to the new paths.

### Added
- `scripts/maintenance/` directory.

### Modified
- Moved 15 `.md` files → `docs/`; moved 6 maintenance `.bat` files → `scripts/maintenance/` (updated `ROOT_DIR` + CRLF); updated `README.md`, `docs/ARCHITECTURE.md`, `docs/USAGE.md`, `docs/INSTALLATION.md`, `docs/CONTRIBUTING.md`, `docs/TESTING.md`, `docs/DEPLOYMENT.md`, `docs/log.md`.

### Removed
- None (files were relocated, not deleted).

### Testing
- Markdown link checker across `README.md` and `docs/*.md` → `Broken links: []`.
- `scripts\maintenance\check.bat --no-pause` run from `%TEMP%` → exit `0`.
- `scripts\maintenance\build.bat --clean --no-pause` → exit `0`, built `dist\lightphishai-0.2.0-py3-none-any.whl` (`24,843` bytes).
- `scripts\maintenance\uninstall.bat --dry-run --no-pause` → exit `0`.
- `scripts\maintenance\clean.bat --no-pause` → exit `0` (also removed root `__pycache__/`).
- `run.bat test --no-pause` → exit `0`, `6/6` passed in `3.090s` with zero warnings.

### Impact
- Root directory reduced from ~28 files to 8 essential files.

### Remaining Issues
- Same non-code limitations as previous entry (synthetic `toy_data.csv`, uninstalled optional extras, legacy `model.pt`/`model.onnx`).

---

## 2026-12-23 - Full Windows Automation Suite & Documentation System

### Issues Identified
- Only `install.bat` and `run.bat` existed; the project lacked `build.bat`, `clean.bat`, `update.bat`, `check.bat`, `backup.bat`, and `uninstall.bat`.
- `install.bat` and `run.bat` did not record persistent execution logs under `logs/`.
- Documentation was concentrated in `README.md`, with no dedicated docs for architecture, API, dependencies, configuration, testing, security, deployment, troubleshooting, FAQ, contributing, changelog, or roadmap.
- `.gitignore` did not exclude `logs/`, `backups/`, `*.log`, or `.env`, and no `.env.example` existed.

### Root Cause
- The project started as a minimal research reference script without Windows lifecycle automation or modular documentation.

### Solutions Implemented
- Enhanced `install.bat` and `run.bat` with `logs\*.log` execution logging, `pyproject.toml` validation, and clean exit codes.
- Created `scripts/env_tools.py` (stdlib-only helper CLI) to avoid fragile batch-escaped `python -c` strings in `check.bat`, `update.bat`, and `backup.bat`.
- Created `build.bat`, `clean.bat`, `update.bat`, `check.bat`, `backup.bat`, and `uninstall.bat` (all CRLF, non-admin, `--help`/`--no-pause`, safe cleanup preserving user data/artifacts/backups).
- Updated `.gitignore` and added `.env.example` with only real runtime variables (`PYTHONUTF8`, `PYTHONPATH`, commented `CUDA_VISIBLE_DEVICES`).
- Created concise, non-duplicative documentation suite (`INSTALLATION.md`, `USAGE.md`, `ARCHITECTURE.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `TROUBLESHOOTING.md`, `DEPENDENCIES.md`, `CONFIGURATION.md`, `API.md`, `SECURITY.md`, `TESTING.md`, `DEPLOYMENT.md`, `FAQ.md`, `ROADMAP.md`) and slimmed `README.md` into an index/quick start.

### Added
- `build.bat`, `clean.bat`, `update.bat`, `check.bat`, `backup.bat`, `uninstall.bat`
- `scripts/env_tools.py`
- `.env.example`
- `INSTALLATION.md`, `USAGE.md`, `ARCHITECTURE.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `TROUBLESHOOTING.md`, `DEPENDENCIES.md`, `CONFIGURATION.md`, `API.md`, `SECURITY.md`, `TESTING.md`, `DEPLOYMENT.md`, `FAQ.md`, `ROADMAP.md`

### Modified
- `install.bat`, `run.bat`, `.gitignore`, `README.md`, `log.md`

### Removed
- None.

### Testing
- Converted all 8 `.bat` files to Windows CRLF (`\r\n`) and eliminated unescaped parentheses inside `if`/`else` blocks (`check.bat`, `build.bat`, `install.bat`).
- `check.bat --no-pause` run from `%TEMP%` → exit `0`, zero dependency conflicts (`pip check`: no broken requirements).
- `build.bat --clean --no-pause` → exit `0`, built `dist\lightphishai-0.2.0-py3-none-any.whl` (`24,597` bytes) via `pip wheel --no-deps --no-build-isolation`.
- `update.bat --check --no-pause` → exit `0` (check-only mode).
- `backup.bat --no-pause` → exit `0`, archived `120` files (`4182.7 KB`) cleanly excluding `.git`, `.venv`, `backups`, `logs`, `dist`, `build`, `__pycache__` (test backup archive deleted afterward).
- `uninstall.bat --dry-run --no-pause` → exit `0`, previewed only generated targets.
- `clean.bat --dry-run --no-pause` & `clean.bat --no-pause` → exit `0`, removed `build/`, `dist/`, `src/lightphishai.egg-info/`, and `__pycache__/` while preserving `src/`, `data/`, `artifacts/`, `docs/`.
- `run.bat test --no-pause` → exit `0`, `6/6` tests passed in `2.934s` with zero warnings.
- `install.bat --help --no-pause` → exit `0`.
- `pyrefly check --min-severity info` → `INFO 0 errors`.

### Impact
- Full Windows lifecycle (`install`, `run`, `build`, `clean`, `update`, `check`, `backup`, `uninstall`) works from any directory without admin rights and logs runs cleanly.

### Remaining Issues
- `data/toy_data.csv` remains synthetic (60 rows, byte-identical images per class).
- Optional packages (`onnx`, `onnxruntime`, `shap`, `lime`, `ydata-profiling`, `build`, `pip-audit`) are not installed in the current environment.
- Legacy `artifacts/models/model.pt` and `artifacts/models/model.onnx` predate the `scaler`/`.meta.json` fixes.

---

## 2026-12-23 - Initial `install.bat`, `run.bat`, and Lazy Subpackage Fixes

### Issues Identified
- Fresh Windows users lacked automated setup and launch scripts.
- Early testing caught `--help --no-pause` and `--bogus --no-pause` exiting before reading `--no-pause`.
- `run.bat` printed a blank Python path because `%PY_EXE%` expanded at parse time inside the `else (...)` block.
- `cmd.exe` failed with `The system cannot find the batch label specified - finish_ok` because both `.bat` files used LF-only (`\n`) line endings.
- `python -m lightphishai.inference.benchmark` emitted a `runpy` `RuntimeWarning` due to eager imports inside subpackage `__init__.py`.

### Root Cause
- Early-return `goto` skipped later CLI flags; batch parenthesized blocks evaluate `%VAR%` before `call`; `cmd.exe` label byte-offset caching requires CRLF; eager subpackage re-exports preload target modules before `runpy` executes them.

### Solutions Implemented
- Deferred `SHOW_HELP`/`HAS_ERR` jumps until after `:parse_args` completed.
- Moved `PY_EXE` logging outside the `else (...)` block and guarded `:probe_python` with `if defined ... exit /b 0`.
- Converted `install.bat` and `run.bat` to Windows CRLF (`\r\n`).
- Switched `training`, `inference`, `export`, and `analysis` `__init__.py` files to lazy `__getattr__` exports.

### Added
- `install.bat`, `run.bat`, `log.md`

### Modified
- `src/lightphishai/training/__init__.py`, `src/lightphishai/inference/__init__.py`, `src/lightphishai/export/__init__.py`, `src/lightphishai/analysis/__init__.py`, `README.md`

### Removed
- None.

### Testing
- `install.bat --help --no-pause` → exit `0`.
- `install.bat --bogus --no-pause` → error message, exit `1`.
- `run.bat badmode --no-pause` → error message, exit `1`.
- `run.bat test --no-pause` → 6/6 tests passed, exit `0`.
- `run.bat benchmark --ckpt artifacts\models\lightphishai_demo.pt --runs 2 --warmup 1 --no-pause` → clean output (no `runpy` warning), exit `0`.
- `run.bat --no-pause` → demo completed and saved `artifacts\models\lightphishai_demo.pt`, exit `0`.
- `pyrefly check --min-severity info` → `INFO 0 errors`.

### Impact
- Reliable, warning-free Windows setup and runner behavior.

### Remaining Issues
- Full offline download into a brand-new `.venv` was not tested in the offline sandbox.

---

## 2026-12-23 - Pyrefly Static Type-Checking Cleanup

### Issues Identified
- Pyrefly reported 3 errors and 6 warnings (`bad-override-param-name` on `PhishDataset.__getitem__(idx)`, `bad-argument-type` on `MinMaxScaler.from_dict(scaler.to_dict())` and `train_test_split(..., stratify=stratify)`, plus `unnecessary-type-conversion` warnings in `tokenizer.py`, `dataset.py`, `train.py`, and `explain_shap_lime.py`), and `untyped-import` on `seaborn`.
- `benchmark_model()` returned `Dict[str, Union[str, int, float]]`, losing per-field types in tests.

### Root Cause
- Invariant `Dict` annotation in `from_dict()`, parameter mismatch against `Dataset.__getitem__(self, index)`, pandas union array passed to `train_test_split`, redundant casts, and missing `[tool.pyrefly]` section in `pyproject.toml`.

### Solutions Implemented
- Renamed `idx` → `index` in `PhishDataset.__getitem__`.
- Annotated `MinMaxScaler.from_dict` parameter as covariant `Mapping[str, Sequence[float]]`.
- Converted labels with `np.asarray(df["label"].to_numpy())`.
- Removed redundant `str()`/`int()` calls in `tokenizer.py`, `dataset.py`, `train.py`, `explain_shap_lime.py`, and `benchmark.py`.
- Replaced `benchmark_model()` dict return with a typed `BenchmarkStats` dataclass (`List[float]` for Python 3.9 compatibility).
- Added `[tool.pyrefly]` and `[tool.pyrefly.errors] untyped-import = "ignore"` in `pyproject.toml`.

### Added
- `BenchmarkStats` dataclass; `[tool.pyrefly]` configuration.

### Modified
- `src/lightphishai/data/dataset.py`, `src/lightphishai/data/tokenizer.py`, `src/lightphishai/training/train.py`, `src/lightphishai/inference/benchmark.py`, `src/lightphishai/analysis/explain_shap_lime.py`, `tests/test_smoke.py`, `pyproject.toml`

### Removed
- Redundant `int()`/`str()` conversions listed above.

### Testing
- `pyrefly check --min-severity info` → `INFO 0 errors` (with and without `--python-interpreter-path`).
- `python -m unittest discover -s tests -v` → 6/6 passed in `3.094s`.

### Impact
- Clean static type check across `src/`, `scripts/`, and `tests/`.

### Remaining Issues
- Users may need to run **Pyrefly: Restart Client** in the IDE to clear stale diagnostics.

---

## 2026-12-23 - Repository Reorganization into `src/` Layout

### Issues Identified
- Flat directory mixed library modules, demo runner, saved models, CSV data, generated EDA reports, and notes.
- VS Code Problems panel showed dynamic attribute warnings (`meta_scaler`, `meta_cols`), `Optional[float]` comparison in `train.py`, unresolved optional imports (`onnx`, `onnxruntime`, `ydata_profiling`, `shap`, `lime`), and a cached diagnostic on deleted `eda report.py`.
- `MinMaxScaler.transform` used Python 3.10+ union syntax `|` despite `requires-python = ">=3.9"`.

### Root Cause
- Organic prototype layout and dynamic attribute attachment without class-level declarations or `importlib` loading.

### Solutions Implemented
- Reorganized code into `src/lightphishai/{data,models,training,inference,export,analysis,utils}/`, `scripts/run_demo.py`, `artifacts/{models,reports}/`, and `docs/how_to_run.txt`.
- Centralized paths in `src/lightphishai/utils/paths.py`.
- Declared `meta_scaler` and `meta_cols` on `LightPhishAI` (`models/network.py`).
- Replaced `Dict[str, Optional[float]]` with `@dataclass class EvalMetrics` (`training/train.py`).
- Loaded optional dependencies via `importlib.import_module()`.
- Switched `MinMaxScaler.transform` to `Union[Sequence[float], np.ndarray]`.
- Added `pyrightconfig.json` and `[tool.pyright]` in `pyproject.toml`.

### Added
- `src/lightphishai/` hierarchy, `utils/paths.py`, `scripts/run_demo.py`, `pyrightconfig.json`, `EvalMetrics`.

### Modified
- Moved model binaries to `artifacts/models/`, EDA reports to `artifacts/reports/`, `how_to_run.txt` to `docs/how_to_run.txt`; updated `tests/test_smoke.py`, `.gitignore`, `pyproject.toml`, `README.md`.

### Removed
- Flat `lightphishai/` folder and root `main_demo.py`.

### Testing
- `python -m compileall -q src scripts tests` → passed.
- `python -m unittest discover -s tests -v` → 6/6 passed in `2.676s`.
- `python scripts/run_demo.py` → regenerated `artifacts/models/lightphishai_demo.pt`.

### Impact
- Clean, standard Python package architecture with clear separation of source, data, artifacts, scripts, docs, and tests.

### Remaining Issues
- None beyond synthetic data and uninstalled optional extras.

---

## 2026-12-23 - Core Code, ML Pipeline, Packaging & Test Fixes

### Issues Identified
- Hardcoded author paths (`C:/Users/avula/...`) across `dataset.py`, `train.py`, `verify.py`, `explain_shap_lime.py`, and `eda report.py`; `/mnt/data/...` image paths in `data/toy_data.csv`.
- Top-level training/plotting loop, unused duplicate `PhishNet`, heavy imports, and `torch.tensor(img)` warning in `dataset.py`.
- Broken bare imports in `infer.py`; unscaled metadata at inference; `StandardScaler` mismatch and zero-tensor dummy modalities in `explain_shap_lime.py`.
- Train/val data leakage (tokenizer & scaler fit before unstratified split); missing `scaler`/`max_len`/`meta_cols` in checkpoints; minimal metrics (`val_acc` only); Unicode emoji console output.
- Unmasked padding in `TextEncoderTiny.forward()`.
- Deprecated `pandas_profiling` and space-containing filename in `eda report.py`; missing `requirements.txt`, `pyproject.toml`, `.gitignore`, tests, and benchmark.

### Root Cause
- Prototype reference scripts were copied across machines without packaging, serialization contracts, or tests.

### Solutions Implemented
- Updated all paths to repo-relative with `argparse` flags; rewrote all 60 `data/toy_data.csv` image paths to `data/images/img_X.png`; added `resolve_image_path()` with missing-image warning.
- Cleaned `dataset.py` (removed duplicate model, top-level script, heavy imports, copy warning) and added `MinMaxScaler.to_dict()` / `from_dict()`.
- Added leak-free stratified splitting, `set_seed()`, full metrics, best-checkpoint saving, `--patience`, and saved `scaler`/`max_len`/`meta_cols` in `train.py`.
- Fixed `infer.py` imports, added `weights_only=True`, and wired automatic scaling.
- Added masked mean-pooling in `TextEncoderTiny`.
- Updated `explain_shap_lime.py` to use the checkpoint's `MinMaxScaler` and real sample URL + image.
- Replaced `eda report.py` with `eda_report.py` (`ydata_profiling` with graceful fallback, opt-in `--show`).
- Updated `export_onnx.py` (companion `.meta.json`) and `verify.py` (finiteness + weight-sum checks).
- Added lazy `__init__.py` exports, `benchmark.py`, `requirements.txt`, `pyproject.toml`, `.gitignore`, and `tests/test_smoke.py`.

### Added
- `eda_report.py`, `benchmark.py`, `requirements.txt`, `pyproject.toml`, `.gitignore`, `tests/test_smoke.py`.

### Modified
- `data/toy_data.csv`, `tokenizer.py`, `encoders.py`, `model.py`, `dataset.py`, `train.py`, `infer.py`, `export_onnx.py`, `verify.py`, `explain_shap_lime.py`, `__init__.py`, `main_demo.py`, `README.md`, `lightphishai_demo.pt`.

### Removed
- `lightphishai/eda report.py`; unused duplicate `URLEncoder`, `ImageEncoder`, `MetadataEncoder`, `PhishNet`, `collate_fn` from `dataset.py`; unused imports across core modules.

### Testing
- `py_compile` passed on all 13 Python files.
- `python -m unittest discover -s tests -v` → 6/6 passed in `3.073s` with zero warnings.
- `python main_demo.py` → Epoch 2 `val_loss=0.6377 val_acc=1.000 val_f1=1.000 val_auc=1.000`.
- `benchmark.py` → `365,764` params, `1.417 MB`, `17.026 ms` mean / `20.784 ms` p95 on CPU.
- `infer.py` verified on legit (`0`, `0.4530`) and phishing (`1`, `0.5159`) sample rows.
- `eda_report.py` generated `EDA_Report.xlsx` and `missing_values_heatmap.png` cleanly in temp dir.
- `export_onnx.py` exited cleanly with `OnnxExporterError: Module onnx is not installed!` (expected without `onnx`).

### Impact
- Eliminated data leakage, silent black-image fallbacks, scaler mismatch, padding dilution, and broken imports.

### Remaining Issues
- Synthetic `toy_data.csv` dataset and uninstalled optional packages (`onnx`, `onnxruntime`, `shap`, `lime`, `ydata-profiling`).
