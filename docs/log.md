# Development Log

Chronological record of verified engineering changes made to LightPhishAI. No historical entries or test results are fabricated.

## 2026-12-23 - Fix Windows `0xc000001d` Illegal-Instruction Crash in `check_numerics.py` (`bf16` CPU GRU)

### Issues Identified
- With `-u -X faulthandler` enabled, `Test (windows-latest / Python 3.12)` revealed the exact crash in `scripts/check_numerics.py`:
  - `Windows fatal exception: code 0xc000001d` (`STATUS_ILLEGAL_INSTRUCTION`) inside `torch/nn/modules/rnn.py`, line `1441` (`forward`), called from `src/lightphishai/models/encoders.py`, line `90` (`self.gru(seq)`), immediately after `fp32 bwd` passed during the `bf16` CPU stress test.

### Root Cause
- Some GitHub-hosted `windows-latest` CPU SKUs do not support the instruction set used by PyTorch's native `bfloat16` CPU GRU kernel, triggering an uncatchable hardware `0xc000001d` trap. Because `try/except` cannot catch illegal-instruction faults, the entire CI audit aborted.

### Solutions Implemented
- Refactored Section 5 of `scripts/check_numerics.py` into `_run_precision_case()` with an internal `--probe-dtype` CLI flag.
- On `win32`, the `bf16` CPU GRU check runs in an isolated subprocess:
  - When supported (`returncode == 0`), real `bf16 fwd`/`bwd` measurements print unchanged.
  - When the host CPU traps with `0xc000001d` (`3221225501` / `-1073741795`), it logs `[SKIP] bf16 CPU GRU trapped with 0xc000001d...` and continues to `fp16` and Section 6.
  - Any other failure propagates non-zero exit status cleanly.
- Documented the `0xc000001d` Windows BF16 CPU limitation in `docs/TROUBLESHOOTING.md`.

### Added
- `_run_precision_case()`, `_WIN_ILLEGAL_INSTRUCTION_CODES`, and `--probe-dtype` subprocess isolation in `scripts/check_numerics.py`.

### Modified
- `scripts/check_numerics.py`, `docs/TROUBLESHOOTING.md`, `docs/log.md`.

### Removed
- None.

### Testing
- Local `.\.venv\Scripts\python.exe -u -X faulthandler scripts\check_numerics.py` → exit `0`; subprocess `bf16` probe passed cleanly (`bf16 fwd: finite=True`, `bf16 bwd: loss=0.9531 finite_loss=True non_finite_grad_tensors=0`), plus `fp32` and `fp16` passed with `issues: 0`, `nan=0`, `inf=0`, `subnormal=0`.
- `pyrefly check --python-interpreter-path ".venv\Scripts\python.exe" --min-severity info` → **`INFO 0 errors`** (0 warnings).

### Impact
- `scripts/check_numerics.py` still runs real `bf16` tests on Linux and BF16-capable Windows CPUs while eliminating random `0xc000001d` crashes on older `windows-latest` runner SKUs.

### Remaining Issues
- Dependabot PRs `#1`, `#2`, `#3` can be rebased/re-tested after pushing this fix.

---

## 2026-12-23 - Fix `ci.yml` Release-Helper Check for Auto-Bumped Versions

### Issues Identified
- After `release.yml` auto-bumped `pyproject.toml` and `src/lightphishai/__init__.py` to `0.4.0` (`d6a3b0b`), CI's `Verify release helper script` step failed on PR #1 (`51344409986`) with exit code `2` (`No changelog section found for v0.4.0`).

### Root Cause
- `.github/workflows/ci.yml` required `docs/CHANGELOG.md` to contain a manual `## [<current_version>]` section, even though auto-releases fall back to GitHub's `--generate-notes` when no matching section exists.

### Solutions Implemented
- Synced local repo via `git pull --tags origin main` (pulled `d6a3b0b` and tags `v0.3.0`, `v0.4.0`).
- Updated `.github/workflows/ci.yml` → `Verify release helper script` to validate `version`, `check-tag`, `next-version`, and `notes` extraction against the historical `0.3.0` section instead of failing on auto-bumped versions.

### Added
- None.

### Modified
- `.github/workflows/ci.yml`
- `docs/log.md`

### Removed
- None.

### Testing
- Verified `release.yml` auto-release `51343976390` succeeded in `1m32s`, publishing `LightPhishAI v0.4.0` (`Latest`) and committing `d6a3b0b` back to `main`.
- Verified GitHub `/languages` API now reports `{ Python: 132220, Batchfile: 42346, Typst: 30299, TeX: 9545 }` (`0%` HTML).
- Verified `scripts/release_notes.py` commands locally (`version` → `0.4.0`, `check-tag --tag v0.4.0` → exit `0`, `next-version --tags="v0.4.0"` → `0.5.0 true`, `notes --version 0.3.0` → exit `0`).

### Impact
- Future auto-bumped versions (`v0.4.0`, `v0.5.0`, ...) pass CI cleanly even without a manual `CHANGELOG.md` entry.

### Remaining Issues
- Dependabot PRs `#1`, `#2`, and `#3` remain open for user review (re-test/rebase after this CI fix).

---

## 2026-12-23 - Automatic Minor Version Bumping & Releases on Every `main` Push

### Issues Identified
- Previously, `.github/workflows/release.yml` skipped creating a release on pushes to `main` unless `pyproject.toml` was bumped manually.
- `src/lightphishai/__init__.py` also stored `__version__ = "0.3.0"`, which needed to stay synchronized with `pyproject.toml`.

### Root Cause
- `release.yml` only checked whether `v<pyproject.version>` already existed and did not compute or commit the next version automatically.

### Solutions Implemented
- Extended `scripts/release_notes.py` with `compute_next_version()`, `next-version`, `bump_version_files()`, and `bump`:
  - Default auto-bump on `main` is **minor** (`v0.3.0` → `v0.4.0` → `v0.5.0` → ...).
  - Supports `[patch]`, `[major]`, and `[skip release]` commit-message markers, and respects manual bumps already above the highest `vX.Y.Z` tag.
  - Keeps `pyproject.toml` and `src/lightphishai/__init__.py` in sync.
- Updated `.github/workflows/release.yml` to fetch tags, compute the next version safely (reading commit message via `git log -1 --pretty=%B` instead of template interpolation), bump both version files, run tests + numerical audit (`-u -X faulthandler`), build `.whl`/`.tar.gz`/`SHA256SUMS.txt`, commit `chore(release): vX.Y.Z [skip ci]` back to `main`, create the tag, and publish the GitHub Release (using `docs/CHANGELOG.md` when present, otherwise `--generate-notes`).
- Published historical releases `v0.1.0` (`d4be8ee`) and `v0.2.0` (`6b8eeea`) with `--latest=false` so `v0.3.0` stayed `Latest`.
- Updated `docs/DEPLOYMENT.md` to document automatic version bumping.

### Added
- `compute_next_version()`, `bump_version_files()`, `next-version`, and `bump` in `scripts/release_notes.py`.

### Modified
- `scripts/release_notes.py`, `.github/workflows/release.yml`, `docs/DEPLOYMENT.md`, `docs/log.md`.

### Removed
- None.

### Testing
- Tested `scripts/release_notes.py next-version` locally across default minor (`v0.3.0` → `0.4.0 true`), next push (`v0.4.0` → `0.5.0 true`), `[patch]` (`0.3.1 true`), `[major]` (`1.0.0 true`), and manual pre-bump (`0.3.0` ahead of `v0.1.0 v0.2.0` → `0.3.0 false`).
- Tested `bump_version_files()` against temporary copies of `pyproject.toml` and `__init__.py` (verified both updated cleanly without touching repo files).
- `pyrefly check --python-interpreter-path ".venv\Scripts\python.exe" --min-severity info` → **`INFO 0 errors`** (0 warnings).
- Verified `release.yml` YAML has no tabs and valid UTF-8.

### Impact
- Every push to `main` now automatically cuts the next version (`v0.4.0`, `v0.5.0`, ...) with built wheel/sdist, checksums, release notes, and synchronized version strings.

### Remaining Issues
- After each auto-release commits `chore(release): vX.Y.Z [skip ci]` to `main`, run `git pull` locally before pushing new commits.
- GitHub `/languages` API still awaits GitHub's background Linguist re-index (`main` has `0` `.html` files).

---

## 2026-12-23 - Enable Unbuffered Output & `faulthandler` in CI/Release Audits

### Issues Identified
- Dependabot PR #2 (`actions/checkout` 4 → 7) failed `Test (windows-latest / Python 3.12)` at `Run numerical stability audit` with `Error: Process completed with exit code 1.` and zero stdout/stderr output flushed.
- Local `.venv` run and both `main` runs (`af31264`, `8a01c4d`), PR #1, and PR #3 all passed the exact same step.

### Root Cause
- Python buffers stdout in non-TTY CI environments; without `PYTHONUNBUFFERED=1` and `-X faulthandler`, any abnormal native crash on Windows terminates without flushing diagnostic output or a stack trace.

### Solutions Implemented
- Added `PYTHONUNBUFFERED: "1"` to `env:` in `.github/workflows/ci.yml` and `.github/workflows/release.yml`.
- Updated the numerical audit step in both workflows to run `python -u -X faulthandler scripts/check_numerics.py` so future crashes emit immediate output and C/Python tracebacks.

### Added
- None.

### Modified
- `.github/workflows/ci.yml`
- `.github/workflows/release.yml`
- `docs/log.md`

### Removed
- None.

### Testing
- Ran `.\.venv\Scripts\python.exe scripts\check_numerics.py` locally → exit `0`, `0` weight/activation issues, `nan=0`, `inf=0`, `subnormal=0`, all FP32/BF16/FP16 forward+backward checks `finite=True`.
- Verified workflow YAML files contain no tabs and valid UTF-8.

### Impact
- Eliminates silent exit-code-1 diagnostics in CI and Release numerical audits across Linux and Windows.

### Remaining Issues
- PR #2 needs a re-run or `@dependabot rebase` on GitHub to pick up the updated workflow/re-test.
- GitHub `/languages` API still awaits GitHub's background Linguist re-index (`main` has `0` `.html` files).

---

## 2026-12-23 - Add `.gitattributes` for GitHub Linguist & Batch CRLF Preservation

### Issues Identified
- GitHub's repository Languages bar and API (`/repos/saicharan-bhuthkuri/LightPhishAI/languages`) were still serving stale counts from initial commit `d4be8ee`: `HTML: 733033` (95.8%) and `Python: 32308` (4.2%).
- No `.gitattributes` file existed to exclude generated reports/artifacts from GitHub Linguist or guarantee CRLF preservation for `.bat` files.

### Root Cause
- GitHub caches Linguist language calculations server-side; `d4be8ee` contained `data/EDA_Report.html` (`733,033` bytes) and `~32 KB` of Python, and Linguist had not re-indexed after commits `6b8eeea` and `af31264`.

### Solutions Implemented
- Added `.gitattributes` marking `artifacts/**`, `paper/figures/**`, `paper/experiment_results.json`, and `*.html` as `linguist-generated=true`, and enforcing `*.bat text eol=crlf`.
- Pushing `.gitattributes` both triggers GitHub Linguist re-evaluation and prevents future optional `--html` reports from distorting repository language stats.

### Added
- `.gitattributes`

### Modified
- `docs/log.md`

### Removed
- None.

### Testing
- Verified GitHub API before push returned `{ HTML: 733033, Python: 32308 }` (matching deleted `d4be8ee:data/EDA_Report.html`).
- Verified `0` `.html` files exist in `HEAD`.
- Checked `main` CI/Release status after `af31264`: green check and `LightPhishAI v0.3.0` release published automatically.

### Impact
- Prevents generated HTML/artifacts from skewing GitHub language statistics and guarantees `.bat` CRLF endings across platforms.

### Remaining Issues
- GitHub's server-side Linguist cache refreshes asynchronously after push.
- 3 Dependabot branches exist on `origin` (`actions/checkout-7`, `actions/setup-python-7`, `actions/upload-artifact-7`) awaiting user review.

---

## 2026-12-23 - Add GitHub Actions CI, Auto-Releases & Dependabot

### Issues Identified
- Repository had no `.github/workflows/` CI checks, no automated build/release workflow, and stale `0.2.0` / `365,764` param references in `docs/DEPLOYMENT.md`.

### Root Cause
- Continuous integration, automated GitHub Releases, and dependency update automation had not yet been configured.

### Solutions Implemented
- Added `.github/workflows/ci.yml` (`permissions: contents: read`):
  - Matrix test job on `ubuntu-latest` (Python `3.10`, `3.12`) and `windows-latest` (Python `3.12`) using CPU-only PyTorch: bytecode compilation, smoke tests, `scripts/check_numerics.py`, and EDA Markdown report smoke verification.
  - Wheel + sdist build job (`python -m build`), release helper verification, and `lightphishai-dist` artifact upload (14-day retention).
  - Windows batch check job verifying `--help --no-pause` exit codes and enforcing pure ASCII + CRLF line endings on every `.bat` file.
- Added `.github/workflows/release.yml` (`permissions: contents: write`):
  - Runs automatically on pushes to `main` (creates tag `v<version>` and publishes a GitHub Release whenever `pyproject.toml`'s version has no tag yet on `origin`), on `v*.*.*` tag pushes (enforcing tag == `v<pyproject.version>`), or manually via `workflow_dispatch` (with optional `prerelease` toggle).
  - Runs bytecode, unit test, and numerical audits before building `.whl`, `.tar.gz`, and `SHA256SUMS.txt`, extracting release notes from `docs/CHANGELOG.md` (with `--generate-notes` fallback), and publishing via the preinstalled GitHub CLI (`gh release create`) with zero extra secrets.
- Added `.github/dependabot.yml` for weekly `pip` and `github-actions` update PRs.
- Added stdlib helper `scripts/release_notes.py` (`version`, `check-tag`, `notes`) using `tomllib` (via `importlib`) with regex fallback for Python 3.9–3.10.
- Updated `docs/DEPLOYMENT.md` to `v0.3.0` (`246,308` params, `0.940 MB` weights) with CI/release instructions, and added CI/Release badges + `.github/` tree entry to `README.md`.

### Added
- `.github/workflows/ci.yml`
- `.github/workflows/release.yml`
- `.github/dependabot.yml`
- `scripts/release_notes.py`

### Modified
- `README.md`, `docs/DEPLOYMENT.md`, `docs/log.md`

### Removed
- None.

### Testing
- `scripts/release_notes.py version` → `0.3.0` (exit `0`).
- `scripts/release_notes.py check-tag --tag v0.3.0` → exit `0`; `--tag v9.9.9` → exit `1` as expected.
- `scripts/release_notes.py notes --version 0.3.0 --out ...` → exit `0`, extracted `### Added`, `### Changed`, and `### Fixed` sections cleanly.
- `python -m compileall -q src scripts tests` → exit `0`.
- Verified all 9 `.bat` files locally: `lfOnly=0`, `nonAscii=0`, and `--help --no-pause` exited `0` for `install.bat`, `run.bat`, `build.bat`, and `check.bat`.
- Verified `.github/` YAML files contain UTF-8 text with zero tab characters (`hasTab=False`).
- `pyrefly check --python-interpreter-path ".venv\Scripts\python.exe" --min-severity info` → **`INFO 0 errors`** (0 warnings, verified after switching `tomllib` import to `importlib.import_module()`).

### Impact
- Every push/PR to `main` is now validated across Linux and Windows, and bumping `pyproject.toml`'s version + updating `docs/CHANGELOG.md` automatically verifies, builds, checksums, tags, and publishes a GitHub Release.

### Remaining Issues
- Local environment has no `PyYAML` or `actionlint` installed, and the workflows have not yet executed on GitHub until pushed to `origin/main`.
- Pre-existing uncommitted working-tree changes remain untouched so the user can review and commit/push when ready.

---

## 2026-12-23 - Convert EDA Report Output from Single-File HTML to Markdown + Separate PNGs

### Issues Identified
- Single-file `artifacts/reports/EDA_Report.html` (`188,255` B) embedded base64 PNG strings inline, making it awkward to read in code editors and impossible to preview cleanly in VS Code/GitHub Markdown views.

### Root Cause
- `_build_builtin_html()` wrote a monolithic HTML document with inline base64 data URIs instead of a human-readable report format with standalone chart images.

### Solutions Implemented
- Refactored `src/lightphishai/analysis/eda_report.py` so the default output is plain-English GitHub-Flavored Markdown (`EDA_Report.md`) referencing standalone PNG charts (`charts/category_balance.png`, `missing_values_heatmap.png`, `charts/feature_correlation.png`, `charts/url_length_distribution.png`), alongside `EDA_Report.xlsx`.
- Kept HTML output opt-in via `--html` (`html_report: bool = False`, preserving backward compatibility for existing callers) — using `ydata-profiling` when installed on Python 3.9–3.13 or a lightweight HTML page referencing the external PNG files with `html.escape()` applied.
- Removed the monolithic `artifacts/reports/EDA_Report.html` and synchronized `docs/API.md`, `docs/ARCHITECTURE.md`, `docs/DEPENDENCIES.md`, and `docs/TROUBLESHOOTING.md`.

### Added
- `artifacts/reports/EDA_Report.md` (`5,888` B)
- `artifacts/reports/charts/category_balance.png` (`38,521` B)
- `artifacts/reports/charts/feature_correlation.png` (`44,746` B)
- `artifacts/reports/charts/url_length_distribution.png` (`38,451` B)
- Opt-in `--html` CLI flag and `html_report=False` parameter in `generate_eda_report()`.

### Modified
- `src/lightphishai/analysis/eda_report.py`
- `artifacts/reports/EDA_Report.xlsx`, `artifacts/reports/missing_values_heatmap.png`
- `docs/API.md`, `docs/ARCHITECTURE.md`, `docs/DEPENDENCIES.md`, `docs/TROUBLESHOOTING.md`, `docs/log.md`

### Removed
- `artifacts/reports/EDA_Report.html` (`188,255` B monolithic base64 HTML, replaced by `EDA_Report.md` + standalone PNG charts).

### Testing
- `pyrefly check --python-interpreter-path ".venv\Scripts\python.exe" --min-severity info` → **`INFO 0 errors`** (0 warnings, verified after adding `html.escape()`).
- `cmd.exe /c ".\run.bat eda --csv data\toy_data.csv --no-pause"` → exit `0`, zero warnings; generated `EDA_Report.md` (`5,888` B), `EDA_Report.xlsx` (`5,507` B), `missing_values_heatmap.png` (`30,259` B), and 3 charts under `artifacts/reports/charts/`.
- Optional `--html` flag verified in temp dir (`EXIT=0`, lightweight `1,705` B external-image HTML written cleanly without base64 bloat).

### Impact
- EDA reports are now 97% smaller as text (`188 KB` → `5.9 KB`), readable directly in any text editor or GitHub, previewable with `Ctrl+Shift+V` in VS Code/Antigravity, and keep PNG charts reusable as standalone images.

### Remaining Issues
- `ydata-profiling` interactive `--html` profiling remains available only on Python 3.9–3.13 until upstream releases Python 3.14 support.

---

## 2026-12-23 - Plain-English Rewrite of Built-in `EDA_Report.html`

### Issues Identified
- The initial built-in `EDA_Report.html` used terse technical labels (`dtype`, `unique`, `count`, `std`, `label=0/1`, raw MD5 line) without plain-English explanations or reading guides for tables and charts.

### Root Cause
- `_build_builtin_html()` only rendered raw pandas DataFrames and untitled matplotlib figures without narrative context or dynamic findings.

### Solutions Implemented
- Updated `src/lightphishai/analysis/eda_report.py` with dynamic plain-English helpers (`_friendly_dtype()`, `_friendly_label()`, `_format_cell()`, `_audit_images()`, `_build_takeaways()`) so every CSV gets:
  - KPI overview cards (Total examples, Information fields, Blank cells, Repeated rows).
  - **"What Stands Out at a Glance"** dynamic bullet summary covering category balance, missing cells, duplicate rows, MD5 image uniqueness/missing files, and non-overlapping numeric clue warnings.
  - **Section 1 ("What Each Column Contains")** with everyday field descriptions and friendly data-type labels.
  - **Section 2 ("Typical Values and Spread")** with renamed stat labels, comma-formatted numbers, and `&mdash;` for non-applicable cells.
  - **Section 3 ("Screenshot Check")** explaining MD5 fingerprints and listing repeated image groups with row counts, example files, and category breakdown.
  - **Section 4 ("Visual Charts")** with titled cards, count/% bar labels, `Legitimate (0)` / `Phishing (1)` legends, and plain-English "how to read this chart" captions.
- Fixed 1 Pyrefly `no-matching-overload` error (`pd.isna(object)` → explicit `None` / `pd.NA` / `pd.NaT` / `math.isnan()` checks) and 6 unnecessary `int()`/`str()` casts.

### Added
- Plain-English EDA report template helpers in `src/lightphishai/analysis/eda_report.py`.

### Modified
- `src/lightphishai/analysis/eda_report.py`
- `artifacts/reports/EDA_Report.html`, `artifacts/reports/EDA_Report.xlsx`, `artifacts/reports/missing_values_heatmap.png`
- `docs/log.md`

### Removed
- None.

### Testing
- `pyrefly check --python-interpreter-path ".venv\Scripts\python.exe" --min-severity info` → **`INFO 0 errors`** (0 warnings).
- `cmd.exe /c ".\run.bat eda --csv data\toy_data.csv --no-pause"` → exit `0`, zero warnings; regenerated `artifacts\reports\EDA_Report.html` (`188,255` B), `EDA_Report.xlsx` (`5,507` B), and `missing_values_heatmap.png` (`25,994` B).

### Impact
- Both technical and non-technical readers can now understand dataset health, duplicate placeholder images, and numeric shortcut clues directly inside `EDA_Report.html`.

### Remaining Issues
- `ydata-profiling` interactive profiling remains available only on Python 3.9–3.13 until upstream releases Python 3.14 support.

---

## 2026-12-23 - Fix `install.bat --eda` on Python 3.14, Stray Version Files & Built-in EDA HTML Report

### Issues Identified
- `.\install.bat --eda` failed on Python 3.14.3 with `No matching distribution found for ydata-profiling>=4.6` because all `ydata-profiling` releases through `4.18.4` specify `Requires-Python <3.14`.
- Nine stray empty/redirected files (`0.13`, `1.24`, `1.3`, `10.0`, `2.0`, `3.1`, `3.7`, `4.6`, `68`) appeared in the repository root after running `install.bat`.
- Updated `src/lightphishai/analysis/eda_report.py` triggered 2 Pyrefly `bad-argument-type` errors (`counts.values` passed to `ax.bar` and `df[c].dtype` passed to `np.issubdtype`) and 1 `Pandas4Warning` on pandas 3.1.2 (`fillna("")` on `float64` columns).

### Root Cause
- `ydata-profiling` has not published Python 3.14-compatible metadata yet, while `pyproject.toml` and `install.bat` unconditionally requested it.
- In `install.bat`, `:ensure_pkg` echoed and logged unquoted `%PIP_SPEC%` values containing `>=` (e.g. `numpy>=1.24`), which `cmd.exe` parsed as `>` stdout redirection, writing `[SKIP]`/`[INFO]` lines into files named `1.24`, `2.0`, `10.0`, etc.
- Pandas 3.x stub typing allows `ExtensionArray`/`Categorical` for `Series.values` and `ExtensionDtype` for `Series.dtype`; `fillna("")` triggers a future compatibility warning on float columns.

### Solutions Implemented
- Deleted all 9 stray version-named files from the repository root and audited all `.bat` files under the root and `scripts\maintenance\` for unquoted `>`/`<` in `echo` lines (0 remaining issues).
- Rewrote `install.bat` (saved as ASCII CRLF) so `:ensure_pkg` takes three arguments (`MOD_NAME`, `DISPLAY_NAME`, `PIP_SPEC`), keeping `>=` out of all `echo` and log statements, and skips `ydata-profiling` cleanly when Python is `>= 3.14`.
- Gated `ydata-profiling` in `pyproject.toml` with `python_version < '3.14'`.
- Upgraded `src/lightphishai/analysis/eda_report.py` with a self-contained built-in HTML fallback (`_fig_to_b64()`, `_build_builtin_html()`) producing schema/missing table, summary statistics (`na_rep=""`), MD5 image uniqueness/existence audit, class distribution bar chart (`counts.tolist()`), missing-values heatmap, numeric correlation matrix (`pd.api.types.is_numeric_dtype`), and URL length histogram as base64-embedded PNGs. Removed unused `numpy` import.

### Added
- Built-in pandas + matplotlib HTML EDA report fallback in `src/lightphishai/analysis/eda_report.py`.

### Modified
- `install.bat` (3-arg `:ensure_pkg`, Python `<3.14` check for `ydata-profiling`, ASCII CRLF verified: `9576` bytes, `0` non-ASCII).
- `pyproject.toml` (`"ydata-profiling>=4.6; python_version < '3.14'"`).
- `src/lightphishai/analysis/eda_report.py` (built-in HTML report, Pyrefly typing fixes, removed unused `numpy` import, `na_rep=""` for pandas 3.x cleanliness).
- `docs/DEPENDENCIES.md`, `docs/TROUBLESHOOTING.md`, `docs/log.md`.

### Removed
- 9 stray redirected files in repo root: `0.13`, `1.24`, `1.3`, `10.0`, `2.0`, `3.1`, `3.7`, `4.6`, `68`.
- Unused `import numpy as np` in `src/lightphishai/analysis/eda_report.py`.

### Testing
- `cmd.exe /c ".\install.bat --help --no-pause"` → exit `0`.
- `cmd.exe /c ".\install.bat --eda --no-pause"` → exit `0`; verified `.venv` packages skipped, `ydata-profiling` skipped cleanly on Python 3.14, `lightphishai-0.3.0` installed in editable mode, and 0 stray files created in repo root.
- `cmd.exe /c ".\run.bat test --no-pause"` → exit `0`, **8/8 tests passed** in `4.863s` (`.venv`, Python 3.14.3, `torch 2.16.0`).
- `cmd.exe /c ".\run.bat eda --csv data\toy_data.csv --out-dir ... --no-pause"` → exit `0`; generated `EDA_Report.xlsx` (`5,508` B), `missing_values_heatmap.png` (`25,994` B), and built-in `EDA_Report.html` (`165,991` B, `4` base64 PNG charts, MD5 image audit, schema & summary tables).
- `.\.venv\Scripts\python.exe -m lightphishai.analysis.eda_report --csv data\toy_data.csv --out-dir ...` (after `na_rep=""` fix) → exit `0`, zero `Pandas4Warning`s; generated `EDA_Report.xlsx` (`5,507` B), `missing_values_heatmap.png` (`25,994` B), and `EDA_Report.html` (`166,062` B).
- `cmd.exe /c ".\run.bat eda --csv data\toy_data.csv --no-pause"` → exit `0`, zero warnings; regenerated repository `artifacts\reports\` (`EDA_Report.html` `166,062` B, `EDA_Report.xlsx` `5,508` B, `missing_values_heatmap.png` `25,994` B) with `0` `/mnt/data` references, `4` embedded base64 PNG charts, and valid MD5 image audit.
- `pyrefly check --python-interpreter-path ".venv\Scripts\python.exe" --min-severity info` → **0 errors, 0 warnings** (re-run verified after final `na_rep=""` cleanup).

### Impact
- Fresh Windows installs with `--eda` now succeed cleanly on Python 3.14+ without creating stray files or failing on `ydata-profiling`, while still producing a complete self-contained HTML EDA report.

### Remaining Issues
- `ydata-profiling` interactive profiling remains available only on Python 3.9–3.13 until upstream releases Python 3.14 support.

---

## 2026-12-23 - Numerical Stability Audit & Fixes (OVERFLOW/UNDERFLOW Hardening)

### Issues Identified
- **Standard FP32 state:** Already **NORMAL** (`0` NaN, `0` Inf, `0` subnormal weights/activations/gradients; `max|w|=3.8318`, `max|act|=16.771`, `0` vanishing grads `<1e-7`).
- **FP16 OVERFLOW crash (`src/lightphishai/models/encoders.py`):** `TextEncoderTiny.forward()` used `masked_fill(~mask, -1e9)`, raising `RuntimeError: value cannot be converted to type at::Half without overflow`.
- **FP16 UNDERFLOW -> NaN (`src/lightphishai/training/train.py`):** `torch.log(w.clamp(min=1e-8))` produced `ent=nan` and `grad=[nan, nan, nan]` on extreme attention logits in FP16.
- **Extreme metadata OVERFLOW -> NaN (`src/lightphishai/models/encoders.py`):** Unclipped raw metadata values `1e20` and `1e35` caused `LayerNorm` variance overflow in `MetadataEncoderMLP` (`logit=nan`, `w=[nan, nan, nan]`).
- **Transient gradient spikes:** 4 layer gradients exceeded `10.0` (max `28.7677` at Epoch 6 in `core.image_enc.net.0.weight`; caught by `clip_grad_norm_(1.0)`, so weights never diverged).

### Root Cause
- `-1e9` exceeds FP16 range (`±65504`); `1e-8` underflows/loses precision in FP16 inside `log()`; squaring `1e20` inside `LayerNorm` exceeds FP32 max (`3.4e38`); `GroupNorm` default `eps=1e-5` amplified gradients on near-constant feature maps.

### Solutions Implemented
- `TextEncoderTiny.forward()`: switched fill value to `-1e4 if out.dtype == torch.float16 else -1e9`.
- `DSConvBlock` & `ImageEncoderLite`: raised `GroupNorm` `eps=1e-4`.
- `MetadataEncoderMLP.forward()`: clamped inputs to `[-100.0, 100.0]` in FP16 and `[-1e6, 1e6]` in FP32/BF16 before `LayerNorm`.
- `AttentionFusion.forward()`: computed `softmax` in FP32 (`torch.softmax(alpha.float() / self.temperature, dim=1).to(alpha.dtype)`).
- `training/train.py`: computed entropy regularization in FP32 with `clamp(min=1e-12)` (`w32 = w.float().clamp(min=1e-12)`).
- Added reusable `scripts/check_numerics.py` and regression test `test_numerical_stability_extreme_inputs_and_fp16` in `tests/test_smoke.py`.

### Added
- `scripts/check_numerics.py`
- `test_numerical_stability_extreme_inputs_and_fp16` in `tests/test_smoke.py`

### Modified
- `src/lightphishai/models/encoders.py`, `src/lightphishai/training/train.py`, `tests/test_smoke.py`, `artifacts/models/lightphishai_demo.pt`, `docs/log.md`

### Removed
- None.

### Testing
- `scripts/check_numerics.py` before vs. after:
  - Extreme metadata `1e20` / `1e35`: `NaN` → `finite=True` (`-0.1434` / `-0.1484`).
  - FP16 fwd+bwd: `RuntimeError` overflow crash → `finite=True`, `loss=0.8076`, `0` non-finite grad tensors.
  - FP16 extreme entropy (`[0, 20, -20]`): `ent=nan, grad=nan` → `ent=5.96e-8`, finite grads.
  - Max gradient over 10 FP32 epochs: `28.7677` (4 spikes `>10`) → `18.9409` (1 spike `>10`, clipped at `1.0`).
  - Demo checkpoint (2 epochs): `val_loss=0.2981` → `0.2949`, `val_acc=1.000`, `val_H=1.085`.
  - Final classification across FP32, BF16, and FP16: **NORMAL**.
- Note: negative total loss at Epoch 10 (`-0.0167` pre-fix) is expected for `BCE - 0.05 * H(w)` when `BCE < 0.05 * H(w)`, not underflow.

### Impact
- Model is now numerically **NORMAL** across FP32, BF16, and FP16, robust to extreme unclipped metadata and all-pad URLs, with slightly lower demo validation loss (`0.2949`).

### Remaining Issues
- Real-world dataset benchmarking and ONNX Runtime FP32/FP16 parity testing remain pending optional packages.

---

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
