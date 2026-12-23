# Deployment & CI/CD

## 1. Build a Distributable Python Wheel & Sdist

```bat
scripts\maintenance\build.bat --clean
```

Produces `dist\lightphishai-0.3.0-py3-none-any.whl` (uses `python -m build` when installed, or falls back to `pip wheel . --no-deps --no-build-isolation`). Install on a target host with:

```bash
pip install dist/lightphishai-0.3.0-py3-none-any.whl
```

## 2. GitHub Actions CI & Auto-Releases

Workflows live under `.github/workflows/`:

- **[CI](.github/workflows/ci.yml):** Runs on pushes and pull requests to `main` (plus manual dispatch).
  - Tests across `ubuntu-latest` (Python `3.10`, `3.12`) and `windows-latest` (Python `3.12`) using CPU-only PyTorch: `compileall`, `unittest`, `scripts/check_numerics.py`, and EDA Markdown report generation.
  - Builds both `.whl` and `.tar.gz` distributions, verifies `scripts/release_notes.py`, and uploads `lightphishai-dist` artifacts (14-day retention).
  - Verifies Windows `.bat` help flags and enforces pure ASCII + CRLF line endings on every `.bat` file.
- **[Release](.github/workflows/release.yml):** Automatically increments, tags, builds, and publishes a new GitHub Release on **every push to `main`** (zero extra secrets — uses built-in `GITHUB_TOKEN` with `contents: write`).
  - **Auto-increment rule (default = minor):** reads the highest `vX.Y.Z` tag and `pyproject.toml`. If you already bumped `pyproject.toml` manually above the latest tag, it releases that exact version. Otherwise it auto-bumps the minor version (`v0.3.0` → `v0.4.0` → `v0.5.0` → ...).
  - **Commit-message overrides:** add `[patch]` for a patch bump (`0.4.0` → `0.4.1`), `[major]` for a major bump (`0.4.0` → `1.0.0`), or `[skip release]` to skip releasing a commit.
  - **What it does:** updates `pyproject.toml` and `src/lightphishai/__init__.py`, verifies bytecode/tests/numerical stability (`-u -X faulthandler`), builds `.whl` + `.tar.gz` + `SHA256SUMS.txt`, commits `chore(release): vX.Y.Z [skip ci]` back to `main`, creates tag `vX.Y.Z`, and publishes the GitHub Release (using `docs/CHANGELOG.md` when a matching section exists, or GitHub's `--generate-notes` automatically).
  - **Tag push (`v*.*.*`):** verifies the pushed tag matches `pyproject.toml` before testing, building, and publishing.
  - **Manual (`workflow_dispatch`):** supports an optional `prerelease` toggle.
- **[Dependabot](.github/dependabot.yml):** Checks `pip` and `github-actions` weekly (up to 5 open PRs each).

### How to Ship a New Version

Just **commit and push to `main`** — GitHub Actions automatically bumps `v0.3.0` → `v0.4.0` → `v0.5.0`…, updates `pyproject.toml` and `src/lightphishai/__init__.py`, tags the commit, attaches `.whl`/`.tar.gz`/`SHA256SUMS.txt`, and publishes the GitHub Release. *(Remember to `git pull` before your next local commit so you pick up the bot's `chore(release)` commit.)*

*(Optional: include `[patch]` or `[major]` in your commit message, or `[skip release]` to push without cutting a new release.)*

## 3. Export for IoT / Edge Deployment (ONNX)

1. Train on your real labeled dataset (`run.bat train ...`).
2. Install ONNX tooling: `install.bat --onnx` (or `pip install -e ".[onnx]"`).
3. Export and verify:
   ```bat
   run.bat export --ckpt artifacts\models\lightphishai_demo.pt --out artifacts\models\lightphishai.onnx
   run.bat verify --onnx artifacts\models\lightphishai.onnx
   ```
4. Deploy **both** files together:
   - `lightphishai.onnx` (model graph; inputs `url_ids` `[B, max_len]` int64, `image` `[B, 3, 224, 224]` float32, `metadata` `[B, meta_in_dim]` float32; outputs `logits` `[B, 1]`, `fusion_weights` `[B, 3]`)
   - `lightphishai.meta.json` (contains `arch_version`, `model_config`, `vocab`, `max_len`, `meta_in_dim`, `meta_cols`, and `scaler` `mins`/`maxs`)

## 4. Baseline Footprint (CPU Reference)

Measured on `v0.3.0` (`ARCH_VERSION = "v2"`, `artifacts/models/lightphishai_demo.pt`):
- **Parameters:** `246,308` (`text_enc`: `97,984`; `image_enc`: `68,128`; `meta_enc`: `4,672`; `fusion`: `66,947`; `cls`: `8,577`)
- **Weight memory (fp32):** `0.940 MB` | **Checkpoint size:** `0.970–0.971 MB`
- **CPU latency (uncontested, 50 runs / 10 warmup):** `11.362 ms` mean / `9.804 ms` p50 / `16.692 ms` p95

## Pre-Release Checklist

- Train and evaluate on a real, stratified, diverse dataset (do not ship demo weights for production use).
- Record dataset version, metrics, and checksums of `.pt`/`.onnx`/`.meta.json` artifacts.
- Run `scripts\maintenance\check.bat`, `scripts\maintenance\build.bat --clean`, `run.bat test`, and `scripts\check_numerics.py`.
- Create a backup via `scripts\maintenance\backup.bat` before replacing production artifacts.
