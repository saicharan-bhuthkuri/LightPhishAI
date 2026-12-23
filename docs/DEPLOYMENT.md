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
- **[Release](.github/workflows/release.yml):** Automatically publishes GitHub Releases with zero extra secrets (uses built-in `GITHUB_TOKEN` with `contents: write`).
  - **Automatic on `main`:** reads `[project].version` from `pyproject.toml`. If tag `v<version>` does not exist yet on GitHub, it runs bytecode/unit/numerical checks, builds wheel + sdist + `SHA256SUMS.txt`, extracts release notes from `docs/CHANGELOG.md` via `scripts/release_notes.py`, creates tag `v<version>`, and publishes the GitHub Release.
  - **Tag push (`v*.*.*`):** verifies the pushed tag matches `pyproject.toml` before testing, building, and publishing the release.
  - **Manual (`workflow_dispatch`):** supports an optional `prerelease` toggle.
- **[Dependabot](.github/dependabot.yml):** Checks `pip` and `github-actions` weekly (up to 5 open PRs each).

### How to Ship a New Version

1. Bump `version` in `pyproject.toml` (e.g., `0.3.0` → `0.3.1`).
2. Add a matching `## [0.3.1] - YYYY-MM-DD` section to `docs/CHANGELOG.md`.
3. Update `docs/log.md`.
4. Commit and push to `main` — GitHub Actions automatically tags `v0.3.1`, attaches `.whl`, `.tar.gz`, and `SHA256SUMS.txt`, and publishes the release.

*(Or push a matching tag directly: `git tag v0.3.1 && git push origin v0.3.1`.)*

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
