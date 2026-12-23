# Deployment

## 1. Build a Distributable Python Wheel

```bat
scripts\maintenance\build.bat --clean
```

Produces `dist\lightphishai-0.2.0-py3-none-any.whl` (uses `python -m build` when installed, or falls back to `pip wheel . --no-deps --no-build-isolation`). Install on a target host with:

```bash
pip install dist/lightphishai-0.2.0-py3-none-any.whl
```

## 2. Export for IoT / Edge Deployment (ONNX)

1. Train on your real labeled dataset (`run.bat train ...`).
2. Install ONNX tooling: `install.bat --onnx` (or `pip install -e ".[onnx]"`).
3. Export and verify:
   ```bat
   run.bat export --ckpt artifacts\models\model.pt --out artifacts\models\lightphishai.onnx
   run.bat verify --onnx artifacts\models\lightphishai.onnx
   ```
4. Deploy **both** files together:
   - `lightphishai.onnx` (model graph; inputs `url_ids` `[B, max_len]` int64, `image` `[B, 3, 224, 224]` float32, `metadata` `[B, meta_in_dim]` float32; outputs `logits` `[B, 1]`, `fusion_weights` `[B, 3]`)
   - `lightphishai.meta.json` (contains `vocab`, `max_len`, `meta_in_dim`, `meta_cols`, and `scaler` `mins`/`maxs`)

## 3. Baseline Footprint (CPU Reference)

Measured on `artifacts/models/lightphishai_demo.pt` (PyTorch `2.9.1+cpu`):
- **Parameters:** `365,764`
- **Checkpoint size:** `1.417 MB`
- **CPU latency:** `~9–17 ms` mean per sample (varies with warmup/system load)

## Pre-Release Checklist

- Train and evaluate on a real, stratified, diverse dataset (do not ship demo weights).
- Record dataset version, metrics, and checksums of `.pt`/`.onnx`/`.meta.json` artifacts.
- Run `check.bat`, `build.bat --clean`, `run.bat test`, and `run.bat verify`.
- Create a backup via `backup.bat` before replacing production artifacts.
