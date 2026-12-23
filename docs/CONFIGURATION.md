# Configuration

## Configuration Files

| File | Purpose |
| --- | --- |
| `pyproject.toml` | PEP 621 package metadata, `src/` discovery, optional extras, `[tool.pyright]`, and `[tool.pyrefly]` |
| `pyrightconfig.json` | Mirrors `include`, `extraPaths`, `pythonVersion`, and `typeCheckingMode` for VS Code / Pylance |
| `requirements.txt` | Flat list of core pip dependencies |
| `.env.example` | Optional runtime environment variables (no credentials) |
| `.gitignore` | Excludes caches, `.venv/`, `.env`, `build/`, `dist/`, `logs/`, `backups/`, and `explainability/` outputs |

## Environment Variables

No API keys, passwords, or tokens are used. Optional variables (see `.env.example`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `PYTHONUTF8` | `1` (set by `run.bat`) | Forces UTF-8 console I/O on Windows |
| `PYTHONPATH` | `src` (set by `run.bat`) | Resolves `lightphishai` without an editable install |
| `CUDA_VISIBLE_DEVICES` | unset | Set empty to force CPU even when CUDA is available |

## Training CLI Flags (`lightphishai.training.train`)

| Flag | Default | Description |
| --- | --- | --- |
| `--csv` | `data/toy_data.csv` | Input CSV dataset path |
| `--epochs` | `3` | Maximum training epochs |
| `--batch_size` | `16` | Mini-batch size |
| `--lr` | `1e-3` | Adam learning rate |
| `--max_len` | `96` | Character sequence length (pad/truncate) |
| `--val_ratio` | `0.2` | Validation split fraction |
| `--seed` | `42` | Random seed (`random`, `numpy`, `torch`) |
| `--patience` | `0` | Early stopping patience (`0` disables) |
| `--device` | auto (`cuda` if available, else `cpu`) | Target device |
| `--save` | `artifacts/models/model.pt` | Output checkpoint path |

Other CLI flags:
- `benchmark`: `--ckpt`, `--runs` (`50`), `--warmup` (`10`), `--device` (`cpu`).
- `export`: `--ckpt`, `--out`, `--no-verify`.
- `verify`: `--onnx`, `--meta`.
- `eda`: `--csv`, `--out-dir`, `--show`.
- `explain`: `--model`, `--csv`, `--out-dir`, `--sample-idx`.

## Checkpoint & ONNX Metadata Schemas

**PyTorch `.pt` checkpoint dict:**
```text
model_state   # PyTorch state_dict for LightPhishAI
vocab         # dict[str, int] mapping char -> token id (<pad>=0, <unk>=1)
max_len       # int URL token sequence length (default 96)
meta_in_dim   # int number of metadata features (default 3)
meta_cols     # list[str] ordered metadata column names
scaler        # {"mins": list[float], "maxs": list[float]}
```

**Companion ONNX `<name>.meta.json`:** same keys except `model_state`.
