# Architecture

## Directory Layout

```text
LightPhishAI/
├── README.md / install.bat / run.bat
├── pyproject.toml / pyrightconfig.json / requirements.txt / .env.example / .gitignore
├── src/lightphishai/
│   ├── __init__.py                 # Lazy top-level exports
│   ├── data/
│   │   ├── tokenizer.py            # CharTokenizer (char-level URL encoding)
│   │   └── dataset.py              # PhishDataset, MinMaxScaler, image loading
│   ├── models/
│   │   ├── encoders.py             # TextEncoderTiny, ImageEncoderLite, MetadataEncoderMLP, AttentionFusion, ClassifierHead
│   │   └── network.py              # PhishFusionNet, LightPhishAI wrapper
│   ├── training/
│   │   └── train.py                # Leak-free stratified split, EvalMetrics, training loop & CLI
│   ├── inference/
│   │   ├── infer.py                # load_model(), predict() with automatic scaling
│   │   └── benchmark.py            # BenchmarkStats, parameter count, size & latency
│   ├── export/
│   │   ├── export_onnx.py          # ONNX export + companion .meta.json
│   │   └── verify.py               # ONNX checker + runtime finiteness/normalization check
│   ├── analysis/
│   │   ├── eda_report.py           # Plain-English Markdown report, PNG charts, Excel stats & optional HTML
│   │   └── explain_shap_lime.py    # SHAP & LIME metadata attributions on real URL/image
│   └── utils/
│       └── paths.py                # Single source of truth for repo/data/artifact paths
├── scripts/
│   ├── run_demo.py                 # Quickstart demo runner
│   ├── env_tools.py                # Stdlib helper CLI for maintenance scripts
│   └── maintenance/                # build.bat, clean.bat, update.bat, check.bat, backup.bat, uninstall.bat
├── tests/test_smoke.py             # unittest smoke & integration tests
├── data/                           # toy_data.csv + images/img_0.png..img_59.png
├── artifacts/                      # models/ (.pt, .onnx) and reports/ (EDA, heatmap)
└── docs/                           # Project docs, HOW_TO_RUN.md, CHANGELOG.md & log.md
```

## Model Architecture

```mermaid
flowchart LR
    U["URL IDs [B, 96]"] --> TE["TextEncoderTiny (Emb + BiGRU + Masked Mean Pool)"]
    I["Screenshot [B, 3, 224, 224]"] --> IE["ImageEncoderLite (4x Conv-BN-ReLU + AvgPool)"]
    M["Metadata [B, 3] (MinMax-scaled)"] --> ME["MetadataEncoderMLP (Linear-ReLU-Linear-ReLU)"]
    TE -->|"t [B, 128]"| AF["AttentionFusion (Project -> D=128, Softmax Weights)"]
    IE -->|"i [B, 128]"| AF
    ME -->|"m [B, 64]"| AF
    AF -->|"fused [B, 128]"| CH["ClassifierHead (Linear 64 -> ReLU -> Dropout 0.2 -> Linear 1)"]
    AF -->|"fusion_weights [B, 3]"| W["Attention over [text, image, metadata]"]
    CH -->|"logits [B, 1]"| P["Sigmoid -> Phishing Probability"]
```

- **Parameter count (demo vocab size 40, `meta_in_dim=3`):** `365,764`
- **Checkpoint size:** `~1.417 MB`
- **Masked pooling:** `TextEncoderTiny` masks out `<pad>` positions (`pad_idx = 0`) using `lengths = mask.sum(dim=1).clamp(min=1.0)` so short URLs are not diluted and all-pad inputs return zeros instead of `NaN`.

## Execution Flows

### Leak-Free Training Flow
1. `train()` reads CSV and validates required columns.
2. Stratified `train_test_split` partitions `train_df` and `val_df` *before* any fitting.
3. `CharTokenizer` and `MinMaxScaler` fit **strictly on `train_df`**.
4. Both splits share the fitted tokenizer and scaler via `PhishDataset(..., fit_tokenizer=False)`.
5. Each epoch computes `val_loss`, `val_acc`, `val_precision`, `val_recall`, `val_f1`, and `val_roc_auc` (guarded when validation has a single class).
6. Lowest-`val_loss` state dict is saved alongside `vocab`, `max_len`, `meta_in_dim`, `meta_cols`, and `scaler` (`mins`/`maxs`).

### Inference & ONNX Export Flow
- **PyTorch (`infer.py`):** `load_model()` uses `torch.load(..., weights_only=True)`, reconstructs `LightPhishAI`, restores `meta_scaler` and `meta_cols`, and `predict()` automatically scales raw metadata before inference.
- **ONNX (`export_onnx.py`):** exports `(url_ids, image, metadata) -> (logits, fusion_weights)` plus a companion `<name>.meta.json` so edge runtimes can reproduce exact tokenization and scaling without PyTorch.

### Lazy Subpackage Imports
`src/lightphishai/__init__.py` and the `training`, `inference`, `export`, and `analysis` subpackage `__init__.py` files use `__getattr__` lazy loading to keep startup fast and avoid `runpy` `RuntimeWarning` messages when invoking `python -m lightphishai.<pkg>.<mod>`.
