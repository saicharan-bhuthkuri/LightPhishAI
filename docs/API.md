# Python API Reference

> **Note:** LightPhishAI is an offline Python package and CLI tool. It does **not** expose an HTTP/REST server, network endpoints, or authentication layer.

## Top-Level Lazy Exports (`lightphishai`)

```python
from lightphishai import (
    CharTokenizer,
    LightPhishAI,
    MinMaxScaler,
    PhishDataset,
    PhishFusionNet,
    benchmark_model,
    export_to_onnx,
    generate_eda_report,
    load_model,
    predict,
    run_explainability,
    train,
    verify_onnx,
)
```

## Core Functions & Classes

| Symbol | Module | Signature / Behavior |
| --- | --- | --- |
| `CharTokenizer` | `lightphishai.data.tokenizer` | `CharTokenizer(vocab=None, max_len=96)`; `.fit(urls)`, `.encode(url) -> List[int]`, `.pad_id -> int`. |
| `MinMaxScaler` | `lightphishai.data.dataset` | `.fit(X)`, `.transform(X) -> np.ndarray`, `.to_dict() -> Dict[str, List[float]]`, `.from_dict(data: Mapping[str, Sequence[float]]) -> MinMaxScaler`. |
| `PhishDataset` | `lightphishai.data.dataset` | `PhishDataset(csv_path=None, tokenizer=None, scaler=None, df=None, meta_cols=DEFAULT_META_COLS, image_dir=IMAGE_PATH, fit_tokenizer=True)`. Yields `(url_ids, img, meta_vec, label, url_str, image_path_str)`. |
| `resolve_image_path` | `lightphishai.data.dataset` | `resolve_image_path(path, image_dir=IMAGE_PATH) -> str`. |
| `load_image` | `lightphishai.data.dataset` | `load_image(path, size=(224, 224), image_dir=IMAGE_PATH, warn_missing=True) -> torch.Tensor` (`[3, H, W]` float32 in `[0, 1]`). |
| `LightPhishAI` | `lightphishai.models.network` | `LightPhishAI(vocab_size, meta_in_dim, url_max_len=96)`; forward `(url_ids, image, metadata) -> (logits, fusion_weights)`. Exposes typed `meta_scaler` and `meta_cols`. |
| `train` | `lightphishai.training.train` | `train(csv_path, epochs=3, batch_size=16, lr=1e-3, device=None, save_path=DEFAULT_MODEL_CKPT, max_len=96, val_ratio=0.2, seed=42, patience=0, meta_cols=DEFAULT_META_COLS) -> str`. Returns saved checkpoint path. |
| `load_model` | `lightphishai.inference.infer` | `load_model(ckpt_path, device=None) -> (model, tokenizer, device)`. Loads with `weights_only=True` and restores `model.meta_scaler` / `model.meta_cols`. |
| `predict` | `lightphishai.inference.infer` | `predict(model, tok, url, image_path, metadata_vec, device=None, scaler=None) -> (label, prob, weights)`. Scales `metadata_vec` automatically if a scaler is attached or provided. |
| `benchmark_model` | `lightphishai.inference.benchmark` | `benchmark_model(ckpt_path, runs=50, warmup=10, device="cpu") -> BenchmarkStats`. |
| `export_to_onnx` | `lightphishai.export.export_onnx` | `export_to_onnx(ckpt_path, onnx_path=None, seq_len=96, meta_in_dim=3, verify=True) -> str`. Writes `.onnx` and `.meta.json`. |
| `verify_onnx` | `lightphishai.export.verify` | `verify_onnx(onnx_path, meta_path=None) -> None`. Checks graph validity, finiteness, and `fusion_weights.sum() ≈ 1.0`. |
| `generate_eda_report` | `lightphishai.analysis.eda_report` | `generate_eda_report(data_path, out_dir=None, show=False, html_report=False) -> None`. |
| `run_explainability` | `lightphishai.analysis.explain_shap_lime` | `run_explainability(model_path, data_csv, out_dir, sample_idx=0) -> None`. |

## Quick Inference Example

```python
from lightphishai import load_model, predict

model, tok, device = load_model("artifacts/models/lightphishai_demo.pt")
label, prob, weights = predict(
    model,
    tok,
    "https://www.university.org/account/78",
    "data/images/img_0.png",
    [1896.7, 1.0, 48.8],
    device,
)
print(label, prob, weights)
```
