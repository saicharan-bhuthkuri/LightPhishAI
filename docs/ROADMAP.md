# Roadmap

Prioritized next steps for evolving LightPhishAI from a reference implementation into a production-ready detector:

1. **Real benchmark dataset:** Replace or supplement `data/toy_data.csv` with a reproducible, diverse dataset of benign and phishing URLs, real screenshots, and metadata (plus train/val/test split with domain-level grouping to prevent leakage).
2. **Pretrained encoder options:** Add optional `transformers` TinyBERT text encoder and `torchvision` MobileNetV2 image encoder behind extras without breaking offline defaults.
3. **ONNX & edge optimization:** Add end-to-end ONNX Runtime parity tests (`PyTorch` vs `ONNX` outputs), INT8 dynamic quantization, and ONNX latency/memory benchmarks on target edge hardware.
4. **Sequence packing for BiGRU:** Evaluate `pack_padded_sequence` (or ONNX-friendly backward masking) so right-to-left GRU states also ignore trailing pad tokens.
5. **CI & security automation:** Add GitHub Actions running `compileall`, `unittest`, `pyrefly`, wheel build, and `pip-audit`, plus a pinned lockfile.
6. **Explainability enhancements:** Extend `explain_shap_lime.py` to support URL-character and image-region attributions in addition to metadata.
7. **Artifact hygiene:** Consider moving legacy binaries (`artifacts/models/model.pt`, `model.onnx`) to releases or Git LFS and regenerating clean artifacts with `.meta.json`.
