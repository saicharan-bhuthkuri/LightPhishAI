# FAQ

**Why is `val_acc=1.000` after only 2 demo epochs?**
`data/toy_data.csv` has only 60 synthetic rows with byte-identical placeholder PNGs per class and non-overlapping `domain_age` ranges. It verifies the pipeline runs end-to-end, not real-world phishing accuracy.

**Does this actually use TinyBERT?**
No. `TextEncoderTiny` is a lightweight offline character-level BiGRU surrogate so the repo runs with zero Hugging Face downloads. You can swap it for a `transformers`-based TinyBERT in `src/lightphishai/models/encoders.py`.

**Can I run it without a GPU?**
Yes. Training, inference, and benchmarking automatically fall back to CPU when CUDA is unavailable.

**Why are `onnx`, `shap`, `lime`, and `ydata-profiling` optional?**
They are heavy and only needed for specific subcommands. Keeping them optional keeps the core install fast and lightweight.

**Why did `artifacts/models/model.pt` trigger a scaler warning?**
`model.pt` and `model.onnx` are legacy pre-fix artifacts committed before `scaler` and `.meta.json` persistence were added. Retrain and re-export to eliminate the warning.

**Does `clean.bat` or `uninstall.bat` delete my datasets or trained models?**
No. Both preserve `src/`, `scripts/`, `tests/`, `data/`, `artifacts/`, `backups/`, and `docs/`.

**Is there a REST API or web UI?**
No. LightPhishAI is a Python library and CLI tool (see [API.md](API.md)).
