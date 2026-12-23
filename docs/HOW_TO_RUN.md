# How to Run (Quick Commands)

Concise command cheat sheet for LightPhishAI. For full details, see [INSTALLATION.md](INSTALLATION.md) and [USAGE.md](USAGE.md).

## Windows One-Click Scripts

```bat
menu.bat         :: Interactive menu for all project .bat scripts
install.bat      :: Create .venv, install missing core deps & link src/
run.bat          :: Run 2-epoch demo -> artifacts\models\lightphishai_demo.pt
run.bat test     :: Run smoke test suite
```

## Manual Setup

Makes `python -m lightphishai.*` work from anywhere:

```bash
pip install -r requirements.txt
pip install -e . --no-build-isolation --no-deps
```

## Python Commands

**Run smoke tests:**
```bash
python -m unittest discover -s tests -v
```

**Run the demo** (trains for 2 epochs and saves `artifacts/models/lightphishai_demo.pt`):
```bash
python scripts/run_demo.py
```

**Train on your own CSV** (columns: `url,image_path,domain_age,ssl_valid,whois_count,label`):
```bash
python -m lightphishai.training.train --csv path/to/your.csv --epochs 10 --batch_size 32 --lr 1e-3 --patience 5 --save artifacts/models/model.pt
```

**Benchmark size and latency:**
```bash
python -m lightphishai.inference.benchmark --ckpt artifacts/models/lightphishai_demo.pt --runs 50 --warmup 10
```

**Export & verify ONNX** (requires `pip install -e ".[onnx]"`):
```bash
python -m lightphishai.export.export_onnx --ckpt artifacts/models/lightphishai_demo.pt --out artifacts/models/lightphishai.onnx
python -m lightphishai.export.verify --onnx artifacts/models/lightphishai.onnx
```

**Explainability** (requires `pip install -e ".[explain]"`):
```bash
python -m lightphishai.analysis.explain_shap_lime --model artifacts/models/lightphishai_demo.pt --csv data/toy_data.csv --sample-idx 0
```

**EDA report** (`ydata-profiling` optional for HTML):
```bash
python -m lightphishai.analysis.eda_report --csv data/toy_data.csv
```
