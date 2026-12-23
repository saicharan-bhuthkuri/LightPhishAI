# Usage

## Interactive Menu (`menu.bat`)

Double-click `menu.bat` or run it from any directory to automatically discover all project `.bat` scripts with their purpose and usage instructions:

```bat
menu.bat         :: Interactive menu (number to run, H # for help, R to refresh, Q to quit)
menu.bat --list  :: Print all detected .bat scripts and exit
```

## Windows Runner (`run.bat`)

`run.bat` automatically picks `.venv\Scripts\python.exe` (falling back to system Python), verifies core dependencies, sets `PYTHONUTF8=1` and `PYTHONPATH=src`, and logs runs to `logs\run.log`.

| Command | Action |
| --- | --- |
| `run.bat` or `run.bat demo` | Runs `scripts\run_demo.py` (2 epochs on `data\toy_data.csv` → `artifacts\models\lightphishai_demo.pt`) |
| `run.bat test` | Runs `python -m unittest discover -s tests -v` |
| `run.bat train [flags]` | Runs `lightphishai.training.train` |
| `run.bat benchmark [flags]` | Runs `lightphishai.inference.benchmark` |
| `run.bat export [flags]` | Runs `lightphishai.export.export_onnx` *(requires `onnx`)* |
| `run.bat verify [flags]` | Runs `lightphishai.export.verify` *(requires `onnx`, `onnxruntime`)* |
| `run.bat eda [flags]` | Runs `lightphishai.analysis.eda_report` |
| `run.bat explain [flags]` | Runs `lightphishai.analysis.explain_shap_lime` *(requires `shap`, `lime`, `openpyxl`)* |
| `run.bat help` | Prints usage and examples |

Append `--no-pause` to any `.bat` command for non-interactive execution.

## Dataset Format

Prepare a CSV with these columns (no `NaN` values in metadata or `label`):

```text
url,image_path,domain_age,ssl_valid,whois_count,label
```

- `url`: full URL string (`http://...` or `https://...`).
- `image_path`: absolute path, path relative to repo root (`data/images/img_0.png`), path relative to `<csv_dir>/images`, or filename fallback.
- `domain_age`, `ssl_valid`, `whois_count`: numeric metadata features.
- `label`: `0` (legitimate) or `1` (phishing).

## Common Workflows

### Train on a custom dataset
```bat
run.bat train --csv path\to\dataset.csv --epochs 10 --batch_size 32 --lr 1e-3 --patience 5 --save artifacts\models\model.pt
```

### Benchmark model size and CPU latency
```bat
run.bat benchmark --ckpt artifacts\models\lightphishai_demo.pt --runs 50 --warmup 10
```

### Export and verify ONNX
```bat
run.bat export --ckpt artifacts\models\lightphishai_demo.pt --out artifacts\models\lightphishai.onnx
run.bat verify --onnx artifacts\models\lightphishai.onnx
```
`export` also saves `artifacts\models\lightphishai.meta.json` containing `vocab`, `max_len`, `meta_in_dim`, `meta_cols`, and `scaler`.

### Generate EDA reports
```bat
run.bat eda --csv data\toy_data.csv
```
Pass `--show` to open the missing-values heatmap interactively, or `--out-dir path` to override `artifacts\reports\`.

### Run SHAP & LIME explainability
```bat
run.bat explain --model artifacts\models\lightphishai_demo.pt --csv data\toy_data.csv --sample-idx 0
```
Writes `shap_values.xlsx`, `shap_summary.png`, `shap_report.html`, and `lime_report.html` under `artifacts\reports\explainability\`.

### Maintenance Scripts
```bat
scripts\maintenance\check.bat                       :: Verify files, Python, versions, pip check & optional pip-audit
scripts\maintenance\build.bat --clean               :: Compile bytecode and build wheel into dist\
scripts\maintenance\clean.bat --dry-run             :: Preview cache/build cleanup
scripts\maintenance\update.bat                      :: Check outdated packages without changing anything
scripts\maintenance\update.bat --apply              :: Upgrade core packages within current major version
scripts\maintenance\backup.bat                      :: Create timestamped zip in backups\
scripts\maintenance\uninstall.bat --dry-run         :: Preview safe removal of .venv\ and build outputs
```

For programmatic Python usage, see [API.md](API.md).
