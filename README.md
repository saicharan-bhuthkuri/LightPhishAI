# LightPhishAI (Reference Implementation)

[![CI](https://github.com/saicharan-bhuthkuri/LightPhishAI/actions/workflows/ci.yml/badge.svg)](https://github.com/saicharan-bhuthkuri/LightPhishAI/actions/workflows/ci.yml)
[![Release](https://github.com/saicharan-bhuthkuri/LightPhishAI/actions/workflows/release.yml/badge.svg)](https://github.com/saicharan-bhuthkuri/LightPhishAI/releases)

Lightweight, offline-runnable **multimodal phishing detection** reference implementation aimed at IoT/edge devices.

It fuses three modalities through adaptive attention to return a binary label (`0` = legitimate, `1` = phishing), phishing probability, and attention weights over `[text, image, metadata]`:

- **URL text**: character-level BiGRU with masked mean-pooling (`TextEncoderTiny`, offline surrogate for TinyBERT).
- **Webpage screenshot**: lightweight CNN (`ImageEncoderLite`, swappable for MobileNetV2).
- **Metadata**: MLP (`MetadataEncoderMLP`) over `domain_age`, `ssl_valid`, and `whois_count`.

## Quick Start (Windows)

```bat
menu.bat                                    :: Interactive menu for all project .bat scripts
install.bat                                 :: Creates .venv and installs only missing core packages
run.bat                                     :: Trains 2-epoch demo -> artifacts\models\lightphishai_demo.pt
run.bat test                                :: Runs unittest smoke tests
scripts\maintenance\check.bat               :: Verifies files, Python, versions & pip check
```

## Project Layout

```text
LightPhishAI/
├── README.md
├── menu.bat                    # Interactive menu discovering & running all .bat scripts
├── install.bat                 # One-click Windows installer
├── run.bat                     # One-click Windows launcher
├── pyproject.toml              # Package metadata, extras & Pyright/Pyrefly config
├── pyrightconfig.json          # VS Code / Pylance config
├── requirements.txt            # Core dependencies
├── .env.example                # Optional runtime env vars (no credentials)
├── .gitignore
├── .github/                    # GitHub Actions CI, auto-release & Dependabot
├── src/lightphishai/           # Core package (data, models, training, inference, export, analysis, utils)
├── scripts/
│   ├── run_demo.py             # Demo entry point
│   ├── check_numerics.py       # Numerical stability audit (FP32/BF16/FP16)
│   ├── release_notes.py        # Version check & changelog extraction for auto-releases
│   ├── env_tools.py            # Stdlib helper CLI for maintenance scripts
│   ├── menu_cli.py             # Interactive menu backend for menu.bat
│   └── maintenance/            # build.bat, clean.bat, update.bat, check.bat, backup.bat, uninstall.bat
├── tests/                      # Unit & integration smoke tests
├── data/                       # toy_data.csv + images/
├── artifacts/                  # models/ (.pt, .onnx) and reports/ (EDA, heatmap)
├── paper/                      # IEEE conference paper in Typst (charged-ieee:0.1.4)
└── docs/                       # Full documentation, CHANGELOG.md & log.md
```

## Maintenance Scripts (`scripts\maintenance\`)

| Script | Purpose |
| --- | --- |
| `scripts\maintenance\build.bat` | Compiles bytecode and builds a wheel package into `dist\` |
| `scripts\maintenance\clean.bat` | Safely removes caches and temp build outputs (preserves data/artifacts/backups) |
| `scripts\maintenance\update.bat` | Checks outdated packages (default) or upgrades core deps within current major version |
| `scripts\maintenance\check.bat` | Validates required files, Python, versions, `pip check`, and optional `pip-audit` |
| `scripts\maintenance\backup.bat` | Creates a timestamped zip backup under `backups\` |
| `scripts\maintenance\uninstall.bat` | Prompts and safely removes `.venv\` and build caches without touching source/data/artifacts |

## Documentation (`docs\`)

- [HOW_TO_RUN.md](docs/HOW_TO_RUN.md) — Quick command cheat sheet
- [INSTALLATION.md](docs/INSTALLATION.md) — Prerequisites, Windows/manual setup, optional extras
- [USAGE.md](docs/USAGE.md) — Modes, CLI commands, CSV format, workflows
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — Package layout, model diagram, data/training flow
- [API.md](docs/API.md) — Python package API reference *(no HTTP/REST server)*
- [CONFIGURATION.md](docs/CONFIGURATION.md) — Config files, env vars, checkpoint & `.meta.json` schemas
- [DEPENDENCIES.md](docs/DEPENDENCIES.md) — Audited core, optional, and build dependencies
- [TESTING.md](docs/TESTING.md) — Unit tests, Pyrefly checks, validation results
- [DEPLOYMENT.md](docs/DEPLOYMENT.md) — Wheel packaging, ONNX edge export & sizing notes
- [SECURITY.md](docs/SECURITY.md) — Security practices, trust boundaries, reporting
- [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) — Common errors, causes, and fixes
- [CONTRIBUTING.md](docs/CONTRIBUTING.md) — Coding standards and contribution workflow
- [CHANGELOG.md](docs/CHANGELOG.md) — Release-level change history
- [log.md](docs/log.md) — Detailed chronological development log
- [FAQ.md](docs/FAQ.md) — Frequently asked questions
- [ROADMAP.md](docs/ROADMAP.md) — Planned improvements and technical priorities
- [paper/main.typ](paper/main.typ) — IEEE conference paper source (`typst compile paper/main.typ paper/main.pdf` → [main.pdf](paper/main.pdf))

## Current Status

- **Version:** `0.3.0` (`v2` model: depthwise-separable `GroupNorm`+SE CNN, masked Conv1d–BiGRU URL encoder, residual `LayerNorm` MLP, temperature-scaled fusion with modality dropout & entropy regularization; `246,308` params, `0.971 MB`, `11.362 ms` mean CPU latency, 0 Pyrefly errors).
- **Demo dataset:** `data/toy_data.csv` is a 60-row synthetic smoke-test dataset — supply a real dataset for genuine evaluation.
