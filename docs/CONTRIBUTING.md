# Contributing

## Local Development Setup

1. Run `install.bat --all` (or `pip install -e ".[onnx,explain,eda]"` inside `.venv`).
2. Verify your environment with `scripts\maintenance\check.bat`.

## Coding Standards

- Maintain compatibility with **Python >= 3.9** (use `typing.Union`, `typing.Optional`, `typing.List`, `typing.Mapping` instead of Python 3.10+ `X | Y` syntax in annotations).
- Keep all filesystem paths centralized in `src/lightphishai/utils/paths.py` — never hardcode user-specific directories.
- Keep optional third-party imports (`onnx`, `onnxruntime`, `shap`, `lime`, `ydata_profiling`) dynamic via `importlib.import_module()` so core functionality stays lightweight and type-check clean.
- Always use `torch.load(..., weights_only=True)` when loading checkpoints.
- Use ASCII status tags (`[INFO]`, `[OK]`, `[WARN]`, `[ERROR]`, `[SUCCESS]`) rather than emojis in CLI output for Windows `cp1252` safety.
- Save Windows `.bat` files with CRLF (`\r\n`) line endings.
- Do not add unused dependencies or duplicate implementations.

## Required Checks Before Submitting Changes

1. Run bytecode compilation / build: `build.bat --clean --no-pause`
2. Run tests: `run.bat test --no-pause`
3. Run static type check (if Pyrefly is installed): `pyrefly check --min-severity info`
4. Run environment check: `check.bat --no-pause`
5. Update `log.md` (detailed entry), `CHANGELOG.md` (if release-level), and any affected doc file (`USAGE.md`, `API.md`, `DEPENDENCIES.md`, `CONFIGURATION.md`, etc.).
