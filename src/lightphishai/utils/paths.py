from pathlib import Path


def _detect_project_root() -> Path:
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "data").exists():
        return candidate
    return Path.cwd()


PROJECT_ROOT: Path = _detect_project_root()
DATA_DIR: Path = PROJECT_ROOT / "data"
DEFAULT_CSV_PATH: str = str(DATA_DIR / "toy_data.csv")
DEFAULT_IMAGE_DIR: str = str(DATA_DIR / "images")

ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
MODELS_DIR: Path = ARTIFACTS_DIR / "models"
REPORTS_DIR: Path = ARTIFACTS_DIR / "reports"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

DEFAULT_DEMO_CKPT: str = str(MODELS_DIR / "lightphishai_demo.pt")
DEFAULT_MODEL_CKPT: str = str(MODELS_DIR / "model.pt")
DEFAULT_ONNX_PATH: str = str(MODELS_DIR / "model.onnx")
