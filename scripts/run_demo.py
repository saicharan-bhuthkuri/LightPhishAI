import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lightphishai.training.train import train
from lightphishai.utils.paths import DEFAULT_CSV_PATH, DEFAULT_DEMO_CKPT

if __name__ == "__main__":
    train(
        csv_path=DEFAULT_CSV_PATH,
        epochs=2,
        batch_size=16,
        lr=1e-3,
        save_path=DEFAULT_DEMO_CKPT,
    )
    print("Saved:", DEFAULT_DEMO_CKPT)
