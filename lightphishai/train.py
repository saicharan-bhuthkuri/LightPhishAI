import os, math, time, sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

# -----------------------------
# Fix: Ensure project root is in sys.path
# -----------------------------
FILE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(FILE_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Now imports will work
from lightphishai.tokenizer import CharTokenizer
from lightphishai.dataset import PhishDataset, MinMaxScaler
from lightphishai.model import LightPhishAI

# -----------------------------
# Default CSV path (your dataset)
# -----------------------------
DEFAULT_CSV_PATH = "C:/Users/avula/slk projects/Mrs. Gaddam Lakshmi/LightPhishAI/data/toy_data.csv"


def train(csv_path: str = DEFAULT_CSV_PATH, epochs: int = 3,
          batch_size: int = 16, lr: float = 1e-3,
          device: str = None, save_path: str = "model.pt"):

    # device setup
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # init tokenizer + dataset
    tok = CharTokenizer(max_len=96)
    dset = PhishDataset(csv_path, tokenizer=tok)

    # split train/val (80/20)
    n = len(dset)
    n_train = int(0.8 * n)
    n_val = n - n_train
    train_set, val_set = random_split(
        dset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    # init model
    model = LightPhishAI(
        vocab_size=len(tok.vocab),
        meta_in_dim=dset.meta_in_dim
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    # training loop
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            # Handle dataset returning dicts or tuples
            if isinstance(batch, dict):
                url_ids = batch['url_ids'].to(device)
                imgs = batch['imgs'].to(device)
                meta = batch['meta'].to(device)
                y = batch['label'].to(device)
            else:
                # unpack first 4 elements only
                url_ids, imgs, meta, y = batch[:4]
                url_ids = url_ids.to(device)
                imgs = imgs.to(device)
                meta = meta.to(device)
                y = y.to(device)

            opt.zero_grad()
            logits, _ = model(url_ids, imgs, meta)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * url_ids.size(0)

        train_loss = total_loss / len(train_loader.dataset)

        # validation
        model.eval()
        val_loss, correct, count = 0.0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                if isinstance(batch, dict):
                    url_ids = batch['url_ids'].to(device)
                    imgs = batch['imgs'].to(device)
                    meta = batch['meta'].to(device)
                    y = batch['label'].to(device)
                else:
                    url_ids, imgs, meta, y = batch[:4]
                    url_ids = url_ids.to(device)
                    imgs = imgs.to(device)
                    meta = meta.to(device)
                    y = y.to(device)

                logits, _ = model(url_ids, imgs, meta)
                loss = criterion(logits, y)
                val_loss += loss.item() * url_ids.size(0)

                probs = torch.sigmoid(logits)
                preds = (probs >= 0.5).float()
                correct += (preds == y).sum().item()
                count += y.numel()

        val_loss /= len(val_loader.dataset)
        acc = correct / count if count else 0.0
        print(f"Epoch {epoch}: train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_acc={acc:.3f}")

    # save model
    torch.save({
        "model_state": model.state_dict(),
        "vocab": tok.vocab,
        "meta_in_dim": dset.meta_in_dim
    }, save_path)

    print(f"\n✅ Model saved to: {save_path}")
    return save_path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV_PATH,
                    help="Path to dataset CSV file")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--save", type=str, default="model.pt")
    args = ap.parse_args()

    train(args.csv, args.epochs, args.batch_size, args.lr, save_path=args.save)
