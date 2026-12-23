import copy
import math
import os
import random
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from lightphishai.data.dataset import DEFAULT_META_COLS, MinMaxScaler, PhishDataset
from lightphishai.data.tokenizer import CharTokenizer
from lightphishai.models.network import ARCH_VERSION, LightPhishAI
from lightphishai.utils.paths import DEFAULT_CSV_PATH, DEFAULT_MODEL_CKPT


@dataclass
class EvalMetrics:
    loss: float
    acc: float
    precision: float
    recall: float
    f1: float
    entropy: float
    roc_auc: Optional[float] = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _attention_entropy(weights: np.ndarray) -> float:
    total = float(weights.sum())
    if total <= 0.0:
        return 0.0
    probs = weights / total
    return float(-sum(float(p) * math.log(float(p)) for p in probs if p > 1e-12))


def _split_dataframe(
    df: pd.DataFrame,
    val_ratio: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    n = len(df)
    if n < 2 or val_ratio <= 0.0:
        return df.copy(), df.iloc[0:0].copy()

    n_val = max(1, round(n * val_ratio))
    if n_val >= n:
        n_val = n - 1

    labels = np.asarray(df["label"].to_numpy())
    counts = pd.Series(labels).value_counts()
    can_stratify = len(counts) >= 2 and counts.min() >= 2 and n_val >= len(counts)
    stratify = labels if can_stratify else None

    train_df, val_df = train_test_split(
        df,
        test_size=n_val,
        random_state=seed,
        stratify=stratify,
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> EvalMetrics:
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_probs = []
    all_weights = []

    with torch.no_grad():
        for batch in loader:
            url_ids, imgs, meta, y = (t.to(device) for t in batch[:4])
            logits, w = model(url_ids, imgs, meta)
            loss = criterion(logits, y)
            total_loss += float(loss.item()) * url_ids.size(0)
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            all_probs.append(probs)
            all_labels.append(y.cpu().numpy().ravel())
            all_weights.append(w.cpu().numpy())

    total_samples = sum(len(chunk) for chunk in all_labels)
    if total_samples == 0:
        return EvalMetrics(
            loss=0.0, acc=0.0, precision=0.0, recall=0.0, f1=0.0, entropy=0.0, roc_auc=None
        )

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    y_pred = (y_prob >= 0.5).astype(int)
    w_mean = np.concatenate(all_weights, axis=0).mean(axis=0)
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) >= 2 else None

    return EvalMetrics(
        loss=total_loss / total_samples,
        acc=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        entropy=_attention_entropy(w_mean),
        roc_auc=roc_auc,
    )


def train(
    csv_path: str = DEFAULT_CSV_PATH,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 1e-3,
    device: Optional[str] = None,
    save_path: str = DEFAULT_MODEL_CKPT,
    max_len: int = 96,
    val_ratio: float = 0.2,
    seed: int = 42,
    patience: int = 0,
    meta_cols: Sequence[str] = DEFAULT_META_COLS,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.0,
    modality_dropout: float = 0.2,
    entropy_lambda: float = 0.05,
    fusion_temp: float = 1.5,
    dropout: float = 0.2,
    grad_clip: float = 1.0,
) -> str:
    set_seed(seed)
    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {target_device}")

    df = pd.read_csv(csv_path)
    meta_col_list = list(meta_cols)
    required = {"url", "image_path", "label", *meta_col_list}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    # Split BEFORE fitting tokenizer and scaler to avoid data leakage.
    train_df, val_df = _split_dataframe(df, val_ratio=val_ratio, seed=seed)
    csv_dir = os.path.dirname(os.path.abspath(csv_path))

    tok = CharTokenizer(max_len=max_len)
    tok.fit(train_df["url"].astype(str).tolist())

    scaler = MinMaxScaler().fit(train_df[meta_col_list].astype("float32").values)

    train_set = PhishDataset(
        df=train_df,
        tokenizer=tok,
        scaler=scaler,
        meta_cols=meta_col_list,
        image_dir=os.path.join(csv_dir, "images"),
        fit_tokenizer=False,
    )
    val_set = PhishDataset(
        df=val_df,
        tokenizer=tok,
        scaler=scaler,
        meta_cols=meta_col_list,
        image_dir=os.path.join(csv_dir, "images"),
        fit_tokenizer=False,
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    model = LightPhishAI(
        vocab_size=len(tok.vocab),
        meta_in_dim=train_set.meta_in_dim,
        url_max_len=max_len,
        dropout=dropout,
        fusion_temp=fusion_temp,
        modality_dropout=modality_dropout,
    ).to(target_device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    criterion = nn.BCEWithLogitsLoss()

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0

        for batch in train_loader:
            url_ids, imgs, meta, y = (t.to(target_device) for t in batch[:4])
            y_smooth = y * (1.0 - label_smoothing) + 0.5 * label_smoothing if label_smoothing > 0.0 else y
            opt.zero_grad()
            logits, w = model(url_ids, imgs, meta)
            bce = criterion(logits, y_smooth)
            if entropy_lambda > 0.0:
                w32 = w.float().clamp(min=1e-12)
                ent = -(w32 * torch.log(w32)).sum(dim=1).mean()
                loss = bce - entropy_lambda * ent.to(bce.dtype)
            else:
                loss = bce
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            batch_n = url_ids.size(0)
            total_loss += float(bce.item()) * batch_n
            seen += batch_n

        scheduler.step()
        train_loss = total_loss / max(1, seen)

        if len(val_set) > 0:
            metrics = _evaluate(model, val_loader, criterion, target_device)
            auc_str = f"{metrics.roc_auc:.3f}" if metrics.roc_auc is not None else "n/a"
            print(
                f"Epoch {epoch}/{epochs}: train_loss={train_loss:.4f} "
                f"val_loss={metrics.loss:.4f} val_acc={metrics.acc:.3f} "
                f"val_p={metrics.precision:.3f} val_r={metrics.recall:.3f} "
                f"val_f1={metrics.f1:.3f} val_auc={auc_str} val_H={metrics.entropy:.3f}"
            )
            if metrics.loss < best_loss:
                best_loss = metrics.loss
                best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if patience > 0 and epochs_no_improve >= patience:
                    print(f"Early stopping at epoch {epoch} (patience={patience}).")
                    break
        else:
            best_state = copy.deepcopy(model.state_dict())
            print(f"Epoch {epoch}/{epochs}: train_loss={train_loss:.4f} (no validation split)")

    save_dir = os.path.dirname(os.path.abspath(save_path))
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    torch.save(
        {
            "arch_version": ARCH_VERSION,
            "model_config": model.model_config,
            "model_state": best_state,
            "vocab": tok.vocab,
            "max_len": tok.max_len,
            "meta_in_dim": train_set.meta_in_dim,
            "meta_cols": meta_col_list,
            "scaler": scaler.to_dict(),
        },
        save_path,
    )

    print(f"[SUCCESS] Model saved to: {save_path}")
    return save_path


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Train LightPhishAI v2 on a CSV dataset.")
    ap.add_argument("--csv", default=DEFAULT_CSV_PATH, help="Path to dataset CSV file")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--modality_dropout", type=float, default=0.2)
    ap.add_argument("--entropy_lambda", type=float, default=0.05)
    ap.add_argument("--fusion_temp", type=float, default=1.5)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--max_len", type=int, default=96)
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=0, help="Early stopping patience (0 disables)")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--save", type=str, default=DEFAULT_MODEL_CKPT)
    args = ap.parse_args()

    train(
        csv_path=args.csv,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        save_path=args.save,
        max_len=args.max_len,
        val_ratio=args.val_ratio,
        seed=args.seed,
        patience=args.patience,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        modality_dropout=args.modality_dropout,
        entropy_lambda=args.entropy_lambda,
        fusion_temp=args.fusion_temp,
        dropout=args.dropout,
        grad_clip=args.grad_clip,
    )
