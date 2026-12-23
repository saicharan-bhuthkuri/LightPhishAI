"""Reproducible v0.3.0 experiments for the LightPhishAI IEEE paper (read-only wrt src/)."""

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lightphishai.data.dataset import DEFAULT_META_COLS, MinMaxScaler, PhishDataset
from lightphishai.data.tokenizer import CharTokenizer
from lightphishai.models.network import LightPhishAI
from lightphishai.training.train import _split_dataframe, set_seed

PAPER_DIR = PROJECT_ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
OUT_JSON = PAPER_DIR / "experiment_results.json"
SEEDS = [0, 1, 2]
EPOCHS = 8


def _entropy(w_vec: np.ndarray) -> float:
    s = float(w_vec.sum())
    if s <= 0.0:
        return 0.0
    p = w_vec / s
    return float(-sum(float(x) * math.log(float(x)) for x in p if x > 1e-12))


def _make_loaders(seed: int, batch_size: int = 16):
    df = pd.read_csv(PROJECT_ROOT / "data" / "toy_data.csv")
    train_df, val_df = _split_dataframe(df, val_ratio=0.2, seed=seed)
    meta_cols = list(DEFAULT_META_COLS)
    tok = CharTokenizer(max_len=96)
    tok.fit(train_df["url"].astype(str).tolist())
    scaler = MinMaxScaler().fit(train_df[meta_cols].astype("float32").values)
    img_dir = str(PROJECT_ROOT / "data" / "images")
    train_set = PhishDataset(
        df=train_df, tokenizer=tok, scaler=scaler, meta_cols=meta_cols, image_dir=img_dir, fit_tokenizer=False
    )
    val_set = PhishDataset(
        df=val_df, tokenizer=tok, scaler=scaler, meta_cols=meta_cols, image_dir=img_dir, fit_tokenizer=False
    )
    return (
        tok,
        train_set.meta_in_dim,
        DataLoader(train_set, batch_size=batch_size, shuffle=True),
        DataLoader(val_set, batch_size=batch_size, shuffle=False),
    )


def _apply_mask(u, im, m, active=(True, True, True)):
    if not active[0]:
        u = torch.zeros_like(u)
    if not active[1]:
        im = torch.zeros_like(im)
    if not active[2]:
        m = torch.zeros_like(m)
    return u, im, m


def _train_variant(seed: int, active=(True, True, True), mod_drop_p=0.0, entropy_lambda=0.0, fusion_temp=1.5):
    set_seed(seed)
    tok, meta_dim, train_loader, val_loader = _make_loaders(seed)
    model = LightPhishAI(
        vocab_size=len(tok.vocab),
        meta_in_dim=meta_dim,
        url_max_len=96,
        dropout=0.2,
        fusion_temp=fusion_temp,
        modality_dropout=mod_drop_p if all(active) else 0.0,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    criterion = nn.BCEWithLogitsLoss()

    curve = []
    for ep in range(1, EPOCHS + 1):
        model.train()
        tl, seen = 0.0, 0
        for batch in train_loader:
            u, im, m, y = batch[:4]
            u, im, m = _apply_mask(u, im, m, active)
            opt.zero_grad()
            logits, w = model(u, im, m)
            bce = criterion(logits, y)
            if entropy_lambda > 0.0:
                ent = -(w * torch.log(w.clamp(min=1e-8))).sum(dim=1).mean()
                loss = bce - entropy_lambda * ent
            else:
                loss = bce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += float(bce.item()) * u.size(0)
            seen += u.size(0)
        sched.step()

        model.eval()
        vl, vseen = 0.0, 0
        ys, ps, ws = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                u, im, m, y = batch[:4]
                u, im, m = _apply_mask(u, im, m, active)
                logits, w = model(u, im, m)
                vl += float(criterion(logits, y).item()) * u.size(0)
                vseen += u.size(0)
                ys.append(y.numpy().ravel())
                ps.append(torch.sigmoid(logits).numpy().ravel())
                ws.append(w.numpy())

        y_true = np.concatenate(ys)
        y_prob = np.concatenate(ps)
        y_pred = (y_prob >= 0.5).astype(int)
        w_mean = np.concatenate(ws, axis=0).mean(axis=0)
        auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) >= 2 else float("nan")
        curve.append(
            {
                "epoch": ep,
                "train_loss": tl / max(1, seen),
                "val_loss": vl / max(1, vseen),
                "val_acc": float(accuracy_score(y_true, y_pred)),
                "val_f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "val_auc": auc,
                "w_text": float(w_mean[0]),
                "w_img": float(w_mean[1]),
                "w_meta": float(w_mean[2]),
                "entropy": _entropy(w_mean),
            }
        )
    return curve


def _summarize(runs):
    keys = ["val_loss", "val_acc", "val_f1", "val_auc", "w_text", "w_img", "w_meta", "entropy"]
    out = {}
    for k in keys:
        vals = np.array([r[-1][k] for r in runs], dtype=np.float64)
        out[k] = {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std(ddof=1)), 4)}
    return out


def _plot_architecture():
    fig, ax = plt.subplots(figsize=(6.9, 2.55))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#f4f6f8", ec="#1f2937", lw=1.0, fs=7.5):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08", facecolor=fc, edgecolor=ec, linewidth=lw)
        )
        if sub:
            ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=fs, fontweight="bold", color="#111827", family="serif")
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=fs - 1.15, color="#374151", family="serif")
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color="#111827", family="serif")

    def arrow(x1, y1, x2, y2, lbl="", dx=0.0, dy=0.16):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, linewidth=0.9, color="#1f2937"))
        if lbl:
            ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, lbl, ha="center", va="center", fontsize=6.3, color="#374151", family="serif")

    box(0.12, 2.55, 1.52, 0.72, "URL Tokens", "[B, 96] int64", fc="#eef2ff", ec="#3730a3")
    box(0.12, 1.44, 1.52, 0.72, "Screenshot", "[B, 3, 224, 224]", fc="#ecfdf5", ec="#065f46")
    box(0.12, 0.33, 1.52, 0.72, "Metadata", "[B, 3] MinMax+Clip", fc="#fff7ed", ec="#9a3412")

    box(2.12, 2.55, 2.30, 0.72, "TextEncoderTiny v2", "Conv1d+BiGRU+Mean/Max (98.0k)", fc="#eef2ff", ec="#3730a3")
    box(2.12, 1.44, 2.30, 0.72, "ImageEncoderLite v2", "DSConv+GN+SE+LN (68.1k)", fc="#ecfdf5", ec="#065f46")
    box(2.12, 0.33, 2.30, 0.72, "MetadataEncoderMLP v2", "ResMLP+LN+GELU (4.7k)", fc="#fff7ed", ec="#9a3412")

    box(5.12, 0.90, 1.88, 1.80, "AttentionFusion v2", "LN Proj. D=128\nModDrop + Temp=1.5\n2-Layer Scorer (66.9k)", fc="#f3f4f6", ec="#111827", lw=1.2)
    box(7.55, 1.52, 1.45, 0.92, "ClassifierHead", "LN->64->1\nGELU+Drop (8.6k)", fc="#f3f4f6", ec="#111827", lw=1.1)
    box(9.25, 1.64, 0.65, 0.68, "Prob.", "sigma(z)", fc="#fef2f2", ec="#991b1b")
    box(7.55, 0.42, 2.35, 0.64, "Attention Weights w", "[w_text, w_img, w_meta]", fc="#f9fafb", ec="#4b5563")

    arrow(1.68, 2.91, 2.08, 2.91)
    arrow(1.68, 1.80, 2.08, 1.80)
    arrow(1.68, 0.69, 2.08, 0.69)
    arrow(4.46, 2.91, 5.08, 2.22, "t: 128", dx=0.05, dy=0.23)
    arrow(4.46, 1.80, 5.08, 1.80, "i: 128", dy=0.17)
    arrow(4.46, 0.69, 5.08, 1.38, "m: 64", dx=0.05, dy=-0.24)
    arrow(7.04, 1.98, 7.51, 1.98, "f: 128", dy=0.17)
    arrow(7.04, 1.24, 7.51, 0.78, "w: 3", dx=-0.06, dy=-0.23)
    arrow(9.04, 1.98, 9.21, 1.98)

    plt.tight_layout(pad=0.15)
    plt.savefig(FIG_DIR / "architecture.svg", format="svg", bbox_inches="tight")
    plt.close()


def _plot_results(results):
    plt.rcParams.update({"font.family": "serif", "font.size": 8.0})
    epochs = list(range(1, EPOCHS + 1))
    no_reg = results["raw_curves"]["v2_unreg"]
    full_v3 = results["raw_curves"]["v2_default"]

    def agg(runs, key):
        arr = np.array([[r[e][key] for e in range(EPOCHS)] for r in runs], dtype=np.float64)
        return arr.mean(axis=0), arr.std(axis=0, ddof=1)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.0, 2.25))
    for runs, col, lbl, st in [(no_reg, "#dc2626", "Unreg (T=1.0)", "o-"), (full_v3, "#2563eb", "v0.3.0 Default", "s--")]:
        m, s = agg(runs, "val_loss")
        ax1.plot(epochs, m, st, color=col, lw=1.3, ms=3.0, label=lbl)
        ax1.fill_between(epochs, np.clip(m - s, 0, None), m + s, color=col, alpha=0.16)
    ax1.set_title("(a) Validation BCE Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")
    ax1.set_xticks([1, 2, 4, 6, 8])
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(fontsize=6.4, frameon=True)

    for key, col, lbl, mk in [("w_text", "#4f46e5", "Text", "^-"), ("w_img", "#059669", "Image", "o-"), ("w_meta", "#d97706", "Meta", "s--")]:
        m, s = agg(full_v3, key)
        ax2.plot(epochs, m, mk, color=col, lw=1.25, ms=2.8, label=lbl)
        ax2.fill_between(epochs, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=col, alpha=0.12)
    ax2.set_title("(b) v0.3.0 Default Attention")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Mean Weight")
    ax2.set_xticks([1, 2, 4, 6, 8])
    ax2.set_ylim(-0.04, 1.05)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(fontsize=6.4, frameon=True)

    for runs, col, lbl, st in [(no_reg, "#dc2626", "Unreg (T=1.0)", "o-"), (full_v3, "#2563eb", "v0.3.0 Default", "s--")]:
        m, s = agg(runs, "entropy")
        ax3.plot(epochs, m, st, color=col, lw=1.3, ms=3.0, label=lbl)
        ax3.fill_between(epochs, np.clip(m - s, 0, 1.15), np.clip(m + s, 0, 1.15), color=col, alpha=0.16)
    ax3.axhline(math.log(3), color="#6b7280", linestyle=":", lw=0.9, label="ln 3 max")
    ax3.set_title("(c) Attention Entropy H(w)")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("nats")
    ax3.set_xticks([1, 2, 4, 6, 8])
    ax3.set_ylim(-0.04, 1.18)
    ax3.grid(True, linestyle=":", alpha=0.55)
    ax3.legend(fontsize=6.2, frameon=True)

    plt.tight_layout(w_pad=1.2)
    plt.savefig(FIG_DIR / "multiseed_mitigation.svg", format="svg", bbox_inches="tight")
    plt.close()

    # Ablation chart
    ab_keys = ["url_only", "img_only", "meta_only", "v2_unreg", "v2_moddrop", "v2_entreg", "v2_default"]
    ab_labels = ["URL\nOnly", "Image\nOnly", "Meta\nOnly", "Unreg\nT=1.0", "ModDrop\n0.3", "EntReg\n0.1", "v0.3.0\nDefault"]
    ents = [results["summary"][k]["entropy"]["mean"] for k in ab_keys]
    e_stds = [results["summary"][k]["entropy"]["std"] for k in ab_keys]
    losses = [results["summary"][k]["val_loss"]["mean"] for k in ab_keys]
    l_stds = [results["summary"][k]["val_loss"]["std"] for k in ab_keys]

    x = np.arange(len(ab_labels))
    fig, (bx1, bx2) = plt.subplots(1, 2, figsize=(6.9, 2.2))
    bx1.bar(x, losses, yerr=l_stds, capsize=2.5, color="#3b82f6", edgecolor="#1e3a8a", linewidth=0.6, alpha=0.9)
    bx1.set_xticks(x)
    bx1.set_xticklabels(ab_labels, fontsize=6.4)
    bx1.set_ylabel("Epoch-8 Val BCE Loss")
    bx1.set_title("(a) Validation Loss (3-Seed Mean ± SD)")
    bx1.grid(True, axis="y", linestyle=":", alpha=0.55)

    bx2.bar(x, ents, yerr=e_stds, capsize=2.5, color="#10b981", edgecolor="#065f46", linewidth=0.6, alpha=0.9)
    bx2.axhline(math.log(3), color="#6b7280", linestyle=":", lw=0.9, label="ln 3 max")
    bx2.set_xticks(x)
    bx2.set_xticklabels(ab_labels, fontsize=6.4)
    bx2.set_ylabel("Epoch-8 Entropy H(w) [nats]")
    bx2.set_ylim(0, 1.2)
    bx2.set_title("(b) Attention Entropy (3-Seed Mean ± SD)")
    bx2.grid(True, axis="y", linestyle=":", alpha=0.55)
    bx2.legend(fontsize=6.4, frameon=True)

    plt.tight_layout(w_pad=1.5)
    plt.savefig(FIG_DIR / "ablation_summary.svg", format="svg", bbox_inches="tight")
    plt.close()


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _plot_architecture()
    configs = {
        "url_only": dict(active=(True, False, False), mod_drop_p=0.0, entropy_lambda=0.0, fusion_temp=1.5),
        "img_only": dict(active=(False, True, False), mod_drop_p=0.0, entropy_lambda=0.0, fusion_temp=1.5),
        "meta_only": dict(active=(False, False, True), mod_drop_p=0.0, entropy_lambda=0.0, fusion_temp=1.5),
        "v2_unreg": dict(active=(True, True, True), mod_drop_p=0.0, entropy_lambda=0.0, fusion_temp=1.0),
        "v2_moddrop": dict(active=(True, True, True), mod_drop_p=0.3, entropy_lambda=0.0, fusion_temp=1.5),
        "v2_entreg": dict(active=(True, True, True), mod_drop_p=0.0, entropy_lambda=0.1, fusion_temp=1.5),
        "v2_default": dict(active=(True, True, True), mod_drop_p=0.2, entropy_lambda=0.05, fusion_temp=1.5),
    }

    raw_curves, summary = {}, {}
    for name, kw in configs.items():
        runs = [_train_variant(seed=s, **kw) for s in SEEDS]
        raw_curves[name] = runs
        summary[name] = _summarize(runs)
        sm = summary[name]
        print(
            f"{name:12s} | loss={sm['val_loss']['mean']:.4f}±{sm['val_loss']['std']:.4f} "
            f"acc={sm['val_acc']['mean']:.3f} f1={sm['val_f1']['mean']:.3f} "
            f"w=[{sm['w_text']['mean']:.3f},{sm['w_img']['mean']:.3f},{sm['w_meta']['mean']:.3f}] "
            f"H={sm['entropy']['mean']:.3f}±{sm['entropy']['std']:.3f}",
            flush=True,
        )

    results = {"seeds": SEEDS, "epochs": EPOCHS, "summary": summary, "raw_curves": raw_curves}
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    _plot_results(results)
    print(f"[OK] Saved {OUT_JSON} and updated 3 SVG figures.", flush=True)


if __name__ == "__main__":
    main()
