"""
Explainability: SHAP + LIME for a trained LightPhishAI model.

Conditions metadata attributions on the selected sample's real URL tokens and
webpage screenshot instead of all-zero dummy tensors.

Outputs:
  - shap_values.xlsx
  - shap_report.html
  - shap_summary.png
  - lime_report.html
"""

import argparse
import importlib
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from lightphishai.data.dataset import DEFAULT_META_COLS, MinMaxScaler, load_image
from lightphishai.data.tokenizer import CharTokenizer
from lightphishai.models.network import LightPhishAI
from lightphishai.utils.paths import (
    DEFAULT_CSV_PATH,
    DEFAULT_DEMO_CKPT,
    DEFAULT_IMAGE_DIR,
    REPORTS_DIR,
)

DEFAULT_OUT_DIR = str(REPORTS_DIR / "explainability")


def run_explainability(
    model_path: str = DEFAULT_DEMO_CKPT,
    data_csv: str = DEFAULT_CSV_PATH,
    out_dir: str = DEFAULT_OUT_DIR,
    sample_idx: int = 0,
) -> None:
    try:
        shap = importlib.import_module("shap")
        lime_mod = importlib.import_module("lime.lime_tabular")
        lime_cls = getattr(lime_mod, "LimeTabularExplainer")
    except ImportError as exc:
        raise ImportError(
            "Explainability requires 'shap', 'lime', and 'openpyxl'. "
            "Install with: pip install -e \".[explain]\""
        ) from exc

    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cpu")

    print(f"[INFO] Loading model checkpoint from: {model_path}")
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    vocab = ckpt["vocab"]
    meta_in_dim = int(ckpt["meta_in_dim"])
    max_len = int(ckpt.get("max_len", 96))
    meta_cols = list(ckpt.get("meta_cols") or DEFAULT_META_COLS)

    cfg = ckpt.get("model_config") or {}
    model = LightPhishAI(
        vocab_size=len(vocab),
        meta_in_dim=meta_in_dim,
        url_max_len=max_len,
        dropout=float(cfg.get("dropout", 0.2)),
        fusion_temp=float(cfg.get("fusion_temp", 1.5)),
        modality_dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tok = CharTokenizer(vocab=vocab, max_len=max_len)

    print(f"[INFO] Loading dataset from: {data_csv}")
    df = pd.read_csv(data_csv)
    if "label" not in df.columns:
        raise RuntimeError("Dataset must contain a 'label' column for evaluation.")
    if not (0 <= sample_idx < len(df)):
        raise IndexError(f"sample_idx {sample_idx} out of range for dataset of length {len(df)}.")

    X_meta = df[meta_cols].astype("float32")
    scaler_data = ckpt.get("scaler")
    if scaler_data is not None:
        scaler = MinMaxScaler.from_dict(scaler_data)
    else:
        warnings.warn(
            "Checkpoint has no saved 'scaler'; fitting MinMaxScaler on dataset as fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        scaler = MinMaxScaler().fit(X_meta.values)
    X_scaled = scaler.transform(X_meta.values)
    print(f"[INFO] Metadata features: {meta_cols}")

    row = df.iloc[sample_idx]
    image_dir = os.path.join(os.path.dirname(os.path.abspath(data_csv)), "images")
    if not os.path.isdir(image_dir):
        image_dir = DEFAULT_IMAGE_DIR
    sample_url = torch.tensor([tok.encode(str(row["url"]))], dtype=torch.long, device=device)
    sample_img = load_image(str(row["image_path"]), image_dir=image_dir).unsqueeze(0).to(device)

    with torch.no_grad():
        base_meta = torch.tensor(
            X_scaled[sample_idx : sample_idx + 1], dtype=torch.float32, device=device
        )
        base_logits, base_w = model(sample_url, sample_img, base_meta)
        base_prob = float(torch.sigmoid(base_logits).item())
        print(
            f"[INFO] Sample {sample_idx}: url={row['url']} "
            f"phish_prob={base_prob:.4f} "
            f"attention[text,image,meta]={[round(float(x), 3) for x in base_w.squeeze(0).tolist()]}"
        )

    def predict_fn(meta_np: np.ndarray) -> np.ndarray:
        meta_t = torch.tensor(meta_np, dtype=torch.float32, device=device)
        n = meta_t.size(0)
        url_batch = sample_url.expand(n, -1)
        img_batch = sample_img.expand(n, -1, -1, -1)
        with torch.no_grad():
            logits, _ = model(url_batch, img_batch, meta_t)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
        return np.vstack([1.0 - probs, probs]).T

    print("[INFO] Running SHAP explainability...")
    explainer = shap.Explainer(lambda x: predict_fn(x)[:, 1], X_scaled, feature_names=meta_cols)
    shap_values = explainer(X_scaled)

    shap_df = pd.DataFrame(shap_values.values, columns=meta_cols)
    shap_df.to_excel(os.path.join(out_dir, "shap_values.xlsx"), index=False)
    print("[SAVED] shap_values.xlsx")

    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values.values, X_meta, feature_names=meta_cols, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "shap_summary.png"), dpi=150)
    plt.close()
    print("[SAVED] shap_summary.png")

    base_value = shap_values.base_values[sample_idx] if hasattr(shap_values, "base_values") else 0
    shap_html = shap.force_plot(
        base_value,
        shap_values.values[sample_idx, :],
        X_meta.iloc[sample_idx, :],
    )
    shap.save_html(os.path.join(out_dir, "shap_report.html"), shap_html)
    print("[SAVED] shap_report.html")

    print("[INFO] Running LIME explainability...")
    explainer_lime = lime_cls(
        training_data=X_scaled,
        feature_names=meta_cols,
        class_names=["Legit", "Phishing"],
        mode="classification",
    )
    exp = explainer_lime.explain_instance(
        X_scaled[sample_idx],
        predict_fn,
        num_features=min(10, len(meta_cols)),
    )
    with open(os.path.join(out_dir, "lime_report.html"), "w", encoding="utf-8") as f:
        f.write(exp.as_html())
    print("[SAVED] lime_report.html")

    print(f"\n[SUCCESS] Explainability completed. Outputs saved to: {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run SHAP and LIME explainability on LightPhishAI.")
    ap.add_argument("--model", default=DEFAULT_DEMO_CKPT, help="Path to trained .pt checkpoint")
    ap.add_argument("--csv", default=DEFAULT_CSV_PATH, help="Path to dataset CSV")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory")
    ap.add_argument("--sample-idx", type=int, default=0, help="Row index to explain")
    args = ap.parse_args()
    run_explainability(args.model, args.csv, args.out_dir, args.sample_idx)
