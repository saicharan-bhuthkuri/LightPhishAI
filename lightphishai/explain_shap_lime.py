"""
Explainability: SHAP + LIME for your real LightPhishAI model.
Outputs:
  - shap_values.xlsx
  - shap_report.html
  - shap_summary.png
  - lime_report.html
"""

import os
import torch
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer
from sklearn.preprocessing import StandardScaler

# ---------------- CONFIG ----------------
MODEL_PATH = r"C:\Users\avula\slk projects\Mrs. Gaddam Lakshmi\LightPhishAI\lightphishai\model.pt"
DATA_CSV = r"C:\Users\avula\slk projects\Mrs. Gaddam Lakshmi\LightPhishAI\data\toy_data.csv"
OUT_DIR = os.path.join(os.path.dirname(__file__), "explain_outputs_real")
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cpu")

# ---------------- 1) Load model ----------------
print("[INFO] Loading model checkpoint...")
ckpt = torch.load(MODEL_PATH, map_location=device)
vocab = ckpt["vocab"]
meta_in_dim = ckpt["meta_in_dim"]

from lightphishai.model import LightPhishAI
model = LightPhishAI(vocab_size=len(vocab), meta_in_dim=meta_in_dim)
model.load_state_dict(ckpt["model_state"])
model.eval()

print("[INFO] Model loaded successfully!")

# ---------------- 2) Load dataset ----------------
print("[INFO] Loading dataset...")
df = pd.read_csv(DATA_CSV)

# Identify metadata columns (numeric)
exclude = {"label", "url", "image_path"}
meta_cols = [c for c in df.columns if c not in exclude and np.issubdtype(df[c].dtype, np.number)]

if "label" not in df.columns:
    raise RuntimeError("Dataset must contain a 'label' column for evaluation.")

X_meta = df[meta_cols]
y = df["label"]

# ---------------- 3) Normalize metadata ----------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_meta)
print(f"[INFO] Metadata features: {meta_cols}")

# ---------------- 4) Define prediction wrapper ----------------
def predict_fn(meta_np):
    """Predict probability for phishing class using LightPhishAI model."""
    with torch.no_grad():
        meta_t = torch.tensor(meta_np, dtype=torch.float32)
        url_dummy = torch.zeros((meta_t.size(0), 96), dtype=torch.long)
        img_dummy = torch.zeros((meta_t.size(0), 3, 224, 224), dtype=torch.float32)
        
        # Model output (logits, attention_weights)
        logits, _ = model(url_dummy, img_dummy, meta_t)
        
        probs = torch.sigmoid(logits).cpu().numpy().flatten()
    return np.vstack([1 - probs, probs]).T


# ---------------- 5) SHAP explainability ----------------
print("[INFO] Running SHAP explainability...")
explainer = shap.Explainer(lambda x: predict_fn(x)[:, 1], X_scaled, feature_names=meta_cols)
shap_values = explainer(X_scaled)

# Save SHAP values
shap_df = pd.DataFrame(shap_values.values, columns=meta_cols)
shap_df.to_excel(os.path.join(OUT_DIR, "shap_values.xlsx"), index=False)
print(f"[SAVED] shap_values.xlsx")

# Save SHAP summary plot
plt.figure(figsize=(8, 5))
shap.summary_plot(shap_values.values, X_meta, feature_names=meta_cols, show=False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "shap_summary.png"), dpi=150)
plt.close()
print(f"[SAVED] shap_summary.png")

# Save single-sample SHAP force plot
sample_idx = 0
base_value = shap_values.base_values[sample_idx] if hasattr(shap_values, "base_values") else 0
shap_html = shap.force_plot(
    base_value,
    shap_values.values[sample_idx, :],
    X_meta.iloc[sample_idx, :]
)
shap.save_html(os.path.join(OUT_DIR, "shap_report.html"), shap_html)


# ---------------- 6) LIME explainability ----------------
print("[INFO] Running LIME explainability...")
explainer_lime = LimeTabularExplainer(
    training_data=X_scaled,
    feature_names=meta_cols,
    class_names=['Legit', 'Phishing'],
    mode='classification'
)

exp = explainer_lime.explain_instance(
    X_scaled[sample_idx],
    predict_fn,
    num_features=min(10, len(meta_cols))
)
lime_html = exp.as_html()
with open(os.path.join(OUT_DIR, "lime_report.html"), "w", encoding="utf-8") as f:
    f.write(lime_html)
print(f"[SAVED] lime_report.html")

print("\n✅ Explainability completed!")
print("📁 Outputs saved to:", OUT_DIR)
