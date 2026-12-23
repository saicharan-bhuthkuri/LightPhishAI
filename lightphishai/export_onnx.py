import os
import sys
import torch

# -------------------------------
# Path setup
# -------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(script_dir, ".."))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from lightphishai.model import LightPhishAI

# -------------------------------
# Export function
# -------------------------------
def export_to_onnx(
    ckpt_path: str,
    onnx_path: str = None,
    seq_len: int = 96,
    meta_in_dim: int = 3
):
    device = "cpu"

    # Load checkpoint
    print(f"[INFO] Loading checkpoint from: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)

    # Extract checkpoint components
    vocab = ckpt.get("vocab", None)
    meta_in_dim = ckpt.get("meta_in_dim", meta_in_dim)
    model_state = ckpt.get("model_state", ckpt)

    if vocab is None:
        raise KeyError("Checkpoint missing 'vocab' key. Please verify model.pt contents.")

    # Initialize model
    print("[INFO] Initializing model...")
    model = LightPhishAI(vocab_size=len(vocab), meta_in_dim=meta_in_dim).to(device)
    model.load_state_dict(model_state)
    model.eval()

    # Prepare dummy inputs
    print("[INFO] Preparing dummy inputs for ONNX export...")
    dummy_url = torch.zeros(1, seq_len, dtype=torch.long)
    dummy_img = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
    dummy_meta = torch.zeros(1, meta_in_dim, dtype=torch.float32)

    # Determine ONNX output path
    if onnx_path is None:
        onnx_path = os.path.splitext(ckpt_path)[0] + ".onnx"

    # Export model
    print(f"[INFO] Exporting model to ONNX at: {onnx_path}")
    torch.onnx.export(
        model,
        (dummy_url, dummy_img, dummy_meta),
        onnx_path,
        input_names=["url_ids", "image", "metadata"],
        output_names=["logits", "fusion_weights"],
        opset_version=18,
        dynamic_axes={
            "url_ids": {0: "batch"},
            "image": {0: "batch"},
            "metadata": {0: "batch"},
            "logits": {0: "batch"},
            "fusion_weights": {0: "batch"},
        },
        do_constant_folding=False,
        dynamo=False,
    )

    print(f"[SUCCESS] ONNX model exported successfully to: {onnx_path}")
    return onnx_path


# -------------------------------
# Auto-run when executed
# -------------------------------
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = os.path.join(script_dir, "model.pt")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"❌ model.pt not found at {ckpt_path}")

    export_to_onnx(ckpt_path)
