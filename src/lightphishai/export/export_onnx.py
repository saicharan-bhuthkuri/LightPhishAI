import json
import os
from typing import Optional

import torch

from lightphishai.models.network import LightPhishAI
from lightphishai.utils.paths import DEFAULT_MODEL_CKPT


def export_to_onnx(
    ckpt_path: str,
    onnx_path: Optional[str] = None,
    seq_len: int = 96,
    meta_in_dim: int = 3,
    verify: bool = True,
) -> str:
    device = "cpu"

    print(f"[INFO] Loading checkpoint from: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

    vocab = ckpt.get("vocab")
    if vocab is None:
        raise KeyError("Checkpoint missing 'vocab' key. Please verify checkpoint contents.")

    seq_len = int(ckpt.get("max_len", seq_len))
    meta_in_dim = int(ckpt.get("meta_in_dim", meta_in_dim))
    cfg = ckpt.get("model_config") or {}
    model_state = ckpt.get("model_state", ckpt)

    print("[INFO] Initializing model...")
    model = LightPhishAI(
        vocab_size=len(vocab),
        meta_in_dim=meta_in_dim,
        url_max_len=seq_len,
        dropout=float(cfg.get("dropout", 0.2)),
        fusion_temp=float(cfg.get("fusion_temp", 1.5)),
        modality_dropout=0.0,
    ).to(device)
    model.load_state_dict(model_state)
    model.eval()

    print("[INFO] Preparing dummy inputs for ONNX export...")
    dummy_url = torch.zeros(1, seq_len, dtype=torch.long)
    dummy_img = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
    dummy_meta = torch.zeros(1, meta_in_dim, dtype=torch.float32)

    if onnx_path is None:
        onnx_path = os.path.splitext(ckpt_path)[0] + ".onnx"

    out_dir = os.path.dirname(os.path.abspath(onnx_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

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
        do_constant_folding=True,
        dynamo=False,
    )

    meta_path = os.path.splitext(onnx_path)[0] + ".meta.json"
    meta_payload = {
        "arch_version": ckpt.get("arch_version"),
        "model_config": cfg,
        "vocab": vocab,
        "max_len": seq_len,
        "meta_in_dim": meta_in_dim,
        "meta_cols": ckpt.get("meta_cols"),
        "scaler": ckpt.get("scaler"),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)

    print(f"[SUCCESS] ONNX model exported to: {onnx_path}")
    print(f"[SUCCESS] Companion metadata saved to: {meta_path}")

    if verify:
        try:
            from lightphishai.export.verify import verify_onnx

            verify_onnx(onnx_path, meta_path=meta_path)
        except ImportError as exc:
            print(f"[WARN] Skipping ONNX verification ({exc}).")

    return onnx_path


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Export a LightPhishAI PyTorch checkpoint to ONNX.")
    ap.add_argument("--ckpt", default=DEFAULT_MODEL_CKPT, help="Path to .pt checkpoint")
    ap.add_argument("--out", default=None, help="Output .onnx path")
    ap.add_argument("--no-verify", action="store_true", help="Skip onnx/onnxruntime validation")
    args = ap.parse_args()

    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found at {args.ckpt}")

    export_to_onnx(args.ckpt, onnx_path=args.out, verify=not args.no_verify)
