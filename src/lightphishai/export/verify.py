import argparse
import importlib
import json
import os
from typing import Optional

import numpy as np

from lightphishai.utils.paths import DEFAULT_ONNX_PATH


def verify_onnx(onnx_path: str = DEFAULT_ONNX_PATH, meta_path: Optional[str] = None) -> None:
    try:
        onnx = importlib.import_module("onnx")
        ort = importlib.import_module("onnxruntime")
    except ImportError as exc:
        raise ImportError(
            "ONNX verification requires 'onnx' and 'onnxruntime'. "
            "Install with: pip install -e \".[onnx]\""
        ) from exc

    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")

    seq_len = 96
    meta_in_dim = 3
    if meta_path is None:
        candidate = os.path.splitext(onnx_path)[0] + ".meta.json"
        if os.path.exists(candidate):
            meta_path = candidate
    if meta_path and os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta_info = json.load(f)
        seq_len = int(meta_info.get("max_len", seq_len))
        meta_in_dim = int(meta_info.get("meta_in_dim", meta_in_dim))

    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print(f"[OK] ONNX model is valid: {onnx_path}")
    print("Opset version:", onnx_model.opset_import[0].version)

    sess = ort.InferenceSession(onnx_path)
    print("\nInputs:")
    for inp in sess.get_inputs():
        print(f" - {inp.name} : {inp.shape} ({inp.type})")

    print("\nOutputs:")
    for out in sess.get_outputs():
        print(f" - {out.name} : {out.shape} ({out.type})")

    url_ids = np.zeros((1, seq_len), dtype=np.int64)
    image = np.zeros((1, 3, 224, 224), dtype=np.float32)
    meta = np.zeros((1, meta_in_dim), dtype=np.float32)

    raw_outputs = sess.run(None, {"url_ids": url_ids, "image": image, "metadata": meta})
    outputs = [np.asarray(arr, dtype=np.float32) for arr in raw_outputs]
    for idx, arr in enumerate(outputs):
        if not np.isfinite(arr).all():
            raise ValueError(f"ONNX output {idx} contains non-finite values.")

    weight_sum = float(outputs[1].sum())
    if not np.isclose(weight_sum, 1.0, atol=1e-4):
        raise ValueError(f"Expected fusion_weights to sum to 1.0, got {weight_sum:.6f}")

    print("\n[OK] Inference ran successfully.")
    print("Output shapes:", [list(arr.shape) for arr in outputs])
    print("Fusion weight sum:", f"{weight_sum:.6f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Validate a LightPhishAI ONNX model.")
    ap.add_argument("--onnx", default=DEFAULT_ONNX_PATH, help="Path to .onnx model")
    ap.add_argument("--meta", default=None, help="Optional path to companion .meta.json")
    args = ap.parse_args()
    verify_onnx(args.onnx, meta_path=args.meta)
