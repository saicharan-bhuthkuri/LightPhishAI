import warnings
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from lightphishai.data.dataset import MinMaxScaler, load_image
from lightphishai.data.tokenizer import CharTokenizer
from lightphishai.models.network import ARCH_VERSION, LightPhishAI

DEFAULT_META_CLIP: Tuple[float, float] = (-1.0, 2.0)


def load_model(
    ckpt_path: str,
    device: Optional[str] = None,
) -> Tuple[LightPhishAI, CharTokenizer, str]:
    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=target_device, weights_only=True)

    arch = ckpt.get("arch_version")
    if arch != ARCH_VERSION:
        raise RuntimeError(
            f"Incompatible checkpoint architecture '{arch}' (expected '{ARCH_VERSION}'). "
            "Retrain with 'run.bat train' or 'python scripts/run_demo.py' to produce a v2 checkpoint."
        )

    vocab = ckpt["vocab"]
    meta_in_dim = int(ckpt["meta_in_dim"])
    max_len = int(ckpt.get("max_len", 96))
    cfg = ckpt.get("model_config") or {}

    model = LightPhishAI(
        vocab_size=len(vocab),
        meta_in_dim=meta_in_dim,
        url_max_len=max_len,
        dropout=float(cfg.get("dropout", 0.2)),
        fusion_temp=float(cfg.get("fusion_temp", 1.5)),
        modality_dropout=0.0,  # Disabled during inference
    ).to(target_device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    scaler_data = ckpt.get("scaler")
    if scaler_data is not None:
        model.meta_scaler = MinMaxScaler.from_dict(scaler_data)
    else:
        model.meta_scaler = None
        warnings.warn(
            "Checkpoint does not contain a saved metadata 'scaler'. "
            "Pass a fitted scaler to predict() or retrain to save one.",
            RuntimeWarning,
            stacklevel=2,
        )
    raw_cols = ckpt.get("meta_cols")
    model.meta_cols = list(raw_cols) if raw_cols is not None else None

    tok = CharTokenizer(vocab=vocab, max_len=max_len)
    return model, tok, target_device


def predict(
    model: LightPhishAI,
    tok: CharTokenizer,
    url: str,
    image_path: str,
    metadata_vec: Sequence[float],
    device: Optional[str] = None,
    scaler: Optional[MinMaxScaler] = None,
    clip_range: Optional[Tuple[float, float]] = DEFAULT_META_CLIP,
) -> Tuple[int, float, List[float]]:
    results = predict_batch(
        model=model,
        tok=tok,
        urls=[url],
        image_paths=[image_path],
        metadata_vecs=[metadata_vec],
        device=device,
        scaler=scaler,
        clip_range=clip_range,
    )
    return results[0]


def predict_batch(
    model: LightPhishAI,
    tok: CharTokenizer,
    urls: Sequence[str],
    image_paths: Sequence[str],
    metadata_vecs: Sequence[Sequence[float]],
    device: Optional[str] = None,
    scaler: Optional[MinMaxScaler] = None,
    clip_range: Optional[Tuple[float, float]] = DEFAULT_META_CLIP,
) -> List[Tuple[int, float, List[float]]]:
    if not (len(urls) == len(image_paths) == len(metadata_vecs)):
        raise ValueError("urls, image_paths, and metadata_vecs must have equal length.")
    if not urls:
        return []

    target_device = device if device is not None else str(next(model.parameters()).device)

    meta_arr = np.asarray(metadata_vecs, dtype=np.float32)
    active_scaler = scaler if scaler is not None else model.meta_scaler
    if active_scaler is not None:
        meta_arr = active_scaler.transform(meta_arr, clip_range=clip_range)

    url_ids = torch.tensor([tok.encode(u) for u in urls], dtype=torch.long, device=target_device)
    imgs = torch.stack([load_image(p) for p in image_paths]).to(target_device)
    meta = torch.tensor(meta_arr, dtype=torch.float32, device=target_device)

    model.eval()
    with torch.no_grad():
        logits, w = model(url_ids, imgs, meta)
        probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy().tolist()
        weights_all = w.cpu().numpy().tolist()

    return [
        (1 if float(p) >= 0.5 else 0, float(p), [float(x) for x in w_row])
        for p, w_row in zip(probs, weights_all)
    ]
