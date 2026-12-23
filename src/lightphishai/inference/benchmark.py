import argparse
import os
import time
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch

from lightphishai.inference.infer import load_model
from lightphishai.utils.paths import DEFAULT_DEMO_CKPT


@dataclass
class BenchmarkStats:
    device: str
    params: int
    module_params: Dict[str, int]
    weights_mb: float
    checkpoint_mb: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    runs: int


def benchmark_model(
    ckpt_path: str = DEFAULT_DEMO_CKPT,
    runs: int = 50,
    warmup: int = 10,
    device: str = "cpu",
) -> BenchmarkStats:
    model, tok, dev = load_model(ckpt_path, device=device)
    model.eval()

    core = model.core
    module_params: Dict[str, int] = {
        "text_enc": sum(p.numel() for p in core.text_enc.parameters()),
        "image_enc": sum(p.numel() for p in core.image_enc.parameters()),
        "meta_enc": sum(p.numel() for p in core.meta_enc.parameters()),
        "fusion": sum(p.numel() for p in core.fusion.parameters()),
        "cls": sum(p.numel() for p in core.cls.parameters()),
    }
    param_count = sum(module_params.values())
    weights_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    weights_mb = weights_bytes / (1024 * 1024)
    size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
    meta_dim = len(model.meta_cols) if model.meta_cols is not None else 3

    url_ids = torch.tensor([tok.encode("https://example.org/login")], dtype=torch.long, device=dev)
    img = torch.rand(1, 3, 224, 224, dtype=torch.float32, device=dev)
    meta = torch.zeros(1, meta_dim, dtype=torch.float32, device=dev)

    with torch.no_grad():
        for _ in range(warmup):
            model(url_ids, img, meta)

        latencies_ms: List[float] = []
        for _ in range(runs):
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(url_ids, img, meta)
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    stats = BenchmarkStats(
        device=dev,
        params=param_count,
        module_params=module_params,
        weights_mb=round(weights_mb, 3),
        checkpoint_mb=round(size_mb, 3),
        mean_ms=round(float(arr.mean()), 3),
        p50_ms=round(float(np.percentile(arr, 50)), 3),
        p95_ms=round(float(np.percentile(arr, 95)), 3),
        runs=runs,
    )
    print(f"Device: {stats.device}")
    print(f"Parameters: {stats.params:,} ({stats.module_params})")
    print(f"Weight memory (fp32): {stats.weights_mb:.3f} MB | Checkpoint: {stats.checkpoint_mb:.3f} MB")
    print(
        f"Latency (mean / p50 / p95 over {runs} runs): "
        f"{stats.mean_ms:.3f} ms / {stats.p50_ms:.3f} ms / {stats.p95_ms:.3f} ms"
    )
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Benchmark LightPhishAI checkpoint size and latency.")
    ap.add_argument("--ckpt", default=DEFAULT_DEMO_CKPT, help="Path to .pt checkpoint")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    benchmark_model(args.ckpt, runs=args.runs, warmup=args.warmup, device=args.device)
