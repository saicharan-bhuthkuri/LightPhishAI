"""Comprehensive numerical-stability diagnostic for LightPhishAI (FP32 / BF16 / FP16)."""

import argparse
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lightphishai.data.dataset import DEFAULT_META_COLS, MinMaxScaler, PhishDataset
from lightphishai.data.tokenizer import CharTokenizer
from lightphishai.inference.infer import load_model
from lightphishai.models.network import LightPhishAI
from lightphishai.training.train import _split_dataframe, set_seed

FP32_TINY = torch.finfo(torch.float32).tiny
_WIN_ILLEGAL_INSTRUCTION_CODES = {0xC000001D, 0xC000001D - (1 << 32)}


def _run_precision_case(dtype_name: str, ckpt_path: str) -> int:
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype_name]
    model, tok, _ = load_model(ckpt_path, device="cpu")
    mt = LightPhishAI(vocab_size=len(tok.vocab), meta_in_dim=3).to(dtype=dt)
    mt.load_state_dict({k: v.to(dtype=dt) for k, v in model.state_dict().items()})
    mt.eval()
    u_test = torch.tensor([tok.encode("https://www.university.org/account/78"), [0] * 96], dtype=torch.long)
    im_test = torch.rand(2, 3, 224, 224, dtype=dt)
    m_test = torch.tensor([[0.5, 1.0, 0.5], [0.0, 0.0, 0.0]], dtype=dt)
    with torch.no_grad():
        z, w = mt(u_test, im_test, m_test)
    fin = bool(torch.isfinite(z).all() and torch.isfinite(w).all())
    print(f"  {dtype_name} fwd: finite={fin} z={z.squeeze(-1).tolist()} w0={[round(x, 4) for x in w[0].tolist()]} w1={[round(x, 4) for x in w[1].tolist()]}")
    mt.train()
    u_tr = u_test[:1]
    im_tr = im_test[:1]
    m_tr = m_test[:1]
    y_tr = torch.tensor([[1.0]], dtype=dt)
    z_tr, w_tr = mt(u_tr, im_tr, m_tr)
    bce = nn.functional.binary_cross_entropy_with_logits(z_tr, y_tr)
    ent = -(w32 := w_tr.float().clamp(min=1e-12)) * torch.log(w32)
    loss_tr = bce - 0.05 * ent.sum(dim=1).mean().to(bce.dtype)
    loss_tr.backward()
    bad_g = sum(
        1 for p in mt.parameters() if p.grad is not None and not bool(torch.isfinite(p.grad).all())
    )
    print(f"  {dtype_name} bwd: loss={float(loss_tr.item()):.4f} finite_loss={bool(torch.isfinite(loss_tr))} non_finite_grad_tensors={bad_g}")
    return 0 if (fin and bool(torch.isfinite(loss_tr)) and bad_g == 0) else 1


def inspect_tensor(t: torch.Tensor) -> Dict[str, float]:
    tf = t.detach().float()
    nan = float(torch.isnan(tf).sum().item())
    inf = float(torch.isinf(tf).sum().item())
    finite = tf[torch.isfinite(tf)]
    if finite.numel() == 0:
        return {"abs_max": 0.0, "abs_min_nz": 0.0, "subnormal": 0.0, "zero_frac": 0.0, "nan": nan, "inf": inf}
    nz = finite.abs()
    nz = nz[nz > 0]
    abs_min_nz = float(nz.min().item()) if nz.numel() else 0.0
    subnormal = float(((finite.abs() > 0) & (finite.abs() < FP32_TINY)).sum().item())
    return {
        "abs_max": float(finite.abs().max().item()),
        "abs_min_nz": abs_min_nz,
        "subnormal": subnormal,
        "zero_frac": float((finite == 0).float().mean().item()),
        "nan": nan,
        "inf": inf,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Numerical-stability diagnostic for LightPhishAI.")
    ap.add_argument("--probe-dtype", choices=["fp32", "bf16", "fp16"], default=None, help=argparse.SUPPRESS)
    ap.add_argument("--ckpt", default=str(PROJECT_ROOT / "artifacts" / "models" / "lightphishai_demo.pt"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.probe_dtype is not None:
        return _run_precision_case(args.probe_dtype, args.ckpt)

    ckpt_path = args.ckpt
    csv_path = str(PROJECT_ROOT / "data" / "toy_data.csv")
    img_dir = str(PROJECT_ROOT / "data" / "images")

    print("=== 1. TRAINED DEMO CHECKPOINT WEIGHTS (FP32) ===")
    model, tok, _ = load_model(ckpt_path, device="cpu")
    w_stats: List[Tuple[str, Dict[str, float]]] = []
    w_issues = 0
    for name, p in model.named_parameters():
        st = inspect_tensor(p)
        w_stats.append((name, st))
        if st["nan"] or st["inf"] or st["subnormal"] or st["abs_max"] > 1e3:
            w_issues += 1
            print(f"  [ISSUE] {name}: {st}")
    max_w = max(s["abs_max"] for _, s in w_stats)
    min_nz_w = min(s["abs_min_nz"] for _, s in w_stats if s["abs_min_nz"] > 0)
    sub_w = int(sum(s["subnormal"] for _, s in w_stats))
    print(f"Param tensors: {len(w_stats)} | issues: {w_issues} | max|w|={max_w:.4e} | min_nz|w|={min_nz_w:.4e} | subnormal={sub_w}")
    for n, s in sorted(w_stats, key=lambda x: -x[1]["abs_max"])[:5]:
        print(f"  top |w| {n}: abs_max={s['abs_max']:.4e} min_nz={s['abs_min_nz']:.4e} zero_frac={s['zero_frac']:.3f}")

    print("\n=== 2. ACTIVATIONS ON REAL DATASET (FP32) ===")
    dset = PhishDataset(csv_path, tokenizer=tok, scaler=model.meta_scaler, image_dir=img_dir, fit_tokenizer=False)
    loader = DataLoader(dset, batch_size=16, shuffle=False)
    act_stats: Dict[str, Dict[str, float]] = {}

    def make_hook(name: str):
        def hook(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if isinstance(t, torch.Tensor):
                st = inspect_tensor(t)
                prev = act_stats.get(name)
                if prev is None:
                    act_stats[name] = st
                else:
                    prev["abs_max"] = max(prev["abs_max"], st["abs_max"])
                    prev["nan"] += st["nan"]
                    prev["inf"] += st["inf"]
                    prev["subnormal"] += st["subnormal"]
                    prev["zero_frac"] = max(prev["zero_frac"], st["zero_frac"])
                    if st["abs_min_nz"] > 0 and (prev["abs_min_nz"] == 0 or st["abs_min_nz"] < prev["abs_min_nz"]):
                        prev["abs_min_nz"] = st["abs_min_nz"]
        return hook

    hooks = [m.register_forward_hook(make_hook(n)) for n, m in model.named_modules() if len(list(m.children())) == 0]
    model.eval()
    with torch.no_grad():
        for b in loader:
            model(b[0], b[1], b[2])
    for h in hooks:
        h.remove()

    act_issues = [(n, s) for n, s in act_stats.items() if s["nan"] or s["inf"] or s["subnormal"] or s["abs_max"] > 1e3]
    print(f"Leaf modules hooked: {len(act_stats)} | issues: {len(act_issues)}")
    for n, s in act_issues:
        print(f"  [ISSUE] {n}: {s}")
    print(f"Global max|act|={max(s['abs_max'] for s in act_stats.values()):.4e}")
    for n, s in sorted(act_stats.items(), key=lambda x: -x[1]["abs_max"])[:6]:
        print(f"  top |act| {n}: abs_max={s['abs_max']:.4e} min_nz={s['abs_min_nz']:.4e} nan={int(s['nan'])} inf={int(s['inf'])} sub={int(s['subnormal'])}")

    print("\n=== 3. TRAINING GRADIENTS, LOSS & WEIGHTS (FP32, 10 EPOCHS, seed=42) ===")
    set_seed(42)
    df = pd.read_csv(csv_path)
    tr_df, _ = _split_dataframe(df, 0.2, 42)
    t2 = CharTokenizer(max_len=96)
    t2.fit(tr_df["url"].astype(str).tolist())
    sc2 = MinMaxScaler().fit(tr_df[list(DEFAULT_META_COLS)].astype("float32").values)
    tr_ds = PhishDataset(df=tr_df, tokenizer=t2, scaler=sc2, image_dir=img_dir, fit_tokenizer=False)
    tr_ld = DataLoader(tr_ds, batch_size=16, shuffle=True)
    m2 = LightPhishAI(vocab_size=len(t2.vocab), meta_in_dim=3, modality_dropout=0.2, fusion_temp=1.5)
    opt = torch.optim.AdamW(m2.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()

    max_g_global, min_g_global = 0.0, float("inf")
    nan_g, inf_g, sub_g = 0, 0, 0
    exploding: List[Tuple[int, str, float]] = []
    vanishing: List[Tuple[int, str, float]] = []

    for ep in range(1, 11):
        m2.train()
        ep_max_g, ep_min_layer_g, ep_max_norm = 0.0, float("inf"), 0.0
        last_logit_abs, last_w_min, last_loss = 0.0, 1.0, 0.0
        for b in tr_ld:
            u, im, m, y = b[:4]
            opt.zero_grad()
            logits, w = m2(u, im, m)
            bce = crit(logits, y)
            ent = -(w32 := w.float().clamp(min=1e-12)) * torch.log(w32)
            loss = bce - 0.05 * ent.sum(dim=1).mean().to(bce.dtype)
            loss.backward()
            total_sq = 0.0
            for name, p in m2.named_parameters():
                if p.grad is None:
                    continue
                st = inspect_tensor(p.grad)
                nan_g += int(st["nan"])
                inf_g += int(st["inf"])
                sub_g += int(st["subnormal"])
                gmax = st["abs_max"]
                total_sq += float(p.grad.detach().float().pow(2).sum().item())
                ep_max_g = max(ep_max_g, gmax)
                max_g_global = max(max_g_global, gmax)
                if 0.0 < gmax < ep_min_layer_g:
                    ep_min_layer_g = gmax
                if 0.0 < gmax < min_g_global:
                    min_g_global = gmax
                if gmax > 10.0:
                    exploding.append((ep, name, round(gmax, 4)))
                if 0.0 < gmax < 1e-7:
                    vanishing.append((ep, name, gmax))
            ep_max_norm = max(ep_max_norm, math.sqrt(total_sq))
            last_logit_abs = float(logits.detach().abs().max().item())
            last_w_min = float(w.detach().min().item())
            last_loss = float(loss.detach().item())
            torch.nn.utils.clip_grad_norm_(m2.parameters(), 1.0)
            opt.step()
        if ep in (1, 2, 5, 10):
            print(
                f"  Ep {ep:2d}: loss={last_loss:.4f} max|grad|={ep_max_g:.4e} "
                f"min_layer_max|grad|={ep_min_layer_g:.4e} pre_clip_norm={ep_max_norm:.4e} "
                f"max|logit|={last_logit_abs:.3f} min(w)={last_w_min:.4e}"
            )
    print(f"GLOBAL GRADS: max|grad|={max_g_global:.4e} min_layer_max|grad|={min_g_global:.4e} nan={nan_g} inf={inf_g} subnormal={sub_g}")
    print(f"Exploding layer grads (>10): {len(exploding)} | Vanishing layer grads (<1e-7): {len(vanishing)}")
    if exploding:
        print("  exploding sample:", exploding[:5])
    if vanishing:
        print("  vanishing sample:", vanishing[:5])

    print("\n=== 4. EDGE-CASE STRESS TESTS (FP32) ===")
    model.eval()
    cases = {
        "all_pad_url": (torch.zeros(1, 96, dtype=torch.long), torch.rand(1, 3, 224, 224), torch.zeros(1, 3)),
        "all_zero_img": (torch.tensor([tok.encode("https://a.org")]), torch.zeros(1, 3, 224, 224), torch.tensor([[0.5, 0.5, 0.5]])),
        "all_one_img": (torch.tensor([tok.encode("https://a.org")]), torch.ones(1, 3, 224, 224), torch.tensor([[0.5, 0.5, 0.5]])),
        "raw_meta_1e6": (torch.tensor([tok.encode("https://a.org")]), torch.rand(1, 3, 224, 224), torch.tensor([[1e6, -1e6, 1e6]])),
        "raw_meta_1e20": (torch.tensor([tok.encode("https://a.org")]), torch.rand(1, 3, 224, 224), torch.tensor([[1e20, -1e20, 1e20]])),
        "raw_meta_1e35": (torch.tensor([tok.encode("https://a.org")]), torch.rand(1, 3, 224, 224), torch.tensor([[1e35, -1e35, 1e35]])),
        "tiny_meta_1e-35": (torch.tensor([tok.encode("https://a.org")]), torch.rand(1, 3, 224, 224), torch.tensor([[1e-35, 0.0, 1e-35]])),
    }
    with torch.no_grad():
        for cname, (u, im, m) in cases.items():
            z, w = model(u, im, m)
            ok = bool(torch.isfinite(z).all() and torch.isfinite(w).all())
            print(f"  {cname:18s}: logit={z.item():+.4f} prob={torch.sigmoid(z).item():.4f} w={[round(x, 4) for x in w.squeeze(0).tolist()]} finite={ok}")

    print("\n=== 5. PRECISION STRESS TEST (FP32 / BF16 / FP16) ===")
    for dtype_name in ("fp32", "bf16", "fp16"):
        if sys.platform == "win32" and dtype_name == "bf16":
            # Isolate native BF16 CPU GRU in a child process because older Windows
            # CPU SKUs without BF16 instructions trap with 0xc000001d (illegal instruction).
            proc = subprocess.run(
                [sys.executable, "-u", __file__, "--probe-dtype", dtype_name, "--ckpt", ckpt_path],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                print(proc.stdout.rstrip())
            elif proc.returncode in _WIN_ILLEGAL_INSTRUCTION_CODES or "0xc000001d" in proc.stderr.lower():
                print("  [SKIP] bf16 CPU GRU trapped with 0xc000001d (illegal instruction) on this Windows CPU.")
            else:
                if proc.stdout:
                    print(proc.stdout.rstrip())
                if proc.stderr:
                    print(proc.stderr.rstrip(), file=sys.stderr)
                return proc.returncode or 1
            continue
        try:
            rc = _run_precision_case(dtype_name, ckpt_path)
            if rc != 0:
                return rc
        except Exception as exc:
            print(f"  {dtype_name} FAILED: {type(exc).__name__}: {exc}")
            return 1

    print("\n=== 6. EXTREME ATTENTION LOGIT / ENTROPY CHECK (FP16) ===")
    for dtype_name, dt in [("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)]:
        alpha = torch.tensor([[0.0, 20.0, -20.0]], dtype=dt, requires_grad=True)
        w = torch.softmax(alpha, dim=1)
        ent_old = -(w * torch.log(w.clamp(min=1e-8))).sum(dim=1).mean()
        ent_old.backward()
        print(f"  {dtype_name} old log(clamp(1e-8)): w={w.detach().tolist()} ent={float(ent_old.item())} grad={alpha.grad.tolist() if alpha.grad is not None else None}")
        alpha2 = torch.tensor([[0.0, 20.0, -20.0]], dtype=dt, requires_grad=True)
        log_w = torch.log_softmax(alpha2.float(), dim=1)
        w2 = log_w.exp()
        ent_new = -(w2 * log_w).sum(dim=1).mean().to(dt)
        ent_new.backward()
        print(f"  {dtype_name} new fp32 log_softmax: w={w2.detach().tolist()} ent={float(ent_new.item())} grad={alpha2.grad.tolist() if alpha2.grad is not None else None}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
