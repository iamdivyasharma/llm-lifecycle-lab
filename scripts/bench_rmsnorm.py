"""Benchmark the Triton RMSNorm against PyTorch eager, torch.compile and Liger-Kernel; then end to end in our GPT.

RMSNorm is memory-bound, so the headline metric is effective bandwidth: the bytes an ideal fused kernel must move,
divided by measured time, as a share of the GPU's peak. Baselines to beat: eager (what most code runs) and
torch.compile (the strong baseline). Liger-Kernel is a published Triton kernel for the same op, used as a reference.

    python scripts/bench_rmsnorm.py --out results/kernels
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import time
from pathlib import Path

import torch
import triton
from triton.testing import do_bench

from lifecycle.kernels.rmsnorm import TritonRMSNorm, rmsnorm, rmsnorm_reference
from lifecycle.model import GPT, SIZES, RMSNorm

PEAK_GBS = {"T4": 320, "L4": 300, "A10": 600, "L40S": 864, "A100": 1555, "H100": 3350}


def peak(name: str):
    for k, v in PEAK_GBS.items():
        if k in name:
            return v
    return None


def eager_norm(x, w, eps=1e-6):  # the model's own implementation (lifecycle.model.RMSNorm)
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype) * w


def candidates():
    c = {"eager": eager_norm, "torch.compile": torch.compile(eager_norm, dynamic=False), "triton (ours)": rmsnorm}
    try:
        from liger_kernel.ops.rms_norm import LigerRMSNormFunction

        c["liger-kernel"] = lambda x, w, eps=1e-6: LigerRMSNormFunction.apply(x, w, eps)
    except Exception as e:  # optional reference
        print("liger-kernel unavailable:", type(e).__name__, e)
    return c


def bench_op(dtype, shapes, warm):
    rows = []
    for m, n in shapes:
        x = torch.randn(m, n, device="cuda", dtype=dtype, requires_grad=True)
        w = torch.ones(n, device="cuda", dtype=dtype, requires_grad=True)
        dy = torch.randn_like(x)
        ref = rmsnorm_reference(x.detach().float(), w.detach().float())
        for name, f in candidates().items():
            try:
                err = (f(x, w).float() - ref).abs().max().item()
                fwd = do_bench(lambda f=f, x=x, w=w: f(x, w), warmup=warm, rep=200)
                both = do_bench(lambda f=f, x=x, w=w, dy=dy: f(x, w).backward(dy), warmup=warm, rep=200, grad_to_none=[x, w])
            except Exception as e:
                print(f"{name} failed on {m}x{n}: {type(e).__name__}: {e}")
                continue
            el = x.element_size()
            rows.append({"tokens": m, "hidden": n, "impl": name, "fwd_ms": fwd, "fwd_bwd_ms": both, "max_abs_err": err,
                         "fwd_GBps": 2 * m * n * el / fwd / 1e6, "fwd_bwd_GBps": 5 * m * n * el / both / 1e6})
        del x, w, dy
        torch.cuda.empty_cache()
    return rows


def bench_gpt(size, batch, steps, dtype):
    import lifecycle.model as lm

    out = {}
    for name, norm_cls in (("eager RMSNorm", RMSNorm), ("triton RMSNorm", TritonRMSNorm)):
        lm.RMSNorm = norm_cls  # the model builds its norms from this name
        torch.manual_seed(0)
        cfg = SIZES[size]
        model = GPT(cfg).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler()
        idx = torch.randint(0, cfg.vocab_size, (batch, cfg.seq_len), device="cuda")
        times = []
        for i in range(steps + 10):
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.autocast("cuda", dtype=dtype):
                _, loss = model(idx, idx)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            if i >= 10:
                times.append(time.perf_counter() - t)
        out[name] = {"step_ms": 1000 * st.median(times), "tokens_per_s": batch * cfg.seq_len / st.median(times),
                     "loss": float(loss)}
        del model, opt
        torch.cuda.empty_cache()
    lm.RMSNorm = RMSNorm
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/kernels"))
    p.add_argument("--gpt-size", default="L")
    p.add_argument("--gpt-batch", type=int, default=16)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() and "T4" not in gpu else torch.float16
    shapes = [(m, n) for m in (4096, 16384) for n in (1024, 2048, 4096, 8192)]
    rows = bench_op(dtype, shapes, warm=25)
    gpt = bench_gpt(a.gpt_size, a.gpt_batch, 40, dtype)
    pk = peak(gpu)

    L = [f"# Fused RMSNorm in Triton vs PyTorch ({gpu}, {str(dtype).split('.')[-1]}, triton {triton.__version__}, torch {torch.__version__})", "",
         "Effective bandwidth = bytes an ideal fused kernel moves (forward: read x, write y; forward+backward: also read x, dy and write dx) / median time."
         + (f" Peak for this GPU: {pk} GB/s." if pk else ""), "",
         "| Tokens x hidden | Implementation | Forward ms | Fwd+bwd ms | Fwd+bwd GB/s" + (" (% of peak)" if pk else "") + " | Speedup vs eager (fwd+bwd) | Speedup vs torch.compile | Max abs error |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m, n in shapes:
        grp = {r["impl"]: r for r in rows if r["tokens"] == m and r["hidden"] == n}
        for name, r in grp.items():
            bw = f"{r['fwd_bwd_GBps']:.0f}" + (f" ({100 * r['fwd_bwd_GBps'] / pk:.0f}%)" if pk else "")
            se = grp["eager"]["fwd_bwd_ms"] / r["fwd_bwd_ms"] if "eager" in grp else float("nan")
            sc = grp["torch.compile"]["fwd_bwd_ms"] / r["fwd_bwd_ms"] if "torch.compile" in grp else float("nan")
            L.append(f"| {m:,} x {n:,} | {name} | {r['fwd_ms']:.3f} | {r['fwd_bwd_ms']:.3f} | {bw} | {se:.2f}x | {sc:.2f}x | {r['max_abs_err']:.1e} |")
    ours = [r for r in rows if r["impl"] == "triton (ours)"]
    def geo(base):
        rs = [next(b for b in rows if b["impl"] == base and b["tokens"] == r["tokens"] and b["hidden"] == r["hidden"])["fwd_bwd_ms"] / r["fwd_bwd_ms"]
              for r in ours if any(b["impl"] == base and b["tokens"] == r["tokens"] and b["hidden"] == r["hidden"] for b in rows)]
        return st.geometric_mean(rs) if rs else float("nan")
    e, g = gpt["eager RMSNorm"], gpt["triton RMSNorm"]
    L += ["", f"Geometric-mean speedup of ours (forward+backward): {geo('eager'):.2f}x vs eager, {geo('torch.compile'):.2f}x vs torch.compile"
          + (f", {geo('liger-kernel'):.2f}x vs Liger-Kernel" if any(r['impl'] == 'liger-kernel' for r in rows) else "") + ".", "",
          f"## End to end: one training step of our GPT (size {a.gpt_size}, batch {a.gpt_batch}, median of 40 steps)", "",
          "| Norm | Step ms | Tokens/s |", "| --- | --- | --- |",
          f"| eager RMSNorm | {e['step_ms']:.1f} | {e['tokens_per_s']:,.0f} |",
          f"| triton RMSNorm | {g['step_ms']:.1f} | {g['tokens_per_s']:,.0f} |", "",
          f"End-to-end speedup: {e['step_ms'] / g['step_ms']:.3f}x (norms are a small share of a transformer step, so the gain is bounded)."]
    (a.out / "rmsnorm.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (a.out / "rmsnorm.json").write_text(json.dumps({"gpu": gpu, "dtype": str(dtype), "op": rows, "gpt": gpt}, indent=2), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
