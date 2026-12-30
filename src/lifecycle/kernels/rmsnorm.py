"""Fused RMSNorm in Triton: forward and backward, fp32 math inside, any float dtype outside.

    y = x * rstd * w,  rstd = 1 / sqrt(mean(x^2) + eps)                      (per row of length N)
    g = dy * w
    dx = rstd * g - x * rstd^3 * mean(g * x)
    dw = sum over rows of dy * x * rstd

Why fuse: RMSNorm is memory-bound. PyTorch eager runs it as several kernels (square, mean, rsqrt, two
multiplies), each reading and writing the whole tensor. The fused forward reads x and w once and writes y once;
the fused backward reads x, dy, w and rstd once and writes dx once. dw is reduced without atomics: each program
walks a strided set of rows, keeps a running partial sum in registers, and writes one row of partials that are
summed afterwards (the approach used by Liger-Kernel).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fwd(X, W, Y, RSTD, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
    tl.store(RSTD + row, rstd)
    tl.store(Y + row * stride + cols, (x * rstd * w).to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _bwd(X, W, DY, RSTD, DX, DW_PARTIAL, stride, M, N, rows_per_prog, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    start = pid * rows_per_prog
    for i in range(0, rows_per_prog):
        row = start + i
        if row < M:
            x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD + row)
            g = dy * w
            c = tl.sum(g * x, axis=0) / N
            dx = rstd * g - x * (rstd * rstd * rstd) * c
            tl.store(DX + row * stride + cols, dx.to(DX.dtype.element_ty), mask=mask)
            dw_acc += dy * x * rstd
    tl.store(DW_PARTIAL + pid * N + cols, dw_acc, mask=mask)


def _block(n: int) -> int:
    block = triton.next_power_of_2(n)
    if block > 65536:
        raise ValueError(f"hidden size {n} is too large for a single-block row")
    return block


def _programs(m: int, device) -> int:
    if device.type == "cuda":
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        return max(1, min(m, sms * 4))
    return max(1, min(m, 4))


class _RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        m, n = x2.shape
        y = torch.empty_like(x2)
        rstd = torch.empty(m, device=x.device, dtype=torch.float32)
        block = _block(n)
        _fwd[(m,)](x2, w, y, rstd, x2.stride(0), n, eps, BLOCK=block, num_warps=min(max(block // 256, 1), 16))
        ctx.save_for_backward(x2, w, rstd)
        ctx.shape, ctx.block = shape, block
        return y.reshape(shape)

    @staticmethod
    def backward(ctx, dy):
        x2, w, rstd = ctx.saved_tensors
        m, n = x2.shape
        dy2 = dy.reshape(m, n).contiguous()
        dx = torch.empty_like(x2)
        progs = _programs(m, x2.device)
        rows_per_prog = triton.cdiv(m, progs)
        partial = torch.empty((progs, n), device=x2.device, dtype=torch.float32)
        _bwd[(progs,)](x2, w, dy2, rstd, dx, partial, x2.stride(0), m, n, rows_per_prog,
                       BLOCK=ctx.block, num_warps=min(max(ctx.block // 256, 1), 16))
        dw = partial.sum(0).to(w.dtype)
        return dx.reshape(ctx.shape), dw, None


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _RMSNormFn.apply(x, weight, eps)


def rmsnorm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """PyTorch eager, fp32 math: the correctness reference and the eager speed baseline."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


class TritonRMSNorm(torch.nn.Module):
    """Drop-in replacement for lifecycle.model.RMSNorm."""

    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return rmsnorm(x, self.weight, self.eps)
