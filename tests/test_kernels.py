"""Correctness of the Triton RMSNorm against PyTorch autograd. Runs on GPU, or on CPU with TRITON_INTERPRET=1."""
import os

import pytest
import torch

on_gpu = torch.cuda.is_available()
interp = os.environ.get("TRITON_INTERPRET") == "1"
pytestmark = pytest.mark.skipif(not (on_gpu or interp), reason="needs a GPU or TRITON_INTERPRET=1")


@pytest.mark.parametrize("shape", [(4, 64), (3, 5, 96), (37, 1000), (8, 1)])
def test_forward_backward_match_pytorch(shape):
    from lifecycle.kernels.rmsnorm import rmsnorm, rmsnorm_reference

    dev = "cuda" if on_gpu else "cpu"
    torch.manual_seed(0)
    x = torch.randn(shape, device=dev, dtype=torch.float32, requires_grad=True)
    w = (1 + 0.1 * torch.randn(shape[-1], device=dev)).requires_grad_(True)
    dy = torch.randn(shape, device=dev)

    y = rmsnorm(x, w)
    y.backward(dy)
    gx, gw = x.grad.clone(), w.grad.clone()
    x.grad = w.grad = None

    y_ref = rmsnorm_reference(x, w)
    y_ref.backward(dy)
    torch.testing.assert_close(y, y_ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(gx, x.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gw, w.grad, rtol=1e-4, atol=1e-4)


def test_drop_in_module_matches_model_rmsnorm():
    from lifecycle.kernels.rmsnorm import TritonRMSNorm
    from lifecycle.model import RMSNorm

    dev = "cuda" if on_gpu else "cpu"
    torch.manual_seed(1)
    x = torch.randn(2, 7, 128, device=dev)
    a, b = RMSNorm(128).to(dev), TritonRMSNorm(128).to(dev)
    b.weight.data.copy_(a.weight.data)
    torch.testing.assert_close(b(x), a(x), rtol=1e-4, atol=1e-5)
