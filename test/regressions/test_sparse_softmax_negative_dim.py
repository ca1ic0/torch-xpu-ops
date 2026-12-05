# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
"""Regression test for intel/torch-xpu-ops#6518.

`softmax_backward_sparse_xpu_kernel` / `log_softmax_backward_sparse_xpu_kernel`
passed the raw (possibly negative) `dim_` to `xpu_sparse_coo_softmax_backward`
instead of the normalized `dim` returned by
`softmax_backward_sparse_input_preprocessing`, so `dim=-1` took the wrong
pooling path and silently produced wrong gradients. Mirrors the CPU/CUDA fix
in pytorch/pytorch#207893.
"""
import torch
from torch.testing._internal.common_utils import TestCase

cpu_device = torch.device("cpu")
xpu_device = torch.device("xpu")


def _grads(fn, device, dim, dtype):
    x = torch.tensor(
        [[1.0, 2.0, 0.0], [0.0, 3.0, 4.0]], dtype=dtype, device=device
    ).to_sparse()
    x.requires_grad_(True)
    w = torch.tensor(
        [[1.0, -2.0, 0.0], [0.0, 0.5, 3.0]], dtype=dtype, device=device
    )
    y = fn(x, dim=dim).to_dense()
    (y * w).sum().backward()
    return y.detach(), x.grad.to_dense()


def _hybrid_grads(fn, device, dim, dtype):
    i = torch.tensor([[0, 1]], device=device)
    v = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=dtype, device=device)
    x = torch.sparse_coo_tensor(i, v, (2, 3), device=device).requires_grad_(True)
    y = fn(x, dim=dim).to_dense()
    y.sum().backward()
    return x.grad.to_dense()


class TestSparseSoftmaxNegativeDim(TestCase):
    def _hybrid(self, dtype):
        # hybrid (sparse_dim=1, dense_dim=1): dim=-1 targets the dense part
        # and must take the dense backward path, not the sparse pool path that
        # the raw-negative-dim code wrongly selected. (Runs even on devices
        # whose pure-sparse forward is gated by the PSTL kernels' fp64-aspect
        # requirement.)
        for fn in (torch.sparse.softmax, torch.sparse.log_softmax):
            try:
                g_neg = _hybrid_grads(fn, xpu_device, -1, dtype)
                g_pos = _hybrid_grads(fn, xpu_device, 1, dtype)
            except RuntimeError as e:
                if "aspect fp64" in str(e):
                    self.skipTest(f"fp64 not supported on this device: {e}")
                raise
            torch.testing.assert_close(g_neg, g_pos)

    def _pure_sparse(self, dtype):
        # pure sparse COO: backward(dim=-1) == backward(dim=ndim-1) == CPU
        for fn in (torch.sparse.softmax, torch.sparse.log_softmax):
            try:
                _, g_neg = _grads(fn, xpu_device, -1, dtype)
                _, g_pos = _grads(fn, xpu_device, 1, dtype)
                _, g_ref = _grads(fn, cpu_device, 1, dtype)
            except RuntimeError as e:
                if "aspect fp64" in str(e):
                    self.skipTest(f"fp64 not supported on this device: {e}")
                raise
            torch.testing.assert_close(g_neg, g_pos)
            torch.testing.assert_close(g_neg.cpu(), g_ref)

    def test_sparse_softmax_hybrid_negative_dim_float32(self):
        self._hybrid(torch.float32)

    def test_sparse_softmax_hybrid_negative_dim_float64(self):
        self._hybrid(torch.float64)

    def test_sparse_softmax_pure_negative_dim_float32(self):
        self._pure_sparse(torch.float32)

    def test_sparse_softmax_pure_negative_dim_float64(self):
        self._pure_sparse(torch.float64)


if __name__ == "__main__":
    from torch.testing._internal.common_utils import run_tests

    run_tests()
