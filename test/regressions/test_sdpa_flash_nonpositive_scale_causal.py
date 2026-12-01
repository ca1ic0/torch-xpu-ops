# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.testing._internal.common_utils import TestCase, run_tests

cpu_device = torch.device("cpu")
xpu_device = torch.device("xpu")


class TestSdpaFlashNonpositiveScaleCausal(TestCase):
    # Refer to https://github.com/intel/torch-xpu-ops/issues/6437 and the
    # upstream CPU report https://github.com/pytorch/pytorch/issues/207054:
    # the sycltla flash kernels applied the causal -INFINITY mask to the
    # *unscaled* scores and multiplied by scale afterwards, so is_causal=True
    # with scale == 0 produced NaN (-inf * 0) and scale < 0 produced +inf
    # (-inf * negative) in the softmax, in both forward output and gradients.

    def _reference(self, q, k, v, scale):
        with sdpa_kernel([SDPBackend.MATH]):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
        grads = torch.autograd.grad(out.float().sum(), (q, k, v))
        return out, grads

    def _run_flash(self, q, k, v, scale):
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
        grads = torch.autograd.grad(out.float().sum(), (q, k, v))
        return out, grads

    def test_flash_nonpositive_scale_causal(self):
        if not torch.xpu.is_available():
            self.skipTest("XPU not available")
        torch.manual_seed(0)
        for dt, tol in ((torch.float16, 2e-3), (torch.bfloat16, 1.6e-2)):
            base = [torch.randn(2, 2, 64, 64) for _ in range(3)]
            for scale in (0.5, 0.0, -0.5, -1.75):
                q, k, v = (t.to(xpu_device, dt).requires_grad_(True) for t in base)
                ref, ref_grads = self._reference(q, k, v, scale)
                self.assertFalse(ref.isnan().any())
                try:
                    out, grads = self._run_flash(q, k, v, scale)
                except RuntimeError as e:
                    if "No available kernel" in str(e):
                        self.skipTest(f"SYCLTLA flash backend unavailable: {e}")
                    raise
                self.assertFalse(
                    out.isnan().any(), f"NaN output: dtype={dt} scale={scale}"
                )
                self.assertTrue(
                    torch.allclose(out.float(), ref.float(), atol=tol, rtol=tol),
                    f"output mismatch: dtype={dt} scale={scale}",
                )
                for g, rg in zip(grads, ref_grads):
                    self.assertFalse(g.isnan().any(), f"NaN grad: dtype={dt} scale={scale}")
                    self.assertTrue(
                        torch.allclose(g.float(), rg.float(), atol=20 * tol, rtol=20 * tol),
                        f"grad mismatch: dtype={dt} scale={scale}",
                    )


if __name__ == "__main__":
    run_tests()
