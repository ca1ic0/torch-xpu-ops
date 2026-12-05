# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
"""Regression test for intel/torch-xpu-ops#6008 (eager side).

`FrexpFunctor` used `sycl::frexp`, which returns a +0.0 mantissa for a -0.0
input, losing the sign bit. C99/CUDA frexp(+-0) = (+-0, 0). This surfaced as
the eager-vs-inductor mismatch in upstream test_cuda_repro.py
test_frexp_subnormal (mantissa bit diff 2**31 at the -0.0 element).
"""
import torch
from torch.testing._internal.common_utils import TestCase

cpu_device = torch.device("cpu")
xpu_device = torch.device("xpu")


class TestFrexpNegativeZero(TestCase):
    def _run(self, dtype, int_dtype, mbits, nbits):
        # +-{0.0, subnormals, smallest normal}, mirroring the upstream test
        pos = [0, 1, 2, 3, 127, (1 << mbits) - 1, 1 << mbits]
        bits = pos + [p - (1 << (nbits - 1)) for p in pos]
        x = torch.tensor(bits, dtype=int_dtype).view(dtype)

        m_ref, e_ref = torch.frexp(x.to(cpu_device))
        try:
            m_xpu, e_xpu = torch.frexp(x.to(xpu_device))
        except RuntimeError as e:
            if "aspect fp64" in str(e):
                self.skipTest(f"fp64 not supported on this device: {e}")
            raise
        m_xpu = m_xpu.to(cpu_device)
        e_xpu = e_xpu.to(cpu_device)
        # compare bit patterns to catch a lost -0.0 sign
        torch.testing.assert_close(
            m_xpu.view(int_dtype), m_ref.view(int_dtype)
        )
        torch.testing.assert_close(e_xpu, e_ref)

    def test_frexp_zero_sign_float32(self):
        self._run(torch.float32, torch.int32, 23, 32)

    def test_frexp_zero_sign_float64(self):
        self._run(torch.float64, torch.int64, 52, 64)


if __name__ == "__main__":
    from torch.testing._internal.common_utils import run_tests

    run_tests()
