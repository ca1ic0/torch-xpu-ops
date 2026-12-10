# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]

"""
Regression test for the float8_e5m3fnu XPU copy kernel (issue #5925).

Upstream added the torch.float8_e5m3fnu shell dtype with CPU and CUDA
support but excluded XPU with "torch-xpu-ops has no copy kernel for
float8_e5m3fnu yet": writing into a float8_e5m3fnu XPU tensor raised
"This input type is not Float8 type or has not been supported by copy."
"""

import torch
from torch.testing._internal.common_utils import run_tests, TestCase


class TestFloat8E5M3FnuCopy(TestCase):
    DTYPES = (
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float8_e5m3fnu,
    )
    CAST_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

    def test_copy_into_float8_e5m3fnu(self):
        for dtype in self.DTYPES:
            for cast_dtype in self.CAST_DTYPES:
                src_cpu = torch.tensor([1.0, 2.0, -3.0], dtype=cast_dtype)
                ref = src_cpu.to(dtype).to(cast_dtype)
                got = torch.empty(3, dtype=dtype, device="xpu")
                got.copy_(src_cpu.xpu())
                torch.testing.assert_close(
                    got.to(cast_dtype).cpu(), ref, rtol=0, atol=0
                )

    def test_cast_to_float8_e5m3fnu(self):
        src_cpu = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float32)
        for dtype in self.DTYPES:
            ref = src_cpu.to(dtype)
            got = src_cpu.xpu().to(dtype)
            self.assertEqual(got.dtype, dtype)
            torch.testing.assert_close(got.cpu(), ref, rtol=0, atol=0)

    def test_float8_e5m3fnu_value_roundtrip(self):
        # e5m3fnu: 3 mantissa bits, no inf/nan encoding (fnu).
        src_cpu = torch.tensor([0.25, 1.5, -7.0, 240.0], dtype=torch.float32)
        ref = src_cpu.to(torch.float8_e5m3fnu).float()
        got = src_cpu.xpu().to(torch.float8_e5m3fnu).float().cpu()
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


if __name__ == "__main__":
    run_tests()
