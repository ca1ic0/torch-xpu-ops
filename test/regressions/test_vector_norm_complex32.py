# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]

"""
Regression test for torch.linalg.vector_norm on complex32 (ComplexHalf)
XPU tensors (issue #5978).

The norm launchers selected their fp16 fast path from the *output* dtype
alone, so a complex32 input (float16 output) was read as plain at::Half and
every imaginary component was silently dropped: vector_norm([1+2j, 3+4j])
returned sqrt(10) instead of sqrt(30).
"""

import torch
from torch.testing._internal.common_utils import run_tests, TestCase


class TestVectorNormComplex32(TestCase):
    def test_vector_norm_complex32_matches_cpu(self):
        z_cpu = torch.tensor(
            [[1 + 2j, 3 + 4j], [-1 - 2j, 3 - 4j]], dtype=torch.complex32
        )
        z = z_cpu.xpu()
        for ord_ in (2, 1, float("inf"), 0.5, 0):
            got = torch.linalg.vector_norm(z, ord=ord_)
            expected = torch.linalg.vector_norm(z_cpu, ord=ord_)
            self.assertEqual(got.dtype, expected.dtype)
            torch.testing.assert_close(
                got.cpu(), expected, rtol=1e-3, atol=1e-4
            )

    def test_vector_norm_complex32_basic_value(self):
        # sqrt(1^2 + 2^2 + 3^2 + 4^2) = sqrt(30) ~= 5.4772
        z = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex32).xpu()
        got = torch.linalg.vector_norm(z).item()
        self.assertAlmostEqual(got, 30**0.5, delta=2e-2)

    def test_norm_dim_complex32_matches_cpu(self):
        z_cpu = torch.tensor([[1 + 2j, 3 + 4j], [-2 + 1j, 0 + 2j]], dtype=torch.complex32)
        z = z_cpu.xpu()
        for dim in (0, 1):
            torch.testing.assert_close(
                torch.linalg.vector_norm(z, dim=dim).cpu(),
                torch.linalg.vector_norm(z_cpu, dim=dim),
                rtol=1e-3,
                atol=1e-4,
            )


if __name__ == "__main__":
    run_tests()
