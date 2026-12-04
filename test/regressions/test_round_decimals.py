# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
# Regression test for https://github.com/intel/torch-xpu-ops/issues/6509
# (mirrors pytorch/pytorch#207727 for the XPU kernel):
# round_decimals_kernel must compute 10**|d| and the scale/rint/divide chain
# in at::opmath_type<scalar_t>; storing ten_pow_decimals in scalar_t makes
# float16 overflow to inf/NaN for |decimals| >= 5 and mis-round smaller cases.
import torch
from torch.testing._internal.common_utils import TestCase

xpu_device = torch.device("xpu")


class TestRoundDecimals(TestCase):
    def _check(self, vals, dt, dec):
        x = torch.tensor(vals, dtype=dt)
        cpu = torch.round(x, decimals=dec)
        xpu = torch.round(x.xpu(), decimals=dec).cpu()
        self.assertEqual(cpu, xpu)

    def test_round_decimals_fp16(self):
        # Cases from the upstream issue: |d| >= 5 overflowed 10**d to inf (all
        # NaN), smaller exponents overflowed the a * 10**d product.
        self._check([1.0, 0.125, -2.5, 0.0], torch.float16, 5)
        self._check([1.0, 0.125, -2.5, 0.0], torch.float16, -5)
        self._check([1.0, 7.0, 10.0, -8.5], torch.float16, 4)
        self._check([1.0, 66.0, 100.0, -70.0], torch.float16, 3)
        self._check([500.0, 656.0, 1000.0, -1000.0], torch.float16, 2)
        # Large magnitudes: 13440 * 10**3 must be formed in float, not fp16.
        self._check([4992.0, 9984.0, 14976.0, 19968.0, 13440.0], torch.float16, 3)

    def test_round_decimals_bf16(self):
        self._check([4992.0, 9984.0, 14976.0, 19968.0], torch.bfloat16, -4)
        self._check([4992.0, 9984.0, 14976.0, 19968.0], torch.bfloat16, 3)

    def test_round_decimals_random_exact(self):
        # Same oracle as upstream test_reference_numerics for round: the
        # once-rounded float result, compared exactly.
        torch.manual_seed(0)
        for dt in (torch.float16, torch.bfloat16):
            x = torch.randn(2048, dtype=torch.float32).mul(300).to(dt)
            for dec in (-7, -3, -1, 0, 1, 3, 7):
                expected = torch.round(x.float(), decimals=dec).to(dt)
                actual = torch.round(x.xpu(), decimals=dec).cpu()
                self.assertEqual(expected, actual)

    def test_round_decimals_large_fp16_float_path(self):
        # Exact "large value" tensor used by upstream
        # test_reference_numerics_large_round_decimals_3_*: every element must
        # survive the 10**3 scaling (old kernel returned inf here).
        x = torch.tensor(
            [-501.0, 501.0, -1001.0, 1001.0, -13440.0, 13440.0], dtype=torch.float16
        )
        self.assertEqual(
            torch.round(x, decimals=3), torch.round(x.xpu(), decimals=3).cpu()
        )
