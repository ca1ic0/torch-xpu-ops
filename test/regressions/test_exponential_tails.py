# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
"""
Regression tests for exponential_ tail resolution (#6951).

The XPU exponential_ kernel transformed a uniform value on the fp32 2^-24
grid near 1 with q = -log(u), so:
  - q never dropped below -ln(1 - 2^-24) ~= 5.96e-8 (small tail empty), and
  - multinomial mis-sampled categories with p below ~1e-7.

The kernel now builds q from the raw 32-bit philox draw at 2^-32 resolution
in both tails (small tail through the -log1p(-u) series, large tail through
1 - u built from ~x), mirroring upstream CUDA (pytorch#202464).

This is a port of pytorch main test_torch.py::test_exponential_tails.
"""

import torch
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import run_tests, TestCase


class TestExponentialTails(TestCase):
    @dtypes(torch.float, torch.bfloat16)
    def test_exponential_tails(self, device, dtype):
        # n_small catches q = -log(u) with u rounded near 1 to fp32's 2^-24
        # grid, which never produces q < 2^-24 (skewing torch.multinomial for
        # probabilities below ~1e-7); q_max catches building 1 - u on that
        # grid instead, which caps q at -ln(2^-25) ~ 17.3.
        gen = torch.Generator(device=device).manual_seed(0)
        n_small, q_max = 0, 0.0
        for _ in range(16):
            q = torch.empty(2**26, device=device, dtype=dtype).exponential_(
                generator=gen
            )
            n_small += int((q <= 5.4e-8).sum())
            q_max = max(q_max, q.max().item())
        # Over 2^30 draws n_small ~ Poisson(58), and
        # P(q_max <= 17.5) = exp(-2^30 * exp(-17.5)) ~ 2e-12.
        # The largest finite sample is -ln(2^-33) ~ 22.9.
        self.assertGreater(n_small, 20)
        self.assertLess(n_small, 100)
        self.assertGreater(q_max, 17.5)
        self.assertLess(q_max, 23)

    @dtypes(torch.float, torch.bfloat16)
    def test_exponential_matches_cpu_reference(self, device, dtype):
        # Distribution sanity: mean/variance of a large sample against the
        # analytic 1/lambda moments, for the default lambda = 1.
        gen = torch.Generator(device=device).manual_seed(0)
        q = torch.empty(1 << 24, device=device, dtype=dtype).exponential_(
            generator=gen
        ).double()
        mean = q.mean().item()
        var = q.var(unbiased=False).item()
        self.assertTrue(abs(mean - 1.0) < 0.02, msg=f"mean {mean}")
        self.assertTrue(abs(var - 1.0) < 0.06, msg=f"var {var}")
        # No zero or negative samples: the support is (0, inf).
        self.assertTrue((q > 0).all().item())


instantiate_device_type_tests(
    TestExponentialTails, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
