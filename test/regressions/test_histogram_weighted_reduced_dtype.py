# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import torch
from torch.testing._internal.common_utils import run_tests, TestCase


class TestHistogramWeightedReducedDtype(TestCase):
    # Regression test for intel/torch-xpu-ops#6741: torch.histogram (and
    # histogramdd/histc, which share the histogramdd kernels) accumulated
    # counts and weights into the half/bfloat16 output with per-accumulation
    # atomicAdd rounding. Two runs over the same inputs then disagree by more
    # than the test tolerances (reported: bf16 diff of 1.0 abs / 2.53% rel
    # vs 1.6% rtol on test_overrides.test_redispatch_histogram_xpu_bfloat16,
    # sample input 100: input of shape (5, 5, 5), bins=1, same-shape weight).
    #
    # The kernels now accumulate in fp32 and round once when copying back to
    # the output dtype, so the reduced-precision result is within tolerance
    # for any atomic accumulation order.

    OFFICIAL_SAMPLE_SHAPE = (5, 5, 5)

    def _run_twice_and_compare(self, input_t, weight_t, bins):
        torch.manual_seed(0)
        x_cpu = torch.randn(*self.OFFICIAL_SAMPLE_SHAPE, dtype=torch.float64)
        w_cpu = torch.randn(self.OFFICIAL_SAMPLE_SHAPE, dtype=torch.float64)
        ref = torch.histogram(x_cpu, bins=bins, weight=w_cpu).hist
        x = x_cpu.to("xpu").to(input_t)
        w = w_cpu.to("xpu").to(weight_t)

        first = torch.histogram(x, bins=bins, weight=w).hist
        for _ in range(8):
            again = torch.histogram(x, bins=bins, weight=w).hist
            # This is the criterion used by
            # test_overrides.TestTorchFunctionRedispatchOpsDeviceXPU.
            # test_redispatch: two runs must agree within default tolerances.
            self.assertEqual(first, again)
            self.assertEqual(again.cpu().to(torch.float64), ref, rtol=1e-2, atol=1e-2)

    def test_histogram_weighted_bfloat16_official_sample(self):
        self._run_twice_and_compare(torch.bfloat16, torch.bfloat16, bins=1)

    def test_histogram_weighted_half_official_sample(self):
        self._run_twice_and_compare(torch.float16, torch.float16, bins=1)

    def test_histogram_weighted_bfloat16_stress_collisions(self):
        # 4096 weighted samples colliding in a single bin: pre-fix run-to-run
        # differences reached 13.5 (1.2% of the sum) for bfloat16.
        torch.manual_seed(0)
        x_cpu = torch.randn(4096, dtype=torch.float64)
        w_cpu = torch.randn(4096, dtype=torch.float64)
        ref = torch.histogram(x_cpu, bins=1, weight=w_cpu).hist
        for weight_t in (torch.bfloat16, torch.float16):
            x = x_cpu.to("xpu").to(weight_t)
            w = w_cpu.to("xpu").to(weight_t)
            first = torch.histogram(x, bins=1, weight=w).hist
            for _ in range(8):
                again = torch.histogram(x, bins=1, weight=w).hist
                self.assertEqual(first, again)
                self.assertEqual(
                    again.cpu().to(torch.float64), ref, rtol=1e-2, atol=1e-2
                )

    def test_histogramdd_weighted_bfloat16(self):
        # histogramdd with explicit bin edges exercises the PARALLEL_SEARCH
        # kernel; it shared the same reduced-dtype accumulation.
        torch.manual_seed(0)
        x_cpu = torch.randn(125, dtype=torch.float64)
        w_cpu = torch.randn(125, dtype=torch.float64)
        ref = torch.histogramdd(x_cpu.reshape(-1, 1), bins=(1,), weight=w_cpu).hist
        for weight_t in (torch.bfloat16, torch.float16):
            x = x_cpu.to("xpu").to(weight_t).reshape(-1, 1)
            w = w_cpu.to("xpu").to(weight_t)
            first = torch.histogramdd(x, bins=(1,), weight=w).hist
            for _ in range(8):
                again = torch.histogramdd(x, bins=(1,), weight=w).hist
                self.assertEqual(first, again)
                self.assertEqual(
                    again.cpu().to(torch.float64), ref, rtol=1e-2, atol=1e-2
                )

    def test_histogram_unweighted_bfloat16_counts_exact(self):
        # Unweighted counts accumulate exactly in fp32 before the single
        # rounding into the half/bfloat16 output; a per-accumulation bf16
        # atomicAdd stopped growing near 256 and reported ~256 instead of 4096.
        torch.manual_seed(0)
        x = torch.randn(4096).to("xpu").to(torch.bfloat16)
        hist, _ = torch.histogram(x, bins=1)
        self.assertEqual(
            hist.cpu().to(torch.float64),
            torch.tensor([4096.0], dtype=torch.float64),
        )


if __name__ == "__main__":
    run_tests()
