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


class TestHistogramFp32Determinism(TestCase):
    # Regression test for intel/torch-xpu-ops#6766: for float32 inputs the
    # histogram kernels merge one contribution per sample through a global
    # atomicAdd on the float32 output. The hardware scheduling order of those
    # atomics varies run to run and every add rounds to fp32, so two calls on
    # the same input disagreed by ~1e-5 (reported on
    # test_out_warning_histogram_xpu, sample input 108: input of shape
    # (5, 5, 5), bins=2, same-shape weight, density=False: abs diff
    # 1.24e-05 / rel diff 4.9e-05 against the 1e-05 / 1.3e-06 tolerances).
    #
    # The kernels now accumulate float32 outputs in an fp64 scratch and round
    # once when copying back, so the result no longer depends on the atomic
    # ordering. float64 outputs keep direct accumulation (no wider type);
    # half/bfloat16 outputs are covered by
    # test/regressions/test_histogram_weighted_reduced_dtype.py.

    OFFICIAL_SAMPLE_SHAPE = (5, 5, 5)

    def _check_fp32_deterministic(self, x, w=None, density=False, repeats=8):
        kwargs = {"density": density}
        if w is not None:
            kwargs["weight"] = w
        first = torch.histogram(x, bins=2, **kwargs).hist
        for _ in range(repeats):
            again = torch.histogram(x, bins=2, **kwargs).hist
            # This is the criterion used by test_out_warning: two runs must
            # agree within the default tolerances.
            self.assertEqual(first, again)

        out = torch.empty_like(first)
        edges = torch.empty(first.numel() + 1, device=x.device)
        torch.histogram(x, bins=2, out=(out, edges), **kwargs)
        self.assertEqual(out, first)
        return first

    def test_histogram_weighted_fp32_official_sample(self):
        # The official test_out_warning sample: shape (5, 5, 5), bins=2,
        # same-shape fp32 weight, density=False. Pre-fix, run-to-run diffs
        # exceeded the 1e-05 / 1.3e-06 tolerances in ~74% of 2400 calls.
        torch.manual_seed(0)
        x_cpu = torch.randn(*self.OFFICIAL_SAMPLE_SHAPE, dtype=torch.float64)
        w_cpu = torch.randn(self.OFFICIAL_SAMPLE_SHAPE, dtype=torch.float64)
        ref = torch.histogram(x_cpu, bins=2, weight=w_cpu).hist

        x = x_cpu.to("xpu").to(torch.float32)
        w = w_cpu.to("xpu").to(torch.float32)
        hist = self._check_fp32_deterministic(x, w=w)
        # fp64 accumulation + a single rounding: matches the CPU fp64
        # reference up to the final fp32 rounding of the bin sums.
        self.assertEqual(hist.cpu().to(torch.float64), ref, rtol=1e-5, atol=1e-4)

    def test_histogram_weighted_fp32_density_official_sample(self):
        torch.manual_seed(1)
        x_cpu = torch.randn(*self.OFFICIAL_SAMPLE_SHAPE, dtype=torch.float64)
        w_cpu = torch.rand(self.OFFICIAL_SAMPLE_SHAPE, dtype=torch.float64)
        ref = torch.histogram(x_cpu, bins=2, weight=w_cpu, density=True).hist

        x = x_cpu.to("xpu").to(torch.float32)
        w = w_cpu.to("xpu").to(torch.float32)
        hist = self._check_fp32_deterministic(x, w=w, density=True)
        self.assertEqual(hist.cpu().to(torch.float64), ref, rtol=1e-4, atol=1e-4)

    def test_histogram_weighted_fp32_stress_collisions(self):
        # 1M weighted samples over 100 bins: the largest per-bin sums amplify
        # per-add rounding the most. Input and weights are drawn in fp32 and
        # upcast to fp64 for the CPU reference so both sides bin the exact
        # same values; the bin edges are shared (fp64 on CPU, the same values
        # cast to fp32 on XPU) so boundary comparisons agree bit-for-bit.
        torch.manual_seed(2)
        x_cpu = torch.randn(1_000_000, dtype=torch.float32)
        w_cpu = torch.rand(1_000_000, dtype=torch.float32)
        # 129 edges -> 0.0625 spacing, exactly representable in fp32, so the
        # fp32 edges used on XPU equal the fp64 edges used on CPU bit-for-bit.
        edges_cpu = torch.linspace(-4, 4, 129, dtype=torch.float64)
        ref = torch.histogram(
            x_cpu.to(torch.float64), bins=edges_cpu, weight=w_cpu.to(torch.float64)
        ).hist

        x = x_cpu.to("xpu")
        w = w_cpu.to("xpu")
        edges = edges_cpu.to("xpu").to(torch.float32)
        first = torch.histogram(x, bins=edges, weight=w).hist
        for _ in range(4):
            again = torch.histogram(x, bins=edges, weight=w).hist
            self.assertEqual(first, again)
        self.assertEqual(first.cpu().to(torch.float64), ref, rtol=1e-5, atol=1e-4)

    def test_histogramdd_weighted_fp32_deterministic(self):
        torch.manual_seed(3)
        x_cpu = torch.randn(4096, 2, dtype=torch.float32)
        w_cpu = torch.rand(4096, dtype=torch.float32)
        edges_cpu = [
            torch.linspace(-3, 3, 17, dtype=torch.float64),
            torch.linspace(-3, 3, 9, dtype=torch.float64),
        ]
        ref = torch.histogramdd(
            x_cpu.to(torch.float64), bins=edges_cpu, weight=w_cpu.to(torch.float64)
        ).hist

        x = x_cpu.to("xpu")
        w = w_cpu.to("xpu")
        edges_xpu = [e.to("xpu").to(torch.float32) for e in edges_cpu]
        first = torch.histogramdd(x, bins=edges_xpu, weight=w).hist
        for _ in range(4):
            again = torch.histogramdd(x, bins=edges_xpu, weight=w).hist
            self.assertEqual(first, again)
        self.assertEqual(first.cpu().to(torch.float64), ref, rtol=1e-5, atol=1e-4)

    def test_histogram_unweighted_fp32_deterministic(self):
        # Unweighted counts are integer-valued and independent of the
        # accumulation order; guarded so the out= parity check also holds.
        torch.manual_seed(4)
        x = torch.randn(4096, device="xpu", dtype=torch.float32)
        self._check_fp32_deterministic(x, repeats=4)


if __name__ == "__main__":
    run_tests()
