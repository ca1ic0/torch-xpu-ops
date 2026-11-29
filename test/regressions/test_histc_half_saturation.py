# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import torch
from torch.testing._internal.common_utils import TestCase

import pytest

device = torch.device("xpu")


def _rounded(value, dtype):
    # The exact integer count cast to the half-precision output dtype; every
    # bin must reach this value instead of saturating at the dtype's ulp
    # boundary (256 for bfloat16, 2048 for float16).
    return torch.tensor([value], dtype=dtype).item()


class TestHistcHalfSaturation(TestCase):
    def test_histc_bfloat16_counts_above_256(self):
        # atomicAdd on a bfloat16 output buffer used to saturate every bin at
        # 256 because 256 + 1 rounds back to 256 in bfloat16 (issue #6434).
        for count in (255, 256, 257, 1000, 100_000):
            x = torch.zeros(count, dtype=torch.bfloat16, device=device)
            res = torch.histc(x, bins=1, min=-1, max=1)
            self.assertEqual(res.item(), _rounded(count, torch.bfloat16))

    def test_histc_float16_counts_above_2048(self):
        # Same accumulation issue with float16's 2048 saturation point.
        for count in (2047, 2048, 2049, 30_000):
            x = torch.zeros(count, dtype=torch.float16, device=device)
            res = torch.histc(x, bins=1, min=-1, max=1)
            self.assertEqual(res.item(), _rounded(count, torch.float16))

    def test_histc_bfloat16_randn_bins(self):
        torch.manual_seed(0)
        src = torch.randn(100_000).bfloat16()
        res = torch.histc(src.to(device), bins=10, min=-4, max=4)
        ref = torch.histc(src.float(), bins=10, min=-4, max=4)
        # Each bin must be the exact count rounded once into bfloat16.
        self.assertEqual(res.cpu(), ref.to(torch.bfloat16), atol=0, rtol=0)

    def test_histc_float32_unaffected(self):
        # Control: the float path keeps its previous single-buffer
        # accumulation. CPU and XPU evaluate the bin expression in a
        # different order, so values landing exactly on a computed bin edge
        # may differ by a count of one or two per bin.
        torch.manual_seed(0)
        src = torch.randn(100_000, device=device)
        res = torch.histc(src, bins=10, min=-4, max=4)
        ref = torch.histc(src.cpu(), bins=10, min=-4, max=4)
        self.assertEqual(res.cpu(), ref, atol=2, rtol=1e-3)

    def test_histogramdd_bfloat16_counts_above_256(self):
        for count in (256, 257, 1000):
            x = torch.zeros(count, dtype=torch.bfloat16, device=device)
            hist = torch.histogramdd(
                x.reshape(-1, 1), bins=1, range=(-1.0, 1.0)
            ).hist
            self.assertEqual(hist.item(), _rounded(count, torch.bfloat16))

    def test_histogramdd_float16_counts_above_2048(self):
        for count in (2048, 2049, 30_000):
            x = torch.zeros(count, dtype=torch.float16, device=device)
            hist = torch.histogramdd(
                x.reshape(-1, 1), bins=1, range=(-1.0, 1.0)
            ).hist
            self.assertEqual(hist.item(), _rounded(count, torch.float16))

    def test_histogramdd_bfloat16_density(self):
        # The density normalization runs on the float accumulator before the
        # cast into the half-precision output.
        x = torch.zeros(1000, dtype=torch.bfloat16, device=device)
        out = torch.histogramdd(
            x.reshape(-1, 1), bins=2, range=(0.0, 2.0), density=True
        )
        self.assertEqual(
            out.hist.cpu(), torch.tensor([1.0, 0.0], dtype=torch.bfloat16)
        )

    def test_histogram_bins_tensor_bfloat16(self):
        # torch.histogram routes through the same histogramdd kernels.
        x = torch.zeros(1000, dtype=torch.bfloat16, device=device)
        edges = torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=torch.bfloat16)
        hist = torch.histogram(x, edges).hist
        self.assertEqual(
            hist.cpu(), torch.tensor([0.0, 1000.0], dtype=torch.bfloat16)
        )


if __name__ == "__main__":
    TestCase._default_dtype = torch.float32
    pytest.main([__file__])
