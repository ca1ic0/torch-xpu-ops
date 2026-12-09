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
from torch.testing._internal.common_utils import TestCase, run_tests

device = torch.device("xpu")


class TestTorchMethod(TestCase):
    # Regression test for https://github.com/intel/torch-xpu-ops/issues/6541
    # related bicubic defect https://github.com/intel/torch-xpu-ops/issues/6540
    # The float64 bicubic kernels computed the integer source index with
    # floorf, which narrows the double accscalar_t coordinate through float32.
    # Above 2^24 the float32 spacing is 2.0, so the kernel interpolated from
    # the wrong neighborhood (output 50.0 for an input of 10.0, with the
    # gradient spread over the wrong inputs). The source index is now floored
    # in accscalar_t precision.
    #
    # The oracle is analytic, not CPU parity: with W = 2^24 + 8 and
    # align_corners=True the width scale is exactly 1.0, so every output
    # column must copy its input column with a unit gradient. (CPU itself is
    # imprecise for this shape, so it is not used as reference here.)
    def test_upsample_bicubic_fp64_source_index(self):
        W, IDX = 16_777_224, 16_777_219
        x = torch.zeros((1, 1, 1, W), dtype=torch.float64, device=device)
        x[0, 0, 0, 1::2] = 10.0
        xg = x.clone().requires_grad_(True)
        y = F.interpolate(xg, size=(2, W), mode="bicubic", align_corners=True)
        self.assertEqual(y[0, 0, 0, IDX].item(), 10.0)
        y[0, 0, 0, IDX].backward()
        grad = xg.grad[0, 0, 0, IDX - 1 : IDX + 4]
        self.assertEqual(
            grad.cpu(), torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        )

    # Control: the same setup well below 2^24 already worked before the fix.
    def test_upsample_bicubic_fp64_source_index_small(self):
        W, IDX = 4096, 2049
        x = torch.zeros((1, 1, 1, W), dtype=torch.float64, device=device)
        x[0, 0, 0, 1::2] = 10.0
        xg = x.clone().requires_grad_(True)
        y = F.interpolate(xg, size=(2, W), mode="bicubic", align_corners=True)
        self.assertEqual(y[0, 0, 0, IDX].item(), 10.0)
        y[0, 0, 0, IDX].backward()
        grad = xg.grad[0, 0, 0, IDX - 1 : IDX + 4]
        self.assertEqual(
            grad.cpu(), torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        )


if __name__ == "__main__":
    run_tests()
