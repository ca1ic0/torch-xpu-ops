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
from torch.testing._internal.common_utils import TestCase

import pytest

device = torch.device("xpu")


class TestGridSamplerNanGrid(TestCase):
    def _check_2d(self, mode, padding_mode, align_corners):
        # A NaN grid coordinate must pick the near-corner border pixel like
        # CPU and CUDA; XPU used to return the far-corner pixel because the
        # clip helper kept std::min/std::max ternary NaN semantics
        # (issue #6430).
        x = torch.arange(1, 17, dtype=torch.float32).reshape(1, 1, 4, 4)
        grid = torch.tensor([[[[float("nan"), float("nan")]]]], dtype=torch.float32)
        expected = x[0, 0, 0, 0].item()  # near-corner border pixel

        out = F.grid_sample(
            x.to(device),
            grid.to(device),
            mode=mode,
            padding_mode=padding_mode,
            align_corners=align_corners,
        )
        self.assertEqual(out.item(), expected)

    def test_nan_grid_2d_all_modes(self):
        for align_corners in (False, True):
            for padding_mode in ("border", "reflection"):
                for mode in ("bilinear", "nearest"):
                    self._check_2d(mode, padding_mode, align_corners)

    def test_nan_grid_2d_matches_cpu(self):
        # One NaN coordinate and one finite coordinate per sample; the finite
        # coordinate keeps its normal contribution.
        x = torch.arange(1, 17, dtype=torch.float32).reshape(1, 1, 4, 4)
        grid = torch.tensor([[[[float("nan"), 1.5], [-0.4, float("nan")]]]])
        for padding_mode in ("border", "reflection"):
            for mode in ("bilinear", "nearest"):
                cpu = F.grid_sample(
                    x, grid, mode=mode, padding_mode=padding_mode, align_corners=False
                )
                xpu = F.grid_sample(
                    x.to(device),
                    grid.to(device),
                    mode=mode,
                    padding_mode=padding_mode,
                    align_corners=False,
                )
                self.assertEqual(xpu.cpu(), cpu)

    def test_nan_grid_3d_near_corner(self):
        # CUDA clips NaN grid coordinates to 0 in 3D as well, so the XPU
        # kernel returns the near-corner voxel. The CPU 3D forward keeps
        # strict std::min/std::max semantics and returns the far-corner
        # voxel (64.0) - an upstream CPU/CUDA divergence this test does
        # not adopt; compare against the CUDA-consistent expectation.
        x = torch.arange(1, 65, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
        grid = torch.full((1, 1, 1, 1, 3), float("nan"))
        for padding_mode in ("border", "reflection"):
            for mode in ("bilinear", "nearest"):
                xpu = F.grid_sample(
                    x.to(device),
                    grid.to(device),
                    mode=mode,
                    padding_mode=padding_mode,
                    align_corners=False,
                )
                self.assertEqual(xpu.item(), x[0, 0, 0, 0, 0].item())

    def test_finite_grid_unaffected(self):
        # Guard against the clip change altering finite coordinates. Uses
        # in-bounds grids plus out-of-bounds border/reflection samples
        # (clipping paths). Partially out-of-bounds zeros-padding bilinear
        # samples are not covered here: XPU drops the whole sample instead
        # of blending the in-bounds taps with zeros there, a separate
        # pre-existing divergence from CPU.
        torch.manual_seed(0)
        x = torch.randn(2, 3, 8, 8)
        grid_in = torch.rand(2, 12, 12, 2) * 2 - 1  # in [-1, 1]
        grid_oob = torch.rand(2, 12, 12, 2) * 4 - 2  # includes out of bounds
        cases = [
            ("zeros", grid_in),
            ("border", grid_in),
            ("reflection", grid_in),
            ("border", grid_oob),
            ("reflection", grid_oob),
        ]
        for padding_mode, grid in cases:
            for mode in ("bilinear", "nearest"):
                for align_corners in (False, True):
                    cpu = F.grid_sample(
                        x,
                        grid,
                        mode=mode,
                        padding_mode=padding_mode,
                        align_corners=align_corners,
                    )
                    xpu = F.grid_sample(
                        x.to(device),
                        grid.to(device),
                        mode=mode,
                        padding_mode=padding_mode,
                        align_corners=align_corners,
                    )
                    self.assertEqual(xpu.cpu(), cpu)


if __name__ == "__main__":
    TestCase._default_dtype = torch.float32
    pytest.main([__file__])
