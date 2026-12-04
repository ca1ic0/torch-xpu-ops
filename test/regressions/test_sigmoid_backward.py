# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
# Regression test for https://github.com/intel/torch-xpu-ops/issues/6508
# (XPU counterpart of pytorch/pytorch#207510, CPU fix d5289c62):
# SigmoidBackwardFloatFunctor must compute grad * (1 - out) * out in
# at::opmath_type<scalar_t> and round once; the scalar_t chain double-rounds
# fp16/bf16 results. Mirrors upstream test_sigmoid_backward_reduced_precision
# (exact comparison, 1027 elements).
import torch
from torch.testing._internal.common_utils import TestCase

xpu_device = torch.device("xpu")


class TestSigmoidBackward(TestCase):
    def test_sigmoid_backward_reduced_precision(self):
        torch.manual_seed(0)
        for dtype in (torch.half, torch.bfloat16):
            grad = torch.randn(1027, device=xpu_device).to(dtype)
            out = torch.rand(1027, device=xpu_device).to(dtype)
            expected = (grad.float() * (1 - out.float()) * out.float()).to(dtype)
            actual = torch.ops.aten.sigmoid_backward(grad, out)
            self.assertEqual(expected, actual)

    def test_sigmoid_backward_finite_extremes(self):
        # Once-rounded float semantics must also hold for saturated outputs
        # (out near 0/1) where 1 - out in scalar_t loses the most precision.
        torch.manual_seed(1)
        for dtype in (torch.half, torch.bfloat16):
            grad = torch.randn(1027, dtype=torch.float32).mul(3).to(dtype)
            out = torch.rand(1027, dtype=torch.float32).clamp(1e-4, 1 - 1e-4).to(dtype)
            expected = (grad.float() * (1 - out.float()) * out.float()).to(dtype)
            actual = torch.ops.aten.sigmoid_backward(
                grad.xpu(), out.xpu()
            )
            self.assertEqual(expected, actual.cpu())
