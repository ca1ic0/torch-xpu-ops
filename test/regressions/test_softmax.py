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

cpu_device = torch.device("cpu")
xpu_device = torch.device("xpu")


class TestNNMethod(TestCase):
    def test_softmax_half_to_float(self):
        shape = [
            [8],
            [7, 8],
            [8192, 64],
            [8192, 8192],
            [7, 8, 512],
            [7, 8, 11],
            [16, 7, 8, 512],
            [16, 7, 8, 512, 35],
            [117, 7, 9, 513, 35],
        ]
        input_type = torch.float16
        output_type = torch.float
        for i in range(len(shape)):
            for j in range(len(shape[i])):
                dim = j - 1
                x = torch.randn(shape[i]).to(input_type)
                grad = torch.randn(shape[i]).to(output_type)
                x_cpu = x.clone().requires_grad_()
                y_cpu = F.softmax(x_cpu, dim, dtype=output_type)
                y_cpu.backward(grad.clone())

                x_xpu = x.clone().to(xpu_device).requires_grad_()
                y_xpu = F.softmax(x_xpu, dim, dtype=output_type)
                y_xpu.backward(grad.clone().to(xpu_device))
                self.assertEqual(y_cpu, y_xpu.cpu())
                self.assertEqual(x_cpu.grad, x_xpu.grad.cpu())

    def test_softmax_size1_dim_oversized_stride(self):
        # GitHub issue #6486: a contiguous view may carry an oversized
        # stride on its size-1 dim (randn(1, N)[:, k:] has strides
        # (N, 1)). Deriving inner_size from stride(dim) zeroed outer_size
        # and the kernel launch was skipped entirely.
        x = torch.randn(1, 1024)[:, 512:]  # shape (1, 512), strides (1024, 1)
        self.assertTrue(x.is_contiguous())
        x_xpu = x.to(xpu_device)
        self.assertEqual(tuple(x_xpu.stride()), (1024, 1))

        ref = torch.softmax(x, 0)
        self.assertEqual(torch.softmax(x_xpu, 0).cpu(), ref)
        self.assertEqual(
            torch.log_softmax(x_xpu, 0).cpu(), torch.log_softmax(x, 0)
        )

        out = torch.full((1, 512), -7.0, device=xpu_device)
        torch.ops.aten._softmax.out(x_xpu, 0, False, out=out)
        self.assertEqual(out.cpu(), ref)

        for dtype in (torch.float16, torch.bfloat16):
            xh = x.to(dtype)
            self.assertEqual(
                F.softmax(xh.to(xpu_device), 0, dtype=torch.float32).cpu(),
                F.softmax(xh, 0, dtype=torch.float32),
            )

    def test_softmax_backward_size1_dim_oversized_stride(self):
        # Same host-side inner_size derivation in the backward wrapper: a
        # saved forward output that is itself such a sliced view hit the
        # same zero-work-group launch and never wrote grad_input.
        base = torch.randn(1, 1024)
        out = torch.softmax(base, -1)[:, 512:]  # (1, 512), strides (1024, 1)
        self.assertTrue(out.is_contiguous())
        grad = torch.randn(1, 512)

        ref = torch.ops.aten._softmax_backward_data(grad, out, 0, torch.float32)
        res = torch.ops.aten._softmax_backward_data(
            grad.to(xpu_device), out.to(xpu_device), 0, torch.float32
        )
        self.assertEqual(res.cpu(), ref)

    def test_masked_softmax_size1_dim_oversized_stride(self):
        x = torch.randn(1, 1024)[:, 512:]  # shape (1, 512), strides (1024, 1)
        mask = torch.rand(1, 512) > 0.5
        ref = torch.ops.aten._masked_softmax(x, mask, 0, 2)
        res = torch.ops.aten._masked_softmax(
            x.to(xpu_device), mask.to(xpu_device), 0, 2
        )
        self.assertEqual(res.cpu(), ref)
