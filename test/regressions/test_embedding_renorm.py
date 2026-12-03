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


class TestEmbeddingRenorm(TestCase):
    def _renorm_case(self, row, max_norm, norm_type, dtype=torch.float32):
        weight_cpu = torch.tensor([row], dtype=dtype)
        weight_device = weight_cpu.to("xpu")
        index_cpu = torch.zeros(1, dtype=torch.long)
        index_device = index_cpu.to("xpu")
        torch.embedding_renorm_(weight_cpu, index_cpu, max_norm, norm_type)
        torch.embedding_renorm_(weight_device, index_device, max_norm, norm_type)
        self.assertEqual(weight_device.cpu(), weight_cpu)

    def test_embedding_renorm_negative_general_norm_type(self):
        # Regression test for https://github.com/intel/torch-xpu-ops/issues/6491.
        # The p-norm is (sum |x_i|^p)^(1/p); the XPU renorm_kernel summed
        # pow(x, p) without abs() for norm types other than 1 and 2, so rows
        # with negative entries were left unnormalized (NaN or cancelling
        # norm) or rescaled with the wrong norm.
        rows = (
            [-3.0, 3.0],
            [-3.0, 1.0],
            [-2.0, 3.0],
            [-2.0, -3.0, 1.0],
        )
        for row in rows:
            for norm_type in (1.5, 3.0):
                self._renorm_case(row, 1.0, norm_type)

    def test_embedding_renorm_positive_rows_unchanged(self):
        # Positive entries were already correct; keep them covered so the
        # abs() cannot perturb the fast paths.
        for norm_type in (1.0, 1.5, 2.0, 3.0):
            self._renorm_case([3.0, 4.0], 1.0, norm_type)

    def test_embedding_max_norm_negative_entries(self):
        # F.embedding / nn.Embedding(max_norm=...) route through
        # embedding_renorm_ and must agree with the CPU result.
        weight_cpu = torch.tensor([[-3.0, 4.0]], dtype=torch.float32)
        weight_xpu = weight_cpu.to("xpu")
        index = torch.tensor([0])
        out_cpu = torch.nn.functional.embedding(
            index, weight_cpu, max_norm=1.0, norm_type=1.5
        )
        out_xpu = torch.nn.functional.embedding(
            index.to("xpu"), weight_xpu, max_norm=1.0, norm_type=1.5
        )
        self.assertEqual(out_xpu.cpu(), out_cpu)


if __name__ == "__main__":
    run_tests()
