# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import unittest

import torch
from torch.testing._internal.common_utils import TestCase, run_tests

cpu_device = torch.device("cpu")
xpu_device = torch.device("xpu")


class TestNestedToPaddedTensorInt64Offsets(TestCase):
    # Refer to https://github.com/intel/torch-xpu-ops/issues/6460 and the
    # upstream CUDA report https://github.com/pytorch/pytorch/issues/207105:
    # the XPU add_padding kernels computed flat output/input offsets in
    # 32-bit arithmetic, so a padded output with more than INT32_MAX elements
    # wrapped the offsets of the trailing batches and wrote out of bounds
    # (UR_RESULT_ERROR_DEVICE_LOST on the reporter's device).

    def _check_to_padded(self, ts, padding, output_size=None):
        nt_xpu = torch.nested.as_nested_tensor([t.to(xpu_device) for t in ts])
        nt_cpu = torch.nested.as_nested_tensor(ts)
        out_xpu = torch.nested.to_padded_tensor(nt_xpu, padding, output_size)
        out_cpu = torch.nested.to_padded_tensor(nt_cpu, padding, output_size)
        self.assertEqual(out_xpu.to(cpu_device), out_cpu)

    def test_to_padded_small_sizes(self):
        # The fast path covers float/double/half for nested dims 2-4.
        torch.manual_seed(0)
        for dt in (torch.float32, torch.float64, torch.float16):
            ts2 = [torch.randn(l, 7, dtype=dt) for l in (3, 5, 1)]
            self._check_to_padded(ts2, 0.0)
            ts3 = [torch.randn(2, l, 9, dtype=dt) for l in (4, 2, 7)]
            self._check_to_padded(ts3, -1.5)
            ts4 = [torch.randn(2, l, l + 1, dtype=dt) for l in (2, 4, 3)]
            self._check_to_padded(ts4, 2.0)
        # Explicit output_size larger than the ragged maximum.
        ts = [torch.randn(l, 3) for l in (2, 5)]
        self._check_to_padded(ts, 0.0, output_size=[3, 8, 3])

    def test_to_padded_int32_overflow(self):
        # B * H * L * L > INT32_MAX: the batch at index
        # (2**31 - 1) // (H * L * L) is the first whose flat output offset no
        # longer fits in int32. Uses the smallest dtype the fast path
        # dispatches (~4.04 GiB of padded output); skipped when the device
        # cannot provide a single allocation of that size.
        B, H, L = 128, 8, 1456
        numel = B * H * L * L
        self.assertTrue(numel > 2**31 - 1)
        per_batch = H * L * L
        first_over = (2**31 - 1) // per_batch

        torch.manual_seed(0)
        lens = [torch.randint(50, L // 2, ()).item() for _ in range(B)]
        lens[0] = L
        try:
            ts = [torch.randn(H, l, l, dtype=torch.float16).to(xpu_device) for l in lens]
            nt = torch.nested.as_nested_tensor(ts)
            del ts
            torch.xpu.empty_cache()
            out = torch.nested.to_padded_tensor(nt, 0.0)
            torch.xpu.synchronize()
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                self.skipTest(f"device cannot hold the >4 GiB padded output: {e}")
            raise

        checked = [0, 1, B // 2] + list(range(first_over, B))
        for i in checked:
            l = lens[i]
            blk = out[i].to(cpu_device).float()
            ref = nt[i].to(cpu_device).float()
            self.assertTrue(torch.equal(blk[:, :l, :l], ref), f"batch {i} data mismatch")
            self.assertEqual(blk[:, l:, :].abs().sum().item(), 0.0, f"batch {i} pad mismatch")
            self.assertEqual(blk[:, :l, l:].abs().sum().item(), 0.0, f"batch {i} pad mismatch")
        del out, nt
        torch.xpu.empty_cache()


if __name__ == "__main__":
    run_tests()
