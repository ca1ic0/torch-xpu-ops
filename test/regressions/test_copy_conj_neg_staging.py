# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]

"""
Regression test for copy_ of conjugate/negative views across the CPU/XPU
boundary when broadcasting forces temporary staging (issue #5683).

The staging path materialized the source view with .contiguous() (which
already applies the conj/neg transform) and then re-set the view bits,
so the recursive copy applied the transform a second time and silently
wrote the *physical* values: copy_(z.conj()) left 1+2j where 1-2j was
expected.
"""

import torch
from torch.testing._internal.common_utils import run_tests, TestCase


class TestCopyConjNegStaging(TestCase):
    def setUp(self):
        super().setUp()
        # (2, 1): broadcasting to (2, 2) forces temporary staging
        self.z_cpu = torch.tensor([[1 + 2j], [3 + 4j]], dtype=torch.complex64)
        self.z_xpu = self.z_cpu.xpu()
        self.ref_conj = torch.empty(2, 2, dtype=torch.complex64)
        self.ref_conj.copy_(self.z_cpu.conj())
        self.ref_neg = torch.empty(2, 2, dtype=torch.complex64)
        self.ref_neg.copy_(self.z_cpu.neg())

    def test_conj_cpu_to_xpu_broadcast(self):
        dst = torch.empty(2, 2, dtype=torch.complex64, device="xpu")
        dst.copy_(self.z_cpu.conj())
        torch.testing.assert_close(dst.cpu(), self.ref_conj, rtol=0, atol=0)

    def test_neg_cpu_to_xpu_broadcast(self):
        dst = torch.empty(2, 2, dtype=torch.complex64, device="xpu")
        dst.copy_(self.z_cpu.neg())
        torch.testing.assert_close(dst.cpu(), self.ref_neg, rtol=0, atol=0)

    def test_conj_xpu_to_cpu_broadcast(self):
        dst = torch.empty(2, 2, dtype=torch.complex64)
        dst.copy_(self.z_xpu.conj())
        torch.testing.assert_close(dst, self.ref_conj, rtol=0, atol=0)

    def test_conj_xpu_to_xpu_broadcast(self):
        dst = torch.empty(2, 2, dtype=torch.complex64, device="xpu")
        dst.copy_(self.z_xpu.conj())
        torch.testing.assert_close(dst.cpu(), self.ref_conj, rtol=0, atol=0)

    def test_conj_cpu_to_xpu_strided_view(self):
        # non-broadcast strided view also goes through staging when the
        # destination is non-contiguous
        src_cpu = torch.tensor(
            [[1 + 2j, 3 + 4j], [5 + 6j, 7 + 8j]], dtype=torch.complex64
        )
        src_view = src_cpu.t().conj()  # transposed + conj: not viewable
        dst = torch.empty(2, 2, dtype=torch.complex64, device="xpu")
        dst.copy_(src_view)
        ref = torch.empty(2, 2, dtype=torch.complex64)
        ref.copy_(src_cpu.t().conj())
        torch.testing.assert_close(dst.cpu(), ref, rtol=0, atol=0)

    def test_conj_view_of_dst_is_untouched(self):
        # dst itself being a conj view must keep working (no double negate)
        dst_view = torch.empty(2, 2, dtype=torch.complex64, device="xpu")
        dst_view = dst_view.conj()
        dst_view.copy_(self.z_cpu)
        expected = torch.empty(2, 2, dtype=torch.complex64)
        expected = expected.conj()
        expected.copy_(self.z_cpu)
        torch.testing.assert_close(dst_view.cpu(), expected, rtol=0, atol=0)

    def test_imag_of_staged_conj_copy(self):
        # from the issue report: the imag sign flip is the observable
        z = torch.tensor([1 + 2j, 1 + 2j], dtype=torch.complex64, device="xpu")
        out = z.imag
        torch.testing.assert_close(out.cpu(), torch.tensor([2.0, 2.0]), rtol=0, atol=0)
        src = self.z_cpu.conj().expand(2, 2).contiguous().xpu()
        dst = torch.empty(2, 2, dtype=torch.complex64, device="xpu")
        dst.copy_(src)
        torch.testing.assert_close(dst.imag.cpu(), src.imag.cpu(), rtol=0, atol=0)


if __name__ == "__main__":
    run_tests()
