# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]

"""
Regression test for torch.isin with a non-contiguous multi-dimensional
test_elements on XPU (issue #5575).

The XPU default (broadcast) kernel flattened test_elements with .view(),
which raises "view size is not compatible with input tensor's size and
stride" for inputs that cannot be flattened without a copy (e.g. a
transposed matrix). numpy.isin and the CPU kernel accept such input.
"""

import torch
from torch.testing._internal.common_utils import run_tests, TestCase
from torch.testing._internal.common_device_type import instantiate_device_type_tests


class TestIsinNonContigTestElements(TestCase):
    # NB: the CPU reference is computed on a contiguous copy. The CPU
    # isin_default_kernel_cpu has the twin defect for inputs it cannot
    # flatten (upstream pytorch/pytorch#199211, open) - numpy.isin is the
    # semantic oracle and accepts the non-contiguous input directly.

    def test_isin_transposed_test_elements(self):
        elements = torch.arange(1000) % 7
        test_elements = torch.tensor([[1, 2], [3, 4]]).t()  # (2, 2) non-contig
        self.assertFalse(test_elements.is_contiguous())

        got = torch.isin(elements.xpu(), test_elements.xpu())
        expected = torch.isin(elements, test_elements.contiguous())
        torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)

    def test_isin_transposed_test_elements_invert(self):
        elements = torch.arange(100) % 5
        test_elements = torch.tensor([[1, 2], [3, 4]]).t()
        got = torch.isin(elements.xpu(), test_elements.xpu(), invert=True)
        expected = torch.isin(elements, test_elements.contiguous(), invert=True)
        torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)

    def test_isin_3d_transposed_test_elements(self):
        elements = torch.randint(0, 10, (17, 3))
        test_elements = torch.arange(12).reshape(3, 2, 2).permute(2, 0, 1)
        self.assertFalse(test_elements.is_contiguous())
        got = torch.isin(elements.xpu(), test_elements.xpu())
        expected = torch.isin(elements, test_elements.contiguous())
        torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)

    def test_isin_contiguous_test_elements_control(self):
        elements = torch.arange(1000) % 7
        test_elements = torch.tensor([[1, 2], [3, 4]])
        got = torch.isin(elements.xpu(), test_elements.xpu())
        expected = torch.isin(elements, test_elements)
        torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)


instantiate_device_type_tests(
    TestIsinNonContigTestElements, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
