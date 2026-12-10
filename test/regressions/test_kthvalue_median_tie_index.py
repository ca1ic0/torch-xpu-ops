# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]

"""
Regression test for kthvalue/median tie-index selection on XPU (issue #5612).

The gather kernels stored the tie index with an unsynchronized
last-write-wins store, so kthvalue/median(dim)/nanmedian(dim) did not
return the first occurrence of the selected value (the behavior CUDA has
had since pytorch#165762). On some devices the race could even leave the
indices output unwritten.
"""

import torch
from torch.testing._internal.common_utils import run_tests, TestCase
from torch.testing._internal.common_device_type import instantiate_device_type_tests


def assert_first_occurrence(x, values, indices, dim):
    wrong = []
    for r in range(x.shape[0]):
        val = x[r, indices[r]]
        first = (x[r] == val).nonzero()[0, 0].item()
        if indices[r].item() != first:
            wrong.append((r, indices[r].item(), first))
        # values must point at the selected element
        assert val.item() == values[r].item()
    assert not wrong, f"tie-index rows wrong: {wrong[:5]} (of {x.shape[0]})"


class TestKthValueMedianTieIndex(TestCase):
    def test_kthvalue_median_tie_index(self):
        torch.manual_seed(0)
        # many duplicated values -> tie-prone
        x = torch.randint(0, 3, (512, 4097), dtype=torch.float32).xpu()
        v, i = torch.kthvalue(x, 2049, dim=1)
        assert_first_occurrence(x.cpu(), v.cpu(), i.cpu(), 1)
        vm, im = x.median(dim=1)
        assert_first_occurrence(x.cpu(), vm.cpu(), im.cpu(), 1)
        vn, im_n = x.nanmedian(dim=1)
        assert_first_occurrence(x.cpu(), vn.cpu(), im_n.cpu(), 1)

    def test_median_first_occurrence_simple(self):
        # median value 5 appears at indices 1 and 3; both must report 1
        x = torch.tensor([[7.0, 5.0, 9.0, 5.0, 2.0]]).xpu()
        v, i = x.median(dim=1)
        self.assertEqual(v.item(), 5.0)
        self.assertEqual(i.item(), 1)

    def test_kthvalue_first_occurrence_simple(self):
        # k-th (2nd smallest) value 2 appears at indices 0 and 4
        x = torch.tensor([[2.0, 8.0, 9.0, 7.0, 2.0]]).xpu()
        v, i = torch.kthvalue(x, 2, dim=1)
        self.assertEqual(v.item(), 2.0)
        self.assertEqual(i.item(), 0)

    def test_deterministic_no_alert(self):
        x = torch.randint(0, 3, (4, 129), dtype=torch.float32).xpu()
        torch.use_deterministic_algorithms(True)
        try:
            torch.kthvalue(x, 64, dim=1)
            x.median(dim=1)
        finally:
            torch.use_deterministic_algorithms(False)


instantiate_device_type_tests(
    TestKthValueMedianTieIndex, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
