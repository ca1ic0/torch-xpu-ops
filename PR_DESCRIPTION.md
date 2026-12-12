# Fix `unique(dim=...)` NaN handling: strict weak ordering + NaN-row collapse

Intel torch-xpu-ops patch for https://github.com/intel/torch-xpu-ops/issues/5562
(upstream twin: https://github.com/pytorch/pytorch/issues/199057)

## Root cause

`UniqueDimLessFunctor` in `src/ATen/native/xpu/sycl/UniqueKernels.cpp` compares
sub-tensor elements with raw `<` / `>`. Both comparisons are false whenever
either operand is NaN, so the comparator is not a strict weak ordering: once the
input contains a NaN, `pstl::sort` output order is undefined, duplicate rows
stop grouping together, and the adjacent-run passes (`compute_unique` /
`compute_inverse`) run over an effectively unsorted index sequence. Observed
symptoms: duplicates not deduplicated, wrong counts, unsorted output, and even
dropped rows (9-row fuzz case). The `dim=None` path in the same file is
unaffected because its comparator uses `std::isless`.

The `UniqueDimEqualFunctor` / `UniqueDimNotEqualFunctor` compare with `!=`, so
two NaN sub-tensors are never equal even after ordering is fixed.

## Fix

- `UniqueDimLessFunctor`: for floating types, order NaN after every number
  (NaN row compares greater unless both are NaN), and use `std::isless` for
  number pairs - the same convention the flat path and `at::sort` use.
- `UniqueDimEqualFunctor` / `UniqueDimNotEqualFunctor`: treat two NaN elements
  as equal, so NaN sub-tensors collapse to a single output row with a merged
  count - matching `numpy.unique(axis=...)` (numpy >= 1.21) and the XPU
  `dim=None` path. Non-floating types keep the raw `<` / `>` / `!=` code
  paths (`if constexpr` guarded, zero codegen change for ints/bool).

Note the CPU `unique(dim=)` comparator has the same defect (pytorch#199057 is
still open), so CPU cannot be used as an oracle for NaN inputs; verification
below uses `numpy.unique` and hard-coded expectations.

## Verification (Arc B580, torch 2.17.0.dev20261209+xpu wheel)

Before:
```
unique([[0],[nan],[0]], dim=0) -> values [0.0, nan, 0.0], counts [1, 1, 1]  (want [0, nan] / [2, 1])
unique([[1],[nan],[0],[0]], dim=0) -> [1.0, nan, 0.0]  (want [0, 1, nan])
9x3 fuzz vs numpy: order and grouping wrong whenever a NaN is present; a row
was dropped entirely (6 output rows for 7 unique inputs) in one iteration.
```
After: all targeted cases pass (issue case, NaN-last ordering, dim=1,
unique_consecutive, inverse_indices, two-NaN-rows collapse); 60-iteration fuzz
against `numpy.unique(axis=0)` matches value-for-value and count-for-count;
40-iteration NaN-free fuzz still matches CPU bitwise.

## Repo / branch

Branch `fix/unique-dim-nan-ordering` (based on upstream main 992581e55).
