# Make kthvalue/median tie-index selection deterministic on XPU (#5612)

https://github.com/intel/torch-xpu-ops/issues/5612

## Summary

XPU `kthvalue`, `median(dim)` and `nanmedian(dim)` picked the index of a tied
value with an unsynchronized last-write-wins store, so they did not return the
first occurrence of the selected value — the behavior CUDA has had since
pytorch#165762 (commit 79a4a9c02e73, landed 2025-10-25). On a 512x4097 float32
input with ~2049 tied values per row, **all 512 rows** reported a later
duplicate index for `kthvalue(k)`, `median(dim)` and `nanmedian(dim)`. Every
returned index still pointed at the correct *value* — this is a tie-index
defect only. On A770 the race could additionally leave the indices output
completely unwritten (uninitialized memory returned as the index). Under
`torch.use_deterministic_algorithms(True)` the op raised
`kthvalue XPU does not have a deterministic implementation`.

## Root cause

`gather_kth_value_kernel_func` / `gather_median_kernel_func`
(`src/ATen/native/xpu/sycl/Sorting.cpp`) find the rank-k value with a
work-group `radixSelect`, then every work-item scans the slice for the first
element equal to it and the winner does `indicesSliceStart[0] = i; break;` —
an unsynchronized store racing across work-items. The median kernel has the
same loop; the kthvalue kernel additionally writes nothing at all when the
racing item exits before any store lands.

## Fix (mirrors the landed CUDA fix)

- Resolve ties to the first occurrence with a work-group local minimum: an
  SLM `int32_t` slot, initialized to INT32_MAX by lane 0, updated with
  `sycl::atomic_ref<..., local_space>::fetch_min`, read after a
  `group_barrier` and written unconditionally (also fixes the
  uninitialized-index case).
- Add host-side `slicesize <= INT32_MAX` guards in `kthvalue_out_impl` and
  `median_with_indices_impl` (the SLM slot is 32-bit), mirroring the CUDA
  host check.
- Drop the `kthvalue XPU` / `median XPU with indices output`
  `alertNotDeterministic` calls and their comments.

## Validation (B580, torch 2.17.0.dev20261209 wheel → patched build)

- before: 512/512 wrong tie rows for kthvalue, median and nanmedian;
  deterministic-mode alert fired
- after: 0/512 wrong (first occurrence everywhere), values unchanged,
  `torch.use_deterministic_algorithms(True)` no longer alerts
- `test/regressions/test_kthvalue_median_tie_index.py` (new): 4 tests green

## Upstream context

CUDA fix: pytorch/pytorch#165762. The `torch/__init__.py`
`use_deterministic_algorithms` docstring still lists the CUDA kthvalue
alert — removing that entry is a pytorch-core follow-up.
