# Fix test_peak_memory_foreach Muon peak-memory bound on XPU

Fixes https://github.com/intel/torch-xpu-ops/issues/6640

## Summary

The newly parametrized `test_peak_memory_foreach_Muon_xpu_float32` fails on XPU with
`AssertionError: 32256 not less than or equal to 25267.2`: the `_test_peak_memory_foreach`
override in `test/xpu/test_optim_xpu.py` has no per-optimizer `nintermediates` entry for
Muon, so Muon is held to the default budget of 1 intermediate while its multi-tensor
Newton-Schulz step legitimately keeps ~2.6 intermediate lists live.

## Root cause

Measured on BMG (B580, torch 2.17.0.dev20261213+xpu) by tracing `torch.xpu.memory_allocated()`
around every `torch._foreach_*` call inside the second (steady-state) step:

- `_foreach_lerp_` (momentum): in-place, no allocation.
- NS entry: `u.to(torch.bfloat16, copy=True)` for 10 params: 10 x 256B -> 10 x 512B
  (each small allocation rounds up to a full 512-byte minimum block on XPU).
- `torch._foreach_norm(updates)`: +5120B transient (10 scalar outputs, 512B each).
- `torch._foreach_clamp_min(...)`: +5120B while the norm outputs are still alive.
- `del norms` frees one list; `_foreach_div_` / `_foreach_mul_` / `_foreach_add_` are in-place.

Peak = st + bf16 copies (1.0) + norm outputs (1.0) + clamp outputs (1.0) - overlap
~= st + 2.6 intermediate lists (13312B), i.e. 32256 vs the allowed (18944 + 5120) * 1.05 = 25267.2.

The scalar-output allocation pattern is identical in pytorch CUDA
`foreach_tensor_norm_cuda_internal` (10 x `empty_cuda({})`); CUDA passes the bound only
because of its small-buffer optimization, which XPU lacks (upstream note: "XPU has no
small buffer optimization either"). NAdam/RAdam/Adadelta already have per-optimizer
nintermediates entries; Muon foreach is new upstream (pytorch#206816) and was missed.

## Fix

Add a Muon branch to the override with `nintermediates = 3` and a comment documenting the
measured allocation trace. With this change, on B580 + the failing wheel:

- before: `test_peak_memory_foreach_Muon_xpu_float32` FAILED (32256 > 25267.2)
- after: 13/13 `-k peak_memory` tests PASSED (incl. Muon)

## Notes

- pytorch#208601 (NS matmul batching, open) will change Muon foreach memory profile again;
  revisit the bound when it lands.
- pytorch-side tracker: pytorch#209347 (same failure in pytorch XPU CI).
