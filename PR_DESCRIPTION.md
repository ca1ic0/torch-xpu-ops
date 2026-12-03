# Guard test_nan_assert with skip_if_lt_x_gpu(2)

Fixes #6419

## Summary

`ProcessGroupXCCLTest.test_nan_assert` reads `self.rank_to_GPU[self.rank][0]` but, unlike every other multi-rank test in the class, had no `@skip_if_lt_x_gpu(2)` guard. When fewer GPUs are visible than `world_size`, rank 1 crashes with:

```
File "third_party/torch-xpu-ops/test/xpu/distributed/test_c10d_xccl.py", line 356, in test_nan_assert
    device = self.rank_to_GPU[self.rank][0]
IndexError: list index out of range
```

## Fix

Add the same `@skip_if_lt_x_gpu(2)` decorator the adjacent multi-rank tests (`test_allgather_*`, `test_broadcast_*`, `test_allreduce_*`, …) already use, placed between `@requires_xccl()` and `@parametrize`.

## Validation

On a 1-GPU XPU host (Arc B580, torch 2.16.0a0):

- `skip_but_pass_in_sandcastle_if(not torch.xpu.device_count() >= 2, ...)` — the exact expression the helper builds — marks a decorated dummy test skipped (`__unittest_skip__ = True`, reason "atleast 2 GPUs needed"), so all six parametrized variants (`float16/float32/float64/bfloat16/float8_e4m3fn/float8_e5m2`) skip instead of crashing rank 1.
- The unguarded path reproduces the reported failure shape: `rank_to_GPU = [[0]]` (one entry per visible GPU) and rank 1 → `IndexError: list index out of range`.

Full 2-rank execution requires an XCCL-enabled build (`c10d.is_xccl_available()`); the guard itself is device-count only and matches the established pattern in the same file.
