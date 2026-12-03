# Take abs() of entries in embedding_renorm_ for general norm types

Fixes #6491

## Summary

`torch.embedding_renorm_` on XPU (and therefore `F.embedding` / `nn.Embedding` with `max_norm`) computes the wrong row norm for `norm_type` other than 1 or 2 when the row contains negative entries. Depending on the values, the row is left unnormalized (the norm is NaN or cancels out, so the `norm > max_norm` check fails) or is rescaled using the wrong norm — silently.

## Root cause

`renorm_kernel` in `src/ATen/native/xpu/sycl/Embedding.cpp` accumulated

```cpp
} else {
  v += std::pow(x, norm_type);   // x < 0 → NaN or wrong sign
}
```

The p-norm is `(sum |x_i|^p)^(1/p)`; the general branch must take `abs(x)` first, exactly like the norm_type==1 branch above it. CPU computes `row.norm(p)` and is correct.

This mirrors the same omission in the CUDA `renorm_kernel` reported upstream in pytorch/pytorch#207573, whose proposed fix pytorch/pytorch#207662 changes `std::pow(x, norm_type)` to `std::pow(std::abs(x), norm_type)` in `aten/src/ATen/native/cuda/Embedding.cu`. The XPU kernel inherited the bug; once #207662 lands, its device-generic test would fail on XPU until this is fixed here.

## Fix

One line in the SYCL renorm kernel:

```cpp
v += std::pow(std::abs(x), norm_type);
```

plus a regression test (`test/regressions/test_embedding_renorm.py`) covering:
- negative rows under norm_type 1.5 / 3.0 vs the CPU oracle (mirrors and extends the test proposed in pytorch/pytorch#207662),
- positive rows under 1 / 1.5 / 2 / 3 (guards the fast paths),
- the `F.embedding(max_norm=1.0, norm_type=1.5)` entry point.

## Validation (Arc A770, dg2 build of this tree)

Before (nightly-equivalent build):

```
dt=float32 p=1.5 row=[-3.0, 4.0] CPU=[-0.5372, 0.7163] XPU=[-3.0, 4.0]     match=False
dt=float32 p=3.0 row=[-3.0, 3.0] CPU=[-0.7937, 0.7937] XPU=[-3.0, 3.0]     match=False
dt=float32 p=3.0 row=[-2.0, 3.0] CPU=[-0.6114, 0.9171] XPU=[-0.7495, 1.1243] match=False
(8/8 float32 cases mismatched; fp64 additionally mismatches on fp64-capable GPUs per the issue)
```

After (this patch, incremental rebuild):

```
RESULT: ALL MATCH (fixed)     # all float32 cases match CPU within rtol=1e-5
```

- `test/regressions/test_embedding_renorm.py`: 3/3 PASSED
- upstream `test/nn/test_embedding.py -k renorm`: 1/1 PASSED (`test_embedding_renorm_non_contiguous_weight_xpu`)

fp64 cases were skipped on the A770 validation host (no fp64 aspect); the kernel path is dtype-generic through `accscalar_t` and the issue's B60 fp64 log shows the identical pre-fix mismatch.
