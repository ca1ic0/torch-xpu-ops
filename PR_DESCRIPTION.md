# Derive softmax inner_size from sizes instead of strides

## Summary

All four softmax host wrappers (`spatial_softmax_forward`,
`spatial_softmax_backward`, `masked_softmax_forward`,
`masked_softmax_backward` in `src/ATen/native/xpu/sycl/SoftMaxKernels.cpp`)
computed

```cpp
auto inner_size = input.stride(dim);
auto outer_size = input.numel() / (inner_size * dim_size);
```

A contiguous view may carry an oversized stride on its size-1 dim — e.g.
`randn(1, N)[:, k:]` has shape `(1, N-k)` with strides `(N, 1)` and
`is_contiguous() == True` (the contiguity walk skips size-1 dims), so both
the `.contiguous()` in `_softmax_kernel` and the `TORCH_CHECK` in
`host_softmax` pass it through unchanged. Then `inner_size = N` instead of
`N-k`, `outer_size` evaluates to **0**, and the spatial kernel launches a
zero-sized global range: no work-groups run and the output keeps its previous
contents.

```python
import torch
x = torch.randn(1, 1024, device="xpu")[:, 512:]  # (1, 512), strides (1024, 1)
out = torch.full((1, 512), -7.0, device="xpu")
torch.ops.aten._softmax.out(x, 0, False, out=out)
print(out.min().item(), out.max().item())  # -7.0 -7.0 on XPU, 1.0 1.0 on CPU
y = x.softmax(0)                            # uninitialized memory
```

CUDA `host_softmax` / `host_softmax_backward` derive both extents from the
**sizes**; this PR does the same via a small `softmax_inner_size` helper, so
the softmax dim's stride is never consulted. The kernels' dense linear
addressing is unchanged and remains correct for every `is_contiguous()`
tensor (a size-1 dim never advances the linear index).

Fixes #6486. Found via a vLLM test in intel/intel-xpu-backend-for-triton#8353.

## Testing

- Regression tests added to `test/regressions/test_softmax.py` covering the
  forward/`out=`/`half_to_float` variants, `_softmax_backward_data` with a
  sliced-view saved output, and `_masked_softmax` over the same view
  (all four fixed host sites).
- A770 (DG2), pytorch d0f2af8 + txo main + this patch:
  - issue repro: before `-7.0/-7.0` (untouched output) → after `1.0/1.0` (matches CPU);
    plain `x.softmax(0)` before returned uninitialized memory `-7.0/0.0` → after `1.0/1.0`.
  - new regression tests: 3/3 pass; full `test_softmax.py`: 4/4 pass.
