# Fix sparse softmax backward gradients for negative dim

Fixes #6518

## Summary

`softmax_backward_sparse_xpu_kernel` and `log_softmax_backward_sparse_xpu_kernel` in
`src/ATen/native/sparse/xpu/sycl/SparseSoftmaxKernels.cpp` passed the raw (possibly
negative) `dim_` to `xpu_sparse_coo_softmax_backward` instead of the normalized `dim`
returned by `softmax_backward_sparse_input_preprocessing`. For a negative dim the
kernel then compared `dim >= sparse_dim` on the raw value and pooled along the wrong
dimension, silently producing wrong gradients (the forward is correct, so autograd
gradients for `dim=-1` disagree with `dim=ndim-1` and with CPU).

This is the XPU instance of pytorch/pytorch#207891; the upstream CPU/CUDA fix draft
pytorch/pytorch#207893 changes the same two call sites in `SoftMax.cpp` / `SoftMax.cu`
and does not cover XPU (the kernels live here).

## Root cause

```cpp
std::tie(grad_input, grad, output, dim) =
    softmax_backward_sparse_input_preprocessing(grad_, output_, dim_, input_, "softmax_backward");
...
xpu_sparse_coo_softmax_backward<scalar_t, false>(
    grad_input, grad, output, dim_, input_.scalar_type());   // dim_ -> dim
```

Both backward entry points (softmax at line 700, log_softmax at line 724 on main)
pass the unwrapped `dim_`. The forward entry points already use the normalized
`dim`, which is why only gradients are wrong. `xpu_sparse_coo_softmax_backward`
uses the value to (a) choose the dense vs. sparse pool path via
`dim >= sparse_dim` and (b) build pool offsets / `dim - sparse_dim` shifts, so a
negative value selects the wrong path and pools along the wrong dimension.
Nothing raises.

## Evidence

Wheel `2.17.0.dev20261205+xpu` on Arc B580 (fp64, exact issue reproducer —
bit-identical to the numbers in the issue):

```
_sparse_softmax      fwd_equal=True  bwd_equal=False  neg_dim_matches_cpu_dim1=False
  grad dim=1  [[ 0.5898, -0.5898,  0.0000], [ 0.0000, -0.4915,  0.4915]]   # == CPU
  grad dim=-1 [[ 0.1966, -0.3932,  0.0000], [ 0.0000,  0.0983,  0.5898]]   # wrong
_sparse_log_softmax  fwd_equal=True  bwd_equal=False  neg_dim_matches_cpu_dim1=False
```

Self-built torch (d0f2af8 + this patch) on Arc A770, hybrid input
(sparse_dim=1, dense_dim=1) — the raw `-1` wrongly selects the sparse-pool path
even though the normalized dim targets the dense part:

```
                      before (buggy)                          after (patched)
softmax dim=-1  [[0.0819, 0.1848, 0.2227], [0, 0, 0]]   [[0., 0., 0.], [0., 0., 0.]]  == dim=+1
log_softmax     dim=-1 != dim=+1                        dim=-1 == dim=+1
                ([[0.9100, 0.7553, 0.3348], ...])       ([[0.7299, 0.2658, -0.9957], ...])
```

(The all-zeros gradient is the correct result: softmax over the dense dim sums
to 1, so `y.sum().backward()` has zero gradient.)

## Testing

- `test/regressions/test_sparse_softmax_negative_dim.py` (new), four cases:
  hybrid and pure-sparse, each fp32 + fp64; pure-sparse checks
  `grad(dim=-1) == grad(ndim-1) == CPU`. On A770 (patched build):
  `Ran 4 tests — OK (skipped=3)`; `test_sparse_softmax_hybrid_negative_dim_float32`
  passes, the skips are the documented fp64-aspect device limitation. On the
  unpatched B580 wheel all four cases fail (negative control).
- Official `test/test_sparse.py -k softmax` on the patched A770 build: 8/12
  pass; the 4 errors are pre-existing environment failures (fp64 aspect ×3 and
  the pure-sparse fp32 forward's PSTL fp64-aspect requirement), identical
  before/after and on stock wheels.

## Notes for reviewers

- Mirrors pytorch/pytorch#207893 (CPU/CUDA) one-for-one; keep the three in sync
  when the upstream draft lands.
- Independent observation (not addressed here): on devices without the fp64
  aspect (DG2), the pure-sparse softmax *forward* fails for all dtypes because
  the PSTL kernels require fp64 — worth a separate oneDPL-level issue.
