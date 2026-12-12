# Divide renorm (and embedding-renorm) by the norm exactly; drop the +epsilon guard

Intel torch-xpu-ops patch for https://github.com/intel/torch-xpu-ops/issues/6128
(upstream CPU/CUDA fix proposal: https://github.com/pytorch/pytorch/pull/204132,
same-defect CPU report: https://github.com/pytorch/pytorch/issues/204119)

## Root cause

Two XPU copies add an epsilon to the renorm denominator:

- `src/ATen/native/xpu/sycl/RenormKernel.cpp` (`Tensor.renorm` / `renorm_`):
  `maxnorm / (norm + 1e-7)`. The guard is unnecessary: the scaling branch only
  runs when `norm > maxnorm >= 0`, so `norm > 0`. The absolute epsilon makes
  renormalised rows land below `max_norm` with an unbounded relative error:
  ~2e-8 relative at `max_norm = 1`, 4.8% at `1e-6`, and a row with norm
  `2e-7` renormed to `max_norm = 1e-7` lands 33% short (`6.7e-8` instead of
  `1e-7`).
- `src/ATen/native/xpu/sycl/Embedding.cpp` (`F.embedding(max_norm=...)` /
  `embedding_bag` renorm): `max_norm / (norm + numeric_limits<accscalar_t>::epsilon())`,
  a dtype-relative variant of the same unnecessary guard.

The renorm kernel is a faithful port of the current upstream CUDA kernel; the
upstream fix proposal pytorch#204132 divides by `norm` exactly on CPU, CUDA and
MPS. This patch mirrors that for XPU so both copies renormalise rows to
`max_norm` exactly.

## Verification (Arc B580, torch 2.17.0.dev20261209+xpu wheel)

Before (fp64):
```
x.renorm(2, 0, 1e-7) on a row with norm 5e-7 -> row norm 6.7e-8 (33% short)
x.renorm(2, 0, 1.0)  on a row with norm 5   -> 0.9999999800000003
```
After: all dtypes (fp64/fp32/fp16/bf16) renormalise the long row to within
dtype rounding of `max_norm`; fp64 lands exactly (`1.0`, `1e-7`, sweep
`{1, 1e-4, 1e-6, 1e-7}`); rows with `norm <= max_norm` and zero rows are
untouched; `F.embedding(max_norm=1)` fp32/fp64 output norm == 1.0.

Note: until pytorch#204132 lands upstream, XPU is now more exact than CPU for
this op (CPU still carries the `+1e-7`); differences are ~2e-8 relative at
typical `max_norm` and far inside all UT tolerances.

## Repo / branch

Branch `fix/renorm-exact-max-norm` (based on upstream main 992581e55).
