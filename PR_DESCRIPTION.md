# Fix complex log1p real-part cancellation near the unit circle

Intel torch-xpu-ops patch for https://github.com/intel/torch-xpu-ops/issues/5723

## Root cause

`Log1pFunctor` (in `src/ATen/native/xpu/sycl/UnaryLogKernels.cpp`) dispatches
complex inputs to `std::log1p`, i.e. the `__SYCL_DEVICE_ONLY__` branch of
`c10::complex` log1p (in `torch/headeronly/util/complex_math.h`, shared with
CUDA/Mac). That branch

1. selects the accurate `0.5 * log1p(r)` form only when `|z| < 0.5`, and
2. computes complex math in the tensor's own precision (no opmath upcast for
   complex64).

For `z` near the unit circle (`|z| ~ 1`, e.g. `-0.5 + 0.866i`), the `else`
branch evaluates the real part as `log(hypot(1+x, y))` with `|1+z| ~ 1`; one
rounding of `hypot` at ulp(1.0) swamps `log|1+z|`, so float32 inputs lose the
real part at 2.6e-3 relative error where the CPU (which computes complex64
unary math in double) reaches 4e-8.

The `__SYCL_DEVICE_ONLY__` branch exists deliberately (pytorch#174492 moved XPU
off the CPU formula after it NaN'd complex64 in `logcumsumexp`, #2816), so the
fix must not fall back to the CPU-formula branch.

## Fix

Add a local `log1p_compensated` helper in `UnaryLogKernels.cpp` and use it for
all complex types:

- keep the upstream `r = x*(x+2) + y*y` form (computing `(1+x)^2` first would
  round away the `2x` term of tiny inputs), but branch on `|r| < 0.5` **or**
  the original `|z| < 0.5`, so the accurate `0.5*log1p(r)` form is selected
  exactly where cancellation occurs and everywhere it was selected before;
- the `r == 0` case now returns real part 0 (correct: `log(|1+z|) = log(1) = 0`)
  instead of the upstream `{x, theta}` quirk, which becomes reachable outside
  the old gate (e.g. `z = -2` where `|1+z|^2 - 1 == 0` exactly);
- the hypot form remains the far-from-unit-circle and overflow-scale fallback,
  preserving #174492's NaN-free behavior;
- compute in `c10::complex<double>` regardless of input precision, matching the
  CPU, which also upcasts complex64 unary math to double. This is required: in
  float32 the `y*y` rounding alone caps `r`'s accuracy at ~3e-8 absolute and
  the real part at ~0.3% error near the unit circle.

`log`, `log2`, `log10` functors are untouched (their complex paths have no
reported issue).

Official test: `test_unary_ufuncs.py -k log1p` -> 554 passed; the two
`test_reference_numerics_extremal` XPU complex64 tests flip from fail to pass.
They are registered as `unittest.expectedFailure` on XPU cfloat in pytorch's
`torch/testing/_internal/common_methods_invocations.py` (both the log1p OpInfo
and `_refs.log1p`) citing intel/torch-xpu-ops#5552 - those two DecorateInfo
entries should be dropped upstream once this lands.

## Verification (Arc B580, source build)

Issue cases, complex64 (real-part relative error vs complex128 reference,
before -> after):
```
-0.5+0.8660312j : 2.64e-3 -> 6.9e-8   (CPU: 3.78e-8, float32 floor ~5e-8)
-0.5+0.8660831j : 1.24e-3 -> 4.0e-8
-0.5+0.8666026j : 2.34e-5 -> 5.0e-8
1e-19+1e-18j    : 0       -> 0        (tiny inputs keep the 2x term)
```
complex128 worst-case real-part error over the 16-value battery: 6.7e-12
before -> 2.8e-12 after; extra battery (exact unit circle, `z=-2`,
`z=-1`, quadrants, 1e19-scale) all within double rounding of the CPU.
`logcumsumexp` complex64 (the #2816 regression guard) stays NaN-free;
`torch.log`/`log2`/`log10` complex64 outputs are bitwise unchanged.

## Repo / branch

Branch `fix/complex-log1p-unit-circle` (based on upstream main 992581e55).
