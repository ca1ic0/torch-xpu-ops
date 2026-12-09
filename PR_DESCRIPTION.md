# Floor bicubic upsample source index in accscalar_t precision

Fixes #6540

## Summary

`F.interpolate(mode="bicubic")` in float64 returned **out-of-range values** for
wide inputs: with `W = 16777224` (= 2^24 + 8), `align_corners=True`,
`size=(2, W)` the width scale is exactly 1.0, so output column 16777219 must
equal input column 16777219 (`10.0`) with a unit gradient. XPU returned
`50.0` (outside the input value range) and the gradient landed on the wrong
inputs: `[0.0, 3.0, -2.5, 2.0, -1.5]` instead of `[0, 1, 0, 0, 0]`. Nothing
raised.

## Root cause

Both the forward and backward bicubic kernels computed the integer source
index with `floorf` (`UpSampleBicubic2dKernels.cpp`, forward x2, backward x2):

```cpp
accscalar_t real_x = area_pixel_compute_source_index(...);  // double for fp64
int in_x = floorf(real_x);                                  // narrows double -> float
```

`floorf`'s parameter is `float`, so the double coordinate is narrowed first.
float32 spacing above 2^24 is 2.0: `16777219 -> 16777220.0f -> floor ->
16777220`, leaving `t_x = -1.0` and a wrong cubic neighborhood.

The CUDA kernel has the same `floorf` narrowing (upstream report
pytorch#208393, open), so the CUDA reference cannot be copied; the fix is to
floor in `accscalar_t` precision. CPU is also imprecise here in a different
way (it returns `0.0` with a shifted gradient), so CPU parity is not usable
as the oracle for this shape — the oracle is analytic (identity scale ⇒
output equals input).

## Fix

Replace the four `floorf(real)` with `static_cast<int>(sycl::floor(real))`
(forward `in_x`/`in_y`, backward `input_x`/`input_y`). `sycl::floor` is
dtype-generic: no-op semantics for float32 accscalar_t, full double
precision for float64. `floor` (not a plain int cast) keeps the correct
behavior for the slightly negative source coordinates the cubic path can
produce.

## Reproducer

```python
import torch, torch.nn.functional as F
W, IDX = 16_777_224, 16_777_219
x = torch.zeros((1, 1, 1, W), dtype=torch.float64, device="xpu")
x[0, 0, 0, 1::2] = 10.0
xg = x.clone().requires_grad_(True)
y = F.interpolate(xg, size=(2, W), mode="bicubic", align_corners=True)
print(y[0, 0, 0, IDX].item())            # expected 10.0
y[0, 0, 0, IDX].backward()
print(xg.grad[0, 0, 0, IDX-1:IDX+4])     # expected [0, 1, 0, 0, 0]
```

## Verification (Intel Arc B580, Linux, torch built from pytorch `8887a55c4e1` 2026-12-07 + torch-xpu-ops main `1273ad62` + patch)

Reproducer (`W=16777224`, `IDX=16777219`, bicubic, align_corners=True, size=(2, W), float64):

| | before | after |
|---|---|---|
| `y[IDX]` | **50.0** (outside input value range) | **10.0** |
| `grad[IDX-1:IDX+4]` | `[0.0, 3.0, -2.5, 2.0, -1.5]` | `[0.0, 1.0, 0.0, 0.0, 0.0]` |
| `test/regressions/test_upsample_bicubic_fp64.py` | **FAILED** (failures=1: big-shape oracle; small control passed) | **OK (2 tests)** |
| CPU-parity fuzz: 16 configs (float32/float64 x shapes x sizes x align_corners, forward+backward, all below 2^24) | 16/16 within tolerance (no regression) | 16/16 within tolerance (no regression) |
| `test/xpu/test_nn_xpu.py -k "bicubic"` | - | **101 passed, 414 skipped** (skips are the suite's built-in device/dtype gates) |

## Tests

- New `test/regressions/test_upsample_bicubic_fp64.py`: analytic-oracle test
  at W = 16777224 (output value + unit gradient, bitwise) plus a small-shape
  control case.
