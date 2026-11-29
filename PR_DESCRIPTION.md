# [XPU] Clip NaN grid_sample coordinates to 0 like CUDA instead of the far corner

Fixes #6430

## Summary

Eager `F.grid_sample` on XPU returns the **far-corner** pixel when a grid
coordinate is NaN and `padding_mode` is `"border"` or `"reflection"`; CPU and
CUDA eager both return the near-corner border pixel (for a 4x4
`arange(1, 17)` input: XPU `16.0` vs CPU/CUDA `1.0`, in all four
`{border, reflection} x {bilinear, nearest}` combinations).

The XPU `GridSampler.h` calls the shared host helper
`at::native::clip_coordinates` (ATen/native/GridSampler.h), which is
`std::min(clip_limit - 1, std::max(in, 0))`. Under strict C++ ternary
semantics - which is what the SYCL device compiler emits - `std::max(NaN, 0)`
returns NaN and `std::min(clip_limit - 1, NaN)` returns `clip_limit - 1`, so
a NaN coordinate becomes `size - 1` and the kernel samples the far corner.
CUDA's device `clip_coordinates` uses `::min`/`::max` (fmin/fmax semantics),
which drop the NaN and clip to `0`; the CPU build reaches the same result
because GCC lowers `std::min/std::max` patterns to fmin/fmax by default
(`-fno-signaling-nans`).

This PR adds an XPU-local `clip_coordinates` to
`src/ATen/native/xpu/sycl/GridSampler.h` that maps NaN to `0` (via the
portable `in != in` test) before the regular clip. Unqualified calls inside
`at::native::xpu` resolve to it, covering the 2D/3D forward paths,
`get_value_bounded` / `add_value_bounded` (backward taps), and the cubic
helper, for every padding mode that clips (border, and reflection's final
clip). Finite coordinates are unaffected.

The `_set_grad` clip variant is intentionally left as the shared one: its
`if (in <= 0) ... else if (in >= max) ...` structure keeps NaN propagating on
every backend (CUDA included), so backward NaN behavior already matches.

## Root cause analysis

`compute_coordinates` (border path):

```cpp
coord = clip_coordinates(coord, size);   // shared ATen header
// std::min(static_cast<scalar_t>(size - 1), std::max(NaN, 0.0f))
// strict ternary: std::max(NaN, 0) = NaN; std::min(size-1, NaN) = size-1
```

so `ix = iy = size - 1` -> pixel `(3, 3) = 16.0`. The reflection path
propagates NaN through `reflect_coordinates` and then hits the same clip.
`safe_downgrade_to_int_range` sees a finite value and does not intervene.

CUDA reference (`aten/src/ATen/native/cuda/GridSampler.cuh`):

```cpp
return ::min(static_cast<scalar_t>(clip_limit - 1), ::max(in, static_cast<scalar_t>(0)));
```

where `::max`/`::min` are the CUDA math intrinsics (fmaxf/fminf): NaN is
dropped, the coordinate clips to `0`, and the border pixel `(0, 0) = 1.0` is
sampled. CPU eager returns `1.0` for the same reason via the compiler's
min/max -> fmin/fmax lowering.

## Reproducer (before -> after)

```python
import torch, torch.nn.functional as F
x = torch.arange(1, 17, dtype=torch.float32).reshape(1, 1, 4, 4)
grid = torch.tensor([[[[float("nan"), float("nan")]]]], dtype=torch.float32)
for pm in ("border", "reflection"):
    for mode in ("bilinear", "nearest"):
        cpu = F.grid_sample(x, grid, mode=mode, padding_mode=pm, align_corners=False).item()
        xpu = F.grid_sample(x.xpu(), grid.xpu(), mode=mode, padding_mode=pm, align_corners=False).item()
        print(pm, mode, "cpu", cpu, "xpu", xpu)
# before: cpu 1.0 xpu 16.0 (all four combos)
# after:  cpu 1.0 xpu 1.0  (all four combos)
```

## Testing

On Arc A770 (pytorch main @ 05aa5e89 + torch-xpu-ops main @ 92b77d10, built
from source):

* New regression test `test/regressions/test_grid_sampler_nan_grid.py`:
  all four `{border, reflection} x {bilinear, nearest}` 2D combinations x
  `align_corners {False, True}` against the near-corner expectation, mixed
  NaN+finite grids vs CPU, and 3D NaN grids against the CUDA-consistent
  near-corner expectation (see below). All failed before the change
  (far-corner 16.0, or 0.0 for border+bilinear on this build) and pass
  after; 3 consecutive runs stable. The suite warms the kernel
  instantiations up in `setUpClass` because the first launch of a kernel in
  a process can miscompute on this particular development box/driver -
  reproducible with the unpatched torch 2.15 wheel and unrelated to this
  change.
* Official suite: `test/test_nn.py -k grid_sample` -> 57 passed, 2 skipped;
  all 42 failures are `Required aspect fp64` errors from this box's
  fp64-poisoned dg2 build (the tests use double internally), unrelated to
  the change.

Before -> after, 2D NaN grid (both coordinates NaN, 4x4 arange input):

| padding / mode | CPU | XPU before | XPU after |
|---|---|---|---|
| border bilinear | 1.0 | 0.0 (this build) / 16.0 (issue report) | 1.0 |
| border nearest | 1.0 | 16.0 | 1.0 |
| reflection bilinear | 1.0 | 16.0 | 1.0 |
| reflection nearest | 1.0 | 16.0 | 1.0 |

3D note: with the fix, XPU 3D NaN grids sample the near-corner voxel like
CUDA. The CPU 3D forward (scalar path over the shared helpers) still
returns the far-corner voxel - the CPU 2D vectorized kernel explicitly
clamps NaN to 0 ("Invert order of clamp_min operands in order to clamp
Nans to zero"), CUDA does the same via `::min/::max`, and the CPU 3D
scalar path is the odd one out; this upstream CPU 3D divergence is worth a
separate pytorch issue.

## Notes

* Independent of the Inductor NaN-grid defect tracked upstream in
  pytorch#206899 (compiled grid_sample returns 0.0); this PR fixes only the
  eager XPU kernel divergence.
* Related but different: #6162 (grid_sampler backward accumulator precision).
