# Add device-side index bounds assert to scatter fill kernels

Fixes #5854

## Root cause

`torch.ops.aten.scatter_` with a `Scalar` value (`scatter_.value`) goes through
`ScatterFillBaseKernel` → `ScatterFillInternalKernel` → `ScatterFillInternalKernelLoopFunctor`
(`src/ATen/native/xpu/sycl/ScatterGatherKernels.cpp`). The functor reads `idx_dim`
from the index tensor and immediately forms the store address:

```cpp
int64_t idx_dim = *(index_t*)(index_ptr_ + offsets[1]);
char* self_data = self_ptr_ + offsets[0];
f_((scalar_t*)self_data + idx_dim * index_stride_, (scalar_t*)&src_val_);
```

There is no validation of `idx_dim`, so an out-of-range index silently stores out
of bounds and the call returns normally.

Two references show the check is required:

- The **tensor-source sibling path in the same file**
  (`ScatterGatherInternalKernelLoopFunctor`, used by `scatter_.Tensor`) already
  guards the index: `XPU_KERNEL_ASSERT_WORKAROUND(idx_dim >= 0 && idx_dim < index_size_, ...)`.
- **CUDA** traps the same condition on the device (`CUDA_KERNEL_ASSERT` in
  `aten/src/ATen/native/cuda/ScatterGatherKernel.cu`) *before* the address is
  formed — deliberately on-device, because a host-side check would force a D2H
  sync on every call (see pytorch#201808 discussion).

`ScatterFillInternalKernel` already receives `index_size` as a parameter; it was
simply not forwarded to the loop functor.

## Change

- Add an `index_size` member to `ScatterFillInternalKernelLoopFunctor` and assert
  `idx_dim >= 0 && idx_dim < index_size_` **before** the address is computed,
  with the same `XPU_KERNEL_ASSERT_WORKAROUND` message style as the tensor-source
  path. `SYCL_KERNEL_ASSERT` stays active in Release (`NDEBUG`) builds, so the
  trap fires in production wheels just like `CUDA_KERNEL_ASSERT` does.
- Forward the already-available `index_size` argument at the construction site.

## Verification

Intel Arc B580 (BMG), Ubuntu Linux, torch `2.17.0.dev20261210` source build +
`torch-xpu-ops` main (`3915f2d94`) with this patch; before/after on the same tree.

Before (main):

```
BUG: no error raised; self after scatter_ = [3]           # 0-dim, index=3 of size 1
BUG: no error raised; row1 = [0.0, 0.0, 7.0, 0.0, 0.0]    # index 99 of size 5, silent OOB
```

After (this patch): the out-of-range index traps with a device-side assert and
the process aborts (same observable behavior as CUDA's `CUDA_KERNEL_ASSERT`,
which also aborts rather than raising a catchable Python error):

```
ScatterGatherKernels.cpp:572: operator(): global id: [0,0,0], local id: [0,0,0]
Assertion `(idx_dim >= 0 && idx_dim < index_size_) && ("scatter fill kernel index out of bounds")` failed.
```

Valid-index behavior is unchanged: 7/7 functional checks pass (in-range
`scatter_` for 0-dim and multi-dim tensors, `reduce="multiply"`, int64 self,
plus the `index_fill_`/`index_copy_`/non-contiguous-index controls in the same
harness, all matching CPU references).

The same reproducer also fails identically on an Intel Arc A770 with the
`2.17.0.dev20261210+xpu` wheel, confirming this is not BMG-specific.

Reproducer: `repro_5854.py` (0-dim and multi-dim out-of-range `scatter_.value`).
