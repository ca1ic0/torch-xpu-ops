# Assert index bounds in IndexKernel before address formation

Fixes #5853

## Root cause

`index_fill_` on XPU is served by `index_fill_kernel`
(`src/ATen/native/xpu/sycl/Indexing.cpp`) on the shared `IndexKernel` framework
(`src/ATen/native/xpu/sycl/Indexing.h`). In `IndexKernel::init_global_batch_info`
the index value is read from the index tensor and negative values are
"normalized" by adding the indexing-dimension size, but **no bound check exists
anywhere**:

```cpp
glb_batch_group_loc_off = cfg_.iinfo_.data[idx_off];
glb_batch_group_loc_off = glb_batch_group_loc_off >= 0
    ? glb_batch_group_loc_off
    : cfg_.indexing_dimension_size_ + glb_batch_group_loc_off;
```

`operator()` then forms `dst_off` from this value and the fill functor stores
`dst[dst_off] = alpha` unconditionally, so an out-of-range index — e.g. the huge
negative value from the issue — silently stores outside the tensor's storage and
the call returns normally. The same framework serves `index_copy_`, which has
the identical gap.

**CUDA** validates the index on the device (`CUDA_KERNEL_ASSERT` in
`aten/src/ATen/native/cuda/Indexing.cu`) *before* forming the address — on
purpose on-device, since a host-side check would require a D2H sync per call
(pytorch#201807). **CPU** raises `Index out of bounds`. Negative index values
are invalid on both references for `index_fill_`/`index_copy_`.

## Change

Add a `SYCL_KERNEL_ASSERT` on the raw index value right after it is loaded,
before the negative-index wrap:

```cpp
SYCL_KERNEL_ASSERT(
    glb_batch_group_loc_off >= 0 &&
    glb_batch_group_loc_off < cfg_.indexing_dimension_size_);
```

This covers every op routed through the framework (`index_fill_` int/Tensor
value overloads, `index_copy_`) and stays active in Release builds, matching
`CUDA_KERNEL_ASSERT` semantics. Advanced indexing (`index_stub`) does not go
through `IndexKernel`, so legitimate negative-index usage such as `x[[-1]]` is
not affected.

## Verification

Intel Arc B580 (BMG), Ubuntu Linux, torch `2.17.0.dev20261210` source build +
`torch-xpu-ops` main (`3915f2d94`) with this patch; before/after on the same tree.

Before (main):

```
BUG: no error; elements modified: 0 of 1134   # index -860848056773112400, silent OOB store
BUG: no error; elements modified: 0 of 12     # index 12345 of size 4, silent OOB store
```

After (this patch): the out-of-range index traps with a device-side assert
(process aborts, same observable behavior as CUDA's `CUDA_KERNEL_ASSERT`):

```
Indexing.h:239: init_global_batch_info: global id: [160,0,0], local id: [160,0,0]
Assertion `glb_batch_group_loc_off >= 0 && glb_batch_group_loc_off < cfg_.indexing_dimension_size_` failed.
```

Valid-index behavior unchanged: 7/7 functional checks pass (in-range int- and
Tensor-value `index_fill_`, `index_copy_` permutation, non-contiguous index
tensor, plus `scatter_.value` controls), all matching CPU references. An
out-of-range `index_copy_` index is also now trapped by the same assert.

The same reproducer also fails identically on an Intel Arc A770 with the
`2.17.0.dev20261210+xpu` wheel.

Reproducer: `repro_5853.py` (huge-negative and positive out-of-range
`index_fill_`).
