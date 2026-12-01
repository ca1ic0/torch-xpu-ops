# Use 64-bit offsets in nested `to_padded_tensor` XPU padding kernels

Fixes #6460

## Summary

`torch.nested.to_padded_tensor` on XPU faults the device
(`UR_RESULT_ERROR_DEVICE_LOST`) once the padded output exceeds INT32_MAX
elements: the `add_padding{1,2,3}_fn` kernels compute the flat output
offset `batch_id * prod(output_sizes)` — and the input buffer offsets —
in 32-bit arithmetic, and the offsets/sizes metadata is cast to `kInt`
before launch. For the reporter's shape (B=128, H=8, L=1456, i.e.
2,170,814,464 padded elements) the last batch's offset
(`127 * 8 * 1456 * 1456 = 2,153,773,696`) wraps negative and the kernel
writes out of bounds.

This is the XPU counterpart of the open CUDA report
pytorch/pytorch#207105. The XPU kernels live in this repo independently
of the CUDA file, so an upstream CUDA fix would not cover XPU.

## Root cause

`src/ATen/native/nested/xpu/NestedTensorTransformerFunctions.cpp`
casts the packed offsets/sizes metadata to `at::kInt`
(`metadata.to(at::Device(kXPU), at::kInt)`), and
`src/ATen/native/nested/xpu/sycl/NestedTensorTransformerFunctionKernels.cpp`
derives every flat offset from int-typed values:

```cpp
const int output_offset =
    batch_id * output_sizes_1 * output_sizes_2 * output_sizes_3;  // wraps > 2^31
...
const int offset = offsets[batch_id];   // input offsets also capped at 2^31
```

## Fix

- Keep the packed offsets/sizes metadata in `kLong` (it was cast to
  `kInt` before launch) and type the kernel parameters as `const int64_t*`.
- Widen the flat output offset, per-batch `output_numel`, and the linear
  element indices `i`/`ii` to `int64_t`; cast divisor products (e.g.
  `output_sizes_2 * output_sizes_3`) to `int64_t` before use.
- Per-dimension launch parameters (`output_sizes_1/2/3`) and
  per-dimension indices (`i0/i1/i2`) stay `int`, matching the launch
  configuration.

The `remove_padding*` family in the same file has the same latent int32
pattern (exercised by other nested ops, not by `to_padded_tensor`); it
is left for a follow-up to keep this change focused.

## Validation

(Arc A770, Linux, torch built from pytorch main `d0f2af8b66` +
torch-xpu-ops main `38e3245c` + this patch)

- New regression test `test/regressions/test_nested_to_padded_tensor_int64_offsets.py`:
  - `test_to_padded_small_sizes` **passes**: float32/float64/float16
    across nested dims 2/3/4, ragged sizes, non-zero padding values and
    explicit `output_size` — all bitwise-equal to CPU. (An intermediate
    version of this change that widened only the offsets pointer was
    caught immediately by this test with
    `expected scalar type Int but found Long`, so the metadata contract
    is genuinely exercised.)
  - `test_to_padded_int32_overflow`: the > INT32_MAX shape from the
    issue in the smallest fast-path dtype (~4.04 GiB output), checking
    exactly the batches whose flat offset passes 2^31; it self-skips on
    devices that cannot provide a single allocation of that size (this
    16 GB A770 without ReBAR caps single allocations below 4 GiB, so the
    test skips locally and exercises the fix on CI-class 24 GB devices).
- Official suite `test/xpu/test_nestedtensor_xpu.py -k to_padded`: all
  float16/float32 variants (dim2/3/4, noncontiguous, output_size,
  simple, zero-numel errors) **pass** on the patched build. The float64
  and grad-requiring variants fail identically on the patched build and
  on the stock nightly wheel with this dev box's environmental
  `Required aspect fp64 is not supported on the device` — unrelated to
  this change.

## Notes for reviewers

- Full-size reproduction of the fault needs a device able to allocate
  the > 4 GiB padded output (the reporter used a 24 GB Arc Pro B60);
  the arithmetic root cause is deterministic from the kernel source.
- CUDA (pytorch/pytorch#207105) has the identical `const int
  output_offset` pattern and still needs its own fix upstream.
