# Fix isin rejecting non-contiguous test_elements on XPU (#5575)

https://github.com/intel/torch-xpu-ops/issues/5575
(Upstream CPU twin: pytorch/pytorch#199211 — open.)

## Summary

`torch.isin(elements, test_elements)` raised

```
RuntimeError: view size is not compatible with input tensor's size and stride
(at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
```

on XPU whenever `test_elements` is a multi-dimensional tensor that cannot be
flattened without a copy (e.g. a transposed matrix). `torch.isin(elements,
test_elements.contiguous())` on the same XPU data returned the correct
answer, and `numpy.isin` accepts the non-contiguous input directly. Both
`invert=False` and `invert=True` raised.

## Root cause

The XPU default (broadcast) kernel `isin_kernel`
(`src/ATen/native/xpu/sycl/TensorCompareKernels.cpp`) built the flattened
broadcast shape with `test_elements.view(bc_shape)`, which hard-requires the
input to be viewable without a copy. `test_elements` is user input with no
documented contiguity requirement.

## Fix

Flatten with `.reshape(bc_shape)` — identical semantics for viewable inputs,
copies when a view is not possible (the tensor is tiny, so the copy cost is
negligible).

## Validation (B580, torch 2.17.0.dev20261209 wheel → patched build)

- before: `torch.isin(elements, transposed_2x2.xpu())` raises the RuntimeError
- after: matches the CPU result bit-exactly for transposed 2-D and 3-D
  test_elements, with and without `invert`
- `test/regressions/test_isin_noncontig_test_elements.py` (new): 4 tests green

## Upstream context

The CPU kernel twin (pytorch/pytorch#199211) is still open; the XPU fix here
uses the reshape approach that issue also suggests.
