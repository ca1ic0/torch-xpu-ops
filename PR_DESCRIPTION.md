# Fix copy_ double-applying conj/neg on staged CPU<->XPU copies (#5683)

https://github.com/intel/torch-xpu-ops/issues/5683
(Upstream report: pytorch/pytorch#200613 — open, blames the same staging
branch in cuda/Copy.cu; the XPU Copy.cpp carries an independent copy of it.)

## Summary

A blocking `Tensor.copy_` of a conjugate (or negative) view across the
CPU/XPU boundary wrote the view's *physical* values instead of its logical
values whenever broadcasting forced temporary staging. The copy completed
without raising; only the sign was wrong — a silent-correctness bug:

| Direction | Source view | Actual | Expected |
|---|---|---|---|
| cpu -> xpu | `z.conj()` | `[(1+2j), (1+2j)]` | `[(1-2j), (1-2j)]` |
| xpu -> cpu | `z.conj()` | `[(1+2j), (1+2j)]` | `[(1-2j), (1-2j)]` |
| xpu -> xpu | `z.conj()` | correct | correct |

## Root cause

In the `_copy_xpu` staging branch, `src_contig` is materialized via
`.to(dtype).expand_as(dst).contiguous()`. For a non-contiguous conjugate view
(broadcast or strided), `contiguous()` **copies and materializes the logical
(conjugated) values, clearing the view bits**. The code then unconditionally
re-applied the bits from the source view:

```cpp
src_contig._set_conj(iter.tensor(1).is_conj());
src_contig._set_neg(iter.tensor(1).is_neg());
```

so the recursive same-dtype copy conjugated the already-conjugated data a
second time (conj(conj(x)) == x) and the destination received the physical
values. Plain (non-bit) sources were unaffected, and copies of already
contiguous conj views were unaffected because `contiguous()` returns the same
view with its bits intact — the recursive copy then applies the transform
exactly once through the iterator fixups. Negated views "worked" by accident:
TensorIterator resolves neg bits early (iter.tensor(1).is_neg() is false for
the staging copy), while conj bits are preserved into the copy.

## Fix

Stop re-setting the source conj/neg bits on `src_contig`; the bits already on
the staged tensor are exactly right for both cases:

- materialized (bits cleared): plain copy, data already logical;
- contiguous() returned the same view (bits intact): recursive copy applies
  the transform once.

The **destination** side (`dst_contig._set_conj/_set_neg(dst.is_conj()/...)`)
is kept — it is required so the final copy back into a conj/neg view of dst
stays correct.

## Validation (B580, torch 2.17.0.dev20261209 wheel → patched build)

- before: broadcast conj cpu→xpu and xpu→cpu both wrote physical values
- after: all four directions match the CPU reference bit-exactly, including
  strided (transposed) views and a conj-view destination
- `test/regressions/test_copy_conj_neg_staging.py` (new): 7 tests green

## Upstream context

pytorch/pytorch#200613 reports the identical defect for CUDA/ROCm
(`cuda/Copy.cu` lines ~1121-1125 carry the same `_set_conj/_set_neg`
lines); the same two-line fix applies there.
