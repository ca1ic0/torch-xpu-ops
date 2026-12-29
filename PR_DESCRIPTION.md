# linear_int4_kernel (M=1): derive scale/zero-point offsets from the absolute element index

Fixes #6977

## Problem

`torch._weight_int4pack_mm` returns wrong results on XPU for single-row
(M == 1) inputs whenever the fused dequant+gemv kernel
(`linear_int4_kernel_`) runs its tail loop, i.e. for K values that are not
multiples of 1024, when `qGroupSize` is 64 or 128 (any group size > 32).
Duplicating the identical row (M == 2, which takes the
dequantize + matmul path) produces the correct value.

Reproducer (all values exactly representable in bf16; every weight nibble
is 9, so each decoded weight is `1 * scale + 0`, and a one-hot row selects
exactly one quantization group):

| K | group size | expected | M=1 (before) | M=2, first row |
|---:|---:|---:|---:|---:|
| 128 | 64 | 2 | 1 | 2 |
| 256 | 128 | 2 | 1 | 2 |
| 640 | 64 | 10 | 9 | 10 |
| 1280 | 128 | 10 | 9 | 10 |
| 512 | 64 | 8 | 8 | 8 |
| 3072 | 64 | 48 | 48 | 48 |

### Root cause

The tail loop advanced the scale/zero-point pointers by
`(SgSize * 2 / blocksize) * ld_scale_zp` per 32-element chunk. For
blocksize 64 / 128 / 256 this integer division truncates to zero, so the
pointers never advance and every tail chunk keeps using the parameters of
the first quantization group touched by the tail.

The same kernel also applies one scale per 32-element per-lane tile in the
`k % 1024 == 0` fast path (and the `else`-branch body loop). For
`qGroupSize == 16` a tile spans two quantization groups, so the odd groups
are computed with the wrong scale (K=1024/1536/2048 with group size 16 are
wrong, K=512 with group size 16 happens to be correct via the tail path).
CUDA upstream never hits either defect: its packed-weight layout enforces
`isEvenDivisor(kTiles * kKTileSize, qGroupSize)` (a tile never crosses a
group), and `qGroupSize == 16` is rejected by TORCH_CHECK.

## Fix

Derive the scale/zero-point offset from the absolute element index in all
three loops instead of advancing pointers:

```cpp
const int scale_zp_offset =
    (i + iu * GroupK + sg_id * TileK + ikk) / blocksize * ld_scale_zp;
```

For every previously correct configuration (tile/chunk fully inside one
group) the new expression is provably identical to the old value, so only
the crossing configurations change. The division is by a constexpr
blocksize (compiles to a shift), and for group sizes >= 32 the per-pair
loads all hit the same address and are hoisted by the compiler.

No measurable performance change (K=3072/4096, N=4096, bf16, M=1 GEMV,
B580) before vs after.

## Test

- `test/xpu/extended/test_linalg_int_mm_xpu.py`: new
  `test__int4_mm_m1_scale_selection` — all weight nibbles 9, per-group
  scale = group index + 1, one-hot activations at the first / middle /
  last element of every group must produce exactly that group's scale.
  Covers the K-tail cases from the issue (128/256/640/1280/512/3072 with
  group 64/128), K-tail shapes that only exercise the tail loop
  (192/320/448), the group-16 fast path (1024/1536) and aligned controls.
- Existing `test__int4_mm` (random weights, mean-err < 5%) passes.
- Full official run: `pytest test/xpu/extended/test_linalg_int_mm_xpu.py
  -k "int4 and not compile"` -> **433 passed** (Arc B580, built tree).
- Manual one-hot sweep over all 15 (K, group) combinations: 0 wrong
  positions after the fix (39 wrong before on B580 nightly).

Reproduced and verified on Arc B580 (BMG); the same failure reproduces on
Arc A770 with the 2.16 XPU build. No measurable performance change
(K=3072/4096, N=4096, bf16, M=1 GEMV: 0.0479 -> 0.0360 ms for the
1024-multiple fast path, all other shapes within noise).
