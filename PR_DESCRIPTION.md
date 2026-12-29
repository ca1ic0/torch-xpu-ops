# linear_int4_kernel (M=1): derive scale/zero-point offsets from the absolute element index

Fixes #7012
Fixes #6977

## Problem

`torch._weight_int4pack_mm` returns wrong results on XPU on the single-row
(M == 1) path. Two independent indexing defects in the fused dequant+gemv
kernel (`linear_int4_kernel_`) share the same root cause; this patch fixes
both.

**Defect A — group size 16, 32-element lane tile spans two groups
(#7012).** In the `k % 1024 == 0` fast path and the `else`-branch body
loop, the kernel applies ONE (scale, zero_point) pair per 32-element
per-lane tile via `(sg_id * TileK) / blocksize`. With `qGroupSize == 16`
the tile covers groups `sg_id*2` and `sg_id*2+1`, so the second half of
every tile is dequantized with the first group's parameters. K=1024 with
group size 16 (bf16/fp16): a one-hot probe at k=31 selects group 1
(expected 2) but the single-row path returns 1; the M > 1 path
(`dequant_int4_kernel` + matmul) is correct. Group sizes 32/64/128/256
are unaffected here because a 32-element tile never crosses a group
boundary when `blocksize >= 32`.

**Defect B — group size > 32, K-tail pointer advance truncates to zero
(#6977).** The tail loop advanced the scale/zero-point pointers by
`(SgSize * 2 / blocksize) * ld_scale_zp` per 32-element chunk. For
blocksize 64 / 128 / 256 the integer division truncates to zero, so the
pointers never advance and every tail chunk keeps using the parameters of
the first quantization group touched by the tail.

Reproducers (all values exactly representable in bf16; every weight
nibble is 9, so each decoded weight is `1 * scale + 0`, and a one-hot row
selects exactly one quantization group):

| K | group size | expected | M=1 (before) | M=2, first row | defect |
|---:|---:|---:|---:|---:|---|
| 1024 | 16 | 2 | 1 | 2 | A (#7012) |
| 1536 | 16 | 2 | 1 | 2 | A (#7012) |
| 2048 | 16 | 2 | 1 | 2 | A (#7012) |
| 128 | 64 | 2 | 1 | 2 | B (#6977) |
| 256 | 128 | 2 | 1 | 2 | B (#6977) |
| 640 | 64 | 10 | 9 | 10 | B (#6977) |
| 1280 | 128 | 10 | 9 | 10 | B (#6977) |
| 512 | 64 | 8 | 8 | 8 | (passing guard) |
| 3072 | 64 | 48 | 48 | 48 | (fast-path guard) |

CUDA upstream never hits either defect: its packed-weight layout enforces
`isEvenDivisor(kTiles * kKTileSize, qGroupSize)` (a tile never crosses a
group), and `qGroupSize == 16` is rejected by TORCH_CHECK.

## Root cause

Both defects come from deriving group parameters by *advancing pointers*
with per-step integer strides that only work for `blocksize <= 32`,
instead of indexing by the absolute element position.

## Fix

Derive the scale/zero-point offset from the absolute element index in all
three loops instead of advancing pointers:

```cpp
const int scale_zp_offset =
    (sg_id * TileK + ikk) / blocksize * ld_scale_zp;      // 32-elem tiles
...
const int scale_zp_offset = (i + sg_id * 2) / blocksize * ld_scale_zp; // tail
```

For every configuration where the old code was correct, the new
expression evaluates to the identical offsets, so correct paths are
bit-for-bit unchanged; only the previously-wrong configurations change.

## Verification (Intel Arc B580, BMG)

- Issue #7012 reproducer (n=32, k=1024, g=16, one-hot probes at
  k = 15, 31, ..., across bf16 and fp16): single-row `[1, 1]` → `[2, 2]`,
  matches the multi-row control.
- Full one-hot sweep per group at offsets {0, mid, last} for
  (k, g) ∈ {(1024,16), (1536,16), (64,16), (128,64), (256,128),
  (640,64), (1280,128), (512,64), (3072,64), (96,32)}: 0 mismatches
  (39 before the fix).
- Official int4 tests (`test_linalg_int_mm_xpu.py` and
  `test_linear_int4.py` scope): 433 passed; no perf regression on the
  K=3072 fast path.

## Regression test

`test/xpu/extended/test_linalg_int_mm_xpu.py`:
`test__int4_mm_m1_scale_selection` — per-group one-hot probes at offsets
{0, group_size/2, group_size-1} covering both halves of a 32-element tile
(group size 16) and the K-tail path (group sizes 64/128), exactly the
coverage requested in #7012.
