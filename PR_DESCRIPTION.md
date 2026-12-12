# Relax the batch-transpose SLM budget so fp32 transposes run the tiled kernel on 64KB-SLM parts

Intel torch-xpu-ops patch for https://github.com/intel/torch-xpu-ops/issues/6106

## Root cause

`detect_batch_transpose` (in `src/ATen/native/xpu/sycl/TransposeKernel.cpp`)
requires the SLM per work group to fit at full thread-slot-limited
concurrency:

```
slm_per_wg       = TILE_DIM * (TILE_DIM + slm_pad) * elem_size;   // fp32: 32*33*4 = 4224
concurrent_wgs   = slots_per_xc / sgs_per_wg;                     // A770: 128 / 8 = 16
slm_per_wg_upbound = getDeviceLocalMemSize() / concurrent_wgs;    // 64KB / 16 = 4096
if (slm_per_wg > slm_per_wg_upbound) return false;
```

On Arc A770 (64KB SLM per Xe-core, 16 EU/subslice x 8 hw threads) the 4224-byte
fp32 tile exceeds the 4096-byte budget by 128 bytes, so *every* fp32 transpose
rejects the tiled kernel and falls back to the generic
`ElementwiseGlobalRangeKernel` copy. fp16/bf16 tiles (2176 bytes) fit. BMG is
unaffected because it has 128KB SLM (B580: budget 16384 bytes).

The check is an occupancy heuristic; by its own accounting the fp32 tile still
fits 15 of the 16 concurrent work groups. The issue author benchmarked the same
tiled kernel with identical geometry outside torch on the A770: 281-447 GB/s vs
65-112 GB/s for the generic copy (4.3-8.9x).

## Fix

Require SLM to host only *half* of the thread-slot-limited concurrency instead
of all of it:

```
int64_t slm_fits = getDeviceLocalMemSize() / slm_per_wg;
if (slm_fits * 2 < concurrent_wgs) return false;
```

A770 fp32: 65536/4224 = 15 resident work groups, 15*2 >= 16 -> accepted.
fp16/bf16 and BMG behaviour is unchanged (they passed the old check with big
margins and still do). Tiles that would leave fewer than half the work groups
resident are still rejected, so the heuristic keeps protecting genuinely
concurrency-starved cases.

## Verification

- Arc A770 (torch 2.17.0.dev20261210+xpu wheel, before):
  fp32 65/81/49 GB/s vs fp16 332/390/414 GB/s on 8192x4096 / 6144x6144 /
  1048576x64 - the issue numbers, reproduced.
- Arc B580 (source build with this patch): fp32 still selects the transpose
  kernel (profiler kernel names), transposed `.contiguous()` bitwise-correct on
  35 shape x dtype combinations (5 dtypes incl. fp64/int32 x 7 shapes incl.
  32/33 tile edges), channels_last fp32/fp16/bf16 flows correct, fp16/bf16
  throughput unchanged.

(After-fix A770 bandwidth was not re-measured on hardware: the A770 test box has
no oneAPI compiler; the accept condition is derived from the same device
properties the issue documents, and the geometry is the one benchmarked there.)

## Repo / branch

Branch `fix/batch-transpose-fp32-slm-budget` (based on upstream main 992581e55).
