# Fix NaN in sycltla flash SDPA for `is_causal=True` with non-positive scale

Fixes #6437 (sycltla flash path)

## Summary

On XPU, `F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=s)`
returns NaN output **and** NaN gradients for `s <= 0` in fp16/bf16 when the
fused FLASH_ATTENTION (sycltla) backend runs. The math backend is finite for
the same inputs, and positive scales match math on every backend.

This is the XPU counterpart of the CPU flash-attention bug
pytorch/pytorch#207054. The upstream fix direction (pytorch/pytorch#207059,
CPU-only) is to apply the scale **before** the causal `-inf` fill; this PR
applies the same ordering to the XPU sycltla kernels.

## Root cause

Forward (`xe_fmha_fwd_mainloop.h`): the causal/remainder masks write
`-INFINITY` into the **unscaled** scores, then `softmax()` multiplies by
`params.scale`:

- `scale == 0`: `0 * -inf = NaN` — every masked entry poisons the row.
- `scale < 0`: `-inf * negative = +inf`, and
  `max(tS_max, scale * tS_bmax)` is no longer the maximum of the scaled
  scores (the max/min order flips under a negative scale).

Backward (`mha_bwd_launch.h::scale_apply_exp2`): recomputes probabilities as
`exp2f(tensor * scale_softmax_log2 - LSE * log2e)` where `tensor` still
carries the `-INFINITY` sentinels from `apply_mask` — same NaN/+inf
poisoning of the gradients.

## Fix

- Forward: scale the scores right after the QK^T GEMM, **before** the
  remainder/causal masks; `softmax()` then operates on already-scaled scores
  (its two `params.scale *` uses are removed). For positive scale the
  numerics are identical — the same multiplications happen one step earlier,
  and `max(scale*x) == scale*max(x)` under a positive monotone scale.
- Backward: masked entries (`== -INFINITY`) map straight to probability 0
  instead of being scaled.

## Validation

Compiled and linked with `USE_SYCLTLA=1` against pytorch main `d0f2af8b66`
+ torch-xpu-ops main `38e3245c` (all sycltla hdim variants build clean;
torch imports and runs on the device afterwards).

- The sycltla flash kernels are gated at runtime to PVC/BMG
  (`intel_gpu_{pvc,pvc_vg,bmg_g21,bmg_g31}`; `mha_fwd.cpp` TORCH_CHECK), so
  the available Arc A770 (DG2) dev box cannot execute the flash path and the
  runtime before/after of the flash kernels has to come from CI-class
  BMG/PVC hardware. The new regression test
  `test/regressions/test_sdpa_flash_nonpositive_scale_causal.py` runs
  there and self-skips elsewhere (`No available kernel` / builds without
  `USE_SYCLTLA`).
- On the same box the OVERRIDEABLE backend reproduces the NaN from the
  issue (fp16/bf16, scale <= 0) both before and after this patch — that
  path is the oneDNN-graph implementation in pytorch core
  (`mkldnn/xpu/Attention.cpp`) and is out of scope here; its positive-scale
  behavior matches math on both sides (no regression).
- Positive-scale behavior of the changed softmax math is unchanged by
  construction: the same `scale * score` multiplications happen one step
  earlier, and `max(scale*x) == scale*max(x)` for positive scale.

## Out of scope (tracked in the issue)

The OVERRIDEABLE backend hits the same NaN for fp16/bf16, but its XPU
implementation is the oneDNN-graph path in **pytorch core**
(`aten/src/ATen/native/mkldnn/xpu/Attention.cpp`), not this repo — it needs
a oneDNN or pytorch-core fix (its fp32 path is already correct).
