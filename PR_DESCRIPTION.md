# Remove whisper-tiny from `emulate_precision_casts` (breaks bf16 after pytorch#208459)

Fixes #6571

## Summary

`openai/whisper-tiny` bfloat16 inference accuracy fails on BMG since PyTorch picked up
pytorch/pytorch#208459 ("[reland][inductor] Deterministic mode: turn off Triton FMA
contraction, with an opt-out"):

```
RMSE (res-fp64): 0.03804, (ref-fp64): 0.01132, shape=[1, 1, 51865], multiplier 3.0, tol 0.001
```

whisper-tiny is the only entry in `.ci/benchmarks/huggingface.yaml`'s XPU-local
`emulate_precision_casts` key, so CI passes `--inductor-config emulate_precision_casts=True`
for it. That config turns *off* Triton FMA contraction — but pytorch#208459 also rewrote the
Inductor runtime helpers in `torch/_inductor/runtime/triton_helpers.py` (welford combine,
online-softmax combine, rand) to call `tl.fma` explicitly, which fuses regardless of the
contraction setting. Under `emulate_precision_casts` this changes whisper's bf16 numerics
enough to fail accuracy; with the flag off, everything passes.

## Change

Drop the whisper-tiny entry (the key is kept as an empty list so the XPU-local anchor for
upstream re-syncs stays in place, with the reason documented in the comment):

- The workaround existed for intel/torch-xpu-ops#6293 (fp16 SDPA math decomposition rounding)
  and #6424 (amp_bf16), both closed.
- Verified on BMG B580 with the CI-style accuracy harness (`benchmarks/dynamo/huggingface.py
  --accuracy -d xpu -n10 --backend=inductor --disable-cudagraphs --inference`,
  nightly `2.17.0.dev20261209+xpu` / `bb6a67499572`, triton-xpu 3.9.1+git21b54fe7).
  The harness verdict is `res_error <= 3 * ref_error + tol/10` (RMSE vs the fp64 golden),
  so the ratio res/ref is what matters; CI's B60 fails bf16-on at 0.03804/0.01132 = 3.36.
  On this node the eager baseline noise differs, so absolute RMSEs are not comparable to CI,
  but the on/off effect is:

| dtype    | emulate on: res/ref (RMSE) | emulate off: res/ref (RMSE) |
|----------|------------------------------|------------------------------|
| bfloat16 | 0.86 (0.01995/0.02321)       | **0.50 (0.01162/0.02321)**   |
| float16  | 0.28 (0.00131/0.00470)       | 0.54 (0.00256/0.00470)       |
| amp_bf16 | 1.90 (0.05949/0.03136)       | 1.95 (0.06122/0.03136)       |

  All six configs pass on B580 (the CI failure is a device-dependent marginal verdict:
  the same bf16-on degradation that moves the ratio 0.50 → 0.86 here pushes the B60 run
  from ~1.6 to 3.36 there), but the data is unambiguous about direction:
  with pytorch#208459 in, `emulate_precision_casts` *hurts* whisper bf16 (the only dtype
  it is still expected to help), is a wash for amp_bf16, and is unnecessary for fp16
  (both sides pass with wide margin; #6293 is closed). Dropping the entry removes the
  regression trigger entirely.

## Test plan

- [x] bf16/fp16/amp_bf16 × emulate on/off accuracy matrix run on B580 (numbers above);
      all pass with the flag off — this change's config
- [x] The bf16 on/off RMSE degradation direction reproduces the CI mechanism
- [ ] CI huggingface benchmark runs green on the next nightly pull run
