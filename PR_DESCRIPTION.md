# Fix the Philox distribution regression test build on Windows

Fixes #6839

## Why

`test_philox_distribution_xpu.py` builds a small `load_inline` extension
that calls the three `TORCH_XPU_API` philox entry points
(`_philox_uniform_xpu_`, `_philox_normal_xpu_`, `_philox_randint_xpu_`)
directly, and links them with `extra_ldflags=["-ltorch_xpu"]`. On
Windows the extension fails to link (ninja exit 1120 / LNK1120, 3
unresolved externals) and all 12 tests error out at setup on the LNL
nightly runner.

The MSVC `link.exe` command line in the failure log shows the cause
verbatim:

```
LINK : warning LNK4044: unrecognized option '/ltorch_xpu'; ignored
main.o : error LNK2019: unresolved external symbol ... _philox_uniform_xpu_ ...
main.o : error LNK2019: unresolved external symbol ... _philox_normal_xpu_ ...
main.o : error LNK2019: unresolved external symbol ... _philox_randint_xpu_ ...
```

`-ltorch_xpu` is GCC/clang syntax; MSVC parses it as `/ltorch_xpu`,
warns LNK4044 and **ignores** it, so `torch_xpu.lib` is never linked
and the dllimport declarations of the `TORCH_XPU_API` functions stay
unresolved. The other torch libraries (c10, torch_cpu, torch,
torch_python) link fine because `load_inline` adds them itself in
MSVC-compatible form, from the same `torch/lib` directory that is
already on the linker's LIBPATH — which is exactly where
`torch_xpu.lib` lives too.

## How

Select the flag per platform, using `IS_WINDOWS` from
`common_utils` (already imported transitively by this file's
neighbours):

```python
ldflags = ["torch_xpu.lib"] if IS_WINDOWS else ["-ltorch_xpu"]
...
extra_ldflags=ldflags,
```

`torch_xpu.lib` is passed as a plain linker input, which both MSVC and
the GNU drivers accept from a LIBPATH / `-L` search path, so Linux
behavior is bit-identical to before.

## Test Plan

- Linux BMG (Arc B580, driver 1.18.40196) with nightly
  2.17.0.dev20261221+xpu, fresh torch-extensions cache:
  `python test/regressions/test_philox_distribution_xpu.py -v` — all
  12 tests pass (IS_WINDOWS=False path, unchanged flags).
- Windows LNL: not run locally (no Windows machine); the fix is
  verified against the reporter's link line — `torch_xpu.lib` resolves
  from the LIBPATH `load_inline` already sets (the reporter's log
  links c10.lib/torch_cpu.lib/torch.lib from that exact directory),
  and the LNK4044 warning disappears because no `-l` option is passed
  on Windows.
