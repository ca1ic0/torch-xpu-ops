# Cache committed oneMKL DFT descriptors so FFT ops are XPU graph capturable

Fixes #6893

## Problem

Since the Inductor XPU graph trees backend was enabled, `torch.compile(mode="reduce-overhead")`
crashes with `RuntimeError: level_zero backend failed with error: 72 (UR_RESULT_ERROR_GRAPH_CAPTURE_UNSUPPORTED)`
on any compiled graph that contains an FFT op. Manual `torch.xpu.XPUGraph` capture of
`torch.fft.rfft`/`fft2`/`ifft` (eager, even fully warmed up) fails the same way.
Reported on Arc Pro B70 (BMG); reproduced verbatim on Arc B580.

## Root cause

All torch FFT ops on XPU dispatch to oneMKL DFT (`_fft_r2c_mkl` / `_fft_c2c_mkl` / `_fft_c2r_mkl`
in `src/ATen/native/xpu/mkl/SpectralOps.cpp`), and `_mkl_dft()` re-created the pipeline on
**every call**:

1. construct a fresh `oneapi::mkl::dft::descriptor`,
2. `desc.commit(queue)`,
3. `get_value(WORKSPACE_BYTES)` + `at::empty` + `desc.set_workspace(...)`,
4. `compute_forward/compute_backward`.

Steps 2 and 3 are **not graph-capture safe**. Isolated with a standalone SYCL program against the
runtime stacks of both the system oneAPI and the nightly wheel (in-order queue + `enable_native_recording`,
mirroring `XPUGraph::capture_begin`):

| operation during capture | result |
|---|---|
| plain named-kernel launch | OK |
| `queue.throw_asynchronous()` | OK |
| `compute_forward` on a warm-committed descriptor with fixed workspace | OK |
| `descriptor::commit()` | **FAILS** (`UR_RESULT_ERROR_GRAPH_CAPTURE_UNSUPPORTED` on the wheel's runtime stack) |
| torch-like per-call commit + `get_value` + `set_workspace` + compute | **FAILS** |
| warm-committed descriptor + `set_workspace` (fresh workspace) | **FAILS** |
| free-function `nd_launch` / kernel-object launch / kernel-info queries | OK |

A gdb catch-throw backtrace on the failing wheel run pins it further: the exception is raised from
`descriptor::set_workspace()` -> oneMKL `setWorkspace` -> `add_workspace` -> `sycl event_impl::wait()`,
i.e. MKL performs a **host blocking wait** during capture (commit performs non-representable UR
operations as well). Since the descriptor was committed on every invocation, even a fully warmed-up
capture hit step 2/3 inside the capture.

The alternative SYCL spectral path (`FFTKernelFunctor.cpp`, gated behind `USE_SYCL_SPECTRAL` and
off by default in nightlies) only uses per-call kernel launches and is capture-safe; it is untouched
by this change.

## Fix

Cache committed descriptors the same way ATen CUDA caches cuFFT plans
(`CuFFTPlanCache` / `CUFFT_DEFAULT_CACHE_SIZE`):

* a per-`<precision, domain>` LRU cache (`MklDftPlanCache`, max 4096 entries) keyed by the full
  descriptor configuration (batch, lengths, distances, strides, direction) **plus the SYCL queue
  identity** — a committed descriptor executes on the queue it was committed with and oneMKL DFT has
  no per-execution stream override (cuFFT re-targets plans via `cufftSetStream`, which has no
  oneMKL DFT equivalent), so plans are never reused across streams;
* the cache entry owns the workspace tensor: `set_workspace()` is capture-unsafe, so the cached
  descriptor must keep pointing at a stable allocation instead of a fresh per-call one;
* on a warm cache, `_mkl_dft()` only submits `compute_forward`/`compute_backward`, which are
  capture-safe;
* `queue.throw_asynchronous()` is kept (it is capture-safe and preserves eager error reporting).

Entry creation (commit + workspace setup) happens outside capture; compilers warm up a function
before capturing it, so by capture time the cache is warm. Capturing a never-seen configuration
cold still fails the same way as before this change (first use must run outside a capture first).

## Verification (Arc B580, Linux)

Repro before this change (`2.17.0.dev20261218+xpu` wheel, identical on a source build of this
commit's parent): `torch.compile(lambda x: torch.fft.rfft(x).abs(), mode="reduce-overhead")`
raises `UR_RESULT_ERROR_GRAPH_CAPTURE_UNSUPPORTED` inside `cudagraph_trees._record`;
manual `torch.xpu.XPUGraph` capture of `rfft` / `fft2` fails identically.

After this change (source build), with the issue's repro and a wider probe:

* `matmul`, `rfft(4x1024)`, `fft2(4x512x512)`, `rfft->irfft`, `fftn(2x16x16x16)` all capture,
  replay and synchronize OK;
* correctness battery vs CPU: rfft over `{512,1023,1024,2048,4096} x {1,4,16}` batches + repeats
  (cache-hit path, bit-identical), complex fft/ifft roundtrips, r2c/c2r roundtrips, fp64 (where
  supported), fft backward — all pass;
* `torch.xpu.XPUGraph` capture keeps working for non-FFT graphs unchanged.

## Notes for reviewers

* Both directions of a c2c transform occupy separate cache entries (the descriptor's FWD/BWD
  config differs by direction), mirroring the per-call descriptors they replace.
* Eviction follows the CUDA plan-cache precedent (LRU, default 4096); entries are `shared_ptr`
  held so an in-use plan survives eviction.
* `linalg` ops route through oneMKL LAPACK with an analogous per-call `SYCL_ONEMKL_SUBMIT` +
  `throw_asynchronous` pattern in `mkl/BatchLinearAlgebra.cpp`; `torch.linalg.svd` under capture
  currently fails the same way (the LAPACK path needs its own workspace/commit audit and is left
  out of this change).
