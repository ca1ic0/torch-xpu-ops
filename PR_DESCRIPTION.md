# Set TEMP_DIR (with barrier file) for distributed upstream-UT jobs

Fixes #6912

## Why

`test/distributed/test_distributed_spawn.py` refuses to import unless the
environment provides all three of `BACKEND`, `WORLD_SIZE` and `TEMP_DIR`
(a directory containing a `barrier` rendezvous file):

```
RuntimeError: Missing expected env vars for `test_distributed_spawn.py`.
Please ensure to specify the following:
'BACKEND' = one of ('gloo', 'nccl', 'ucc', 'xccl')
'WORLD_SIZE' = int >= 2
'TEMP_DIR' specifying a directory containing a barrier file named 'barrier'.
```

`.github/scripts/run_upstream_ut.py` provides the first two for its
distributed jobs (`DISTRIBUTED_ENV = {"BACKEND": "xccl", "USE_CCL_V2": "1"}`
plus `WORLD_SIZE = len(gpus)`), but never `TEMP_DIR`, so the newly listed
`test_distributed_spawn.py` file fails at import and none of its cases run
(the "Failed to collect" in the issue).

## How

In `distributed_jobs()`, create a dedicated temp directory via
`tempfile.mkdtemp(prefix="torch-distributed-ut-")`, touch the required
`barrier` rendezvous file inside it, and export it as `TEMP_DIR` in the job
environment alongside the existing `BACKEND` / `WORLD_SIZE` / `USE_CCL_V2`.
A fresh per-run directory avoids cross-run pollution of the rendezvous /
per-pid files upstream writes under `TEMP_DIR` (the weekly
`run_distributed_local.py` path already does the equivalent via
`export TEMP_DIR=/tmp` in the workflow).

## Verification

Probed `distributed_jobs()` directly (importing the script module and
calling it with `--dry-run` semantics) on Linux B580:

- Before (origin/main): job env has `TEMP_DIR: None`, no barrier file.
- After: job env has `TEMP_DIR=/tmp/torch-distributed-ut-<random>`,
  `os.path.isfile(TEMP_DIR + "/barrier") == True`, and `BACKEND=xccl`,
  `WORLD_SIZE=4`, `USE_CCL_V2=1` unchanged; the rendered pytest command for
  `test_distributed_spawn.py` is otherwise identical.
