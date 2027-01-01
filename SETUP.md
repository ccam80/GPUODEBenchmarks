# Environment setup

Every package runs in its own environment; `bench.py` picks the interpreter
per package from `runner_scripts/launch.py`. One command builds them all:

```
python setup_all_environments.py
```

It runs, in order, the cubie, JAX, PyTorch, Myokit-CUDA, gradsolve and modax
setup scripts under `GPU_ODE_*/` and then `setup_julia.py`, and reports which
failed. Each script can be run on its own and reuses an existing venv.

## Prerequisites

- An NVIDIA GPU with a driver that reports CUDA 13 in `nvidia-smi`. The JAX,
  PyTorch, Myokit, gradsolve and modax setups read the CUDA major from `nvcc`,
  or from `nvidia-smi` when no `nvcc` is on PATH, and refuse any other; the
  cubie setup targets CUDA 13 wheels unless `CUBIE_CUDA_MAJOR=12` is set.
- Python 3.11 or newer for the suite (`tomllib`); the PyTorch setup looks for
  the newest CPython that torch publishes wheels for (3.14 at the pin) and
  recreates its venv with it.
- The CUDA toolkit (`nvcc`) for MPGOS; on Windows also Visual Studio with the
  C++ workload (`run_ode_cpp.ps1` enters it through `vswhere`).
- Julia through `juliaup`: `setup_julia.py` pins this directory to the 1.13
  channel and every launcher runs `julia +1.13` (override with `JULIA`).
- A run needs an elevated shell (passwordless `sudo nvidia-smi` on Linux,
  an Administrator console on Windows) and the card's row in
  `runner_scripts/gpu_clocks.conf` (`calibrate_clocks.py` writes it).
- `rclone` with the `box:` remote and a box set up by `sync/store_box.sh`
  (its venv runs the box-side prune after every push; `sync/README.md`), or
  `--no-sync` on every run and analysis.

On a fresh Linux machine:

```
sudo apt install build-essential nvidia-cuda-toolkit python3-venv python3-pip git
curl -fsSL https://install.julialang.org | sh -s -- --yes
```

## Packages

### cubie

```
python GPU_ODE_CUBIE/setup_environment.py
```

Builds `GPU_ODE_CUBIE/venv` with `uv`: `cubie` 0.16.0 or later from PyPI with its
`cuda13` extra (cubie-numba-cuda-mlir) and its test extra, plus
`pyarrow`, `duckdb` and `matplotlib`, and uninstalls numba-cuda from a venv
that still holds it. That venv is also the suite interpreter: `bench.py`,
the store CLI, the Julia and C++ runners' store writes and the analyses all
run under it.

### jax

```
python GPU_ODE_JAX/setup_environment.py
```

Linux only; elsewhere the script prints a skip and exits 0.
Installs the pinned
`jax[cuda13]`, Diffrax and Equinox with `pyarrow` and `tzdata`, and fails
when jax-cuda plugins of two CUDA generations coexist in the venv.

### pytorch

```
python GPU_ODE_PyTorch/setup_environment.py
```

Installs the pinned torch from the `cu132` wheel index, the vmap-capable
torchdiffeq fork at its pinned commit, `pyarrow` and `tzdata`, then runs a
`torch.vmap` solve through the fork on CUDA and fails if it does not work.

### myokit_cuda

```
python GPU_ODE_MYOKIT_CUDA/setup_environment.py
```

Installs `GPU_ODE_MYOKIT_CUDA/requirements.txt` (pinned Myokit), the pinned
`cupy-cuda13x`, `pyarrow` and `tzdata`, and checks that CuPy sees a device.
See `GPU_ODE_MYOKIT_CUDA/README.md` for what the kernel does.

### gradsolve

```
python GPU_ODE_GRADSOLVE/setup_environment.py
```

Linux only; elsewhere the script prints a skip and exits 0. Installs the
pinned gradsolve, `warp-lang` and `jax[cuda13]` with `pyarrow` and `tzdata`,
fails when jax-cuda plugins of two CUDA generations coexist, and imports the
stack on jax's CPU backend, so setting up needs no free GPU. An adaptive trial
runs `gradsolve.solve` on the engine its router picks; a fixed trial runs its
fixed-step `lax.scan` Tsit5 or RK4. The adapter
(`runner_scripts/gradsolve_bench.py`) registers the problem's field, declares it
non-stiff for Tsit5 and stiff for Rosenbrock23, and passes `gradsolve.solve` the
tolerances and nothing else, so gradsolve chooses the kernel, the first step and
the step bound and refuses a problem past its own state limits. The adapter
turns off gradsolve's `dispatch.CUDA_TSIT5_ENABLED` switch, so a non-stiff
problem of 16 states or fewer runs on `warp_ode`. The runner log
names the engine each solve ran. `gradsolve.solve` takes and
returns host arrays. For an adaptive Tsit5 solve without transfers, the
adapter uploads the inputs before the timing and launches the `warp_ode` kernel
that `gradsolve.solve` runs, with the same first step and step bound, through
private gradsolve functions. The adapter refuses to do this on a gradsolve other
than 0.2.1, whose private functions it calls. The adapter records no solve on
resident inputs for an adaptive solve on any other engine, such as Rosenbrock23
on `warp_rosenbrock`.
Warp compiles into `generated/gradsolve_warp_cache`.

### modax

```
python GPU_ODE_MODAX/setup_environment.py
```

Linux only; elsewhere the script prints a skip and exits 0. Installs the
pinned `modax-solvers[cuda13]` (numba-cuda-mlir, numba-enzyme-cuda) and
`jax[cuda13]` with `pyarrow` and `tzdata`, fails when upstream `numba-enzyme`
or jax-cuda plugins of two CUDA generations are installed, and imports the
stack on jax's CPU backend. modax integrates in float64 only and adaptively
only (Tsit5, Rodas5P), so it runs in the float64 precision comparison of `perf`
and `golden_grid` alone. The `rodas5p` algorithm runs Rodas5P with modax's
default float32 LU factorisation and `rodas5p_lu64` with a float64 one. The
adapter leaves the first step and the step bound to modax. modax
builds a C++ FFI shim at first use, so `g++` must be on PATH.

### cpp

MPGOS needs no environment: `runner_scripts/gpu/run_ode_cpp.ps1` and `.sh`
compile `GPU_ODE_MPGOS/Bench.cu` with `nvcc` per (problem, solver,
trajectory count, precision) into `GPU_ODE_MPGOS/build_cache/<key>/` and
record through the suite interpreter. `runner_scripts/mpgos_trials.py`
refreshes `GPU_ODE_MPGOS/protocol.h` from `protocol.toml` before a build.

### julia_gpu and julia_cpu

```
python setup_julia.py            # instantiate the committed Manifest.toml
python setup_julia.py --update   # re-resolve and rewrite Project/Manifest
```

`Project.toml` and `Manifest.toml` at the repo root are the one Julia
project; `GPU_ODE_JuliaKernels` is a path dependency whose precompile
workload warms the DiffEqGPU kernels (`GPU_ODE_JuliaKernels/README.md`).
Every launcher passes `--project=$JULIA_PROJECT`, or this checkout when
the variable is unset; `worktree_setup.py` sets it to the main checkout
so a worktree shares its pkgimage instead of precompiling its own. A
julia_gpu run stops when the shared kernel-package sources differ (line endings ignored); unset the variable to use the checkout's own.
`runner_scripts/gpu/julia_driver.py` runs `Pkg.instantiate()` and
`Pkg.precompile()` once before its builds. `bench_ode_cpu.jl` and
`bench_ode_gpu.jl` record through `runner_scripts/results.jl`, which calls
the store CLI under the suite interpreter, or under the `python` on PATH
when the cubie venv is absent; that interpreter then needs `pyarrow` and
`duckdb`.

## Pinned versions

Change these in the setup scripts.

| package | pin |
| --- | --- |
| torch | 2.13.0 (`cu132` index), torchdiffeq `utkarsh530/torchdiffeq@4f4524f` |
| jax / jaxlib | 0.11.1 (`cuda13` extra), diffrax 0.7.2, equinox 0.13.8 |
| myokit | 1.39.2 (`GPU_ODE_MYOKIT_CUDA/requirements.txt`), cupy-cuda13x 14.2.0 |
| gradsolve | 0.2.1, warp-lang 1.19.0, jax 0.11.1 (`cuda13` extra) |
| modax | modax-solvers 0.0.7 (`cuda13` extra), jax 0.11.1 (`cuda13` extra), numba-cuda-mlir 0.6.0, numba-enzyme-cuda 0.3.1 |
| cubie | newest PyPI release at setup time; `package_version` records it per row |
| Julia | `Manifest.toml` (julia 1.13); DiffEqGPU and OrdinaryDiffEq versions are recorded per row |

## Verification

```
GPU_ODE_CUBIE/venv/bin/python -c "import cubie, pyarrow, duckdb, matplotlib"
GPU_ODE_JAX/venv/bin/python -c "import jax, diffrax; print(jax.default_backend())"
GPU_ODE_PyTorch/venv/bin/python -c "import torch, torchdiffeq; print(torch.cuda.is_available())"
GPU_ODE_MYOKIT_CUDA/venv/bin/python -c "import cupy, myokit"
GPU_ODE_GRADSOLVE/venv/bin/python -c "import gradsolve, warp, jax; print(jax.default_backend())"
GPU_ODE_MODAX/venv/bin/python -c "import modax.tsit5, modax.rodas5P, jax; print(jax.default_backend())"
julia +1.13 --project=. -e "using DiffEqGPU, CUDA, GPU_ODE_JuliaKernels"
nvidia-smi && nvcc --version
python bench.py plan --set perf
```

On Windows the interpreters are `venv\Scripts\python.exe`. `plan` does no
GPU work but refuses to run when `nvidia-smi` cannot name the GPU.

## Troubleshooting

To rebuild a Python environment, remove its venv and re-run the setup
script.

```
rm -rf GPU_ODE_CUBIE/venv                          # Linux, macOS
Remove-Item -Recurse -Force GPU_ODE_CUBIE\venv     # Windows
```

If the Julia project fails to instantiate, `setup_julia.py --update`
re-resolves it under the 1.13 channel.

Caches safe to delete: `generated/` (cubie code, `jax_cache`,
`gradsolve_jax_cache`, `gradsolve_warp_cache`, `modax_jax_cache`),
`GPU_ODE_MYOKIT_CUDA/models/generated/` and `GPU_ODE_MPGOS/build_cache/`.
