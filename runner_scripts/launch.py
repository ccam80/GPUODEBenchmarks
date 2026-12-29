"""The runner registry for bench.py: per package, the interpreter, script and environment that consume a trial file (`<runner argv> --trials <path> [--floor]`)."""

import hashlib
import os
import platform
import shlex
import sys

from store import PACKAGES

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VENV = {"cubie": "GPU_ODE_CUBIE/venv", "pytorch": "GPU_ODE_PyTorch/venv", "jax": "GPU_ODE_JAX/venv",
        "myokit_cuda": "GPU_ODE_MYOKIT_CUDA/venv", "gradsolve": "GPU_ODE_GRADSOLVE/venv",
        "modax": "GPU_ODE_MODAX/venv"}
ENV = {"cubie": {"CUBIE_MAX_CACHE_ENTRIES": "0"},
       "jax": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
       "gradsolve": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
       "modax": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
# We restart a cubie runner or precompile worker once it has compiled this many kernels. We start a fresh jax,
# gradsolve or modax runner for each family, because a jax process fails every solve after it runs out of device memory.
RESTART_KERNELS = {"cubie": 8, "jax": 1, "gradsolve": 1, "modax": 1}
# Private memory past which a precompile worker hands the rest of its chunk to a new one.
PRECOMPILE_MEMORY_GB = 6


class Command:
    """One runner invocation: argv, extra environment, the exit codes that are not failures, and whether bench.py starts it on the performance cores."""

    def __init__(self, label, argv, env=None, ok=(0,), pin=False):
        self.label, self.argv, self.env, self.ok = label, list(argv), dict(env or {}), tuple(ok)
        self.pin = pin


def ordered(packages):
    """cubie, then the rest in the given order."""
    return ([p for p in packages if p == "cubie"]
            + [p for p in packages if p != "cubie"])


def venv_python(package):
    """The package venv's interpreter, or this one when the venv is absent."""
    root = os.path.join(REPO_ROOT, VENV[package])
    for candidate in (os.path.join(root, "Scripts", "python.exe"),
                      os.path.join(root, "bin", "python3"),
                      os.path.join(root, "bin", "python")):
        if os.path.isfile(candidate):
            return candidate
    return sys.executable


def suite_python():
    """The suite interpreter: GPU_ODE_CUBIE/venv with pyarrow and duckdb; bench.py, the store CLI and the analyses run under it."""
    return venv_python("cubie")


def julia_command():
    """The julia launcher as argv: `julia +1.13`, or JULIA when set."""
    return shlex.split(os.environ.get("JULIA", "julia +1.13"))


def julia_project():
    """The Julia project every launcher passes as --project: JULIA_PROJECT when set, else this checkout."""
    return os.environ.get("JULIA_PROJECT") or REPO_ROOT


# The files the kernel package's pkgimage is built from, relative to a checkout.
JULIA_SOURCES = ("Project.toml", "Manifest.toml", "GPU_ODE_JuliaKernels/Project.toml",
                 "runner_scripts/problems.jl", "runner_scripts/algorithms.jl",
                 "runner_scripts/julia_systems.jl", "runner_scripts/julia_prob.jl",
                 "runner_scripts/fabbri.jl", "runner_scripts/generated/fabbri_linder_rhs.jl",
                 "runner_scripts/generated/fabbri_settled.toml",
                 "runner_scripts/problems.csv", "runner_scripts/julia_algorithms.csv")


def _julia_source_files(root):
    files = list(JULIA_SOURCES)
    src = os.path.join(root, "GPU_ODE_JuliaKernels", "src")
    if os.path.isdir(src):
        files += sorted("GPU_ODE_JuliaKernels/src/" + name for name in os.listdir(src) if name.endswith(".jl"))
    return files


def _digest(path):
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as handle:
        # Line endings follow each checkout's git settings, so CRLF and LF compare equal.
        return hashlib.sha256(handle.read().replace(b"\r\n", b"\n")).hexdigest()


def julia_sources_differing(project, root=REPO_ROOT):
    """The Julia source files whose contents, line endings aside, differ between a project checkout and this one."""
    names = sorted(set(_julia_source_files(root)) | set(_julia_source_files(project)))
    return [name for name in names
            if _digest(os.path.join(root, name)) != _digest(os.path.join(project, name))]


def check_julia_project(root=REPO_ROOT):
    """Exit when JULIA_PROJECT names another checkout whose precompiled Julia sources differ from this one's; julia_gpu loads that checkout's kernel package."""
    project = julia_project()
    if os.path.normcase(os.path.abspath(project)) == os.path.normcase(os.path.abspath(root)) \
            or not os.path.isdir(project):
        return project
    differing = julia_sources_differing(project, root)
    if differing:
        raise SystemExit(
            "JULIA_PROJECT={0}: its precompiled Julia sources differ from this checkout's ({1}). "
            "Unset JULIA_PROJECT and run again to use this checkout's files; it precompiles its own "
            "kernel package and leaves {0} untouched.".format(project, ", ".join(differing)))
    return project


def _script(path):
    return os.path.join(REPO_ROOT, *path.split("/"))


def _python_runner(package, script):
    return [venv_python(package), _script(script)]


def _cpp_runner():
    if platform.system() == "Windows":
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                _script("runner_scripts/gpu/run_ode_cpp.ps1")]
    return ["bash", _script("runner_scripts/gpu/run_ode_cpp.sh")]


# package -> callable giving the argv a trial file is appended to.
RUNNERS = {
    "cubie": lambda: _python_runner("cubie", "GPU_ODE_CUBIE/bench_cubie.py"),
    "jax": lambda: _python_runner("jax", "GPU_ODE_JAX/bench_diffrax.py"),
    "pytorch": lambda: _python_runner("pytorch", "GPU_ODE_PyTorch/bench_torchdiffeq.py"),
    "myokit_cuda": lambda: _python_runner("myokit_cuda", "GPU_ODE_MYOKIT_CUDA/bench_myokit_cuda.py"),
    "gradsolve": lambda: _python_runner("gradsolve", "GPU_ODE_GRADSOLVE/bench_gradsolve.py"),
    "modax": lambda: _python_runner("modax", "GPU_ODE_MODAX/bench_modax.py"),
    "cpp": _cpp_runner,
    "julia_gpu": lambda: [suite_python(), _script("runner_scripts/gpu/julia_driver.py")],
    "julia_cpu": lambda: julia_command() + ["-t", "auto", "--project=" + julia_project(),
                                            _script("GPU_ODE_Julia/bench_ode_cpu.jl")],
}


def runner_command(package, trials_path, floor=False):
    """The Command that runs a package's trial file."""
    if package not in RUNNERS:
        raise ValueError("no runner registered for '{0}' (known: {1})".format(
            package, ", ".join(PACKAGES)))
    if package == "julia_gpu":
        check_julia_project()
    argv = list(RUNNERS[package]()) + ["--trials", trials_path]
    if floor:
        argv.append("--floor")
    # We pin the GPU packages because a slow host thread lengthens their small batches; julia_cpu needs every core.
    return Command(package, argv, ENV.get(package, {}), pin=package != "julia_cpu")


def precompile_command(package, trials_path):
    """The Command that compiles a cubie trial file's kernels into the package cache ahead of its runners."""
    argv = list(RUNNERS[package]()) + ["--trials", trials_path, "--precompile", "--jobs", "4",
                                       "--per-worker", str(RESTART_KERNELS[package]),
                                       "--memory-gb", str(PRECOMPILE_MEMORY_GB)]
    return Command(package + " precompile", argv, ENV.get(package, {}))
