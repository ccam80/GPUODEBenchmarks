#!/usr/bin/env python

"""The cubie adapter for runner.py: a build is one system and one Solver whose stepping follows each trial (in a fresh cache directory when cold); optimize applies the kernel's recorded settings or runs Solver.optimize once per kernel and records the winner; compile builds the kernel under its record; a solve runs through host arrays (`both`) or on the resident device inputs (`none`); a trace runs a second Solver of the same stepping that saves every state at the protocol's sample times. `--precompile` on the runner's argv runs cubie_precompile over the trial file instead."""

import gc
import importlib.metadata
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cubie_adapter as adapter  # noqa: E402
import grid as grid_mod  # noqa: E402
import runner  # noqa: E402
from peaks import peak_table  # noqa: E402
import store  # noqa: E402
from cubie_systems import ensemble_parameters, final_states, output_types, trace_states, variable_order  # noqa: E402
from protocol import TRACE_EVERY_S, TRACE_SPAN_S  # noqa: E402
from problems import as_problem  # noqa: E402

PRECISIONS = {"float32": np.float32, "float64": np.float64}
# We accept cubie's step controllers by name, and default for the controller cubie picks for the algorithm.
CONTROLLERS = ("fixed", "default", "i", "pi", "pid", "gustafsson")
# The trial fields that reach the Solver only when finite.
PINNED = ("dt", "dt_min", "dt_max", "newton_atol", "newton_rtol")
STEPPING = ("controller",) + PINNED + ("atol", "rtol", "gains")


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def problem_row(trial):
    """The catalogue row of a trial, resized to its system_params states."""
    row = as_problem(trial["problem"])
    params = json.loads(trial["system_params"]) if trial["system_params"] else {}
    if "states" in params:
        row = row.resized(params["states"])
    return row


def stepping_kwargs(trial):
    """The Solver keywords a trial's stepping sets: the controller, atol and rtol when adaptive, and each pin that is not NaN; a NaN leaves cubie's own value in place."""
    kwargs = {}
    if trial["controller"] == "fixed":
        kwargs["step_controller"] = "fixed"
    else:
        kwargs["atol"] = float(trial["atol"])
        kwargs["rtol"] = float(trial["rtol"])
        if trial["controller"] != "default":
            kwargs["step_controller"] = trial["controller"]
    for key in PINNED:
        if _finite(trial[key]):
            kwargs[key] = float(trial[key])
    return kwargs


def gains_of(trial):
    """The explicit controller parameters of a trial as a dict."""
    return json.loads(trial["gains"]) if trial["gains"] else {}


def make_solver(system, trial, solver_class=None, save_every=None):
    """A Solver for a trial's algorithm and stepping; explicit gains are applied after construction; with save_every it saves every state that often. For a peaks problem the Solver saves the first state alone, at every trace sample."""
    if solver_class is None:
        import cubie
        solver_class = cubie.Solver
    # Without save_every cubie saves the final state alone, at any duration.
    kwargs = dict(algorithm=trial["algorithm"], output_types=output_types(system), time_logging_level=None)
    row = problem_row(trial)
    if row.outputs_peaks:
        kwargs.update(save_every=TRACE_EVERY_S, save_variables=[variable_order(row)[0]])
    elif save_every is not None:
        kwargs["save_every"] = float(save_every)
    kwargs.update(stepping_kwargs(trial))
    solver = solver_class(system, **kwargs)
    gains = gains_of(trial)
    if gains:
        solver.update(gains)
    return solver


class Build:
    """One system and one Solver; the grid arrays of the current n and the resident device inputs of the last host solve."""

    def __init__(self, package, key, root, trial, cold=False, solver_class=None):
        self.package, self.key, self.root = package, key, root
        self.solver_class = solver_class
        self.row = problem_row(trial)
        self.precision = PRECISIONS[trial["precision"]]
        self.duration = float(trial["duration"])
        self.states = len(variable_order(self.row))
        self.cache_dir = None
        self.saved_cache_root = None
        self.solver = None
        self.trace_solver = None
        self.grid_n = None
        self.grid_arrays = None
        self.resident_n = None
        self.host_result = None
        if cold:
            from cubie.cache_root import get_cache_root_override, set_cache_root
            self.saved_cache_root = get_cache_root_override()
            self.cache_dir = tempfile.mkdtemp(prefix="cubie_cold_")
            set_cache_root(self.cache_dir)
        try:
            # A resized system keeps its own generated-code cache under a states suffix.
            params = json.loads(trial["system_params"]) if trial["system_params"] else {}
            self.system, _ = adapter.build_system(self.row, self.precision, states=params.get("states"))
            self.solver = make_solver(self.system, trial, solver_class)
        except BaseException:
            self.close()
            raise
        self.applied = {key: trial[key] for key in STEPPING}

    def apply(self, trial):
        """Follow a trial's stepping: a changed controller or gains rebuilds the solver, changed steps or tolerances update it; either drops the resident inputs with the kernel."""
        stepping = {key: trial[key] for key in STEPPING}
        if all(_same(stepping[key], self.applied[key]) for key in STEPPING):
            return
        self.host_result = None
        self.grid_arrays = None
        self.grid_n = None
        self.resident_n = None
        self.close_trace_solver()
        if stepping["controller"] != self.applied["controller"] \
                or stepping["gains"] != self.applied["gains"]:
            self.solver.close()
            self.solver = None
            gc.collect()
            self.solver = make_solver(self.system, trial, self.solver_class)
        else:
            self.solver.update(stepping_kwargs(trial))
        self.applied = stepping

    def grid(self, values):
        """(initial_values, parameters) arrays for a grid of the swept parameter, both in the pinned memory cubie allocates; rebuilt only when n changes."""
        n = int(values.shape[0])
        if self.grid_n != n:
            self.grid_arrays = None
            parameters = ensemble_parameters(self.row, values, self.precision)
            # Pass a dict: cubie returns an array argument as it is, unpinned, and stages it on every solve.
            self.grid_arrays = self.solver.prepare_grid_arrays(parameters=parameters, grid_type="verbatim")
            self.grid_n = n
        return self.grid_arrays

    def host_solve(self, values):
        """One solve through host arrays; its result is kept for the finals and its inputs stay resident."""
        self.host_result = None
        initials, parameters = self.grid(values)
        self.host_result = adapter.solve(self.solver, initials, parameters, self.duration)
        self.resident_n = int(values.shape[0])
        return self.host_result

    def device_solve(self, values):
        """One solve on the resident inputs, uploading through a host solve first when they are not this grid's; returns the host result whose finals the device run reproduces."""
        if self.resident_n != int(values.shape[0]) or self.host_result is None:
            self.host_solve(values)
        adapter.solve(self.solver, self.solver.device_initial_values,
                      self.solver.device_parameters, self.duration, on_device=True)
        return self.host_result

    def trace(self, trial, values):
        """(states, retcode) of the given grid points: every protocol sample time as (runs, samples, variables) and each run's status flags joined by '|', from a solve of the trace Solver built for the trial's stepping on first use."""
        if self.trace_solver is None:
            self.trace_solver = make_solver(self.system, trial, self.solver_class, save_every=TRACE_EVERY_S)
            gains = gains_of(trial)
            if gains:
                self.trace_solver.update(gains)
        initials, parameters = self.trace_solver.prepare_grid_arrays(
            parameters=ensemble_parameters(self.row, values, self.precision), grid_type="verbatim")
        result = adapter.solve(self.trace_solver, initials, parameters, TRACE_SPAN_S)
        states = trace_states(self.system, result, self.row)
        retcode = status_text(result.status_codes)
        del result
        return states, retcode

    def close_trace_solver(self):
        if self.trace_solver is not None:
            self.trace_solver.close()
            self.trace_solver = None
            gc.collect()

    def close(self):
        self.host_result = None
        self.grid_arrays = None
        self.close_trace_solver()
        if self.solver is not None:
            self.solver.close()
            self.solver = None
        gc.collect()
        if self.cache_dir is not None:
            from cubie.cache_root import set_cache_root
            set_cache_root(self.saved_cache_root)
            shutil.rmtree(self.cache_dir, ignore_errors=True)
            self.cache_dir = None


def status_text(status_codes):
    """Each run's cubie status flags joined by '|', empty for a clean run."""
    from cubie.result_codes import decode_status_codes
    codes = np.asarray(status_codes).reshape(-1)
    names = decode_status_codes(codes)
    return ["|".join(names[index]) if index in names else "" for index in range(codes.shape[0])]


def optimize_record(trial, key, root):
    """The kernel's optimize record, or None; a run without --resume, --no-overwrite or --reuse-optimize ignores records other runs wrote, so it optimizes every kernel once."""
    run = os.environ.get(store.RUN_ENV) if os.environ.get(store.OVERWRITE_ENV) else None
    return adapter.load_optimized(trial, key, root=root, run=run)


def _same(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    return a == b


class CubieAdapter:
    """The cubie runner adapter on one machine."""

    controllers = CONTROLLERS

    def __init__(self, package, key, root, solver_class=None):
        self.package, self.key, self.root = package, key, root
        self.solver_class = solver_class

    def version(self):
        return importlib.metadata.version("cubie")

    def states(self, trial):
        return len(variable_order(problem_row(trial)))

    def build(self, trial, cold=False):
        return Build(self.package, self.key, self.root, trial, cold, self.solver_class)

    def recorded(self, trial):
        return optimize_record(trial, self.key, self.root)

    def compile(self, build, trial, values):
        """Compile the kernel that a solve of the grid `values` runs, under the kernel's optimize record when there is one."""
        build.apply(trial)
        tuned = self.recorded(trial)
        if tuned is not None:
            adapter.apply_optimized(build.solver, tuned)
        build.solver.compile(parameters=build.grid(values)[1])

    def optimize(self, build, trial):
        """Apply and compile the kernel's recorded settings, else Solver.optimize on the line's grid with cubie sizing the batch and duration, recorded for the kernel; an overwriting run applies only the records it wrote; returns what was done."""
        build.apply(trial)
        build.host_result = None
        build.resident_n = None
        tuned = self.recorded(trial)
        initials, parameters = build.grid(grid_mod.grid(trial))
        if tuned is not None:
            adapter.apply_optimized(build.solver, tuned)
            build.solver.compile(parameters=parameters)
            return "recorded"
        row = adapter.optimize_point(build.solver, trial, initials, parameters, self.key, root=self.root,
                                     force=True)
        return "{0} on {1} runs over {2}".format(row["label"], row["n"], row["duration"])

    def solve(self, build, trial, values, transfers):
        build.apply(trial)
        if transfers == "both":
            return build.host_solve(values)
        return build.device_solve(values)

    def trace(self, build, trial, values):
        build.apply(trial)
        return build.trace(trial, values)

    def finals(self, build, result):
        """(finals, t_final, retcode) of a host result, the finals a view on its buffer where the states are the problem's variables: the problem's variables in reference order (for a peaks problem, its peak times), the duration, and the status flags joined by '|'."""
        if build.row.outputs_peaks:
            finals = peak_table(np.asarray(result.state)[1:, 0, :])
        else:
            finals = np.asarray(final_states(build.system, result, build.row))
        codes = np.asarray(result.status_codes).reshape(-1)
        return finals, np.full(codes.shape[0], float(build.duration)), status_text(codes)


def run(argv, package):
    """Entry point of the cubie suite: run the trial file through runner.main, or through cubie_precompile.main under --precompile."""
    from cubie.time_logger import default_timelogger
    default_timelogger.set_verbosity(None)
    if "--precompile" in argv:
        import cubie_precompile
        return cubie_precompile.main(argv, package)
    return runner.main(argv, lambda key, root: CubieAdapter(package, key, root))
