"""Timing and watchdog helpers shared by the Python runners; the repeat schedule and the watchdog come from protocol.toml."""

import contextlib
import math
import os
import sys
import threading

from protocol import REPEAT_SCHEDULE, REPEAT_SPREAD, WATCHDOG_EXIT_CODE, WATCHDOG_SECONDS


@contextlib.contextmanager
def _watchdog(on_breach, budget_s):
    """Run on_breach() and exit the process when the body takes longer than budget_s seconds."""
    finished = threading.Event()

    def fire():
        if finished.is_set():
            return
        try:
            on_breach()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            # A hung kernel blocks every exit path except a hard exit.
            os._exit(WATCHDOG_EXIT_CODE)

    timer = threading.Timer(budget_s, fire)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        finished.set()
        timer.cancel()


def run_watchdogged(run, on_breach, budget_s=None):
    """Run run(); when it has not returned after budget_s (default: the soft cap plus 30 s), run on_breach() and hard-exit with WATCHDOG_EXIT_CODE, as watchdog.jl does."""
    # Margin over the soft cap: only never-returning runs reach the hard exit.
    with _watchdog(on_breach, WATCHDOG_SECONDS + 30.0 if budget_s is None else budget_s):
        return run()


def repeat_bounds(first_s, cap):
    """(floor, ceiling) repeats for a run whose first timed run took first_s seconds, both capped at cap."""
    for limit, floor, ceiling in REPEAT_SCHEDULE:
        if first_s < limit:
            return min(floor, cap), min(ceiling, cap)


def repeats_done(timed_s, floor, ceiling):
    """True when the timed runs so far settle the run's minimum: the ceiling is reached, or the floor is and median/min - 1 is within REPEAT_SPREAD."""
    if len(timed_s) >= ceiling:
        return True
    if len(timed_s) < floor:
        return False
    import statistics
    return statistics.median(timed_s) / min(timed_s) - 1.0 <= REPEAT_SPREAD


def timed_min_ms(run, repeats, on_breach=None, setup=None, cap_s=None, single_run_s=math.inf):
    """Time run() after one warm-up and return its best time.

    Parameters
    ----------
    run : callable
        The call to time.
    repeats : int
        The most timed attempts to make. Shorter runs get more of them.
    on_breach : callable, optional
        Called before the process exits when an attempt has not returned
        30 s after the cap.
    setup : callable, optional
        Called untimed before every attempt.
    cap_s : float, optional
        The longest an attempt may take, WATCHDOG_SECONDS by default.
    single_run_s : float
        Return the first attempt's time when it takes longer than this.

    Returns
    -------
    tuple
        The best time in ms (None when an attempt passes the cap), the
        last attempt's result, and every attempt's time in ms with the
        warm-up first.
    """
    import timeit
    cap = WATCHDOG_SECONDS if cap_s is None else float(cap_s)
    samples = []
    timed = []
    floor = ceiling = None
    while True:
        if setup is not None:
            setup()
        # Release the last attempt's result: only the final one is returned, and a solve's host buffers are large.
        result = None
        # Read the clock inside the watchdog, because we spend about 0.2 ms starting and cancelling its thread.
        with contextlib.nullcontext() if on_breach is None else _watchdog(on_breach, cap + 30.0):
            elapsed = timeit.default_timer()
            result = run()
            elapsed = timeit.default_timer() - elapsed
        samples.append(elapsed * 1000.0)
        if elapsed > cap:
            return None, result, samples
        if len(samples) == 1:
            if elapsed > single_run_s:
                return elapsed * 1000.0, result, samples
            continue                     # the warm-up carries the compile
        timed.append(elapsed)
        if floor is None:
            floor, ceiling = repeat_bounds(timed[0], repeats)
        if repeats_done(timed, floor, ceiling):
            return min(timed) * 1000.0, result, samples
