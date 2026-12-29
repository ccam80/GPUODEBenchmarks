"""Peak times of a sampled signal, the output of a solve of a `peaks` problem; peaks.jl finds the same peaks."""

import numpy as np

from protocol import PEAK_SLOTS, PEAK_THRESHOLD, TRACE_EVERY_S

# We search this many trajectories at a time, so the comparison arrays stay small beside the samples.
CHUNK = 8192


def sample_count(duration):
    """Return the number of samples in `duration` seconds, the one at the start excluded.

    Raise ValueError if the sample interval does not divide the duration.
    """
    count = int(round(float(duration) / TRACE_EVERY_S))
    if count < 1 or abs(count * TRACE_EVERY_S - float(duration)) > 1e-9 * float(duration):
        raise ValueError("{0} s is not a whole number of {1} s samples".format(duration, TRACE_EVERY_S))
    return count


def peak_table(samples):
    """Return the peak times of every trajectory in seconds.

    A peak is a local maximum above PEAK_THRESHOLD, placed at the vertex of
    the parabola through its three samples.

    Parameters
    ----------
    samples : ndarray, shape (samples, trajectories)
        The signal at TRACE_EVERY_S, 2 TRACE_EVERY_S and so on.

    Returns
    -------
    ndarray of float64, shape (trajectories, PEAK_SLOTS)
        The first PEAK_SLOTS peak times in order, then zeros. Every slot is
        NaN for a trajectory with a non-finite sample.
    """
    samples = np.asarray(samples)
    count = samples.shape[1]
    table = np.zeros((count, PEAK_SLOTS), dtype=np.float64)
    for start in range(0, count, CHUNK):
        signal = samples[:, start:start + CHUNK].T
        inner = signal[:, 1:-1]
        found = (inner > signal[:, :-2]) & (inner >= signal[:, 2:]) & (inner > PEAK_THRESHOLD)
        trajectory, sample = np.nonzero(found)
        first = np.searchsorted(trajectory, trajectory)
        slot = np.arange(trajectory.size) - first
        kept = slot < PEAK_SLOTS
        trajectory, sample, slot = trajectory[kept], sample[kept], slot[kept]
        left, middle, right = (signal[trajectory, sample + k].astype(np.float64) for k in range(3))
        shift = 0.5 * (left - right) / (left - 2.0 * middle + right)
        table[start + trajectory, slot] = (sample + 2 + shift) * TRACE_EVERY_S
        table[start:start + CHUNK][~np.isfinite(signal).all(axis=1)] = np.nan
    return table
