"""Peak times: the parabola's vertex, the unused slots, non-finite samples, the whole number of samples, a table longer than one chunk, and peaks.jl against peaks.py."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)

import peaks  # noqa: E402
from launch import julia_command  # noqa: E402
from protocol import PEAK_SLOTS, PEAK_THRESHOLD, TRACE_EVERY_S  # noqa: E402

SAMPLES = 400


def parabolas(centres, samples=SAMPLES):
    """Return a (samples, 1) signal of narrow parabolas that peak one unit above the threshold at each centre."""
    times = TRACE_EVERY_S * np.arange(1, samples + 1)
    bumps = [1.0 - ((times - c) / (3.0 * TRACE_EVERY_S)) ** 2 for c in centres]
    return PEAK_THRESHOLD + np.max(bumps + [np.full(samples, -1.0)], axis=0)[:, np.newaxis]


class PeakTableTests(unittest.TestCase):
    def test_a_peak_is_the_vertex_of_its_parabola(self):
        centres = TRACE_EVERY_S * np.array([20.3, 90.0, 200.75])
        table = peaks.peak_table(parabolas(centres))
        np.testing.assert_allclose(table[0, :3], centres, rtol=1e-12)
        np.testing.assert_array_equal(table[0, 3:], 0.0)

    def test_a_maximum_below_the_threshold_or_at_an_end_is_no_peak(self):
        signal = parabolas([TRACE_EVERY_S * 50])
        self.assertFalse(peaks.peak_table(signal - 2.0).any())
        ramp = PEAK_THRESHOLD + np.arange(1.0, SAMPLES + 1)[:, np.newaxis]
        self.assertFalse(peaks.peak_table(np.hstack([ramp, ramp[::-1]])).any())

    def test_the_first_slots_hold_the_first_peaks(self):
        centres = TRACE_EVERY_S * (10.0 + 20.0 * np.arange(PEAK_SLOTS + 3))
        table = peaks.peak_table(parabolas(centres))
        np.testing.assert_allclose(table[0], centres[:PEAK_SLOTS], rtol=1e-12)

    def test_a_non_finite_sample_makes_its_trajectory_nan(self):
        signal = np.hstack([parabolas([0.05]), parabolas([0.05])])
        signal[-1, 1] = np.inf
        table = peaks.peak_table(signal)
        self.assertTrue(np.isfinite(table[0]).all())
        self.assertTrue(np.isnan(table[1]).all())

    def test_every_chunk_lands_on_its_own_trajectories(self):
        centres = TRACE_EVERY_S * np.array([30.0, 60.25, 90.5, 120.75])
        signal = np.hstack([parabolas([c]) for c in centres])
        count = peaks.CHUNK + 5
        table = peaks.peak_table(np.tile(signal, (1, count // 4 + 1))[:, :count])
        np.testing.assert_allclose(table[:, 0], centres[np.arange(count) % 4], rtol=1e-12)

    def test_the_duration_holds_whole_samples(self):
        self.assertEqual(peaks.sample_count(7 * TRACE_EVERY_S), 7)
        for bad in (0.0, 1.5 * TRACE_EVERY_S):
            with self.assertRaises(ValueError):
                peaks.sample_count(bad)


class JuliaTwinTests(unittest.TestCase):
    def test_julia_finds_the_same_peaks(self):
        launcher = julia_command()
        if shutil.which(launcher[0]) is None:
            self.skipTest("julia is not on PATH")
        tmp = tempfile.mkdtemp(prefix="peaks_twin_")
        self.addCleanup(shutil.rmtree, tmp, True)
        signal = np.random.default_rng(5).normal(PEAK_THRESHOLD, 1.0, (40, 12))
        signal[8:, :6] = PEAK_THRESHOLD - 1.0
        signal[3, 11] = np.nan
        signal.T.astype(np.float64).tofile(os.path.join(tmp, "in.bin"))
        script = os.path.join(tmp, "twin.jl")
        with open(script, "w", encoding="utf-8") as handle:
            handle.write('include(raw"{0}")\ninclude(raw"{1}")\n'.format(
                os.path.join(SCRIPTS, "protocol.jl"), os.path.join(SCRIPTS, "peaks.jl")))
            handle.write('signal = reshape(reinterpret(Float64, read(raw"{0}")), 40, 12)\n'.format(
                os.path.join(tmp, "in.bin")))
            handle.write('write(raw"{0}", reduce(hcat, [peak_times(signal[:, i]) for i in 1:12]))\n'.format(
                os.path.join(tmp, "out.bin")))
        run = subprocess.run(launcher + ["--startup-file=no", script], capture_output=True, text=True, timeout=600)
        self.assertEqual(run.returncode, 0, run.stderr)
        got = np.fromfile(os.path.join(tmp, "out.bin")).reshape(12, PEAK_SLOTS)
        np.testing.assert_allclose(got, peaks.peak_table(signal), rtol=1e-13)


if __name__ == "__main__":
    unittest.main()
