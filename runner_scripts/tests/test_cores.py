"""Test the performance-core mask and the affinity that child processes inherit."""

import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import cores  # noqa: E402
import launch  # noqa: E402

CHILD = "import sys; sys.path.insert(0, sys.argv[1]); import cores; print(cores.affinity())"
# We read the affinity in a grandchild because the venv launcher and the runners start further processes.
PARENT = ("import subprocess, sys; "
          "sys.exit(subprocess.call([sys.executable, '-c', sys.argv[2], sys.argv[1]]))")


def record(efficiency, mask, size=48):
    raw = bytearray(size)
    raw[4:8] = size.to_bytes(4, "little")
    raw[9] = efficiency
    raw[32:40] = mask.to_bytes(8, "little")
    return bytes(raw)


class MaskTest(unittest.TestCase):
    def test_records_follow_their_own_sizes(self):
        raw = record(1, 0b11) + record(0, 0b100, size=80) + record(0, 0b1000)
        self.assertEqual(cores.core_records(raw), [(1, 0b11), (0, 0b100), (0, 0b1000)])

    def test_one_logical_processor_of_each_fastest_core(self):
        self.assertEqual(cores.performance_mask([(1, 0b11), (1, 0b1100), (0, 0b10000)]), 0b101)

    def test_equal_cores_have_no_mask(self):
        self.assertIsNone(cores.performance_mask([(0, 0b11), (0, 0b1100)]))


class PinnedCommandTest(unittest.TestCase):
    def test_gpu_timing_runners_alone_are_pinned(self):
        for package in launch.RUNNERS:
            if package != "julia_gpu":
                self.assertEqual(launch.runner_command(package, "x.jsonl").pin, package != "julia_cpu", package)
        self.assertFalse(launch.precompile_command("cubie", "x.jsonl").pin)


@unittest.skipUnless(sys.platform == "win32", "affinity is set on Windows alone")
class AffinityTest(unittest.TestCase):
    def grandchild(self, pin):
        with cores.on_performance_cores(pin):
            proc = subprocess.Popen([sys.executable, "-c", PARENT, os.path.dirname(HERE), CHILD],
                                    stdout=subprocess.PIPE, text=True)
        return int(proc.communicate()[0])

    def test_children_inherit_and_this_process_is_restored(self):
        before = cores.affinity()
        mask = cores.performance_mask(cores.machine_cores())
        self.assertEqual(self.grandchild(True), before if mask is None else mask)
        self.assertEqual(self.grandchild(False), before)
        self.assertEqual(cores.affinity(), before)


if __name__ == "__main__":
    unittest.main()
