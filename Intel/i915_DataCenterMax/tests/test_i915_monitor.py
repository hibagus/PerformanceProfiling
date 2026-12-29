# (C) 2026 Bagus Hanindhito, Dell Technologies Inc.
"""Tests on a simulated sysfs tree; no GPU and no signals."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import i915_gpu_monitor as m  # noqa: E402


def put(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")


def tree(root: Path) -> None:
    for name, vendor, driver in (("0000:03:00.0", "0x1a03", "ast"), ("0000:4b:00.0", "0x8086", "i915"),
                                 ("0000:5b:00.0", "0x8086", "i915"), ("0000:6b:00.0", "0x8086", "xe")):
        device = root / "bus/pci/devices" / name
        put(device / "vendor", vendor)
        put(device / "device", "0x0bd5")
        (root / "drivers" / driver).mkdir(parents=True, exist_ok=True)
        (device / "driver").symlink_to(root / "drivers" / driver)
        if driver != "i915":
            continue
        number = int(name[5], 16)                      # other card and hwmon numbers on every GPU
        for stack in (0, 1):
            gt = device / f"drm/card{number}/gt/gt{stack}"
            put(gt / "rps_act_freq_mhz", str(1600 - 50 * stack))
            put(gt / "rps_RP0_freq_mhz", "1600")
            put(gt / "throttle_reason_pl1", str(stack))
            put(device / f"hwmon/hwmon{10 * number + stack}/name", f"i915_gt{stack}")
            put(device / f"hwmon/hwmon{10 * number + stack}/energy1_input", "500")
        put(device / f"hwmon/hwmon{number}/name", "i915")
        put(device / f"hwmon/hwmon{number}/energy1_input", "1000000")
        put(device / f"hwmon/hwmon{number}/temp1_input", "45500")
        put(device / f"hwmon/hwmon{number}/power1_max", "600000000")


class Monitor(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        tree(self.root)
        self.out = self.root / "t.csv"

    def run_monitor(self, *more):
        return subprocess.run([sys.executable, str(HERE / "i915_gpu_monitor.py"), "--sysfs-root", str(self.root),
                               "-o", str(self.out), "-w", "0.1", *more], capture_output=True, text=True, timeout=30)

    def test_only_i915_gpus_and_same_columns(self):
        gpus = m.discover(self.root)
        self.assertEqual([g.pci for g in gpus], ["0000:4b:00.0", "0000:5b:00.0"])
        self.assertEqual(gpus[0].columns(), gpus[1].columns())
        self.assertIn("gt1_throttle_reason_pl1", gpus[0].columns())
        self.assertIn("card_energy1_average_w", gpus[0].columns())

    def test_values_and_units(self):
        row = m.discover(self.root)[0].sample()
        self.assertEqual((row["gt0_rps_act_freq_mhz"], row["gt1_rps_act_freq_mhz"]), ("1600", "1550"))
        self.assertEqual(row["card_temperature1_c"], "45.500")
        self.assertEqual(row["card_energy1_average_w"], "")      # needs two samples

    def test_average_power(self):
        gpu = m.discover(self.root)[0]
        self.assertEqual(gpu.average_power("x", 10.0, "1000000"), "")
        self.assertEqual(gpu.average_power("x", 12.0, "601000000"), "300.000")
        self.assertEqual(gpu.average_power("x", 13.0, "5"), "")   # the counter went back
        self.assertEqual(gpu.average_power("x", 14.0, ""), "")    # not readable
        self.assertEqual(gpu.average_power("x", 15.0, "9"), "")

    def test_missing_file_is_an_empty_cell(self):
        gpu = m.discover(self.root)[0]
        gpu.files["card_temperature1_c"][0].unlink()
        self.assertEqual(gpu.sample()["card_temperature1_c"], "")

    def test_duration_csv_and_json(self):
        done = self.run_monitor("-W", "0.35")
        self.assertEqual(done.returncode, 0, done.stderr)
        with self.out.open() as handle:
            rows = list(csv.DictReader(handle))
        info = json.loads(Path(f"{self.out}.json").read_text())
        self.assertEqual(len(rows), 2 * info["samples"])
        self.assertGreaterEqual(info["samples"], 3)
        self.assertEqual(info["stopped_by"], "duration")
        self.assertEqual(rows[-1]["card_energy1_average_w"], "0.000")
        self.assertEqual(info["gpus"][0]["limits_start"]["card_power1_max"], "600000000")

    def test_stops_with_watched_process(self):
        with subprocess.Popen(["sleep", "0.5"]) as other:
            done = subprocess.Popen([sys.executable, str(HERE / "i915_gpu_monitor.py"), "--sysfs-root", str(self.root),
                                     "-o", str(self.out), "-w", "0.1", "-W", "20", "--watch-pid", str(other.pid)],
                                    stderr=subprocess.DEVNULL)
            other.wait()
            self.assertEqual(done.wait(15), 0)
        self.assertEqual(json.loads(Path(f"{self.out}.json").read_text())["stopped_by"], "watched process ended")

    def test_existing_output_is_kept(self):
        self.out.write_text("old\n")
        self.assertEqual(self.run_monitor("-W", "0.2").returncode, 2)
        self.assertEqual(self.out.read_text(), "old\n")
        self.assertEqual(self.run_monitor("-W", "0.2", "--overwrite").returncode, 0)

    def test_select(self):
        gpus = m.discover(self.root)
        self.assertEqual([g.index for g in m.select(gpus, ["0000:5b:00.0", "1"])], [1])
        with self.assertRaises(ValueError):
            m.select(gpus, ["7"])


if __name__ == "__main__":
    unittest.main()
