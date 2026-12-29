from __future__ import annotations

import csv
import os
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

TOOLKIT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLKIT_DIR))

import b70_common as common  # noqa: E402
import b70_gpu_monitor as monitor  # noqa: E402
import b70_sources as sources  # noqa: E402

MONITOR = str(TOOLKIT_DIR / "b70_gpu_monitor.py")
REASONS = ("pl1", "pl2", "pl4", "prochot", "ratl", "thermal", "vr_tdc", "vr_thermalert")


class FakeSysfs:
    """The files of an xe card with an on-board PCIe switch, with values as read on an idle B70."""

    def __init__(self, root: Path):
        self.root = root
        (root / "class/drm").mkdir(parents=True)
        (root / "bus/pci/drivers/xe").mkdir(parents=True)
        (root / "bus/pci/drivers/i915").mkdir(parents=True)

    def write(self, path: Path, value: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{value}\n")

    def add_card(self, name: str, bus: int, driver: str = "xe", bdf: str | None = None) -> Path:
        port = self.root / f"devices/pci0000:{bus:02x}/0000:{bus:02x}:01.0"
        upstream = port / f"0000:{bus + 1:02x}:00.0"
        downstream = upstream / f"0000:{bus + 2:02x}:01.0"
        gpu = downstream / (bdf or f"0000:{bus + 3:02x}:00.0")
        for device, pci_class, speed, width in ((port, "0x060400", "32.0", 16), (upstream, "0x060400", "32.0", 16),
                                                (downstream, "0x060400", "2.5", 1), (gpu, "0x030000", "2.5", 1)):
            for file, value in (("vendor", "0x8086"), ("class", pci_class),
                                ("current_link_speed", f"{speed} GT/s PCIe"), ("current_link_width", width)):
                self.write(device / file, value)
        self.write(gpu / "power/runtime_status", "active")
        hwmon = gpu / "hwmon/hwmon4"
        for file, value in {"name": "xe", "energy1_input": 1_000_000_000, "energy1_label": "card",
                            "energy2_input": 500_000_000, "energy2_label": "pkg", "fan1_input": 940,
                            "power1_cap": 230_000_000, "power1_label": "card", "temp2_input": 39_000,
                            "temp2_label": "pkg", "temp3_input": 44_000, "temp3_label": "vram"}.items():
            self.write(hwmon / file, value)
        for gt, top in (("gt0", 2800), ("gt1", 1500)):
            base = gpu / "tile0" / gt
            for file, value in {"act_freq": top, "cur_freq": top, "min_freq": 400, "max_freq": top,
                                "throttle/status": 0, **{f"throttle/reason_{r}": 0 for r in REASONS}}.items():
                self.write(base / "freq0" / file, value)
            self.write(base / "gtidle/idle_residency_ms", 1000)
        os.symlink(self.root / "bus/pci/drivers" / driver, gpu / "driver")
        (self.root / "class/drm" / name).mkdir()
        os.symlink(gpu, self.root / "class/drm" / name / "device")
        (self.root / "class/drm" / f"{name}-DP-1").mkdir()
        return gpu


class Base(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.dir = Path(temporary.name)
        self.sysfs = FakeSysfs(self.dir / "sys")
        self.gpu = self.sysfs.add_card("card1", 0x15)
        self.hwmon = self.gpu / "hwmon/hwmon4"
        self.gt0 = self.gpu / "tile0/gt0"

    def cards(self) -> list[common.Card]:
        return common.discover_cards(self.sysfs.root)

    def sampler(self, interval: float = 0.02, slow: float = 1e-6) -> monitor.CardSampler:
        return monitor.CardSampler(self.cards()[0], interval, slow, [])

    def sample(self, sampler: monitor.CardSampler, number: int = 0, pause: float = 0.02) -> dict:
        time.sleep(pause)
        return sampler.sample(number, 0)


class DiscoveryTests(Base):
    def test_index_follows_the_pci_address_not_the_drm_number(self) -> None:
        self.sysfs.add_card("card0", 0xAB)
        self.assertEqual([(c.index, c.bdf, c.drm_card) for c in self.cards()],
                         [(0, "0000:18:00.0", "card1"), (1, "0000:ae:00.0", "card0")])

    def test_other_drivers_and_integrated_graphics_are_left_out(self) -> None:
        self.sysfs.add_card("card2", 0x40, driver="i915")
        self.sysfs.add_card("card3", 0x50, bdf="0000:00:02.0")
        self.assertEqual([c.bdf for c in self.cards()], ["0000:18:00.0"])

    def test_selection(self) -> None:
        self.sysfs.add_card("card0", 0xAB)
        cards = self.cards()
        for wanted, expected in ((["1"], [1]), (["0000:AE:00.0,0"], [1, 0]), (["18:00.0", "0"], [0]), (None, [0, 1])):
            self.assertEqual([c.index for c in common.select_cards(cards, wanted)], expected)
        with self.assertRaises(ValueError):
            common.select_cards(cards, ["7"])

    def test_link_is_read_at_the_upstream_port_of_the_board(self) -> None:
        row = self.sample(self.sampler())
        self.assertEqual((row["pcie_link_gt_s"], row["pcie_link_width"]), (32.0, 16))

    def test_link_without_an_on_board_switch_is_the_gpus_own(self) -> None:
        self.sysfs.write(self.gpu.parent.parent / "vendor", "0x1000")
        self.assertEqual(self.cards()[0].link_path, str(self.gpu.resolve()))


class SampleTests(Base):
    def test_power_is_energy_over_measured_time(self) -> None:
        sampler = self.sampler()
        first = self.sample(sampler)
        self.assertNotIn("power_w", first)
        self.sysfs.write(self.hwmon / "energy1_input", 1_005_000_000)
        self.sysfs.write(self.hwmon / "energy2_input", 503_000_000)
        row = self.sample(sampler, pause=0.05)
        elapsed = float(row["timestamp_monotonic"]) - float(first["timestamp_monotonic"])
        self.assertGreater(elapsed, 0.05)
        self.assertAlmostEqual(float(row["power_w"]) * elapsed, 5.0, places=2)
        self.assertAlmostEqual(float(row["package_power_w"]) * elapsed, 3.0, places=2)
        summary = sampler.summary(0, None)
        self.assertEqual((summary["energy_j"], summary["package_energy_j"]), (5.0, 3.0))

    def test_wrap_leaves_power_empty_and_the_next_sample_recovers(self) -> None:
        sampler = self.sampler()
        self.sample(sampler)
        self.sysfs.write(self.hwmon / "energy1_input", 1000)
        self.assertNotIn("power_w", self.sample(sampler))
        self.sysfs.write(self.hwmon / "energy1_input", 2_001_000)
        self.assertIn("power_w", self.sample(sampler))
        self.assertEqual(sampler.summary(0, None)["energy_j"], 2.0)

    def test_unchanged_counter_gives_no_power_and_loses_no_energy(self) -> None:
        sampler = self.sampler()
        first = self.sample(sampler)
        self.assertNotIn("power_w", self.sample(sampler))
        self.sysfs.write(self.hwmon / "energy1_input", 1_004_000_000)
        row = self.sample(sampler)
        elapsed = float(row["timestamp_monotonic"]) - float(first["timestamp_monotonic"])
        self.assertAlmostEqual(float(row["power_w"]) * elapsed, 4.0, places=2)

    def test_short_last_interval_counts_energy_but_gives_no_power(self) -> None:
        sampler = self.sampler(interval=10)
        self.sample(sampler)
        self.sysfs.write(self.hwmon / "energy1_input", 1_004_000_000)
        self.assertNotIn("power_w", self.sample(sampler))
        summary = sampler.summary(0, None)
        self.assertEqual(summary["energy_j"], 4.0)
        self.assertNotIn("power_max_w", summary)

    def test_missing_files_are_empty_not_zero_and_not_old(self) -> None:
        sampler = self.sampler()
        self.assertEqual(self.sample(sampler)["gpu_temperature_c"], 39.0)
        for path in (self.hwmon / "temp2_input", self.hwmon / "energy1_input", self.gt0 / "freq0/act_freq",
                     self.gt0 / "freq0/throttle/status", self.gt0 / "gtidle/idle_residency_ms"):
            path.unlink()
        self.sysfs.write(self.hwmon / "energy2_input", 501_000_000)
        row = self.sample(sampler)
        for column in ("gpu_temperature_c", "energy_card_uj", "power_w", "gt0_act_mhz", "gt0_req_mhz",
                       "gt0_throttled", "gt0_throttle_reasons", "gt0_idle_pct"):
            self.assertIsNone(row.get(column), column)
        self.assertIn("package_power_w", row)
        self.assertEqual(row["gt1_act_mhz"], 1500)

    def test_power_does_not_span_a_gap(self) -> None:
        sampler = self.sampler()
        self.sample(sampler)
        (self.hwmon / "energy1_input").unlink()
        self.sample(sampler)
        self.sysfs.write(self.hwmon / "energy1_input", 1_009_000_000)
        self.assertNotIn("power_w", self.sample(sampler))

    def test_requested_frequency_is_not_read_while_the_gt_sleeps(self) -> None:
        self.sysfs.write(self.gt0 / "freq0/act_freq", 0)
        row = self.sample(self.sampler())
        self.assertEqual(row["gt0_act_mhz"], 0)
        self.assertNotIn("gt0_req_mhz", row)
        self.assertEqual(row["gt1_req_mhz"], 1500)

    def test_throttle_names(self) -> None:
        sampler = self.sampler()
        self.assertNotIn("gt0_throttle_reasons", self.sample(sampler))
        for file in ("status", "reason_pl2", "reason_thermal"):
            self.sysfs.write(self.gt0 / "freq0/throttle" / file, 1)
        row = self.sample(sampler)
        self.assertEqual((row["gt0_throttled"], row["gt0_throttle_reasons"]), (1, "pl2 thermal"))
        summary = sampler.summary(0, None)
        self.assertEqual(summary["throttled_pct"], 50.0)
        self.assertEqual(summary["throttle_reasons"], "pl2:50.00% thermal:50.00%")

    def test_idle_share_uses_measured_time(self) -> None:
        sampler = self.sampler()
        self.sample(sampler)
        self.sysfs.write(self.gt0 / "gtidle/idle_residency_ms", 1025)
        share = float(self.sample(sampler, pause=0.05)["gt0_idle_pct"])
        self.assertTrue(20 < share <= 50, share)

    def test_fan_is_empty_in_the_first_row_and_between_slow_reads(self) -> None:
        sampler = self.sampler(slow=0.1)
        rows = [self.sample(sampler), self.sample(sampler), self.sample(sampler, pause=0.1)]
        self.assertEqual([row.get("fan_rpm") for row in rows], [None, None, 940])

    def test_new_hwmon_number_is_found_again(self) -> None:
        sampler = self.sampler()
        self.sample(sampler)
        self.hwmon.rename(self.hwmon.with_name("hwmon9"))
        self.sample(sampler)
        self.assertEqual(self.sample(sampler)["energy_card_uj"], 1_000_000_000)


class SourceTests(unittest.TestCase):
    def test_vram_regions(self) -> None:
        def region(kind: int, total: int, used: int) -> bytes:
            return struct.pack("=HHIQQQQ48x", kind, 0, 4096, total, used, total, used)
        self.assertEqual(sources.parse_mem_regions(struct.pack("=II", 2, 0) + region(0, 9, 5) + region(1, 100, 7)),
                         (7, 100))
        self.assertEqual(sources.parse_mem_regions(struct.pack("=II", 1, 0) + region(1, 100, 0)), (None, 100))

    def test_counter_rates(self) -> None:
        names = ("a", "b")
        self.assertEqual(sources.counter_rates(None, (1, 1, 1), names), {})
        self.assertEqual(sources.counter_rates((0, 0, 0), (2_000_000_000, 10**9, 1_000_000), names),
                         {"a": "2.000000", "b": "1.000000"})
        self.assertEqual(sources.counter_rates((5, 0, 0), (1, 10**9, 1_000_000), names), {"b": "1.000000"})

    def test_engine_share_from_the_pmu_counters(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            base = Path(root) / "bus/event_source/devices/xe_0000_18_00.0"
            base.mkdir(parents=True)
            (base / "type").write_text("17\n")
            files, configs = [], []

            def opener(_type: int, config: int, _cpu: int) -> int:
                path = Path(root) / f"counter{len(files)}"
                path.write_bytes(struct.pack("=QQ", 100, 150 if config & 0xFFF == 2 else 300))
                files.append(path)
                configs.append(config)
                return os.open(path, os.O_RDONLY)

            pmu = sources.EnginePmu(root, "0000:18:00.0", opener)
            self.assertEqual(configs[:2], [0x400002, 0x400003])
            self.assertEqual(pmu.read(), {})
            self.assertEqual(pmu.read()["engine_ccs_pct"], "25.00")
            pmu.close()

    def test_failing_source_is_dropped_and_reported_once(self) -> None:
        class Broken:
            def read(self) -> dict:
                raise OSError("gone")
        with tempfile.TemporaryDirectory() as root:
            fake = FakeSysfs(Path(root) / "sys")
            fake.add_card("card0", 0x15)
            sampler = monitor.CardSampler(common.discover_cards(fake.root)[0], 0.1, 1, [Broken()])
            with mock.patch.object(monitor, "note") as note:
                rows = [sampler.sample(i, 0) for i in range(3)]
        self.assertEqual(note.call_count, 1)
        self.assertEqual(rows[2]["gpu_temperature_c"], 39.0)


class CommandLineTests(Base):
    def command(self, *arguments: str) -> list[str]:
        return [sys.executable, MONITOR, "--sysfs-root", str(self.sysfs.root), "-w", "0.02",
                "-o", str(self.dir / "out.csv"), *arguments]

    def run_monitor(self, *arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run(self.command(*arguments), capture_output=True, text=True, timeout=30)

    def rows(self, name: str = "out.csv") -> list[dict[str, str]]:
        with (self.dir / name).open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertTrue(all(None not in row and None not in row.values() for row in rows))
        return rows

    def wait_for_rows(self, process: subprocess.Popen, count: int) -> None:
        end = time.monotonic() + 20
        while time.monotonic() < end and process.poll() is None:
            path = self.dir / "out.csv"
            if path.exists() and path.read_text().count("\n") > count:
                return
            time.sleep(0.01)
        self.fail("the monitor wrote no rows")

    def test_duration_and_deadlines(self) -> None:
        self.sysfs.add_card("card0", 0xAB)
        result = self.run_monitor("-W", "0.5")
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [row for row in self.rows() if row["gpu"] == "0"]
        self.assertEqual(len(rows) - 1 + int(rows[-1]["missed_deadlines"]), 25)
        span = float(rows[-1]["timestamp_monotonic"]) - float(rows[0]["timestamp_monotonic"])
        self.assertTrue(0.5 <= span < 0.6, span)
        self.assertEqual([row["bdf"] for row in self.rows("out_summary.csv")], ["0000:18:00.0", "0000:ae:00.0"])

    def test_signals_end_the_run_with_complete_files(self) -> None:
        for number in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(number):
                (self.dir / "out.csv").unlink(missing_ok=True)
                process = subprocess.Popen(self.command("--overwrite"), stderr=subprocess.DEVNULL)
                self.wait_for_rows(process, 5)      # also shows that rows are flushed during the run
                process.send_signal(number)
                self.assertEqual(process.wait(timeout=10), 0)
                self.assertEqual(int(self.rows("out_summary.csv")[0]["samples"]), len(self.rows()))

    def test_command_exit_code_and_summary(self) -> None:
        result = self.run_monitor("--", "sh", "-c", "sleep 0.3; exit 7")
        self.assertEqual(result.returncode, 7, result.stderr)
        summary = self.rows("out_summary.csv")[0]
        self.assertEqual(summary["command_exit_code"], "7")
        self.assertTrue(0.3 <= float(summary["seconds"]) < 1.0, summary["seconds"])

    def test_command_killed_by_a_signal_and_command_not_found(self) -> None:
        self.assertEqual(self.run_monitor("--", "sh", "-c", "kill -9 $$").returncode, 137)
        self.assertEqual(self.run_monitor("--overwrite", "--", "no-such-command-b70").returncode, 127)

    def test_signal_is_forwarded_and_the_monitor_waits_for_the_command(self) -> None:
        script = "trap 'sleep 0.2; exit 5' INT; echo $$ > '%s'; while :; do sleep 0.02; done" % (self.dir / "pid")
        process = subprocess.Popen(self.command("--", "bash", "-c", script), stderr=subprocess.DEVNULL)
        self.wait_for_rows(process, 5)
        time.sleep(0.2)
        process.send_signal(signal.SIGINT)
        self.assertEqual(process.wait(timeout=10), 5)
        with self.assertRaises(ProcessLookupError):
            os.kill(int((self.dir / "pid").read_text()), 0)
        self.assertEqual(self.rows("out_summary.csv")[0]["command_exit_code"], "5")

    def test_processes_left_by_the_command_are_ended(self) -> None:
        result = self.run_monitor("--", "sh", "-c", "sleep 60 >/dev/null 2>&1 & echo $!")
        self.assertEqual(result.returncode, 0, result.stderr)
        time.sleep(0.1)
        stat = Path(f"/proc/{int(result.stdout)}/stat")
        self.assertTrue(not stat.exists() or stat.read_text().split()[2] == "Z")

    def test_killed_monitor_ends_the_command(self) -> None:
        process = subprocess.Popen(self.command("--", "sh", "-c", f"echo $$ > '{self.dir}/pid'; exec sleep 60"),
                                   stderr=subprocess.DEVNULL)
        self.wait_for_rows(process, 5)
        time.sleep(0.2)
        process.kill()
        process.wait()
        time.sleep(0.3)
        stat = Path(f"/proc/{int((self.dir / 'pid').read_text())}/stat")
        self.assertTrue(not stat.exists() or stat.read_text().split()[2] == "Z")

    def test_command_runs_without_a_card_and_without_a_writable_output(self) -> None:
        empty = self.dir / "empty"
        empty.mkdir()
        result = subprocess.run([sys.executable, MONITOR, "--sysfs-root", str(empty), "-o", str(self.dir / "x.csv"),
                                 "--", "sh", "-c", "exit 3"], capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 3)
        if os.path.exists("/dev/full"):
            result = subprocess.run([*self.command("--summary-output", str(self.dir / "s.csv"))[:6], "-o", "/dev/full",
                                     "--append", "--summary-output", str(self.dir / "s.csv"),
                                     "--", "sh", "-c", "sleep 0.1; exit 4"], capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 4, result.stderr)

    def test_existing_output_is_kept(self) -> None:
        (self.dir / "out.csv").write_text("keep\n")
        self.assertEqual(self.run_monitor("--", "touch", str(self.dir / "ran")).returncode, 2)
        self.assertEqual((self.dir / "out.csv").read_text(), "keep\n")
        self.assertFalse((self.dir / "ran").exists())

    def test_closed_standard_output_does_not_stop_the_file(self) -> None:
        process = subprocess.Popen(self.command("--both", "-W", "0.5"), stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL)
        process.stdout.close()
        process.wait(timeout=20)
        self.assertGreater(len(self.rows()), 10)


if __name__ == "__main__":
    unittest.main()
