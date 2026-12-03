from __future__ import annotations

import csv
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

TOOLKIT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLKIT_DIR))

import nvsmi_query_monitor as monitor  # noqa: E402
import sweep_join  # noqa: E402

# A stand-in for nvidia-smi: one line per selected GPU, every -lms milliseconds
# until killed; without -lms it answers once (the start-up probe). Fields named
# in $STUB_REJECT make it fail like an unknown query field. It records its PID.
STUB_NVIDIA_SMI = r'''#!{python}
import os, sys, time
args = sys.argv[1:]
fields = next(a.split("=", 1)[1] for a in args if a.startswith("--query-gpu=")).split(",")
if set(fields) & set(filter(None, os.environ.get("STUB_REJECT", "").split(","))):
    print('Field is not a valid field to query.'); sys.exit(2)
interval = int(args[args.index("-lms") + 1]) if "-lms" in args else None
gpus = args[args.index("-i") + 1].split(",") if "-i" in args else ["0"]
if interval is not None and os.environ.get("STUB_PIDFILE"):
    open(os.environ["STUB_PIDFILE"], "w").write(str(os.getpid()))
values = {{
    "power.draw": "812.40", "power.draw.instant": "[N/A]", "enforced.power.limit": "1100.00",
    "clocks.sm": "1965", "clocks.mem": "3996", "temperature.gpu": "41.50",
    "temperature.memory": "[Not Supported]", "utilization.gpu": "100",
}}
n = 0
while True:
    stamp = time.strftime("%Y/%m/%d %H:%M:%S.") + "%03d" % (int(time.time() * 1000) % 1000)
    for gpu in gpus:
        reason = "0x0000000000000004" if n % 2 else "0x0000000000000000"
        row = {{"timestamp": stamp, "index": gpu, "clocks_event_reasons.active": reason}}
        print(", ".join(row.get(f, values.get(f, "0")) for f in fields))
    sys.stdout.flush()
    n += 1
    if interval is None:
        break
    time.sleep(interval / 1000)
'''


def write_stub(directory: Path) -> Path:
    path = directory / "nvidia-smi"
    path.write_text(STUB_NVIDIA_SMI.format(python=sys.executable), encoding="utf-8")
    path.chmod(0o755)
    return path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class ReasonTests(unittest.TestCase):
    def test_nvml_bit_values(self) -> None:
        self.assertEqual(dict(monitor.CLOCK_EVENT_REASONS), {
            0x1: "gpu_idle", 0x2: "applications_clocks_setting", 0x4: "sw_power_cap",
            0x8: "hw_slowdown", 0x10: "sync_boost", 0x20: "sw_thermal_slowdown",
            0x40: "hw_thermal_slowdown", 0x80: "hw_power_brake_slowdown",
            0x100: "display_clock_setting",
        })

    def test_hex_and_decimal_masks(self) -> None:
        self.assertEqual(monitor.parse_reason_mask("0x0000000000000004"), 4)
        self.assertEqual(monitor.parse_reason_mask(" 0x00000000000000A0 "), 0xA0)
        self.assertEqual(monitor.parse_reason_mask("5"), 5)
        self.assertIsNone(monitor.parse_reason_mask("[N/A]"))
        self.assertIsNone(monitor.parse_reason_mask("garbage"))

    def test_decode_including_unknown_bits(self) -> None:
        self.assertEqual(monitor.decode_reasons(0), [])
        self.assertEqual(monitor.decode_reasons(0x84), ["sw_power_cap", "hw_power_brake_slowdown"])
        self.assertEqual(monitor.decode_reasons(0x201), ["gpu_idle", "unknown_0x200"])
        self.assertEqual(monitor.format_reason_mask(0x44), "0x0000000000000044")


class LineParserTests(unittest.TestCase):
    FIELDS = [field for field, _, _ in monitor.QUERY_FIELDS]

    def test_full_line(self) -> None:
        line = ("2026/12/02 03:54:09.448, 7, 812.40, 790.12, 1100.00, 1965, 3996, "
                "41.50, 38, 100, 0x0000000000000004\n")
        row = monitor.parse_line(line, self.FIELDS, 1_700_000_000.25)
        assert row is not None
        self.assertEqual(row["host_epoch_s"], "1700000000.250000")
        self.assertEqual(row["gpu"], "7")
        self.assertEqual(row["power_w"], "812.40")
        self.assertEqual(row["power_instant_w"], "790.12")
        self.assertEqual(row["power_limit_w"], "1100.00")
        self.assertEqual(row["sm_clock_mhz"], "1965")
        self.assertEqual(row["mem_temp_c"], "38")
        self.assertEqual(row["clocks_event_reasons_hex"], "0x0000000000000004")
        self.assertEqual(row["clocks_event_reasons"], "sw_power_cap")
        self.assertEqual(row["reason_sw_power_cap"], "1")
        self.assertEqual(row["reason_gpu_idle"], "0")
        expected = monitor.nvsmi_epoch("2026/12/02 03:54:09.448")
        self.assertAlmostEqual(float(row["nvsmi_epoch_s"]), expected, places=3)
        self.assertEqual(list(row), list(monitor.CSV_FIELDS))

    def test_not_available_values_are_empty(self) -> None:
        line = ("2026/12/02 03:54:09.448, 0, 140.19, [N/A], 1100.00, 120, 3996, "
                "33.16, [Not Supported], 0, [N/A]\n")
        row = monitor.parse_line(line, self.FIELDS, 1.0)
        assert row is not None
        self.assertEqual(row["power_instant_w"], "")
        self.assertEqual(row["mem_temp_c"], "")
        self.assertEqual(row["clocks_event_reasons_hex"], "")
        self.assertEqual(row["reason_gpu_idle"], "")

    def test_dropped_optional_fields(self) -> None:
        fields = [f for f in self.FIELDS if f not in ("power.draw.instant", "temperature.memory")]
        line = "2026/12/02 03:54:09.448, 0, 140.19, 1100.00, 120, 3996, 33.16, 0, 0x1\n"
        row = monitor.parse_line(line, fields, 1.0)
        assert row is not None
        self.assertEqual(row["power_instant_w"], "")
        self.assertEqual(row["reason_gpu_idle"], "1")

    def test_malformed_lines_are_rejected(self) -> None:
        self.assertIsNone(monitor.parse_line("No devices were found\n", self.FIELDS, 1.0))
        bad_index = "t, x, 1, 1, 1, 1, 1, 1, 1, 1, 0x0\n"
        self.assertIsNone(monitor.parse_line(bad_index, self.FIELDS, 1.0))

    def test_command(self) -> None:
        command = monitor.build_command("nvidia-smi", ["timestamp", "index"], 100, [7])
        self.assertEqual(command, [
            "nvidia-smi", "--query-gpu=timestamp,index", "--format=csv,noheader,nounits",
            "-lms", "100", "-i", "7",
        ])


class PercentileTests(unittest.TestCase):
    def test_linear_interpolation(self) -> None:
        values = [4.0, 1.0, 3.0, 2.0]
        self.assertAlmostEqual(sweep_join.percentile(values, 0.5), 2.5)
        self.assertAlmostEqual(sweep_join.percentile(values, 0.1), 1.3)
        self.assertAlmostEqual(sweep_join.percentile(values, 0.9), 3.7)
        self.assertEqual(sweep_join.percentile(values, 0.0), 1.0)
        self.assertEqual(sweep_join.percentile(values, 1.0), 4.0)
        self.assertEqual(sweep_join.percentile([5.0], 0.9), 5.0)
        with self.assertRaises(ValueError):
            sweep_join.percentile([], 0.5)


def monitor_rows(start: float, count: int, step: float, gpu: str = "7") -> list[dict[str, str]]:
    rows = []
    for i in range(count):
        row = {name: "" for name in monitor.CSV_FIELDS}
        row.update({
            "host_epoch_s": f"{start + i * step:.6f}", "gpu": gpu,
            "power_w": str(100 + i), "power_instant_w": str(200 + i) if i % 2 else "",
            "power_limit_w": "1000.00", "sm_clock_mhz": str(1900 + i), "mem_clock_mhz": "3996",
            "gpu_temp_c": str(40 + i * 0.5), "mem_temp_c": "",
            "clocks_event_reasons_hex": "0x0000000000000004" if i == 25 else "0x0000000000000000",
        })
        rows.append(row)
    return rows


class SweepJoinTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def write_monitor(self, rows: list[dict[str, str]]) -> Path:
        path = self.dir / "mon.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=monitor.CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            handle.write("1000.9,")  # truncated final line from a killed monitor
        return path

    def run_join(self, points: list[object], rows: list[dict[str, str]], **options: object) -> list[dict[str, str]]:
        points_path = self.dir / "points.jsonl"
        points_path.write_text(
            "\n".join(p if isinstance(p, str) else json.dumps(p) for p in points) + "\n",
            encoding="utf-8",
        )
        samples = sweep_join.read_samples(self.write_monitor(rows), options.get("gpu"), "host_epoch_s")  # type: ignore[arg-type]
        output = io.StringIO()
        sweep_join.join(
            sweep_join.read_points([points_path]), samples,
            float(options.get("trim_s", 2.0)), int(options.get("min_samples", 20)), output,  # type: ignore[arg-type]
        )
        return list(csv.DictReader(io.StringIO(output.getvalue())))

    def test_window_trim_stats_and_efficiency(self) -> None:
        # Samples every 0.1 s from t=1000.0; the window [1002.0, 1006.0] holds i = 20..60.
        point = {"point_id": "dfma-148", "family": "vector", "test": "dfma", "active_sms": 148,
                 "tflops": 60.0, "t_start_epoch": 1000.0, "t_end_epoch": 1006.0,
                 "zeta": "x", "alpha": 1, "nested": {"a": 1}}
        out = self.run_join([point], monitor_rows(1000.0, 100, 0.1))[0]
        self.assertEqual(out["samples_used"], "41")
        self.assertEqual(out["low_samples"], "0")
        self.assertEqual(out["power_w_median"], "140")
        self.assertEqual(out["power_w_p10"], "124")
        self.assertEqual(out["power_w_p90"], "156")
        self.assertEqual(out["power_instant_w_median"], "240")  # odd i only: 21..59
        self.assertEqual(out["sm_clock_mhz_median"], "1940")
        self.assertEqual(out["power_limit_w_median"], "1000")
        self.assertEqual(out["gpu_temp_c_max"], "70")
        self.assertEqual(out["mem_temp_c_max"], "")
        self.assertEqual(out["clocks_event_reasons"], "sw_power_cap")
        self.assertEqual(out["clocks_event_reasons_hex"], "0x0000000000000004")
        self.assertEqual(out["sw_power_cap_frac"], f"{1 / 41:.6g}")
        self.assertEqual(out["tflops_per_w"], f"{60 / 140:.6g}")
        self.assertEqual(out["gops_per_w"], "")
        self.assertEqual(float(out["window_start_epoch"]), 1002.0)

    def test_column_order_and_junk_lines(self) -> None:
        good = {"point_id": "a", "t_start_epoch": 1000.0, "t_end_epoch": 1001.0,
                "zeta": 1, "alpha": "x", "test": "ex2", "power_w_median": 5}
        rows = self.run_join(
            ["not json", json.dumps({"event": "start"}), {"point_id": "b", "t_start_epoch": 1}, good],
            monitor_rows(1000.0, 10, 0.1),
        )
        self.assertEqual(len(rows), 1)
        header = list(rows[0])
        self.assertEqual(header[:5], ["point_id", "test", "t_start_epoch", "t_end_epoch", "alpha"])
        self.assertIn("point_power_w_median", header)
        self.assertEqual(header[-len(sweep_join.TELEMETRY_COLUMNS):], list(sweep_join.TELEMETRY_COLUMNS))

    def test_zero_samples_and_low_samples(self) -> None:
        points = [
            {"point_id": "empty", "t_start_epoch": 5000.0, "t_end_epoch": 5010.0, "tflops": 1.0},
            {"point_id": "short", "t_start_epoch": 1000.0, "t_end_epoch": 1003.0, "gops": 50.0},
            {"point_id": "all-trimmed", "t_start_epoch": 1000.0, "t_end_epoch": 1001.5},
        ]
        empty, short, trimmed = self.run_join(points, monitor_rows(1000.0, 100, 0.1))
        self.assertEqual((empty["samples_used"], empty["low_samples"]), ("0", "1"))
        self.assertEqual(empty["power_w_median"], "")
        self.assertEqual(empty["tflops_per_w"], "")
        self.assertEqual(empty["clocks_event_reasons"], "")
        self.assertEqual((short["samples_used"], short["low_samples"]), ("11", "1"))
        self.assertEqual(short["gops_per_w"], f"{50 / 125:.6g}")
        self.assertEqual(trimmed["samples_used"], "0")

    def test_min_samples_and_trim_options(self) -> None:
        point = {"point_id": "p", "t_start_epoch": 1000.0, "t_end_epoch": 1003.0}
        out = self.run_join([point], monitor_rows(1000.0, 100, 0.1), trim_s=0.0, min_samples=31)[0]
        self.assertEqual((out["samples_used"], out["low_samples"]), ("31", "0"))

    def test_gpu_filter(self) -> None:
        rows = monitor_rows(1000.0, 50, 0.1, "6") + monitor_rows(1000.0, 50, 0.1, "7")
        for row in rows[:50]:
            row["power_w"] = "999"
        point = {"point_id": "p", "t_start_epoch": 1000.0, "t_end_epoch": 1004.0}
        with self.assertRaises(ValueError):
            self.run_join([point], rows)
        out = self.run_join([point], rows, gpu=7)[0]
        self.assertEqual(out["samples_used"], "21")
        self.assertEqual(out["power_w_median"], "130")


class MonitorEndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        write_stub(self.dir)
        self.env = dict(os.environ, PATH=f"{self.dir}{os.pathsep}{os.environ.get('PATH', '')}",
                        STUB_PIDFILE=str(self.dir / "stub.pid"))
        self.output = self.dir / "out" / "mon.csv"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def start(self, *extra: str, env: dict[str, str] | None = None) -> subprocess.Popen[str]:
        command = [sys.executable, str(TOOLKIT_DIR / "nvsmi_query_monitor.py"),
                   "-g", "7", "--interval-ms", "100", "-o", str(self.output), "--overwrite", *extra]
        return subprocess.Popen(command, env=env or self.env, stderr=subprocess.PIPE, text=True)

    def wait_rows(self, count: int, timeout: float = 2.5) -> list[dict[str, str]]:
        deadline = time.monotonic() + timeout
        rows: list[dict[str, str]] = []
        while time.monotonic() < deadline:
            if self.output.exists():
                rows = read_csv(self.output)
                if len(rows) >= count:
                    return rows
            time.sleep(0.05)
        self.fail(f"only {len(rows)} rows appeared")

    def stub_alive(self) -> bool:
        pid = int((self.dir / "stub.pid").read_text())
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True

    def wait_stub_gone(self) -> None:
        deadline = time.monotonic() + 2
        while self.stub_alive() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(self.stub_alive(), "stub nvidia-smi left running")

    def test_sigterm_writes_flushed_rows(self) -> None:
        process = self.start()
        try:
            live = self.wait_rows(3)  # rows are visible while the monitor runs
            process.send_signal(signal.SIGTERM)
            _, stderr = process.communicate(timeout=3)
        finally:
            if process.poll() is None:
                process.kill()
        self.assertEqual(process.returncode, 128 + signal.SIGTERM, stderr)
        with self.output.open(encoding="utf-8") as handle:
            self.assertEqual(handle.readline().strip().split(","), list(monitor.CSV_FIELDS))
        rows = read_csv(self.output)
        self.assertGreaterEqual(len(rows), len(live))
        self.assertTrue(all(row["gpu"] == "7" for row in rows))
        self.assertEqual(rows[0]["power_w"], "812.40")
        self.assertEqual(rows[0]["power_instant_w"], "")
        self.assertEqual(rows[0]["mem_temp_c"], "")
        self.assertEqual({row["clocks_event_reasons_hex"] for row in rows[:2]},
                         {"0x0000000000000000", "0x0000000000000004"})
        times = [float(row["host_epoch_s"]) for row in rows]
        self.assertEqual(times, sorted(times))
        self.assertAlmostEqual(times[0], time.time(), delta=10)
        self.wait_stub_gone()

    def test_rejected_optional_field_is_dropped(self) -> None:
        env = dict(self.env, STUB_REJECT="temperature.memory")
        process = self.start("-W", "1", env=env)
        _, stderr = process.communicate(timeout=4)
        self.assertEqual(process.returncode, 0, stderr)
        self.assertIn("temperature.memory", stderr)
        rows = read_csv(self.output)
        self.assertGreaterEqual(len(rows), 3)
        self.assertEqual(rows[0]["mem_temp_c"], "")
        self.assertEqual(rows[0]["sm_clock_mhz"], "1965")

    def test_killed_monitor_takes_nvidia_smi_down(self) -> None:
        process = self.start()
        try:
            self.wait_rows(1)
            process.kill()
            process.wait(timeout=3)
        finally:
            if process.poll() is None:
                process.kill()
            process.stderr.close()  # type: ignore[union-attr]
        self.wait_stub_gone()

    def test_existing_output_is_protected_and_dry_run(self) -> None:
        self.output.parent.mkdir(parents=True)
        self.output.write_text("keep\n", encoding="utf-8")
        command = [sys.executable, str(TOOLKIT_DIR / "nvsmi_query_monitor.py"), "-g", "7",
                   "-o", str(self.output), "-W", "1"]
        result = subprocess.run(command, env=self.env, capture_output=True, text=True, timeout=5)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "keep\n")
        result = subprocess.run(
            [sys.executable, str(TOOLKIT_DIR / "nvsmi_query_monitor.py"), "-g", "7",
             "--nvidia-smi", "/nonexistent/nvidia-smi", "--dry-run"],
            capture_output=True, text=True, timeout=5,
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("-lms 100 -i 7", result.stderr)


if __name__ == "__main__":
    unittest.main()
