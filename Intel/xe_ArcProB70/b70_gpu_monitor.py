#!/usr/bin/env python3
# (C) 2026 Bagus Hanindhito, Dell Technologies Inc.
"""Power, temperature, clock, throttle, idle and VRAM telemetry of Intel Arc Pro B70 cards (Linux xe driver), as CSV.

Runs for --duration seconds, until SIGINT/SIGTERM, or around a command (``-- command args``). Needs no root and
starts no work on the GPU. One CSV row per card and sample, and one summary row per card at the end.
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import select
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b70_common import (Card, CsvSink, discover_cards, note, open_text_file, positive_float,  # noqa: E402
                        read_int, read_text, select_cards, utc_timestamp)
from b70_sources import (ENGINES, EnginePmu, Sysman, SysmanMemory, SysmanPcie, SysmanRefused,  # noqa: E402
                         VramQuery)

GTS = ("gt0", "gt1")
CSV_FIELDS = [
    "timestamp_epoch", "timestamp_utc", "timestamp_monotonic", "interval_seconds", "sample", "missed_deadlines",
    "gpu", "bdf", "drm_card", "runtime_status",
    "power_w", "package_power_w", "power_limit_w", "energy_card_uj", "energy_package_uj",
    "gpu_temperature_c", "memory_temperature_c", "fan_rpm",
    *(f"{gt}_{name}" for gt in GTS for name in (
        "act_mhz", "req_mhz", "throttled", "throttle_reasons", "idle_pct", "idle_residency_ms")),
    "vram_used_mib", "vram_total_mib", "pcie_link_gt_s", "pcie_link_width",
    *ENGINES, "memory_read_gb_s", "memory_write_gb_s", "pcie_rx_gb_s", "pcie_tx_gb_s", "read_ms",
]
SUMMARY_FIELDS = [
    "gpu", "bdf", "start_utc", "end_utc", "seconds", "samples", "missed_deadlines",
    "energy_j", "package_energy_j", "power_mean_w", "power_max_w", "package_power_mean_w", "package_power_max_w",
    "gpu_temperature_mean_c", "gpu_temperature_max_c", "memory_temperature_mean_c", "memory_temperature_max_c",
    "gt0_act_mean_mhz", "gt0_act_mean_awake_mhz", "gt0_idle_pct", "throttled_pct", "throttle_reasons",
    "vram_used_max_mib", "gt0_min_mhz", "gt0_max_mhz", "gt1_min_mhz", "gt1_max_mhz", "power_limit_w",
    "command_exit_code",
]
POWER = (("power_w", "energy_card_uj"), ("package_power_w", "energy_package_uj"))


class Mean:
    def __init__(self) -> None:
        self.total, self.count, self.high = 0.0, 0, -math.inf

    def add(self, value: float | None) -> None:
        if value is not None:
            self.total, self.count, self.high = self.total + value, self.count + 1, max(self.high, value)

    def mean(self, digits: int = 3) -> float | None:
        return round(self.total / self.count, digits) if self.count else None

    def max(self) -> float | None:
        return self.high if self.count else None


class CardSampler:
    """Reads one card and keeps what the next sample and the summary need."""

    def __init__(self, card: Card, interval: float, slow_interval: float, extras: list):
        self.card, self.interval, self.slow_interval, self.extras = card, interval, slow_interval, extras
        self.slow_due = -math.inf
        self.samples = 0
        self.first: tuple[float, float] | None = None       # epoch, monotonic
        self.last: tuple[float, float] | None = None
        self.counters: dict[str, tuple[float, int]] = {}    # column -> monotonic, value
        self.energy = {column: [0.0, 0.0] for column, _ in POWER}       # joules, seconds covered
        self.idle = [0.0, 0.0]                              # gt0: idle ms, elapsed ms
        self.means = {name: Mean() for name in (
            "power_w", "package_power_w", "gpu_temperature_c", "memory_temperature_c", "gt0_act_mhz",
            "gt0_awake_mhz", "vram_used_mib")}
        self.throttle_known = self.throttled = 0
        self.reasons: Counter[str] = Counter()
        self.reason_files = {}
        self.limits = {}
        for gt in GTS:
            base = f"{card.path}/tile0/{gt}"
            try:
                names = sorted(n for n in os.listdir(f"{base}/freq0/throttle") if n.startswith("reason_"))
            except OSError:
                names = []
            self.reason_files[gt] = [(n[len("reason_"):], f"{base}/freq0/throttle/{n}") for n in names]
            # These two reads are answered by the GPU's power firmware and are slow: once, before the run.
            for limit in ("min", "max"):
                self.limits[f"{gt}_{limit}_mhz"] = read_int(f"{base}/freq0/{limit}_freq")
        self.power_limit = None
        read_int(card.files.get("energy_card_uj"))          # wakes a suspended card before the first timed read

    def _delta(self, name: str, now: float, value: int | None) -> tuple[int, float] | None:
        """(increase, seconds) since the last good reading. None on the first reading and on a wrap or reset."""

        if value is None:
            self.counters.pop(name, None)                   # a gap: start again at the next good reading
            return None
        before = self.counters.get(name)
        if before is not None and value == before[1]:       # not updated yet: keep the older starting point
            return None
        self.counters[name] = (now, value)
        if before is None or value < before[1] or now <= before[0]:
            return None
        return value - before[1], now - before[0]

    def sample(self, number: int, missed: int) -> dict[str, object]:
        card, files = self.card, self.card.files
        begin = time.monotonic()
        row: dict[str, object] = {"gpu": card.index, "bdf": card.bdf, "drm_card": card.drm_card, "sample": number,
                                  "missed_deadlines": missed}
        # Read first: every read below resumes a suspended card.
        row["runtime_status"] = read_text(f"{card.path}/power/runtime_status")

        t0 = time.monotonic()
        for _, source in POWER:
            row[source] = read_int(files.get(source))
        now = (t0 + time.monotonic()) / 2
        epoch = time.time() - (time.monotonic() - now)
        row.update(timestamp_epoch=f"{epoch:.6f}", timestamp_utc=utc_timestamp(epoch),
                   timestamp_monotonic=f"{now:.6f}")
        if self.last is not None:
            row["interval_seconds"] = f"{now - self.last[1]:.6f}"
        for column, source in POWER:
            delta = self._delta(source, now, row[source])
            if delta is not None:
                self.energy[column][0] += delta[0] * 1e-6
                self.energy[column][1] += delta[1]
                if delta[1] >= self.interval / 2:   # the counters move in steps: no power over a short last interval
                    watts = delta[0] * 1e-6 / delta[1]
                    row[column] = f"{watts:.3f}"
                    self.means[column].add(watts)

        for column in ("gpu_temperature_c", "memory_temperature_c"):
            value = read_int(files.get(column))
            row[column] = None if value is None else value / 1000
            self.means[column].add(row[column])
        value = read_int(files.get("power_limit_w"))
        if value is not None:
            row["power_limit_w"] = self.power_limit = value / 1e6
        for gt in GTS:
            self._sample_gt(gt, row)
        if begin >= self.slow_due:
            self._sample_slow(row, begin)
        self._sample_extras(row)

        self.samples += 1
        self.last = (epoch, now)
        self.first = self.first or self.last
        row["read_ms"] = f"{(time.monotonic() - begin) * 1e3:.3f}"
        return row

    def _sample_gt(self, gt: str, row: dict[str, object]) -> None:
        base = f"{self.card.path}/tile0/{gt}"
        actual = row[f"{gt}_act_mhz"] = read_int(f"{base}/freq0/act_freq")
        if actual:      # the driver wakes the GT to answer cur_freq, so do not ask while it sleeps
            row[f"{gt}_req_mhz"] = read_int(f"{base}/freq0/cur_freq")
        status = row[f"{gt}_throttled"] = read_int(f"{base}/freq0/throttle/status")
        names = []
        if status:
            names = [name for name, path in self.reason_files[gt] if read_int(path)] or ["unknown"]
            row[f"{gt}_throttle_reasons"] = " ".join(names)
        t0 = time.monotonic()
        residency = row[f"{gt}_idle_residency_ms"] = read_int(f"{base}/gtidle/idle_residency_ms")
        t1 = (t0 + time.monotonic()) / 2
        before = self.counters.get(f"{gt}_idle")
        self.counters.pop(f"{gt}_idle", None)
        if residency is not None:
            self.counters[f"{gt}_idle"] = (t1, residency)
            if before is not None and residency >= before[1] and t1 > before[0]:
                elapsed = (t1 - before[0]) * 1e3
                row[f"{gt}_idle_pct"] = f"{100 * (residency - before[1]) / elapsed:.2f}"
                if gt == "gt0":
                    self.idle[0] += residency - before[1]
                    self.idle[1] += elapsed
        if gt == "gt0":
            self.means["gt0_act_mhz"].add(actual)
            self.means["gt0_awake_mhz"].add(actual or None)
            if status is not None:
                self.throttle_known += 1
                self.throttled += bool(status)
                self.reasons.update(names)

    def _sample_slow(self, row: dict[str, object], begin: float) -> None:
        """Fan and PCIe link: only in some rows, the cells of the others stay empty."""

        first = self.slow_due == -math.inf
        self.slow_due = begin + self.slow_interval - 1e-3
        fan = read_int(self.card.files.get("fan_rpm"))
        if not first:   # the driver averages over the time since the last read, which is unknown the first time
            row["fan_rpm"] = fan
        speed = (read_text(f"{self.card.link_path}/current_link_speed") or "").split(" ")[0]
        try:
            row["pcie_link_gt_s"] = float(speed)
            row["pcie_link_width"] = read_int(f"{self.card.link_path}/current_link_width")
        except ValueError:
            pass
        if row["energy_card_uj"] is None and row["energy_package_uj"] is None:
            self.card.find_hwmon()      # a re-bound driver gets a new hwmon number

    def _sample_extras(self, row: dict[str, object]) -> None:
        for source in list(self.extras):
            try:
                if isinstance(source, VramQuery):
                    used, total = source.read()
                    for column, value in (("vram_used_mib", used), ("vram_total_mib", total)):
                        row[column] = None if value is None else round(value / 2**20, 3)
                    self.means["vram_used_mib"].add(row["vram_used_mib"])
                else:
                    row.update(source.read())
            except Exception as error:  # noqa: BLE001 - an optional source must never stop the run
                note(f"Warning: {self.card.bdf}: {type(source).__name__} failed and is switched off: {error}")
                self.extras.remove(source)

    def summary(self, missed: int, exit_code: int | None) -> dict[str, object]:
        m = self.means
        row: dict[str, object] = {"gpu": self.card.index, "bdf": self.card.bdf, "samples": self.samples,
                                  "missed_deadlines": missed, "power_limit_w": self.power_limit,
                                  "command_exit_code": exit_code, **self.limits}
        if self.first and self.last:
            row.update(start_utc=utc_timestamp(self.first[0]), end_utc=utc_timestamp(self.last[0]),
                       seconds=round(self.last[1] - self.first[1], 3))
        for (column, _), energy_name in zip(POWER, ("energy_j", "package_energy_j")):
            joules, seconds = self.energy[column]
            prefix = column[:-2]
            if seconds:
                row[energy_name] = round(joules, 3)
                row[f"{prefix}_mean_w"] = round(joules / seconds, 3)
                if m[column].count:
                    row[f"{prefix}_max_w"] = round(m[column].max(), 3)
        for name in ("gpu_temperature", "memory_temperature"):
            row[f"{name}_mean_c"], row[f"{name}_max_c"] = m[f"{name}_c"].mean(2), m[f"{name}_c"].max()
        row["gt0_act_mean_mhz"] = m["gt0_act_mhz"].mean(1)
        row["gt0_act_mean_awake_mhz"] = m["gt0_awake_mhz"].mean(1)
        row["vram_used_max_mib"] = m["vram_used_mib"].max()
        if self.idle[1]:
            row["gt0_idle_pct"] = round(100 * self.idle[0] / self.idle[1], 2)
        if self.throttle_known:
            row["throttled_pct"] = round(100 * self.throttled / self.throttle_known, 2)
            row["throttle_reasons"] = " ".join(
                f"{name}:{100 * count / self.throttle_known:.2f}%" for name, count in self.reasons.most_common())
        return row

    def close(self) -> None:
        for source in self.extras:
            try:
                source.close()
            except OSError:
                pass


def open_extras(cards: list[Card], sysfs_root: Path, use_sysman: bool, use_engines: bool) -> dict[str, list]:
    """Open the sources that are not sysfs files. What cannot be opened is reported once and its cells stay empty."""

    extras: dict[str, list] = {card.bdf: [] for card in cards}
    if os.path.realpath(sysfs_root) != "/sys":      # a copy of a sysfs tree: do not touch the real devices
        return extras
    problems: dict[str, None] = {}

    def attempt(what: str, bdf: str, make) -> None:
        try:
            extras[bdf].append(make())
        except (OSError, SysmanRefused, KeyError, AttributeError) as error:
            problems.setdefault(f"{what} not available: {error}")

    sysman = None
    if use_sysman:
        try:
            sysman = Sysman()
        except (OSError, SysmanRefused, AttributeError) as error:
            problems.setdefault(f"Level Zero Sysman not available: {error}")
    for card in cards:
        attempt("VRAM use", card.bdf, lambda: VramQuery(f"/dev/dri/{card.render_node}"))
        if use_engines:
            attempt("engine activity (perf PMU)", card.bdf, lambda: EnginePmu(str(sysfs_root), card.bdf))
        if sysman is not None:
            attempt("memory bandwidth", card.bdf, lambda: SysmanMemory(sysman, card.bdf))
            attempt("PCIe throughput", card.bdf, lambda: SysmanPcie(sysman, card.bdf))
    for problem in problems:
        note(f"Note: {problem}; its columns stay empty")
    return extras


# --------------------------------------------------------------------------------------------- signals and command
class Signals:
    """Records SIGINT/SIGTERM/SIGHUP and ends a wait at once on them and on SIGCHLD."""

    def __init__(self) -> None:
        self.received: list[int] = []
        self.reader, writer = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        signal.set_wakeup_fd(writer, warn_on_full_buffer=False)
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            if number == signal.SIGHUP and signal.getsignal(number) == signal.SIG_IGN:
                continue        # started with nohup
            signal.signal(number, lambda signum, _frame: self.received.append(signum))
        signal.signal(signal.SIGCHLD, lambda _signum, _frame: None)

    def wait(self, seconds: float) -> None:
        if select.select([self.reader], [], [], max(0.0, seconds))[0]:
            try:
                os.read(self.reader, 4096)
            except BlockingIOError:
                pass


class Command:
    """The wrapped command, in a session of its own, so that a terminal's Ctrl-C reaches it once, forwarded by us."""

    def __init__(self, argv: list[str]):
        libc, parent = ctypes.CDLL(None), os.getpid()

        def in_child() -> None:
            libc.prctl(1, signal.SIGTERM)       # PR_SET_PDEATHSIG: end the command if the monitor is killed
            if os.getppid() != parent:
                os._exit(1)

        self.process = subprocess.Popen(argv, start_new_session=True, preexec_fn=in_child)

    def signal_group(self, number: int) -> bool:
        try:
            os.killpg(self.process.pid, number)
            return True
        except (ProcessLookupError, PermissionError):
            return False

    def exit_code(self) -> int | None:
        code = self.process.poll()
        return code if code is None or code >= 0 else 128 - code

    def clean_up(self, grace: float = 10.0) -> None:
        """End what the command left running in its process group."""

        if not self.signal_group(signal.SIGTERM):
            return
        note("Warning: the command left processes behind; sent them SIGTERM")
        end = time.monotonic() + grace
        while time.monotonic() < end:
            if not self.signal_group(0):
                return
            time.sleep(0.05)
        note("Warning: they did not end; sending SIGKILL")
        self.signal_group(signal.SIGKILL)


# --------------------------------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], usage="%(prog)s [options] [-- command ...]")
    parser.add_argument("-g", "--gpus", nargs="+", metavar="GPU",
                        help="index (ascending PCI address, see --list) or PCI address; default: all")
    parser.add_argument("-w", "--interval", type=positive_float, default=0.1,
                        help="sampling interval in seconds (default 0.1)")
    parser.add_argument("-W", "--duration", type=positive_float, help="stop after this many seconds")
    parser.add_argument("--slow-interval", type=positive_float, default=2.0,
                        help="seconds between reads of fan and PCIe link (default 2)")
    parser.add_argument("--sysman", action="store_true",
                        help="also try Level Zero Sysman for memory bandwidth and PCIe throughput")
    parser.add_argument("--engines", action="store_true",
                        help="also read engine activity; this keeps the card awake and raises its idle power")
    parser.add_argument("--sysfs-root", type=Path, default=Path("/sys"), help=argparse.SUPPRESS)
    parser.add_argument("--output-mode", choices=("stdout", "file", "both"), default="file")
    shortcuts = parser.add_mutually_exclusive_group()
    shortcuts.add_argument("--stdout", action="store_true")
    shortcuts.add_argument("--both", action="store_true")
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--filename", default=f"{stamp}_b70_gpu.csv")
    parser.add_argument("--summary-output", type=Path, help="default: the CSV's name with _summary.csv")
    writes = parser.add_mutually_exclusive_group()
    writes.add_argument("--overwrite", action="store_true")
    writes.add_argument("--append", action="store_true")
    parser.add_argument("--list", action="store_true", help="list the cards found and exit")
    return parser


def output_paths(args: argparse.Namespace) -> tuple[Path | None, Path | None]:
    if args.stdout or args.both:
        args.output_mode = "stdout" if args.stdout else "both"
    path = None
    if args.output_mode != "stdout":
        path = args.output
        if path is None:
            if not args.filename or "/" in args.filename:
                raise ValueError("--filename must be non-empty and must not contain '/'")
            path = args.output_dir / (args.filename if args.filename.endswith(".csv") else args.filename + ".csv")
    summary = args.summary_output or (path and path.with_name(f"{path.stem}_summary.csv"))
    if path and summary and path.resolve() == summary.resolve():
        raise ValueError("the CSV and the summary must be different files")
    return path, summary


def sample_all(samplers: list[CardSampler], sink: CsvSink, number: int, missed: int) -> None:
    rows = []
    for sampler in samplers:
        try:
            rows.append(sampler.sample(number, missed))
        except Exception as error:  # noqa: BLE001 - one card must not stop the others or the command
            if not getattr(sampler, "reported", False):
                sampler.reported = True
                note(f"Warning: {sampler.card.bdf}: sample {number} failed: {error!r} (reported once)")
    sink.write(rows)


def run(args: argparse.Namespace, samplers: list[CardSampler], sink: CsvSink, argv: list[str],
        signals: Signals) -> tuple[int, int, int | None]:
    """Sample on absolute deadlines. Returns (missed deadlines, exit status, exit code of the command)."""

    missed = number = forwarded = 0
    command, code = None, None
    sample_all(samplers, sink, 0, 0)        # the starting point, taken before the command starts
    if argv:
        if signals.received:
            return 0, 128 + signals.received[0], None
        try:
            command = Command(argv)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            note(f"Error: cannot start {argv[0]}: {error}")
            return 0, 127 if isinstance(error, FileNotFoundError) else 126, None
    start = time.monotonic()
    tick = 1                                # deadline k is start + k * interval
    end = start + args.duration if args.duration else math.inf
    while True:
        due = min(start + tick * args.interval, end)
        while True:
            if command is not None:
                while forwarded < len(signals.received):
                    command.signal_group(signals.received[forwarded])
                    forwarded += 1
                code = command.exit_code()
            finished = code is not None if command is not None else bool(signals.received)
            remaining = due - time.monotonic()
            if finished or remaining <= 0:
                break
            signals.wait(remaining)
        number += 1
        sample_all(samplers, sink, number, missed)
        now = time.monotonic()
        if finished or now >= end:
            break
        following = max(tick + 1, math.floor((now - start) / args.interval) + 1)
        missed += following - tick - 1
        tick = following
    if command is not None:
        command.clean_up()
    return missed, code or 0, code


def print_summary(rows: list[dict[str, object]]) -> None:
    def text(row: dict, name: str, unit: str) -> str:
        return "n/a" if row.get(name) is None else f"{row[name]:g} {unit}"

    for r in rows:
        note(f"GPU {r['gpu']} ({r['bdf']}): {r['samples']} samples in {text(r, 'seconds', 's')}, "
             f"{r['missed_deadlines']} missed deadlines; board {text(r, 'energy_j', 'J')}, "
             f"mean {text(r, 'power_mean_w', 'W')}, max {text(r, 'power_max_w', 'W')}; "
             f"GPU mean {text(r, 'gpu_temperature_mean_c', 'C')}, max {text(r, 'gpu_temperature_max_c', 'C')}; "
             f"VRAM mean {text(r, 'memory_temperature_mean_c', 'C')}, max {text(r, 'memory_temperature_max_c', 'C')}; "
             f"gt0 mean {text(r, 'gt0_act_mean_mhz', 'MHz')}; throttled {text(r, 'throttled_pct', '%')} "
             f"{r.get('throttle_reasons') or ''}".rstrip())


def main() -> int:
    arguments = sys.argv[1:]
    argv: list[str] = []
    wrapping = "--" in arguments
    if wrapping:
        position = arguments.index("--")
        arguments, argv = arguments[:position], arguments[position + 1:]
    parser = build_parser()
    args = parser.parse_args(arguments)
    if wrapping and not argv:
        parser.error("no command after --")
    if argv and args.duration is not None:
        parser.error("--duration cannot be combined with a command: sampling ends when the command ends")
    try:
        found = discover_cards(args.sysfs_root)
        cards = select_cards(found, args.gpus)
        path, summary_path = output_paths(args)
    except ValueError as error:
        parser.error(str(error))
    if args.list:
        for c in cards:
            print(f"{c.index}  {c.bdf}  {c.drm_card}  {c.render_node or '-'}  device {read_text(c.path + '/device')}  "
                  f"link {read_text(c.link_path + '/current_link_speed')} x{read_text(c.link_path + '/current_link_width')}")
        return 0 if cards else 1
    if not cards:
        note(f"{'Warning' if argv else 'Error'}: no discrete Intel GPU with the xe driver found")
        if not argv:
            return 1

    signals = Signals()
    collisions = [p for p in (path, summary_path) if p and p.exists() and not args.overwrite and not args.append]
    if collisions:
        parser.error(f"output already exists: {', '.join(map(str, collisions))} (use --overwrite or --append)")
    try:
        outputs = [(sys.stdout, False)] if args.output_mode != "file" else []
        if path:
            outputs.append(open_text_file(path, overwrite=args.overwrite, append=args.append))
        summary = open_text_file(summary_path, overwrite=args.overwrite, append=args.append) if summary_path else None
    except (OSError, ValueError) as error:
        parser.error(str(error))
    sink = CsvSink(outputs, CSV_FIELDS)
    if path:
        note(f"Output CSV: {path}")
    extras = open_extras(cards, args.sysfs_root, args.sysman, args.engines)
    samplers = [CardSampler(card, args.interval, args.slow_interval, extras[card.bdf]) for card in cards]
    missed, status, code = run(args, samplers, sink, argv, signals)

    for sampler in samplers:
        sampler.close()
    sink.close()
    rows = [sampler.summary(missed, code) for sampler in samplers]
    failed = sink.failed
    if summary is not None:
        summary_sink = CsvSink([summary], SUMMARY_FIELDS)
        summary_sink.write(rows)
        summary_sink.close()
        failed = failed or summary_sink.failed
    print_summary(rows)
    return status if argv else int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
