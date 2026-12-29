#!/usr/bin/env python3
# (C) 2026 Bagus Hanindhito, Dell Technologies Inc.
"""Collect Intel Data Center GPU Max telemetry from the i915 driver's sysfs files as CSV.

Reads files only: no root, no xpu-smi, no Level Zero, no GPU context.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import signal
import socket
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

INTEL = "0x8086"
MISSING = ""
LIVE = (
    "drm/card*/gt/gt*/rps_act_freq_mhz",
    "drm/card*/gt/gt*/rps_cur_freq_mhz",
    "drm/card*/gt/gt*/throttle_reason_*",
    "hwmon/hwmon*/energy*_input",
    "hwmon/hwmon*/power*_input",
    "hwmon/hwmon*/temp*_input",
    "hwmon/hwmon*/in*_input",
)
LIMITS = (
    "drm/card*/gt/gt*/rps_RP0_freq_mhz",
    "drm/card*/gt/gt*/rps_max_freq_mhz",
    "drm/card*/gt/gt*/rps_min_freq_mhz",
    "drm/card*/gt/gt*/mem_RP0_freq_mhz",
    "hwmon/hwmon*/power*_max",
    "hwmon/hwmon*/power*_crit",
    "hwmon/hwmon*/curr*_crit",
    "current_link_speed",
    "current_link_width",
    "numa_node",
)
# hwmon file name -> (column suffix, factor to that unit)
HWMON = {
    "energy": ("energy{}_uj", 1),
    "power": ("power{}_w", 1e-6),
    "temp": ("temperature{}_c", 1e-3),
    "in": ("voltage{}_mv", 1),
}


def positive(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive number")
    return number


def utc(epoch: float) -> str:
    stamp = datetime.fromtimestamp(epoch, timezone.utc)
    return stamp.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def read(path: Path | str) -> str:
    """The file's text on one line, or '' if it cannot be read."""
    try:
        with open(path, errors="replace") as handle:
            return " ".join(handle.read().split())
    except OSError:
        return MISSING


def column(device: Path, path: Path) -> tuple[str, float]:
    """A name that does not depend on card or hwmon numbers, and the unit factor."""
    parts = path.relative_to(device).parts
    if parts[0] == "drm":
        return f"{parts[3]}_{parts[-1]}", 1
    if parts[0] == "hwmon":
        match = re.fullmatch(r"(energy|power|temp|in)(\d+)_input", parts[-1])
        domain = read(path.parent / "name") or "hwmon"
        domain = "card" if domain == "i915" else domain.replace("i915_", "")
        if match:
            suffix, factor = HWMON[match[1]]
            return f"{domain}_{suffix.format(match[2])}", factor
        return f"{domain}_{parts[-1]}", 1
    return parts[-1], 1


class Gpu:
    def __init__(self, index: int, device: Path) -> None:
        self.index = index
        self.device = device
        self.pci = device.name
        self.files: dict[str, tuple[Path, float]] = {}
        for path in self.find(LIVE):
            name, factor = column(device, path)
            self.files[name] = (path, factor)
        self.unreadable = sorted(n for n, (p, _) in self.files.items() if read(p) == MISSING)
        self.before: dict[str, tuple[float, int]] = {}

    def find(self, patterns: tuple[str, ...]) -> list[Path]:
        return [p for pattern in patterns for p in sorted(self.device.glob(pattern)) if p.is_file()]

    def limits(self) -> dict[str, str]:
        return {column(self.device, path)[0]: read(path) for path in self.find(LIMITS)}

    def columns(self) -> list[str]:
        energy = [n for n in self.files if re.search(r"_energy\d+_uj$", n)]
        return sorted(self.files) + sorted(self.power_name(n) for n in energy)

    @staticmethod
    def power_name(energy: str) -> str:
        return re.sub(r"_energy(\d+)_uj$", r"_energy\1_average_w", energy)

    def sample(self) -> dict[str, str]:
        row: dict[str, str] = {}
        for name, (path, factor) in self.files.items():
            text = read(path)
            now = time.monotonic()
            if factor != 1 and text:
                try:
                    text = f"{int(text) * factor:.3f}"
                except ValueError:
                    text = MISSING
            row[name] = text
            if re.search(r"_energy\d+_uj$", name):
                row[self.power_name(name)] = self.average_power(name, now, text)
        return row

    def average_power(self, name: str, now: float, text: str) -> str:
        if not text.isdigit():
            self.before.pop(name, None)
            return MISSING
        old = self.before.get(name)
        self.before[name] = (now, int(text))
        if old is None or int(text) < old[1] or now <= old[0]:
            return MISSING
        return f"{(int(text) - old[1]) * 1e-6 / (now - old[0]):.3f}"


def discover(sysfs: Path) -> list[Gpu]:
    found = [
        device
        for device in sorted((sysfs / "bus/pci/devices").glob("*"))
        if read(device / "vendor") == INTEL
        and (device / "driver").resolve().name == "i915"
    ]
    return [Gpu(index, device) for index, device in enumerate(found)]


def select(gpus: list[Gpu], wanted: list[str] | None) -> list[Gpu]:
    if not wanted:
        return gpus
    chosen = []
    for item in wanted:
        match = [g for g in gpus if item in (str(g.index), g.pci)]
        if not match:
            raise ValueError(f"no i915 GPU {item!r}; see --list")
        if match[0] not in chosen:
            chosen.append(match[0])
    return chosen


def start_time(pid: int) -> str | None:
    """Start time of a process, so that a reused PID is not taken for the old one."""
    text = read(f"/proc/{pid}/stat")
    return text.rsplit(")", 1)[1].split()[19] if ")" in text else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-g", "--gpus", nargs="+", metavar="GPU", help="index or PCI address (default: all)")
    parser.add_argument("-w", "--interval", type=positive, default=1.0, help="seconds between samples (default: 1)")
    parser.add_argument("-W", "--duration", type=positive, help="stop after this many seconds")
    parser.add_argument("--watch-pid", type=int, metavar="PID", help="stop when this process has ended")
    parser.add_argument("--cpu", type=int, help="run on this CPU only")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parser.add_argument("-o", "--output", type=Path, default=Path(f"{stamp}_i915_gpu.csv"))
    parser.add_argument("--stdout", action="store_true", help="write the CSV to stdout, and no JSON")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    parser.add_argument("--list", action="store_true", help="list the GPUs and what can be read, then exit")
    parser.add_argument("--sysfs-root", type=Path, default=Path("/sys"), help=argparse.SUPPRESS)
    return parser


def monitor(args: argparse.Namespace, gpus: list[Gpu], sink: TextIO, stop: threading.Event) -> dict[str, object]:
    """Samples until told to stop; returns what the run says about itself."""
    watched = start_time(args.watch_pid) if args.watch_pid else None
    columns = sorted({name for gpu in gpus for name in gpu.columns()})
    writer = csv.DictWriter(sink, ["timestamp_utc", "epoch_s", "gpu", "pci_address", *columns],
                            restval=MISSING, lineterminator="\n")
    writer.writeheader()
    begin = due = time.monotonic()
    samples, worst, reason = 0, 0.0, "signal"
    while not stop.is_set():
        if args.watch_pid and start_time(args.watch_pid) != watched:
            reason = "watched process ended"
            break
        if args.duration and time.monotonic() - begin >= args.duration:
            reason = "duration"
            break
        for gpu in gpus:
            now = time.time()
            writer.writerow({"timestamp_utc": utc(now), "epoch_s": f"{now:.3f}",
                             "gpu": gpu.index, "pci_address": gpu.pci, **gpu.sample()})
        sink.flush()
        samples += 1
        due += args.interval
        worst = max(worst, time.monotonic() - due)
        due = max(due, time.monotonic())
        stop.wait(max(0.0, due - time.monotonic()))
    return {"samples": samples, "worst_delay_s": round(worst, 3), "stopped_by": reason,
            "cpu_seconds": round(time.process_time(), 2)}


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    gpus = discover(args.sysfs_root)
    if not gpus:
        parser.error("no Intel GPU with the i915 driver was found")
    try:
        gpus = select(gpus, args.gpus)
    except ValueError as error:
        parser.error(str(error))
    if args.list:
        for gpu in gpus:
            print(f"{gpu.index} {gpu.pci} device {read(gpu.device / 'device')}: {len(gpu.files)} files,"
                  f" not readable: {', '.join(gpu.unreadable) or 'none'}")
        return 0
    if args.watch_pid and start_time(args.watch_pid) is None:
        parser.error(f"no process {args.watch_pid}")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    stop = threading.Event()
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stop.set())
    if args.stdout:
        monitor(args, gpus, sys.stdout, stop)
        return 0
    info: dict[str, object] = {
        "host": socket.gethostname(), "start": utc(time.time()), "interval_s": args.interval,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "gpus": [{"gpu": g.index, "pci_address": g.pci, "device": read(g.device / "device"),
                  "not_readable": g.unreadable, "limits_start": g.limits()} for g in gpus],
    }
    side = Path(f"{args.output}.json")
    try:
        handle = open(args.output, "w" if args.overwrite else "x", newline="")
    except OSError as error:
        parser.error(f"cannot write {args.output}: {error.strerror}")
    with handle:
        side.write_text(json.dumps(info, indent=1) + "\n")
        print(f"Output CSV: {args.output}", file=sys.stderr)
        info.update(monitor(args, gpus, handle, stop))
    info.update(end=utc(time.time()), limits_end={g.pci: g.limits() for g in gpus})
    side.write_text(json.dumps(info, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
