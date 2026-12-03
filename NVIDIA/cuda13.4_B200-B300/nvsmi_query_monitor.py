# (C) 2026 Bagus Hanindhito, Dell Technologies Inc.
"""Sample B200/B300 power, clocks and clock-event reasons with ``nvidia-smi --query-gpu -lms``."""

from __future__ import annotations

import argparse
import csv
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

from nvsmi_common import (
    open_text_file,
    parse_gpu_ids,
    positive_int,
    resolve_output_path,
    utc_timestamp,
)

# (nvidia-smi field, CSV column, optional). An optional field that the driver
# rejects is dropped from the query at start-up and its column stays empty.
QUERY_FIELDS = (
    ("timestamp", "nvsmi_timestamp", False),
    ("index", "gpu", False),
    ("power.draw", "power_w", False),
    ("power.draw.instant", "power_instant_w", True),
    ("enforced.power.limit", "power_limit_w", False),
    ("clocks.sm", "sm_clock_mhz", False),
    ("clocks.mem", "mem_clock_mhz", False),
    ("temperature.gpu", "gpu_temp_c", False),
    ("temperature.memory", "mem_temp_c", True),
    ("utilization.gpu", "gpu_util_pct", False),
    ("clocks_event_reasons.active", "clocks_event_reasons_hex", False),
)

# NVML nvmlClocksEventReason* bit values (nvml.h; the older
# nvmlClocksThrottleReason* names use the same bits).
CLOCK_EVENT_REASONS = (
    (0x1, "gpu_idle"),
    (0x2, "applications_clocks_setting"),
    (0x4, "sw_power_cap"),
    (0x8, "hw_slowdown"),
    (0x10, "sync_boost"),
    (0x20, "sw_thermal_slowdown"),
    (0x40, "hw_thermal_slowdown"),
    (0x80, "hw_power_brake_slowdown"),
    (0x100, "display_clock_setting"),
)
KNOWN_REASON_MASK = sum(bit for bit, _ in CLOCK_EVENT_REASONS)
REASON_COLUMNS = tuple(f"reason_{name}" for _, name in CLOCK_EVENT_REASONS)

CSV_FIELDS = (
    "host_epoch_s",
    "timestamp_utc",
    "nvsmi_timestamp",
    "nvsmi_epoch_s",
    *(column for _, column, _ in QUERY_FIELDS[1:]),
    "clocks_event_reasons",
    *REASON_COLUMNS,
)

NVSMI_TIME_FORMAT = "%Y/%m/%d %H:%M:%S.%f"


def clean_value(raw: str) -> str:
    """Return the trimmed value, or '' for '[N/A]', '[Not Supported]' and similar."""

    value = raw.strip()
    if not value or value.startswith("[") or value.upper() in {"N/A", "NOT SUPPORTED"}:
        return ""
    return value


def parse_reason_mask(raw: str) -> int | None:
    """Parse ``clocks_event_reasons.active`` (``0x0000000000000004`` or decimal)."""

    value = clean_value(raw)
    if not value:
        return None
    try:
        mask = int(value, 0)
    except ValueError:
        return None
    return mask if mask >= 0 else None


def decode_reasons(mask: int) -> list[str]:
    """Names of the set bits; bits NVML does not define become ``unknown_0x...``."""

    names = [name for bit, name in CLOCK_EVENT_REASONS if mask & bit]
    unknown = mask & ~KNOWN_REASON_MASK
    if unknown:
        names.append(f"unknown_{unknown:#x}")
    return names


def format_reason_mask(mask: int) -> str:
    return f"0x{mask:016x}"


def nvsmi_epoch(timestamp: str) -> float | None:
    """Convert NVIDIA-SMI's host-local ``YYYY/MM/DD HH:MM:SS.mmm`` to epoch seconds."""

    try:
        return datetime.strptime(timestamp.strip(), NVSMI_TIME_FORMAT).timestamp()
    except ValueError:
        return None


def parse_line(line: str, fields: list[str], epoch: float) -> dict[str, str] | None:
    """Turn one ``csv,noheader,nounits`` line into a CSV row, or None if malformed."""

    values = next(csv.reader([line], skipinitialspace=True), [])
    if len(values) != len(fields):
        return None
    by_field = dict(zip(fields, values))
    row = {name: "" for name in CSV_FIELDS}
    row["host_epoch_s"] = f"{epoch:.6f}"
    row["timestamp_utc"] = utc_timestamp(epoch)
    for field, column, _ in QUERY_FIELDS:
        if field in by_field and field != "clocks_event_reasons.active":
            row[column] = clean_value(by_field[field])
    if not row["gpu"].isdigit():
        return None
    device_epoch = nvsmi_epoch(row["nvsmi_timestamp"])
    row["nvsmi_epoch_s"] = "" if device_epoch is None else f"{device_epoch:.3f}"
    mask = parse_reason_mask(by_field.get("clocks_event_reasons.active", ""))
    if mask is not None:
        names = decode_reasons(mask)
        row["clocks_event_reasons_hex"] = format_reason_mask(mask)
        row["clocks_event_reasons"] = "|".join(names)
        for (bit, _), column in zip(CLOCK_EVENT_REASONS, REASON_COLUMNS):
            row[column] = "1" if mask & bit else "0"
    return row


def build_parser() -> argparse.ArgumentParser:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parser = argparse.ArgumentParser(
        description="Monitor NVIDIA B200/B300 power, clocks and clock-event reasons "
        "with nvidia-smi --query-gpu at sub-second intervals."
    )
    parser.add_argument("-g", "--gpus", nargs="+", metavar="GPU")
    parser.add_argument(
        "-w", "--interval-ms", type=positive_int, default=100,
        help="nvidia-smi -lms sampling interval in milliseconds (default: 100)",
    )
    parser.add_argument(
        "-W", "--duration", type=positive_int,
        help="stop after this many seconds (default: run until SIGINT/SIGTERM)",
    )
    parser.add_argument("--output-mode", choices=("stdout", "file", "both"), default="file")
    shortcuts = parser.add_mutually_exclusive_group()
    shortcuts.add_argument("--stdout", action="store_true")
    shortcuts.add_argument("--both", action="store_true")
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--filename", default=f"{stamp}_nvsmi_query.csv")
    writes = parser.add_mutually_exclusive_group()
    writes.add_argument("--overwrite", action="store_true")
    writes.add_argument("--append", action="store_true")
    parser.add_argument(
        "--nvidia-smi", default=None, metavar="PATH",
        help="nvidia-smi executable (default: nvidia-smi from PATH)",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def build_command(
    nvidia_smi: str, fields: list[str], interval_ms: int, gpu_ids: list[int]
) -> list[str]:
    command = [
        nvidia_smi, f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits", "-lms", str(interval_ms),
    ]
    if gpu_ids:
        command.extend(["-i", ",".join(map(str, gpu_ids))])
    return command


def query_ok(nvidia_smi: str, fields: list[str], gpu_ids: list[int]) -> bool:
    command = [nvidia_smi, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"]
    if gpu_ids:
        command.extend(["-i", ",".join(map(str, gpu_ids))])
    try:
        result = subprocess.run(
            command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def probe_fields(nvidia_smi: str, gpu_ids: list[int]) -> tuple[list[str], list[str]]:
    """Return (supported fields, dropped optional fields) from one-shot queries."""

    fields = [field for field, _, _ in QUERY_FIELDS]
    if query_ok(nvidia_smi, fields, gpu_ids):
        return fields, []
    required = [field for field, _, optional in QUERY_FIELDS if not optional]
    dropped = [
        field for field, _, optional in QUERY_FIELDS
        if optional and not query_ok(nvidia_smi, [*required, field], gpu_ids)
    ]
    fields = [field for field in fields if field not in dropped]
    if not query_ok(nvidia_smi, fields, gpu_ids):
        raise RuntimeError(
            "nvidia-smi rejected the query; run it by hand to see why: "
            + shlex.join([nvidia_smi, f"--query-gpu={','.join(fields)}", "--format=csv"])
        )
    return fields, dropped


def configure_outputs(args: argparse.Namespace) -> tuple[list[tuple[TextIO, bool]], Path | None]:
    if args.stdout:
        args.output_mode = "stdout"
    elif args.both:
        args.output_mode = "both"
    if args.output_mode == "stdout":
        if args.overwrite or args.append:
            raise ValueError("--overwrite and --append require file or both mode")
        return [(sys.stdout, False)], None
    output = resolve_output_path(args.output, args.output_dir, args.filename)
    handle, had_content = open_text_file(
        output, overwrite=args.overwrite, append=args.append
    )
    destinations: list[tuple[TextIO, bool]] = [(handle, had_content)]
    if args.output_mode == "both":
        destinations.insert(0, (sys.stdout, False))
    return destinations, output


def _die_with_parent() -> None:
    """Child pre-exec: get SIGTERM if the monitor itself is killed (Linux prctl)."""

    try:
        import ctypes

        ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except Exception:  # noqa: BLE001 - best effort on non-Linux hosts
        pass


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        gpu_ids = parse_gpu_ids(args.gpus)
    except ValueError as error:
        parser.error(str(error))
    nvidia_smi = args.nvidia_smi or shutil.which("nvidia-smi") or "nvidia-smi"
    all_fields = [field for field, _, _ in QUERY_FIELDS]
    if args.dry_run:
        command = build_command(nvidia_smi, all_fields, args.interval_ms, gpu_ids)
        print(f"NVIDIA-SMI query command: {shlex.join(command)}", file=sys.stderr)
        return 0
    if shutil.which(nvidia_smi) is None:
        parser.error(f"{nvidia_smi} was not found or is not executable")
    try:
        fields, dropped = probe_fields(nvidia_smi, gpu_ids)
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    if dropped:
        print(f"Warning: driver rejects {', '.join(dropped)}; columns left empty", file=sys.stderr)
    command = build_command(nvidia_smi, fields, args.interval_ms, gpu_ids)
    print(f"NVIDIA-SMI query command: {shlex.join(command)}", file=sys.stderr)
    try:
        outputs, output_path = configure_outputs(args)
    except ValueError as error:
        parser.error(str(error))
    if output_path:
        print(f"Output CSV: {output_path}", file=sys.stderr)

    writers = [csv.DictWriter(handle, fieldnames=CSV_FIELDS) for handle, _ in outputs]
    for writer, (handle, has_header) in zip(writers, outputs):
        if not has_header:
            writer.writeheader()
            handle.flush()

    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, text=True, bufsize=1,
        start_new_session=True, preexec_fn=_die_with_parent,
    )
    received_signal: int | None = None

    def stop(signum: int, _frame: object) -> None:
        nonlocal received_signal
        received_signal = signum
        if process.poll() is None:
            process.terminate()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    timer: threading.Timer | None = None
    if args.duration is not None:
        timer = threading.Timer(args.duration, lambda: process.poll() is None and process.terminate())
        timer.daemon = True
        timer.start()
    rows = 0
    try:
        assert process.stdout is not None
        for line in process.stdout:
            epoch = time.time()
            if not line.strip():
                continue
            row = parse_line(line, fields, epoch)
            if row is None:
                print(f"Warning: skipped unrecognized line: {line.rstrip()}", file=sys.stderr)
                continue
            for writer, (handle, _) in zip(writers, outputs):
                writer.writerow(row)
                handle.flush()
            rows += 1
    finally:
        if timer is not None:
            timer.cancel()
        if process.poll() is None:
            process.terminate()
        return_code = process.wait()
        for handle, _ in outputs:
            if handle is not sys.stdout:
                handle.close()
    print(f"Wrote {rows} rows.", file=sys.stderr)
    if received_signal is not None:
        return 128 + received_signal
    if args.duration is not None and return_code in (0, -signal.SIGTERM):
        return 0
    if return_code != 0:
        print(f"Error: nvidia-smi exited with status {return_code}", file=sys.stderr)
        return return_code if return_code > 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
