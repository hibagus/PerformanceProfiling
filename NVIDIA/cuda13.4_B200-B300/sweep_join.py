# (C) 2026 Bagus Hanindhito, Dell Technologies Inc.
"""Join benchmark points (JSONL with time windows) to nvsmi_query_monitor.py telemetry."""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import sys
from pathlib import Path
from typing import Iterable, TextIO

from nvsmi_common import open_text_file, positive_int
from nvsmi_query_monitor import decode_reasons, format_reason_mask, parse_reason_mask

REQUIRED_POINT_KEYS = ("point_id", "t_start_epoch", "t_end_epoch")
FIXED_POINT_COLUMNS = (
    "point_id", "family", "test", "active_sms", "distinct_sms", "unit",
    "tflops", "gops", "m", "n", "k", "t_start_epoch", "t_end_epoch",
)
TELEMETRY_COLUMNS = (
    "window_start_epoch", "window_end_epoch", "samples_used", "low_samples",
    "power_w_median", "power_w_p10", "power_w_p90",
    "power_instant_w_median", "power_instant_w_p10", "power_instant_w_p90",
    "sm_clock_mhz_median", "sm_clock_mhz_p10", "sm_clock_mhz_p90",
    "mem_clock_mhz_median", "power_limit_w_median",
    "gpu_temp_c_max", "mem_temp_c_max",
    "clocks_event_reasons", "clocks_event_reasons_hex", "sw_power_cap_frac",
    "tflops_per_w", "gops_per_w",
)
SPREAD_COLUMNS = ("power_w", "power_instant_w", "sm_clock_mhz")
SW_POWER_CAP = 0x4


def nonnegative_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number") from error
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return parsed


def percentile(values: list[float], q: float) -> float:
    """Linear interpolation between closest ranks (NumPy's default, R type 7).

    The sorted values are placed at positions 0..n-1 and the q-th fraction
    (0 <= q <= 1) lies at position (n - 1) * q.
    """

    if not values:
        raise ValueError("percentile of an empty list")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def to_float(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def fmt(value: float | None) -> str:
    return "" if value is None else f"{value:.6g}"


def read_points(paths: Iterable[Path]) -> list[dict[str, object]]:
    """Points are JSON objects with point_id, t_start_epoch and t_end_epoch."""

    points: list[dict[str, object]] = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict) or any(key not in record for key in REQUIRED_POINT_KEYS):
                    continue
                if to_float(record["t_start_epoch"]) is None or to_float(record["t_end_epoch"]) is None:
                    continue
                points.append(record)
    return points


def read_samples(path: Path, gpu: int | None, time_column: str) -> list[tuple[float, dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {time_column, "gpu", "power_w"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            missing = sorted(required.difference(reader.fieldnames or []))
            raise ValueError(f"monitor CSV is missing columns: {', '.join(missing)}")
        rows = list(reader)
    gpus = {row["gpu"] for row in rows if (row.get("gpu") or "").isdigit()}
    if gpu is None and len(gpus) > 1:
        raise ValueError(f"monitor CSV holds GPUs {', '.join(sorted(gpus, key=int))}; select one with --gpu")
    samples: list[tuple[float, dict[str, str]]] = []
    for row in rows:
        if not (row.get("gpu") or "").isdigit() or (gpu is not None and row["gpu"] != str(gpu)):
            continue  # also drops a truncated final line
        timestamp = to_float(row.get(time_column))
        if timestamp is None:
            continue
        samples.append((timestamp, row))
    samples.sort(key=lambda item: item[0])
    return samples


def column_values(rows: list[dict[str, str]], column: str) -> list[float]:
    values = (to_float(row.get(column)) for row in rows)
    return [value for value in values if value is not None]


def summarize(rows: list[dict[str, str]], min_samples: int) -> dict[str, str]:
    result = {name: "" for name in TELEMETRY_COLUMNS}
    result["samples_used"] = str(len(rows))
    result["low_samples"] = "1" if len(rows) < min_samples else "0"
    for column in SPREAD_COLUMNS:
        values = column_values(rows, column)
        if values:
            result[f"{column}_median"] = fmt(percentile(values, 0.5))
            result[f"{column}_p10"] = fmt(percentile(values, 0.1))
            result[f"{column}_p90"] = fmt(percentile(values, 0.9))
    for column in ("mem_clock_mhz", "power_limit_w"):
        values = column_values(rows, column)
        if values:
            result[f"{column}_median"] = fmt(percentile(values, 0.5))
    for column in ("gpu_temp_c", "mem_temp_c"):
        values = column_values(rows, column)
        if values:
            result[f"{column}_max"] = fmt(max(values))
    masks = [parse_reason_mask(row.get("clocks_event_reasons_hex") or "") for row in rows]
    masks = [mask for mask in masks if mask is not None]
    if masks:
        union = 0
        for mask in masks:
            union |= mask
        result["clocks_event_reasons"] = "|".join(decode_reasons(union))
        result["clocks_event_reasons_hex"] = format_reason_mask(union)
        capped = sum(1 for mask in masks if mask & SW_POWER_CAP)
        result["sw_power_cap_frac"] = fmt(capped / len(masks))
    return result


def join_point(
    point: dict[str, object],
    samples: list[tuple[float, dict[str, str]]],
    times: list[float],
    trim_s: float,
    min_samples: int,
) -> dict[str, str]:
    start = to_float(point["t_start_epoch"]) + trim_s  # type: ignore[operator]
    end = to_float(point["t_end_epoch"])
    assert end is not None
    lo = bisect.bisect_left(times, start)
    hi = bisect.bisect_right(times, end)
    rows = [row for _, row in samples[lo:hi]] if hi > lo else []
    result = summarize(rows, min_samples)
    result["window_start_epoch"] = f"{start:.6f}"
    result["window_end_epoch"] = f"{end:.6f}"
    power = to_float(result["power_w_median"])
    for throughput, efficiency in (("tflops", "tflops_per_w"), ("gops", "gops_per_w")):
        value = to_float(point.get(throughput))
        if value is not None and power:
            result[efficiency] = fmt(value / power)
    return result


def scalar_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def point_columns(points: list[dict[str, object]]) -> list[str]:
    """Fixed point columns present in any point, then other scalar keys sorted."""

    keys: set[str] = set()
    for point in points:
        keys.update(
            key for key, value in point.items()
            if value is None or isinstance(value, (str, int, float, bool))
        )
    fixed = [key for key in FIXED_POINT_COLUMNS if key in keys or key in REQUIRED_POINT_KEYS]
    return fixed + sorted(keys.difference(fixed))


def output_name(column: str) -> str:
    """Point fields that collide with a telemetry column get a ``point_`` prefix."""

    return f"point_{column}" if column in TELEMETRY_COLUMNS else column


def join(
    points: list[dict[str, object]],
    samples: list[tuple[float, dict[str, str]]],
    trim_s: float,
    min_samples: int,
    destination: TextIO,
) -> int:
    columns = point_columns(points)
    writer = csv.writer(destination)
    writer.writerow([*(output_name(column) for column in columns), *TELEMETRY_COLUMNS])
    times = [timestamp for timestamp, _ in samples]
    for point in points:
        telemetry = join_point(point, samples, times, trim_s, min_samples)
        writer.writerow([
            *(scalar_text(point.get(column)) if not isinstance(point.get(column), (dict, list)) else ""
              for column in columns),
            *(telemetry[name] for name in TELEMETRY_COLUMNS),
        ])
    return len(points)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Join per-point benchmark JSONL to nvsmi_query_monitor.py telemetry."
    )
    parser.add_argument("--points", type=Path, action="append", required=True, metavar="FILE",
                        help="point JSONL; repeat for several files")
    parser.add_argument("--monitor", type=Path, required=True, metavar="FILE",
                        help="CSV written by nvsmi_query_monitor.py")
    parser.add_argument("--gpu", type=int, help="GPU index to use when the monitor CSV holds several")
    parser.add_argument("-o", "--output", type=Path, help="output CSV (default: standard output)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--trim-s", type=nonnegative_float, default=2.0,
                        help="seconds dropped from the start of each window (default: 2)")
    parser.add_argument("--min-samples", type=positive_int, default=20,
                        help="fewer samples than this set low_samples=1 (default: 20)")
    parser.add_argument("--time-column", default="host_epoch_s",
                        choices=("host_epoch_s", "nvsmi_epoch_s"),
                        help="monitor time base (default: host_epoch_s)")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        points = read_points(args.points)
        samples = read_samples(args.monitor, args.gpu, args.time_column)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    if args.output is None:
        count = join(points, samples, args.trim_s, args.min_samples, sys.stdout)
    else:
        try:
            handle, _ = open_text_file(args.output, overwrite=args.overwrite, append=False)
        except ValueError as error:
            parser.error(str(error))
        with handle:
            count = join(points, samples, args.trim_s, args.min_samples, handle)
        print(f"Output CSV: {args.output}", file=sys.stderr)
    print(f"Joined {count} points against {len(samples)} monitor samples.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
