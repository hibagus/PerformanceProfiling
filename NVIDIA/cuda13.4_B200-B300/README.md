<a id="readme-top"></a>

<div align="center">

# NVIDIA B200/B300 Monitoring Toolkit

### Sub-second power, clock and throttle telemetry with NVIDIA-SMI

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/CUDA-13.4-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Platform](https://img.shields.io/badge/NVIDIA-B200%20%7C%20B300-76B900?logo=nvidia&logoColor=white)](#target-environment)

Dependency-free Python tools that sample NVIDIA GPU power, clocks, temperature
and clock-event (throttle) reasons every 100 ms, and join those samples to the
time windows of benchmark points.

[Get started](#getting-started) · [Usage](#usage) · [CSV reference](#csv-reference) · [Validation](#validation)

</div>

<details>
  <summary>Table of contents</summary>
  <ol>
    <li><a href="#about-the-project">About the project</a></li>
    <li><a href="#getting-started">Getting started</a></li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#output-handling">Output handling</a></li>
    <li><a href="#csv-reference">CSV reference</a></li>
    <li><a href="#units-and-conversions">Units and conversions</a></li>
    <li><a href="#validation">Validation</a></li>
    <li><a href="#known-limitations">Known limitations</a></li>
    <li><a href="#project-layout">Project layout</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

## About the project

The [H200 toolkit](../cuda13.3_H200/README.md) wraps `nvidia-smi dmon`, which
samples at whole-second intervals. Power and clock behaviour under a power cap
changes faster than that, so this toolkit uses the `--query-gpu` loop mode with
a millisecond interval instead.

| Script | Purpose |
| --- | --- |
| `nvsmi_query_monitor.py` | Sample power (average and instantaneous), power limit, SM and memory clocks, temperatures, utilization and decoded clock-event reasons with `nvidia-smi --query-gpu -lms` |
| `sweep_join.py` | Join benchmark points (JSONL with start and end times) to the monitor CSV: power, clock and temperature statistics, the union of throttle reasons and TFLOP/s per W for each point |
| `nvsmi_common.py` | Shared argument, GPU-selection, timestamp and safe output-file helpers (copied unchanged from the H200 toolkit) |

Every monitor row is stamped with the host time at which the line reached the
wrapper (`host_epoch_s`), and NVIDIA-SMI's own sample time is kept next to it
(`nvsmi_epoch_s`), so a benchmark that logs `CLOCK_REALTIME` start and end
times can be matched to the samples it overlapped.

### Target environment

| Component | Version or configuration |
| --- | --- |
| GPU | 8 × NVIDIA B200 or 8 × NVIDIA B300 (HGX) |
| Platform | Linux bare metal |
| Python | 3.10 or newer (unit tests run on 3.12.3) |
| CUDA toolkit | 13.4 |
| NVIDIA driver / NVIDIA-SMI | R620 |

See [Validation](#validation) for what has and has not been checked on the
hardware.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Getting started

### Prerequisites

- Linux with NVIDIA GPUs and a working NVIDIA kernel driver.
- NVIDIA-SMI available from `PATH` (or pass `--nvidia-smi PATH`).
- Python 3.10 or newer; no `pip install` step is required.

Confirm that the queried fields are supported:

```bash
nvidia-smi --version
nvidia-smi --query-gpu=timestamp,index,power.draw,power.draw.instant,enforced.power.limit,clocks.sm,clocks.mem,temperature.gpu,temperature.memory,utilization.gpu,clocks_event_reasons.active --format=csv
```

Enter the toolkit directory and display the options:

```bash
cd PerformanceProfiling/NVIDIA/cuda13.4_B200-B300
python3 nvsmi_query_monitor.py --help
python3 sweep_join.py --help
```

Run a five-second smoke test on GPU 0:

```bash
python3 nvsmi_query_monitor.py -g 0 -W 5 --stdout
```

Diagnostic messages go to standard error, leaving standard output as valid CSV
when `--stdout` is selected.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Usage

### Query monitor

The monitor runs one long-lived NVIDIA-SMI process:

<details>
  <summary>Show the equivalent native command</summary>

```bash
nvidia-smi --query-gpu=timestamp,index,power.draw,power.draw.instant,enforced.power.limit,clocks.sm,clocks.mem,temperature.gpu,temperature.memory,utilization.gpu,clocks_event_reasons.active \
  --format=csv,noheader,nounits -lms 100 -i 7
```

</details>

```bash
# Sample GPU 7 every 100 ms into a chosen file until SIGINT or SIGTERM.
python3 nvsmi_query_monitor.py -g 7 --interval-ms 100 -o runs/mon.csv --overwrite

# Sample GPUs 0 and 1 every 50 ms for 60 seconds.
python3 nvsmi_query_monitor.py -g 0,1 -w 50 -W 60

# Print the NVIDIA-SMI command and exit.
python3 nvsmi_query_monitor.py -g 7 --dry-run
```

| Option | Meaning |
| --- | --- |
| `-g`, `--gpus` | GPU indexes, space- or comma-separated (default: all GPUs) |
| `-w`, `--interval-ms` | NVIDIA-SMI `-lms` interval in milliseconds (default: 100) |
| `-W`, `--duration` | Stop after this many seconds (default: run until SIGINT or SIGTERM) |
| `--nvidia-smi` | NVIDIA-SMI executable (default: `nvidia-smi` from `PATH`) |
| `--dry-run` | Print the NVIDIA-SMI command and exit |

`-w` is in milliseconds here, as in the [DCGM fabric monitor](../dcgm4.8_nvswitch/README.md);
in the H200 `dmon` wrapper it is in seconds.

Behaviour:

- The CSV header is written and flushed before sampling starts, and every row
  is flushed as it arrives, so the file can be followed with `tail -f`.
- SIGINT or SIGTERM stops NVIDIA-SMI, writes every line it had already
  produced and exits with status `128 + signal` (130 or 143), as the H200
  monitors do. With `-W`, the normal exit status is 0.
- NVIDIA-SMI runs in its own session so that a terminal Ctrl+C reaches only the
  wrapper. On Linux it is also told to exit if the wrapper is killed
  (`PR_SET_PDEATHSIG`), so a `kill -9` of the monitor does not leave an
  orphaned NVIDIA-SMI loop running.
- Before sampling, a one-shot query checks the field list. If the driver
  rejects `power.draw.instant` or `temperature.memory`, that field is dropped,
  a warning is printed and its column stays empty. Any other rejected field is
  an error.
- `[N/A]`, `[Not Supported]` and other bracketed NVIDIA-SMI values become
  empty cells. Lines that do not match the field list (for example `No devices
  were found`) are reported on standard error and skipped.

### Sweep join

`sweep_join.py` reads one or more JSONL files of benchmark points and the
monitor CSV, and writes one row per point.

```bash
python3 sweep_join.py \
  --points runs/vector.jsonl --points runs/tensor.jsonl \
  --monitor runs/mon.csv --gpu 7 \
  -o runs/smsweep-joined.csv --overwrite
```

| Option | Meaning |
| --- | --- |
| `--points FILE` | Point JSONL; repeat for several files |
| `--monitor FILE` | CSV written by `nvsmi_query_monitor.py` |
| `--gpu IDX` | Use this GPU's rows; required when the monitor CSV holds several GPUs |
| `-o`, `--output` | Output CSV (default: standard output); an existing file needs `--overwrite` |
| `--trim-s` | Seconds dropped from the start of every window (default: 2) |
| `--min-samples` | Windows with fewer samples get `low_samples=1` (default: 20) |
| `--time-column` | Monitor time base, `host_epoch_s` (default) or `nvsmi_epoch_s` |

A line is a point when it is a JSON object with `point_id`, a numeric
`t_start_epoch` and a numeric `t_end_epoch`; every other line, including
non-JSON lines, is ignored. The telemetry window of a point is
`[t_start_epoch + trim_s, t_end_epoch]`, both ends inclusive. The trim drops the
ramp at the start of a point, when clocks and power are still settling.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Output handling

The monitor uses the H200 toolkit's output options:

| Option | Behavior |
| --- | --- |
| `--output-mode file` | Write CSV to a file; this is the default |
| `--output-mode stdout` or `--stdout` | Write CSV to standard output |
| `--output-mode both` or `--both` | Write CSV to a file and standard output |
| `-o`, `--output` | Complete output path (any directory; parents are created) |
| `--output-dir`, `--filename` | Directory and name used when `-o` is omitted (default: `./<UTC>_nvsmi_query.csv`) |
| `--overwrite` | Replace an existing file |
| `--append` | Add rows to an existing file without repeating the header |

Without `--overwrite` or `--append`, an existing destination is rejected.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## CSV reference

### Query monitor fields

Columns appear in this order. Names match the H200 toolkit where the quantity
is the same (`power_w`, `timestamp_utc`, `gpu`).

<details>
  <summary><strong>Show query monitor fields</strong></summary>

| Field | Source | Meaning | Unit |
| --- | --- | --- | --- |
| `host_epoch_s` | wrapper | Host time when the line reached the wrapper (`time.time()`) | Unix epoch seconds |
| `timestamp_utc` | wrapper | `host_epoch_s` in ISO 8601 form | UTC |
| `nvsmi_timestamp` | `timestamp` | NVIDIA-SMI sample time, as printed (host local time) | `YYYY/MM/DD HH:MM:SS.mmm` |
| `nvsmi_epoch_s` | `timestamp` | `nvsmi_timestamp` converted with the host's time zone | Unix epoch seconds, ms resolution |
| `gpu` | `index` | NVIDIA-SMI GPU index | — |
| `power_w` | `power.draw` | Board power, averaged by the driver over about one second | W |
| `power_instant_w` | `power.draw.instant` | Instantaneous board power | W |
| `power_limit_w` | `enforced.power.limit` | Power limit currently enforced | W |
| `sm_clock_mhz` | `clocks.sm` | Current SM clock | MHz |
| `mem_clock_mhz` | `clocks.mem` | Current memory clock | MHz |
| `gpu_temp_c` | `temperature.gpu` | GPU core temperature | °C |
| `mem_temp_c` | `temperature.memory` | HBM temperature | °C |
| `gpu_util_pct` | `utilization.gpu` | Share of the sample period in which a kernel was running | % |
| `clocks_event_reasons_hex` | `clocks_event_reasons.active` | Active reason bitmask, normalized to `0x` plus 16 hex digits | — |
| `clocks_event_reasons` | decoded | Names of the set bits, joined with `\|` (empty when none) | — |
| `reason_gpu_idle` … `reason_display_clock_setting` | decoded | One column per reason: `1` set, `0` clear, empty when the mask is unavailable | — |

</details>

### Clock-event reasons

The bits are NVML's `nvmlClocksEventReason*` constants (`nvml.h`; the older
`nvmlClocksThrottleReason*` names use the same values).

| Bit | Column | NVML constant | Meaning |
| --- | --- | --- | --- |
| `0x001` | `reason_gpu_idle` | `nvmlClocksEventReasonGpuIdle` | Nothing is running; clocks are lowered |
| `0x002` | `reason_applications_clocks_setting` | `nvmlClocksEventReasonApplicationsClocksSetting` | Clocks are held by the application-clocks setting |
| `0x004` | `reason_sw_power_cap` | `nvmlClocksEventReasonSwPowerCap` | The software power-capping algorithm lowers clocks to stay under the power limit |
| `0x008` | `reason_hw_slowdown` | `nvmlClocksThrottleReasonHwSlowdown` | Hardware slowdown (thermal or power brake, a factor of 2 or more) |
| `0x010` | `reason_sync_boost` | `nvmlClocksEventReasonSyncBoost` | Clocks are synchronized with other GPUs in a sync-boost group |
| `0x020` | `reason_sw_thermal_slowdown` | `nvmlClocksEventReasonSwThermalSlowdown` | Software thermal slowdown (GPU or memory temperature above the target) |
| `0x040` | `reason_hw_thermal_slowdown` | `nvmlClocksThrottleReasonHwThermalSlowdown` | Hardware thermal slowdown |
| `0x080` | `reason_hw_power_brake_slowdown` | `nvmlClocksThrottleReasonHwPowerBrakeSlowdown` | External power-brake assertion (for example from the power supply) |
| `0x100` | `reason_display_clock_setting` | `nvmlClocksEventReasonDisplayClockSetting` | Clocks are held by the display clock setting |

Bits outside this set are reported in `clocks_event_reasons` as
`unknown_0x...` and do not get a column.

### Sweep join fields

The output starts with the point's top-level scalar fields (strings, numbers,
booleans as `1`/`0`, `null` as empty; nested objects and lists are left out).
These come first, in this order, when any point has them:

```text
point_id, family, test, active_sms, distinct_sms, unit, tflops, gops, m, n, k,
t_start_epoch, t_end_epoch
```

All other scalar fields follow in alphabetical order. A point field whose name
is also a telemetry column below gets the prefix `point_`. The telemetry
columns come last:

<details>
  <summary><strong>Show sweep join telemetry fields</strong></summary>

| Field | Meaning | Unit |
| --- | --- | --- |
| `window_start_epoch` / `window_end_epoch` | `t_start_epoch + trim_s` and `t_end_epoch` | Unix epoch seconds |
| `samples_used` | Monitor rows of the selected GPU inside the window | count |
| `low_samples` | `1` when `samples_used < --min-samples`, else `0` | — |
| `power_w_median` / `_p10` / `_p90` | Board power statistics | W |
| `power_instant_w_median` / `_p10` / `_p90` | Instantaneous power statistics | W |
| `sm_clock_mhz_median` / `_p10` / `_p90` | SM clock statistics | MHz |
| `mem_clock_mhz_median` | Memory clock median | MHz |
| `power_limit_w_median` | Enforced power limit median | W |
| `gpu_temp_c_max` / `mem_temp_c_max` | Highest GPU and memory temperature | °C |
| `clocks_event_reasons` | Names of every reason seen in the window, joined with `\|` | — |
| `clocks_event_reasons_hex` | Bitwise OR of the window's reason masks | — |
| `sw_power_cap_frac` | Share of samples with `sw_power_cap` set | 0–1 |
| `tflops_per_w` | `tflops / power_w_median`, when the point has a numeric `tflops` | TFLOP/s per W |
| `gops_per_w` | `gops / power_w_median`, when the point has a numeric `gops` | Gop/s per W |

</details>

Each statistic uses only the samples in which that column is not empty. A
window with no samples still produces a row: `samples_used=0`,
`low_samples=1` and empty telemetry.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Units and conversions

With `--format=csv,noheader,nounits`, NVIDIA-SMI prints power in W, clocks in
MHz and temperatures in °C; the values are kept as printed.

Percentiles use linear interpolation between closest ranks, which is NumPy's
default (`method="linear"`) and R's type 7. For `n` sorted values `x[0..n-1]`
and a fraction `q`:

```text
position = (n - 1) * q
p(q)     = x[floor(position)]
           + (x[floor(position) + 1] - x[floor(position)]) * (position - floor(position))
```

The median is `q = 0.5`, so it is the mean of the two middle values for an
even count. Statistics are printed with six significant digits.

`power.draw` is averaged by the driver over about one second, while
`power.draw.instant` is a single reading. With a 100 ms interval, consecutive
`power_w` samples overlap heavily; the default 2 s trim also lets the average
settle after a point starts.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Validation

Run the software tests without a GPU:

```bash
python3 -m unittest discover -s tests -v
```

The 18 tests cover:

- Reason decoding: the NVML bit values, hexadecimal and decimal masks, unknown bits.
- The line parser: complete lines, `[N/A]` and `[Not Supported]`, dropped optional
  fields and malformed lines.
- Percentile arithmetic.
- `sweep_join.py`: window trimming, statistics, efficiency, zero-sample and
  low-sample windows, `--min-samples`, GPU filtering, column order, collisions
  and ignored JSONL lines.
- The monitor end to end, using a stub `nvidia-smi` placed first on `PATH` that
  prints lines at the requested `-lms` interval until it is killed. The tests check
  that rows can be read while the monitor runs, the SIGTERM exit status, the
  header, the dropping of a rejected optional field, the protection of existing
  files, and that killing the monitor with SIGKILL also stops the stub.

The field formats (timestamp layout, `0x`-prefixed 16-digit reason masks,
decimal temperatures) were checked against NVIDIA-SMI `--query-gpu -lms 100`
output captured on an HGX B300. The wrapper itself has not yet been run
against a real GPU.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Known limitations

- **No hardware validation yet.** Before relying on the output, run the monitor
  on the target GPU and confirm that the rows arrive at the requested interval:
  `host_epoch_s - nvsmi_epoch_s` should stay small and roughly constant. If
  NVIDIA-SMI buffers its output when writing to a pipe, rows arrive in bursts
  and `host_epoch_s` is late; in that case join on `--time-column
  nvsmi_epoch_s` instead.
- `nvsmi_epoch_s` is NVIDIA-SMI's host-local time converted with the
  monitoring host's time zone; it has millisecond resolution, and is ambiguous
  for one hour at a daylight-saving change.
- The requested interval is a target. NVIDIA-SMI needs time to query each
  device, and some fields are updated by the driver less often than every
  100 ms, so consecutive rows can repeat values.
- `power_w` is a one-second average (see [Units and conversions](#units-and-conversions)).
  Use `power_instant_w` for short events.
- `utilization.gpu` is the share of time in which any kernel ran, not the
  share of SMs that were busy.
- `-W` stops the sampling loop after that many seconds; the duration is
  approximate.
- The H200 `nvsmi_gpu_monitor.py` (`dmon`) and `nvsmi_combined_monitor.py`
  are not included. The combined monitor runs the H200 NVLink monitor, whose
  parser for `nvidia-smi nvlink --getthroughput d` was validated only on driver
  610 and has not been checked against R620 NVLink 5 output. The `dmon`
  wrapper parses its header generically and may work unchanged, but it is
  limited to one-second sampling and has not been run on R620. Use the
  [H200 toolkit](../cuda13.3_H200/README.md) copies after checking them on the
  target system.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Project layout

```text
cuda13.4_B200-B300/
├── nvsmi_common.py
├── nvsmi_query_monitor.py
├── sweep_join.py
├── tests/
│   └── test_b200_b300_tools.py
└── README.md
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## License

Distributed under the MIT License. See [LICENSE](../../LICENSE) for details.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Acknowledgments

- [NVIDIA-SMI documentation](https://docs.nvidia.com/deploy/nvidia-smi/)
- [NVML clock event reasons](https://docs.nvidia.com/deploy/nvml-api/group__nvmlClocksEventReasons.html)
- README structure inspired by
  [Best-README-Template](https://github.com/othneildrew/Best-README-Template)

<p align="right">(<a href="#readme-top">back to top</a>)</p>
