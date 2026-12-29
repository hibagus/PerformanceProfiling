<a id="readme-top"></a>

<div align="center">

# Intel Arc Pro B70 Monitoring Toolkit

### Power, temperature, clock, throttle, idle and VRAM telemetry with the Linux xe driver

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Driver](https://img.shields.io/badge/Linux-xe%20driver-0071C5?logo=intel&logoColor=white)](#tested-environment)
[![Platform](https://img.shields.io/badge/Intel-Arc%20Pro%20B70-0071C5?logo=intel&logoColor=white)](#tested-environment)

A dependency-free Python collector that runs next to a benchmark, needs no root, starts no work on the GPU, and
writes one CSV row per card and sample.

[Get started](#getting-started) · [Usage](#usage) · [CSV reference](#csv-reference) · [Effect on the GPU](#effect-on-the-gpu-and-overhead)

</div>

<details>
  <summary>Table of contents</summary>
  <ol>
    <li><a href="#about-the-project">About the project</a></li>
    <li><a href="#getting-started">Getting started</a></li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#output-handling">Output handling</a></li>
    <li><a href="#csv-reference">CSV reference</a></li>
    <li><a href="#effect-on-the-gpu-and-overhead">Effect on the GPU and overhead</a></li>
    <li><a href="#validation">Validation</a></li>
    <li><a href="#known-limitations">Known limitations</a></li>
    <li><a href="#project-layout">Project layout</a></li>
    <li><a href="#license">License</a></li>
  </ol>
</details>

## About the project

| File | Purpose |
| --- | --- |
| `b70_gpu_monitor.py` | The collector: sampling, CSV, summary, wrapped commands |
| `b70_common.py` | Options, output files, sysfs access, card discovery |
| `b70_sources.py` | Sources that are not sysfs files: xe ioctl (VRAM), perf PMU (engines), Level Zero Sysman |
| `tests/` | Tests on a fake sysfs tree; they need no GPU |

### Tested environment

| Component | Version or configuration |
| --- | --- |
| GPU | 2 × Intel Arc Pro B70 (PCI device `8086:e223`) |
| Operating system | Ubuntu 25.10, kernel 6.17.0, `xe` driver |
| Python | 3.13.7 on the GPU host; the tests also ran on 3.12.3 |
| Level Zero loader / GPU driver | 1.37.0 / 26.40.40196.8 (used only with `--sysman`) |
| User | not root, member of the `render` group; `kernel.perf_event_paranoid` = 4 |

The tool was tested on idle cards and with one LLM inference workload on one card. Its power values were not compared
with an external power meter. Other Intel GPUs were not tested.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Getting started

```bash
git clone https://github.com/hibagus/PerformanceProfiling.git
cd PerformanceProfiling/Intel/xe_ArcProB70
python3 b70_gpu_monitor.py --list
python3 b70_gpu_monitor.py -W 5 --stdout
```

### Permissions

| Source | Columns | Needs | On the tested host, without root |
| --- | --- | --- | --- |
| sysfs of the xe driver | everything not named below | nothing | works |
| xe device query on `/dev/dri/renderD*` | `vram_*` | membership of the group that owns the node (`render`) | works |
| xe perf PMU | `engine_*` | a lower `kernel.perf_event_paranoid`, `CAP_PERFMON` or root | refused |
| Level Zero Sysman (`--sysman`) | `memory_*_gb_s`, `pcie_*x_gb_s` | read access to `/sys/class/intel_pmt/telem*/telem` (root only by default) | refused |

A source that cannot be opened is named once on standard error, and its cells stay empty.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Usage

**Around a command.** Sampling starts just before the command and ends when it exits. The collector returns the
command's exit code.

```bash
python3 b70_gpu_monitor.py -o runs/triad.csv -- ./benchmark --size 1G
```

**Started and stopped by a script.** Ctrl-C, `kill -INT` or `kill -TERM` stops the collector. It then takes a last
sample, writes the CSV and the summary, and returns 0.

```bash
python3 b70_gpu_monitor.py -o runs/triad.csv &
monitor=$!
./benchmark --size 1G
kill -INT "$monitor"; wait "$monitor"
```

**For a fixed time, on one card:**

```bash
python3 b70_gpu_monitor.py -g 0 -W 60 --output-dir runs
```

| Option | Meaning |
| --- | --- |
| `-g`, `--gpus` | Index or PCI address, several allowed (`-g 0 1`, `-g 0000:03:00.0`). Default: all cards |
| `-w`, `--interval` | Sampling interval in seconds. Default 0.1 |
| `-W`, `--duration` | Stop after this many seconds. Not allowed together with a command |
| `--slow-interval` | Seconds between reads of the fan and the PCIe link. Default 2 |
| `--sysman` | Also try Level Zero Sysman. Off by default: it added nothing for a normal user on the tested host |
| `--stdout`, `--both`, `--output-mode` | Write to standard output, or to both. Default: file |
| `-o`, `--output-dir`, `--filename` | Output file, or directory and name |
| `--summary-output` | Summary file. Default: the CSV's name with `_summary.csv` |
| `--overwrite`, `--append` | What to do with existing files. Default: refuse |
| `--list` | Show index, PCI address, DRM card, render node, device ID and host link, then exit |

### Card index

Index 0 is the card with the lowest PCI address, and so on. This is **not** the number in `/sys/class/drm/cardN`, and
it need not be the order in which Level Zero or SYCL list the devices: on the tested host both orders were the
reverse. Use the `bdf` column to match a card with a benchmark's device. All cards bound to the `xe` driver are used,
except integrated graphics at PCI address `0000:00:02.0`.

### Wrapped commands and signals

- SIGINT, SIGTERM and SIGHUP are forwarded to the command's process group. The collector keeps sampling until the
  command has ended, however long that takes. It does not follow up with SIGKILL.
- The command runs in its own session, so Ctrl-C reaches it once. It cannot read from the terminal's keyboard.
- If the command exits but leaves processes in its group, they get SIGTERM, and SIGKILL after 10 s.
- If the collector itself is killed, the kernel sends SIGTERM to the command.
- Exit codes: the command's own; 128 + n if signal n ended it; 127 or 126 if it could not be started; 2 for a usage
  error, in which case the command was not started.
- If no card is found or the output cannot be written during the run, the command still runs to its end.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Output handling

Every sample is flushed to the operating system when it is taken, so a crash of the collector loses at most the
sample in progress. Diagnostics go to standard error. An output that fails (full disk, closed pipe) is reported once
and dropped; without a wrapped command the exit status is then 1.

Deadlines are absolute (start + k × interval), so the sampling does not drift. A deadline that passed while the
previous sample was still being taken is skipped and counted in `missed_deadlines`.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## CSV reference

**An empty cell means that the value was not read or could not be read.** It never stands for 0, and an old value is
never repeated.

Paths are relative to the card's PCI device directory; `gtN` is `tile0/gtN`. `gt0` holds the render, compute and copy
engines, `gt1` the media engines.

| Column | Unit | Source and meaning |
| --- | --- | --- |
| `timestamp_epoch`, `timestamp_utc` | s, ISO 8601 | Wall clock at the energy reading. Same names and formats as in the other toolkits |
| `timestamp_monotonic` | s | `CLOCK_MONOTONIC` at the same moment |
| `interval_seconds` | s | Measured time since the card's previous sample |
| `sample`, `missed_deadlines` | count | Sample number from 0; deadlines skipped so far |
| `gpu`, `bdf`, `drm_card` | | Card index, PCI address, DRM name |
| `runtime_status` | | `power/runtime_status`, read before anything else: `active`, `suspended`, ... |
| `power_w` | W | Board power: increase of `energy_card_uj` / measured time |
| `package_power_w` | W | GPU package power: the same from `energy_package_uj` |
| `power_limit_w` | W | hwmon `power1_cap`, the board power limit |
| `energy_card_uj`, `energy_package_uj` | µJ | hwmon `energyN_input` with the label `card` or `pkg`, raw |
| `gpu_temperature_c`, `memory_temperature_c` | °C | hwmon `tempN_input` with the label `pkg` or `vram` |
| `fan_rpm` | rpm | hwmon `fan1_input`, only every `--slow-interval` |
| `gtN_act_mhz` | MHz | `gtN/freq0/act_freq`. 0 is the driver's value for a sleeping GT |
| `gtN_req_mhz` | MHz | `gtN/freq0/cur_freq`, the requested frequency. Read only if `gtN_act_mhz` is above 0 |
| `gtN_throttled` | 0/1 | `gtN/freq0/throttle/status` |
| `gtN_throttle_reasons` | | Names of the active `throttle/reason_*` files, separated by spaces. `unknown` if none was set any more |
| `gtN_idle_pct` | % | Increase of the idle residency / measured time |
| `gtN_idle_residency_ms` | ms | `gtN/gtidle/idle_residency_ms`, raw |
| `vram_used_mib`, `vram_total_mib` | MiB | xe device query: VRAM of the whole card, all processes together |
| `pcie_link_gt_s`, `pcie_link_width` | GT/s, lanes | Link to the host, only every `--slow-interval`; see below |
| `engine_ccs_pct`, `engine_rcs_pct`, `engine_bcs_pct` | % | xe PMU, active / total ticks of compute, render and copy engine 0 of gt0 |
| `memory_read_gb_s`, `memory_write_gb_s` | 10⁹ B/s | Sysman memory bandwidth counters |
| `pcie_rx_gb_s`, `pcie_tx_gb_s` | 10⁹ B/s | Sysman PCIe counters |
| `read_ms` | ms | How long this card's sample took |

The `engine_*`, `memory_*_gb_s` and `pcie_*x_gb_s` columns were always empty on the tested host. Their code was only
tested on artificial counter values, so check them before use.

**Power.** The first sample has no power. The cell is also empty if the counter went backwards (wrap or reset), or if
it did not move since the last sample; the next power value then covers the whole time since the last change, so no
energy is lost. It is empty as well for a last interval shorter than half the nominal one.

**Fan.** The driver counts fan pulses and divides by the time since anybody last read the file. Short intervals
therefore give coarse values: at 0.1 s one card read either 0 or 595 rpm, at 2 s 149 to 179 rpm. A second program that
reads the fan shortens the interval for both.

**PCIe link.** The B70 has a PCIe switch on the board. The GPU's own link files show 2.5 GT/s x1, and so does the
switch port next to it. The link to the host is at the switch's upstream port (32 GT/s x16 on the tested host), which
is the one that the tool reads. If there is no such switch, it reads the GPU's own files.

### Summary CSV

One row per card. With a wrapped command it covers the command's run.

| Column | Meaning |
| --- | --- |
| `start_utc`, `end_utc`, `seconds`, `samples`, `missed_deadlines` | Extent of the run |
| `energy_j`, `package_energy_j` | Sum of the counter increases |
| `power_mean_w`, `package_power_mean_w` | That energy / the time it covers |
| `power_max_w`, `package_power_max_w` | Highest value of one sample; see [Update rates](#update-rates) |
| `gpu_temperature_*_c`, `memory_temperature_*_c` | Mean and maximum of the samples |
| `gt0_act_mean_mhz` | Mean of all samples, with 0 for a sleeping GT |
| `gt0_act_mean_awake_mhz` | Mean of the samples above 0 |
| `gt0_idle_pct` | Idle share over the run |
| `throttled_pct`, `throttle_reasons` | Share of the samples in which gt0 was throttled, in total and per reason |
| `vram_used_max_mib` | Highest sampled VRAM use |
| `gtN_min_mhz`, `gtN_max_mhz` | Frequency limits, read once before the run |
| `power_limit_w`, `command_exit_code` | Last power limit; exit code of the command |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Effect on the GPU and overhead

All numbers are from the two idle cards. Card A had no display output. Card B had an enabled display output and the
text console.

### Sampling keeps an idle card from being suspended

The driver suspends an unused card after 1 s (PCI state D3hot). Any sensor read resumes it. The collector therefore
**changes the state of an idle card** at intervals up to about 1 s. Each value below is over 20 s, measured twice:

| | Card A: board power | suspended | gt0 idle | Card B: board power | suspended | gt0 idle |
| --- | --- | --- | --- | --- | --- | --- |
| Two reads, at the start and the end | 36.0 / 35.7 W | 82 / 89 % | 100 / 100 % | 14.4 / 14.4 W | 0 / 0 % | 88 / 88 % |
| Collector at 0.1 s | 5.6 / 5.5 W | 0 / 0 % | 100 / 100 % | 15.0 / 14.2 W | 0 / 0 % | 88 / 89 % |
| Energy counters only, every 0.8 s (one run) | 5.0 W | 0 % | 100 % | 14.9 W | 0 % | 87 % |

- Card A drew *more* power while suspended, according to its energy counter. The VRAM temperature points the same way:
  38 to 40 °C at the end of the suspended phases, 34 to 36 °C after sampling. There was no external power meter.
- An idle power measured with this tool is that of an awake, idle card (about 5.5 W here), not that of a card left
  alone (about 36 W here). State which one you mean.
- Against the slow 0.8 s reads, sampling at 0.1 s cost about 0.5 W on card A. On card B the difference was within the
  variation between runs.
- gt0 stayed in its idle state while being sampled: no loss of idle residency was visible.
- The first read of a suspended card took about 70 ms. The collector does this read before its first sample.
- With an interval above 1 s the card is suspended and resumed between samples, which `runtime_status` then shows.

A benchmark that keeps the GPU busy also keeps it awake. With an LLM inference benchmark on card A, no slowdown was
visible: a 4096-token prompt took 850.9 ms with the collector and 849.7 ms without it, and 128 generated tokens took
1087.1 ms in both cases (mean of two program runs each, single prompt times from 847.9 to 854.4 ms).

### Reads that are avoided

- `cur_freq` (requested frequency) makes the driver wake the GT. Reading it every 0.1 s raised the idle power of card A
  from about 5 W to between 8 and 10 W. It is read only while the GT is awake.
- `min_freq` and `max_freq` took about 0.5 to 0.8 ms per file and raised idle power slightly. They are read once,
  before the run.
- The render node is opened once. Closing it took about 14 ms on card B.

### Cost

| At the default interval, two cards | |
| --- | --- |
| Time to sample one card, median / longest | A: 1.1 / 1.7 ms, B: 0.6 / 1.4 ms |
| CPU time | 0.41 to 0.43 s in a 20 s run, start included: about 2 % of one core |
| Memory | 17 MB resident |
| Missed deadlines | none in 20 s at 0.1 s, none in 5 s at 0.02 s |

Under load, over 34 inference runs with 12368 samples of card A: median 0.8 ms per sample, 99 % within 1.4 ms, longest
13.4 ms, and no missed deadline at 0.1 s.

### Update rates

| Value | Observed on idle cards |
| --- | --- |
| Energy counters, read without pause | a new value about every 2 ms (0.9 to 4.1 ms) |
| Energy counters, read every 0.1 s | uneven steps: on card A about 0.55 J (board), and 6 to 11 % of the samples found no change |
| Idle residency | every 1 ms, in steps of 1 ms |
| Actual frequency | gt0 of card B changed about 2000 times per second between 0 and 400 MHz; the value is a momentary one |
| Temperatures | steps of 1 °C (package) and 2 °C (VRAM) |

- 0.1 s is the default because the counters update much faster than that, and one step of the idle residency is then
  1 % of the interval.
- On an idle card the energy steps make single power values jump, for example between 0.2 and 16 W at a mean of 5.5 W.
  There, use the mean power and the energy; `power_max_w` says little.
- Under load, both energy counters had a new value in every one of 2813 samples above 50 W at 0.1 s.
- In phases of 1.6 to 3.3 s above 200 W with the `pl2` throttle reason set in 41 to 68 % of the samples, the mean board power was
  231 to 235 W, next to the card's limit of 230 W. Single samples still spread by 6 to 10 W (standard deviation).
- `gtN_idle_pct` can exceed 100 % by a step of the counter.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Validation

```bash
python3 -m unittest discover -s tests -v
```

The 30 tests build a fake sysfs tree. They cover power from energy, wraps and gaps, missing files, throttle names,
card order and selection, the PCIe link, signals, exit codes, and commands that leave processes behind.

On the GPU host, without load: `--list`, runs with `--duration`, a wrapped command that exits with 7, and a stop by
SIGINT. After these runs, two details changed that were tested on the fake tree only: no power value for a short last
interval, and SIGHUP stays ignored under `nohup`.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Known limitations

- Nothing has been compared with a loaded GPU or an external power meter yet, including `vram_used_mib` and the
  throttle reasons.
- Without extra permissions there is no memory bandwidth, PCIe throughput or engine activity. The share of time in
  which gt0 is not idle (100 − `gt0_idle_pct`) is the nearest replacement.
- PCIe replay counters are not collected: Sysman reported that the card has none.
- Frequency and throttle state are momentary values. Events between two samples are missed.
- `perf_event_open` is implemented for x86-64 only.
- Integrated graphics are left out by their PCI address, not by a property of the device.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Project layout

```text
Intel/xe_ArcProB70/
├── b70_common.py
├── b70_gpu_monitor.py
├── b70_sources.py
├── README.md
└── tests/
    └── test_b70_monitor.py
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## License

Distributed under the MIT License. See [LICENSE](../../LICENSE) for details.

<p align="right">(<a href="#readme-top">back to top</a>)</p>
