# Intel Data Center GPU Max Monitor (i915 driver)

`i915_gpu_monitor.py` logs clocks per stack, throttle reasons, energy, average power, temperatures and voltage of
Intel Data Center GPU Max cards (Ponte Vecchio) to CSV. It only reads files that the Linux i915 driver shows in
sysfs. It needs no root, `xpu-smi`, Level Zero or GPU context, and no Python package outside the standard library.

For Arc Pro B-series cards, which use the `xe` driver, this tool does not apply: it lists `i915` cards only.

## Status: not yet validated on hardware

| Check | State |
| --- | --- |
| Unit tests on a simulated sysfs tree, Python 3 on Linux | pass |
| Run on a Data Center GPU Max node | **not done yet** |
| Average power compared with another source | **not done yet** |

The file names come from the i915 driver's sysfs interface. Which of them exist, and which an ordinary user may read,
depends on the kernel, the driver version and the site. Run `--list` first: it names the files that cannot be read.

## Usage

Python 3.9 or newer.

```bash
python3 i915_gpu_monitor.py --list                       # cards, and what cannot be read
python3 i915_gpu_monitor.py -W 10 --stdout               # 10 s to the terminal
python3 i915_gpu_monitor.py -g 0 -w 0.5 -o run.csv       # GPU 0, twice a second, until Ctrl-C
python3 i915_gpu_monitor.py -o run.csv --watch-pid $PID  # until that process has ended
```

| Option | Meaning |
| --- | --- |
| `-g`, `--gpus` | Index or PCI address, several allowed; default all. The index is the order of the PCI addresses and can differ from Level Zero's order |
| `-w`, `--interval` | Seconds between samples, default 1 |
| `-W`, `--duration` | Stop after this many seconds |
| `--watch-pid` | Stop when this process has ended |
| `--cpu` | Run on this CPU only, to stay off the cores of the workload |
| `-o`, `--output` | CSV file; an existing file is kept unless `--overwrite` is given |

SIGINT and SIGTERM end the run after the current sample. Every sample is flushed, so a killed run keeps its rows.

In a batch job, start it detached before the workload:

```bash
setsid -f python3 i915_gpu_monitor.py -o "telemetry-$SLURM_JOB_ID.csv" --watch-pid $$ < /dev/null 2> telemetry.log
exec ./workload
```

## Output

One row per GPU and sample. The columns are found at the start; an empty cell means the value could not be read.

| Column | Source | Unit |
| --- | --- | --- |
| `timestamp_utc`, `epoch_s`, `gpu`, `pci_address` | | |
| `gtN_rps_act_freq_mhz`, `gtN_rps_cur_freq_mhz` | actual and requested core clock of stack N | MHz |
| `gtN_throttle_reason_*` | the driver's throttle flags (`status`, `pl1`, `thermal`, ...) | 0 or 1 |
| `card_energyK_uj`, `gtN_energyK_uj` | hwmon energy counter of the card or of one stack | µJ |
| `card_energyK_average_w`, `gtN_energyK_average_w` | computed: energy difference to the previous sample / time; empty in the first row | W |
| `card_powerK_w`, `card_temperatureK_c`, `card_voltageK_mv` | hwmon, if the driver has them | W, °C, mV |

`FILE.csv.json` holds the PCI addresses, the files that could not be read, the limits (maximum clocks, power limits
in µW, PCIe link) at the start and the end, the number of samples, the worst delay of a sample, the monitor's own CPU
time and why it stopped. If it has no `end`, the monitor was killed.

## Limitations

- An idle stack can report its full clock, so the clock does not show that a stack is working.
- Short dips between two samples are not seen. The energy counter does not miss them; the clocks and throttle flags do.
- There is no engine utilization, memory use, PCIe or Xe Link traffic.

## Tests

```bash
python3 -m unittest tests/test_i915_monitor.py
```
