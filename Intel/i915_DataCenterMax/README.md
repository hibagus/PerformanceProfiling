# Intel Data Center GPU Max Monitor (i915 driver)

`i915_gpu_monitor.py` logs clocks per stack, throttle reasons, energy and average power of
Intel Data Center GPU Max cards (Ponte Vecchio) to CSV. It only reads files that the Linux i915 driver shows in
sysfs; temperatures and voltage are added if the driver has them. It needs no root, `xpu-smi`, Level Zero or GPU context, and no Python package outside the standard library.

For Arc Pro B-series cards, which use the `xe` driver, use the [Arc Pro B70 toolkit](../xe_ArcProB70/README.md): this tool lists `i915` cards only.

## Validation

Checked on 2026-12-29 with data of one batch job on a node with four Data Center GPU Max cards (device `0x0bd5`):

| Check | Result |
| --- | --- |
| An earlier version of this script ran on the node next to a GPU workload, as an ordinary user, 1 s interval | 274 samples per card, 0.999 to 1.001 s apart, no value missing |
| Power from the energy counters on that node | unused cards 293 to 296 W, the used card up to 544 W, power limit 600 W |
| Clocks against a separate log of the same job | the same drop to 1400 and 1350 MHz on the stack that was busy |
| This version on a sysfs tree rebuilt from that node's file names, with every sample replayed | all 29,592 raw values and 3,276 power values right |
| Unit tests on a simulated sysfs tree | pass |

Not checked: this version itself on a real node, and the power against another source.

On that node the driver showed clocks, throttle reasons, energy (card and each stack) and limits, all readable without
root, but **no temperature and no voltage**. Other kernels and sites can differ: `--list` names what cannot be read.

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
./workload
```

Here `$$` is the job script. Slurm ends the monitor together with the job, so the `.json` then has no `end` record; the
CSV is complete up to that moment. To get the record as well, give the monitor the workload's PID instead:

```bash
./workload & pid=$!
setsid -f python3 i915_gpu_monitor.py -o "telemetry-$SLURM_JOB_ID.csv" --watch-pid $pid < /dev/null 2> telemetry.log
wait $pid; code=$?
sleep 3; exit $code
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
- PCIe link speed and width in the `.json` read 2.5 GT/s x1 on that node: do not take them for the link of the slot.
- There is no engine utilization, memory use, PCIe or Xe Link traffic.

## Tests

```bash
python3 -m unittest tests/test_i915_monitor.py
```
