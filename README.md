<a id="readme-top"></a>

<div align="center">

# Performance Profiling Utilities

### Lightweight telemetry for accelerator servers

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platforms](https://img.shields.io/badge/AMD%20%7C%20Intel%20%7C%20NVIDIA%20%7C%20Tenstorrent%20%7C%20Mellanox%20%7C%20Slurm%20%7C%20Dell-555?logo=linux&logoColor=white)](#tool-catalog)
[![Contributions](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)](#contributing)

Small, inspectable tools for collecting CPU, GPU, interconnect, network, and
platform telemetry without deploying a full monitoring stack.

[Get started](#getting-started) · [Browse tools](#tool-catalog) · [Choose a monitor](#choosing-a-monitor) · [Contribute](#contributing)

</div>

<details>
  <summary>Table of contents</summary>
  <ol>
    <li><a href="#about-the-project">About the project</a></li>
    <li><a href="#getting-started">Getting started</a></li>
    <li><a href="#tool-catalog">Tool catalog</a></li>
    <li><a href="#choosing-a-monitor">Choosing a monitor</a></li>
    <li><a href="#output-and-data-handling">Output and data handling</a></li>
    <li><a href="#compatibility-and-support">Compatibility and support</a></li>
    <li><a href="#project-layout">Project layout</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

## About the project

Performance Profiling Utilities is a collection of focused monitoring scripts,
parsers, and counter configurations for accelerator servers. The tools record
vendor telemetry alongside benchmarks or applications and produce CSV suitable
for later analysis.

The actively maintained toolkits cover:

- AMD Instinct GPU telemetry, PCIe bandwidth, and peer-to-peer xGMI traffic.
- NVIDIA H200 GPU telemetry, PCIe throughput, and physical-link NVLink traffic.
- Intel CPU, cache, memory, power, PCIe IIO, and UPI counters.
- Intel Data Center GPU Max clocks, throttle reasons, energy and power from the i915 driver, without root.
- Intel Arc Pro B70 GPU power, temperature, clocks, throttling, idle residency and VRAM use, without root.
- InfiniBand port throughput from the Linux RDMA sysfs counters.
- Tenstorrent Blackhole power, clocks, firmware telemetry, PCIe traffic and per-link Ethernet traffic,
  read without instrumenting kernels or changing the cards' power state.
- Multi-node Slurm jobs: one monitor per node and per-run link summaries.

Older utilities for AMD EPYC, previous NVIDIA collectors, Mellanox InfiniBand,
and Dell iDRAC are retained under `legacy/` for reference and reproducibility.
Always consult the README nearest to a tool because requirements and counter
semantics vary by platform.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Getting started

Clone the repository:

```bash
git clone https://github.com/hibagus/PerformanceProfiling.git
cd PerformanceProfiling
```

### AMD ROCm and MI300X

Choose the toolkit that matches the installed ROCm and AMD-SMI stack:

| Environment | Toolkit | Notes |
| --- | --- | --- |
| ROCm 7.2.0 / AMD-SMI 26.2.1 | [`AMD/rocm7.2-Mi300X`](AMD/rocm7.2-Mi300X/README.md) | Corrects the host-specific raw xGMI peer-counter labels and retains their raw identities |
| ROCm 10.0 / AMD-SMI 27.0 | [`AMD/rocm10.0-Mi300X`](AMD/rocm10.0-Mi300X/README.md) | Uses the peer labels exposed by the validated ROCm 10 environment |

```bash
cd AMD/rocm7.2-Mi300X
python3 amdsmi_combined_monitor.py --help
python3 amdsmi_combined_monitor.py -g 0 -w 1 -W 5
```

See the [ROCm 7.2 MI300X monitoring guide](AMD/rocm7.2-Mi300X/README.md) or
[ROCm 10 MI300X monitoring guide](AMD/rocm10.0-Mi300X/README.md) for the
matching installation, CSV schemas, counter semantics, units, and validation
results. Do not interchange the xGMI peer-label assumptions between versions.

### NVIDIA CUDA and H200

```bash
cd NVIDIA/cuda13.3_H200
python3 nvsmi_combined_monitor.py --help
python3 nvsmi_combined_monitor.py -g 0 -w 1 -W 5
```

See the [CUDA 13.3 H200 monitoring guide](NVIDIA/cuda13.3_H200/README.md) for
the `nvidia-smi dmon` schema, NVLink counter calculations, capacity choices,
CSV fields, and the validated eight-GPU TransferBench matrix.

### Tenstorrent Blackhole

```bash
cd Tenstorrent/kmd2.12_Blackhole
python3 tt_card_monitor.py --list
python3 tt_card_monitor.py -w 0.1 -W 60 --stdout          # sysfs only: power, clocks, PCIe
python3 tt_arc_telemetry_monitor.py --dump -c 0           # every firmware telemetry tag
python3 tt_eth_bw_monitor.py --links                      # Ethernet topology and totals
python3 tt_eth_bw_monitor.py -w 0.1 -W 60 --stdout        # per-link bandwidth and FEC
```

See the [Blackhole monitoring guide](Tenstorrent/kmd2.12_Blackhole/README.md) for how each source is read
(sysfs, or the driver's NoC-read ioctl on a power-neutral descriptor), counter units, CSV fields and the
validation on a 4-card p150b server. Requires tt-kmd 2.12 or newer.

### Intel Arc Pro B70

```bash
cd Intel/xe_ArcProB70
python3 b70_gpu_monitor.py --list
python3 b70_gpu_monitor.py -W 5 --stdout
python3 b70_gpu_monitor.py -o runs/bench.csv -- ./benchmark   # sample while a command runs
```

See the [Arc Pro B70 monitoring guide](Intel/xe_ArcProB70/README.md) for the CSV fields, the permissions of each
source, the measured overhead, and how sampling changes the power state of an idle card.

### InfiniBand and Slurm jobs

```bash
python3 Mellanox/sysfs_mlx5/ib_port_bw_monitor.py --list
python3 Mellanox/sysfs_mlx5/ib_port_bw_monitor.py -w 0.1 -W 10 --stdout
```

Inside a Slurm job, start one monitor per node, mark each run, and summarize
the links per run; see the [Slurm job link monitor](Slurm/job_link_monitor/README.md)
and its `example_job.sbatch`.

### Intel PCM

Choose the directory matching the processor generation:

| Processor | Toolkit |
| --- | --- |
| Emerald Rapids, including Xeon Platinum 8570 | [`Intel/pcm202604_emeraldrapids`](Intel/pcm202604_emeraldrapids/README.md) |
| Sapphire Rapids | [`Intel/pcm202604_sapphirerapids`](Intel/pcm202604_sapphirerapids/README.md) |

```bash
cd Intel/pcm202604_emeraldrapids
python3 pcm_iio_monitor.py --help
python3 pcm_iio_monitor.py --duration 5
```

See the [Emerald Rapids Intel PCM monitoring guide](Intel/pcm202604_emeraldrapids/README.md)
for PCM 202604 build instructions, binary discovery, permissions, monitor
selection, the validated Dell PowerEdge XE9680L CPU/GPU-to-IIO topology, and
CUDA TransferBench validation workflows.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Tool catalog

### Current toolkits

| Platform | Tool | Purpose |
| --- | --- | --- |
| AMD ROCm 7.2 / MI300X | [`amdsmi_combined_monitor.py`](AMD/rocm7.2-Mi300X/README.md#combined-monitor) | Collect and merge GPU telemetry with logically remapped peer xGMI utilization |
| AMD ROCm 7.2 / MI300X | [`amdsmi_gpu_monitor.py`](AMD/rocm7.2-Mi300X/README.md#gpu-telemetry-monitor) | Validated temperature, power, clocks, utilization, VRAM, and aggregate PCIe bandwidth |
| AMD ROCm 7.2 / MI300X | [`amdsmi_xgmi_bw_monitor.py`](AMD/rocm7.2-Mi300X/README.md#xgmi-bandwidth-monitor) | Per-peer xGMI bandwidth with corrected logical and preserved raw peer identities |
| AMD ROCm 10.0 / MI300X | [`amdsmi_combined_monitor.py`](AMD/rocm10.0-Mi300X/README.md#combined-monitor) | Collect and merge GPU telemetry with peer xGMI utilization |
| AMD ROCm 10.0 / MI300X | [`amdsmi_gpu_monitor.py`](AMD/rocm10.0-Mi300X/README.md#gpu-telemetry-monitor) | Temperature, power, clocks, utilization, VRAM, and aggregate PCIe bandwidth |
| AMD ROCm 10.0 / MI300X | [`amdsmi_xgmi_bw_monitor.py`](AMD/rocm10.0-Mi300X/README.md#xgmi-bandwidth-monitor) | Per-peer xGMI bandwidth and utilization |
| NVIDIA CUDA 13.3 / H200 | [`nvsmi_combined_monitor.py`](NVIDIA/cuda13.3_H200/README.md#combined-monitor) | Collect and merge GPU telemetry with aggregate physical-link NVLink utilization |
| NVIDIA CUDA 13.3 / H200 | [`nvsmi_gpu_monitor.py`](NVIDIA/cuda13.3_H200/README.md#gpu-telemetry-monitor) | Power, temperature, utilization, clocks, memory, ECC, and PCIe telemetry |
| NVIDIA CUDA 13.3 / H200 | [`nvsmi_nvlink_bw_monitor.py`](NVIDIA/cuda13.3_H200/README.md#nvlink-bandwidth-monitor) | Per-physical-link NVLink bandwidth and utilization from cumulative counters |
| Tenstorrent Blackhole / tt-kmd 2.12 | [`tt_card_monitor.py`](Tenstorrent/kmd2.12_Blackhole/README.md#csv-fields) | Power, clocks, temperature, limits and PCIe bandwidth per card, from sysfs only |
| Tenstorrent Blackhole / tt-kmd 2.12 | [`tt_arc_telemetry_monitor.py`](Tenstorrent/kmd2.12_Blackhole/README.md#csv-fields) | All firmware telemetry tags: board input power, clock-limiting arbiter, GDDR temperatures, Ethernet link state |
| Tenstorrent Blackhole / tt-kmd 2.12 | [`tt_eth_bw_monitor.py`](Tenstorrent/kmd2.12_Blackhole/README.md#csv-fields) | Per-link Ethernet bandwidth, utilization, frame and FEC counters from the MAC counters |
| Intel Arc Pro B70 / Linux xe | [`b70_gpu_monitor.py`](Intel/xe_ArcProB70/README.md#csv-reference) | Board and package power, temperatures, clocks, throttle reasons, idle residency and VRAM use per card, no root needed |
| Linux RDMA sysfs / mlx5 | [`ib_port_bw_monitor.py`](Mellanox/sysfs_mlx5/README.md) | Per-port InfiniBand Rx/Tx bandwidth and utilization, no root needed |
| Slurm | [`node_link_monitor.py`](Slurm/job_link_monitor/README.md) | One task per node: InfiniBand, NVLink and `dmon` monitors until a stop file |
| Slurm | [`run_marker.py`](Slurm/job_link_monitor/README.md#usage) | Start/end markers per run, or wrap a command between them |
| Slurm | [`window_summary.py`](Slurm/job_link_monitor/README.md#summary-csv) | Bytes, mean and peak rates per host, link and run window |
| Intel Data Center GPU Max / Linux i915 | [`i915_gpu_monitor.py`](Intel/i915_DataCenterMax/README.md) | Clocks per stack, throttle reasons, energy, average power and limits from sysfs only, no root needed |
| Intel PCM 202604 / Emerald Rapids | [`pcm_cpu_monitor.py`](Intel/pcm202604_emeraldrapids/README.md#choosing-a-monitor) | CPU, cache, memory, power, and UPI telemetry |
| Intel PCM 202604 / Emerald Rapids | [`pcm_cpu_iio_combined_monitor.py`](Intel/pcm202604_emeraldrapids/README.md#combined-cpu-and-iio-monitor) | Concurrent CPU/UPI and IIO telemetry in one timestamp-aligned CSV |
| Intel PCM 202604 / Emerald Rapids | [`pcm_pcie_monitor.py`](Intel/pcm202604_emeraldrapids/README.md#limits-of-pcm-pcie) | Approximate socket-level PCIe transaction activity |
| Intel PCM 202604 / Emerald Rapids | [`pcm_iio_monitor.py`](Intel/pcm202604_emeraldrapids/README.md#why-pcm-iio-is-preferred-for-gpu-traffic) | PCIe bandwidth by socket, IIO stack, root port, and device |
| Broadcom G4XTOOLS 4.14 / PEX89000 | [`g4x_perf_monitor.py`](Broadcom/g4xtools4.14_pex89000/README.md) | Per-port PCIe switch bandwidth, utilization, TLP counters and switch-port → GPU/root-port map |
| NVIDIA DCGM 4.8 / NVSwitch | [`dcgm_fabric_monitor.py`](NVIDIA/dcgm4.8_nvswitch/README.md) | Per-NVSwitch TX/RX bytes/s, temperature and power; per-GPU NVLink/PCIe bytes and activity (DCGM profiling) |
| Intel PCM 202604 / Emerald Rapids | [`validate_pcm_transferbench.py`](Intel/pcm202604_emeraldrapids/README.md#controlled-validation) | Focused CUDA PCIe, IIO, and UPI validation cases |
| Intel PCM 202604 / Emerald Rapids | [`validate_pcm_cpu_gpu_matrix.py`](Intel/pcm202604_emeraldrapids/README.md#full-cpu-to-gpu-matrix) | Complete CPU-NUMA × GPU × direction validation matrix |
| Intel PCM 202604 / Sapphire Rapids | [`pcm_cpu_monitor.py`](Intel/pcm202604_sapphirerapids/README.md#choosing-a-monitor) | CPU, cache, memory, power, and UPI telemetry |
| Intel PCM 202604 / Sapphire Rapids | [`pcm_cpu_iio_combined_monitor.py`](Intel/pcm202604_sapphirerapids/README.md#combined-cpu-and-iio-monitor) | Concurrent CPU/UPI and IIO telemetry in one timestamp-aligned CSV |
| Intel PCM 202604 / Sapphire Rapids | [`pcm_pcie_monitor.py`](Intel/pcm202604_sapphirerapids/README.md#limits-of-pcm-pcie) | Approximate socket-level PCIe transaction activity |
| Intel PCM 202604 / Sapphire Rapids | [`pcm_iio_monitor.py`](Intel/pcm202604_sapphirerapids/README.md#why-pcm-iio-is-preferred-for-gpu-traffic) | PCIe bandwidth by socket, IIO stack, root port, and device |
| Intel PCM 202604 / Sapphire Rapids | [`validate_pcm_transferbench.py`](Intel/pcm202604_sapphirerapids/README.md#controlled-validation) | Focused PCIe, IIO, and UPI validation cases |
| Intel PCM 202604 / Sapphire Rapids | [`validate_pcm_cpu_gpu_matrix.py`](Intel/pcm202604_sapphirerapids/README.md#full-cpu-to-gpu-matrix) | Complete CPU-NUMA × GPU × direction validation matrix |

### Legacy utilities

These tools may assume a fixed device count, filename convention, counter
layout, or topology. Review and validate them on the target system before use.

| Platform | Utility | Primary dependency |
| --- | --- | --- |
| AMD EPYC Milan | [`AMD_EPYC_Milan_PCIe_xGMI_MEM_BW_Monitor`](AMD/legacy/AMD_EPYC_Milan_PCIe_xGMI_MEM_BW_Monitor/README.md) | AMD uProf PCM |
| AMD ROCm-SMI | Parsers under `AMD/legacy/AMD_ROCM_SMI/` | Python, pandas, NumPy |
| NVIDIA PCIe | `NVIDIA/legacy/NVIDIA_PCIe_Throughput_Counter/` | Bash, `nvidia-smi` |
| NVIDIA NVLink | [`NVLink_Throughput_Counter`](NVIDIA/legacy/NVLink_Throughput_Counter/README.md) | Bash, `nvidia-smi` |
| Mellanox InfiniBand | [`Mellanox_Infiniband_Throughput_Counter`](Mellanox/legacy/Mellanox_Infiniband_Throughput_Counter/README.md) | Bash, Linux InfiniBand sysfs |
| Dell iDRAC | `Dell/legacy/IDRAC_Fan_Speed/idrac-fan-speed-parser.py` | Python, pandas, NumPy |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Choosing a monitor

| Measurement goal | Recommended starting point |
| --- | --- |
| AMD ROCm 7.2 GPU power, temperature, clocks, utilization, VRAM, and PCIe | [`amdsmi_gpu_monitor.py`](AMD/rocm7.2-Mi300X/README.md#gpu-telemetry-monitor) |
| AMD ROCm 7.2 GPU-to-GPU xGMI bandwidth | [`amdsmi_xgmi_bw_monitor.py`](AMD/rocm7.2-Mi300X/README.md#xgmi-bandwidth-monitor) |
| Combined AMD ROCm 7.2 GPU and xGMI telemetry | [`amdsmi_combined_monitor.py`](AMD/rocm7.2-Mi300X/README.md#combined-monitor) |
| AMD ROCm 10 GPU or xGMI telemetry | [ROCm 10 MI300X toolkit](AMD/rocm10.0-Mi300X/README.md#usage) |
| NVIDIA H200 power, temperature, utilization, clocks, memory, and PCIe | [`nvsmi_gpu_monitor.py`](NVIDIA/cuda13.3_H200/README.md#gpu-telemetry-monitor) |
| NVIDIA H200 physical-link NVLink bandwidth | [`nvsmi_nvlink_bw_monitor.py`](NVIDIA/cuda13.3_H200/README.md#nvlink-bandwidth-monitor) |
| Combined NVIDIA H200 GPU and NVLink telemetry | [`nvsmi_combined_monitor.py`](NVIDIA/cuda13.3_H200/README.md#combined-monitor) |
| Intel Data Center GPU Max clocks, throttling, energy and power | [`i915_gpu_monitor.py`](Intel/i915_DataCenterMax/README.md) |
| Intel Arc Pro B70 power, temperature, clocks, throttling and VRAM use | [`b70_gpu_monitor.py`](Intel/xe_ArcProB70/README.md) |
| Intel Emerald Rapids CPU metrics or per-link UPI utilization | [`pcm_cpu_monitor.py`](Intel/pcm202604_emeraldrapids/README.md#choosing-a-monitor) |
| Emerald Rapids CPU-to-GPU PCIe bandwidth by root port or device | [`pcm_iio_monitor.py`](Intel/pcm202604_emeraldrapids/README.md#why-pcm-iio-is-preferred-for-gpu-traffic) |
| Approximate aggregate Emerald Rapids PCIe traffic by socket | [`pcm_pcie_monitor.py`](Intel/pcm202604_emeraldrapids/README.md#limits-of-pcm-pcie) |
| AMD EPYC Milan PCIe, DRAM, or intersocket xGMI counters | [`0x19_0x01.conf`](AMD/legacy/AMD_EPYC_Milan_PCIe_xGMI_MEM_BW_Monitor/0x19_0x01.conf) |
| Older NVIDIA PCIe or NVLink collection workflow | The corresponding utility under `NVIDIA/legacy/` |
| Tenstorrent Blackhole card power, clocks and PCIe traffic | [`tt_card_monitor.py`](Tenstorrent/kmd2.12_Blackhole/README.md) |
| Tenstorrent Blackhole firmware telemetry (input power, throttling arbiter, GDDR) | [`tt_arc_telemetry_monitor.py`](Tenstorrent/kmd2.12_Blackhole/README.md) |
| Tenstorrent Blackhole Ethernet link bandwidth | [`tt_eth_bw_monitor.py`](Tenstorrent/kmd2.12_Blackhole/README.md) |
| Mellanox InfiniBand throughput | [`ib_port_bw_monitor.py`](Mellanox/sysfs_mlx5/README.md) (the legacy Bash loop is under `Mellanox/legacy/`) |
| InfiniBand, NVLink and PCIe during each run of a multi-node job | [Slurm job link monitor](Slurm/job_link_monitor/README.md) |
| Flatten an older ROCm-SMI or iDRAC CSV | The corresponding parser under `AMD/legacy/` or `Dell/legacy/` |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Output and data handling

Generated telemetry can be large and machine-specific. The repository ignores
common generated artifacts, including CSV files, logs, `runs/`, `artifacts/`,
Python caches, virtual environments, and editor metadata.

Use a dedicated output directory for longer captures:

```bash
python3 AMD/rocm7.2-Mi300X/amdsmi_gpu_monitor.py \
  --output-dir runs/telemetry \
  --duration 300
```

Before sharing telemetry, inspect it for hostnames, device identifiers,
workload names, and other environment-specific information.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Compatibility and support

Hardware counters and command output can change across drivers, firmware, and
vendor-tool releases. Treat each toolkit's tested environment as a compatibility
baseline, not a guarantee for every platform.

On the validated ROCm 7.2 host, AMD-SMI's raw xGMI `peer_gpu` label is a
counter-slot identifier and does not generally equal the logical destination.
The ROCm 7.2 monitor applies a one-to-one, per-source mapping and keeps the raw
identity in separate CSV fields. Different logical GPU pairs are never merged.
The two endpoint rows for one physical link are mirrored observations, however,
so adding them would double-count the transfer. See the version-specific
[mapping table](AMD/rocm7.2-Mi300X/README.md#rocm-72-peer-label-correction) and
[complete overlap table](AMD/rocm7.2-Mi300X/README.md#which-counters-overlap-or-collide).

On the validated H200 host, NVIDIA-SMI exposes NVLink traffic by physical link
rather than remote GPU. Driver 610 uses `Data Tx` and `Data Rx` labels, while
older output may use `Tx0` and `Rx0`; the current parser accepts both. Published
Hopper capacity and `nvidia-smi nvlink --status` also present different link
figures, so select the utilization basis explicitly when necessary. See the
[H200 units and conversions](NVIDIA/cuda13.3_H200/README.md#units-and-conversions).

When bringing a tool to another environment:

1. Record the hardware topology and relevant software versions.
2. Inspect raw vendor-tool output before relying on a parser.
3. Capture an idle baseline.
4. Generate a controlled workload and confirm the expected counters respond.
5. Verify units, direction semantics, sampling intervals, and link capacities.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Project layout

```text
PerformanceProfiling/
├── AMD/
│   ├── rocm7.2-Mi300X/
│   ├── rocm10.0-Mi300X/
│   └── legacy/
├── Intel/
│   ├── i915_DataCenterMax/
│   ├── pcm202604_emeraldrapids/
│   ├── pcm202604_sapphirerapids/
│   └── xe_ArcProB70/
├── NVIDIA/
│   ├── cuda13.3_H200/
│   └── legacy/
├── Tenstorrent/
│   └── kmd2.12_Blackhole/
├── Mellanox/
│   ├── sysfs_mlx5/
│   └── legacy/
├── Slurm/
│   └── job_link_monitor/
├── Dell/
│   └── legacy/
├── LICENSE
└── README.md
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Contributing

Issues and pull requests are welcome. Include as much of the following as
practical when reporting a problem or adding a tool:

- Hardware model and topology.
- Operating system and kernel version.
- Driver, firmware, and vendor-tool versions.
- Exact command used and sanitized representative input.
- Expected and observed behavior.
- Units and conversion assumptions.

Keep generated telemetry and local environments out of commits. Prefer a new
version- or platform-specific directory when a substantially different schema
is required.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Acknowledgments

- [AMD ROCm](https://rocm.docs.amd.com/)
- [AMD-SMI](https://rocm.docs.amd.com/projects/amdsmi/en/latest/)
- [Intel Performance Counter Monitor](https://github.com/intel/pcm)
- [Linux xe driver](https://docs.kernel.org/gpu/xe/index.html) and [Level Zero](https://github.com/oneapi-src/level-zero)
- [NVIDIA System Management Interface](https://developer.nvidia.com/system-management-interface)
- [NVIDIA Networking](https://www.nvidia.com/en-us/networking/)
- [Tenstorrent tt-kmd](https://github.com/tenstorrent/tt-kmd), [tt-metal](https://github.com/tenstorrent/tt-metal) and [tt-system-firmware](https://github.com/tenstorrent/tt-system-firmware)
- [Dell Technologies iDRAC](https://www.dell.com/en-us/lp/dt/open-manage-idrac)
- README structure inspired by
  [Best-README-Template](https://github.com/othneildrew/Best-README-Template)

<p align="right">(<a href="#readme-top">back to top</a>)</p>
