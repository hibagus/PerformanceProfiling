# (C) 2026 Bagus Hanindhito, Dell Technologies Inc.
"""Optional sources of the Arc Pro B70 monitor that are not plain sysfs files: xe ioctl, perf PMU, Level Zero Sysman."""

from __future__ import annotations

import ctypes
import fcntl
import os
import struct

from b70_common import read_int, read_text

# --------------------------------------------------------------------------------------------- VRAM (xe ioctl)
# struct drm_xe_device_query {u64 extensions; u32 query, size; u64 data; u64 reserved[2];}
QUERY = struct.Struct("=QIIQQQ")
DRM_IOCTL_XE_DEVICE_QUERY = (3 << 30) | (QUERY.size << 16) | (ord("d") << 8) | 0x40
DRM_XE_DEVICE_QUERY_MEM_REGIONS = 1
# struct drm_xe_mem_region {u16 class, instance; u32 min_page_size; u64 total, used, cpu_visible, cpu_visible_used,
# reserved[6];}, after a header {u32 count, pad;}
REGION = struct.Struct("=HHIQQQQ48x")
MEM_CLASS_VRAM = 1


def parse_mem_regions(data: bytes) -> tuple[int | None, int | None]:
    """(used, total) bytes over all VRAM regions. The kernel reports used = 0 if it withholds the value."""

    count = struct.unpack_from("=I", data)[0]
    regions = [REGION.unpack_from(data, 8 + i * REGION.size) for i in range(count)]
    vram = [r for r in regions if r[0] == MEM_CLASS_VRAM]
    return (sum(r[4] for r in vram) or None, sum(r[3] for r in vram) or None)


class VramQuery:
    """VRAM use of the whole card, from DRM_XE_DEVICE_QUERY on the render node, which stays open.

    Closing the last descriptor of a card that has a console took 14 ms, so the node is not reopened per sample.
    """

    def __init__(self, node: str):
        self.fd = os.open(node, os.O_RDWR | os.O_CLOEXEC)
        try:
            query = bytearray(QUERY.pack(0, DRM_XE_DEVICE_QUERY_MEM_REGIONS, 0, 0, 0, 0))
            fcntl.ioctl(self.fd, DRM_IOCTL_XE_DEVICE_QUERY, query)
            self.size = QUERY.unpack(query)[2]
            self.buffer = ctypes.create_string_buffer(self.size)
            self.read()
        except (OSError, struct.error):
            self.close()
            raise

    def read(self) -> tuple[int | None, int | None]:
        query = bytearray(QUERY.pack(0, DRM_XE_DEVICE_QUERY_MEM_REGIONS, self.size,
                                     ctypes.addressof(self.buffer), 0, 0))
        fcntl.ioctl(self.fd, DRM_IOCTL_XE_DEVICE_QUERY, query)
        return parse_mem_regions(self.buffer.raw)

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


# --------------------------------------------------------------------------------------------- engines (perf PMU)
ENGINES = {"engine_ccs_pct": 4, "engine_rcs_pct": 0, "engine_bcs_pct": 1}      # column -> xe engine class
SYS_PERF_EVENT_OPEN = {"x86_64": 298}.get(os.uname().machine)


def perf_open(pmu_type: int, config: int, cpu: int) -> int:
    """perf_event_open(2) for a system-wide counting event."""

    if SYS_PERF_EVENT_OPEN is None:
        raise OSError("perf_event_open number unknown for this architecture")
    attr = ctypes.create_string_buffer(struct.pack("=IIQ", pmu_type, 128, config), 128)
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.syscall(ctypes.c_long(SYS_PERF_EVENT_OPEN), attr, ctypes.c_int(-1), ctypes.c_int(cpu),
                      ctypes.c_int(-1), ctypes.c_ulong(8))      # 8: PERF_FLAG_FD_CLOEXEC
    if fd < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return fd


class EnginePmu:
    """Busy share of instance 0 of the compute, render and copy engine class of gt0, from the xe perf PMU."""

    def __init__(self, sysfs_root: str, bdf: str, opener=perf_open):
        base = f"{sysfs_root}/bus/event_source/devices/xe_{bdf.replace(':', '_')}"
        pmu_type = read_int(f"{base}/type")
        if pmu_type is None:
            raise OSError("the kernel has no xe PMU for this card")
        cpu = int((read_text(f"{base}/cpumask") or "0").replace("-", ",").split(",")[0])
        self.fds: dict[str, tuple[int, int]] = {}
        self.last: dict[str, tuple[int, int]] = {}
        opened: list[int] = []
        try:
            for column, engine_class in ENGINES.items():
                for event in (2, 3):                            # engine-active-ticks, engine-total-ticks
                    opened.append(opener(pmu_type, event | engine_class << 20, cpu))
                self.fds[column] = (opened[-2], opened[-1])
        except OSError:
            for fd in opened:
                os.close(fd)
            raise

    def read(self) -> dict[str, str]:
        out = {}
        for column, fds in self.fds.items():
            now = tuple(struct.unpack("=Q", os.read(fd, 8))[0] for fd in fds)
            before, self.last[column] = self.last.get(column), now
            if before and now[0] >= before[0] and now[1] > before[1]:
                out[column] = f"{100 * (now[0] - before[0]) / (now[1] - before[1]):.2f}"
        return out

    def close(self) -> None:
        for fds in self.fds.values():
            for fd in fds:
                os.close(fd)
        self.fds = {}


# --------------------------------------------------------------------------------------------- Level Zero Sysman
_P, _U32, _I32, _U64, _I64, _B = (ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64,
                                  ctypes.c_int64, ctypes.c_uint8)


class PciSpeed(ctypes.Structure):
    _fields_ = [("gen", _I32), ("width", _I32), ("max_bandwidth", _I64)]


class PciProperties(ctypes.Structure):
    _fields_ = [("stype", _U32), ("next", _P), ("domain", _U32), ("bus", _U32), ("device", _U32), ("function", _U32),
                ("max_speed", PciSpeed), ("have_bandwidth", _B), ("have_packets", _B), ("have_replay", _B)]


class PciStats(ctypes.Structure):
    _fields_ = [("timestamp", _U64), ("replay", _U64), ("packets", _U64), ("rx", _U64), ("tx", _U64),
                ("speed", PciSpeed)]


class MemBandwidth(ctypes.Structure):
    _fields_ = [("read", _U64), ("write", _U64), ("max_bandwidth", _U64), ("timestamp", _U64)]


class SysmanRefused(Exception):
    pass


def sysman_check(what: str, code: int) -> None:
    code &= 0xFFFFFFFF
    if code:
        reason = {0x70010000: "insufficient permissions", 0x78000003: "not supported"}.get(code, "error")
        raise SysmanRefused(f"{what}: {reason} ({code:#x})")


def counter_rates(before: tuple | None, now: tuple, columns: tuple[str, str]) -> dict[str, str]:
    """GB/s from (counter_a, counter_b, timestamp_us) in bytes; empty after a wrap or reset."""

    if before is None or now[2] <= before[2]:
        return {}
    seconds = (now[2] - before[2]) * 1e-6
    return {c: f"{(b - a) / seconds / 1e9:.6f}" for c, a, b in zip(columns, before, now) if b >= a}


class Sysman:
    """Device handles by PCI address. Only started with --sysman."""

    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libze_loader.so.1")
        sysman_check("zesInit", self.lib.zesInit(0))
        self.devices = {}
        for driver in self.handles(self.lib.zesDriverGet):
            for device in self.handles(self.lib.zesDeviceGet, driver):
                p = PciProperties(stype=2)
                sysman_check("zesDevicePciGetProperties", self.lib.zesDevicePciGetProperties(device, ctypes.byref(p)))
                self.devices[f"{p.domain:04x}:{p.bus:02x}:{p.device:02x}.{p.function:x}"] = device

    @staticmethod
    def handles(function, *parent) -> list:
        count = _U32(0)
        sysman_check(function.__name__, function(*parent, ctypes.byref(count), None))
        array = (_P * count.value)()
        if count.value:
            sysman_check(function.__name__, function(*parent, ctypes.byref(count), array))
        return [_P(value) for value in array]


class SysmanMemory:
    """Memory bandwidth of the first memory module."""

    def __init__(self, sysman: Sysman, bdf: str):
        self.lib, self.last = sysman.lib, None
        modules = sysman.handles(sysman.lib.zesDeviceEnumMemoryModules, sysman.devices[bdf])
        if not modules:
            raise SysmanRefused("no memory module")
        self.module = modules[0]
        self.read()

    def read(self) -> dict[str, str]:
        s = MemBandwidth()
        sysman_check("zesMemoryGetBandwidth", self.lib.zesMemoryGetBandwidth(self.module, ctypes.byref(s)))
        now = (s.read, s.write, s.timestamp)
        before, self.last = self.last, now
        return counter_rates(before, now, ("memory_read_gb_s", "memory_write_gb_s"))

    def close(self) -> None:
        pass


class SysmanPcie:
    """PCIe throughput counters."""

    def __init__(self, sysman: Sysman, bdf: str):
        self.lib, self.last, self.device = sysman.lib, None, sysman.devices[bdf]
        self.read()

    def read(self) -> dict[str, str]:
        s = PciStats()
        sysman_check("zesDevicePciGetStats", self.lib.zesDevicePciGetStats(self.device, ctypes.byref(s)))
        now = (s.rx, s.tx, s.timestamp)
        before, self.last = self.last, now
        return counter_rates(before, now, ("pcie_rx_gb_s", "pcie_tx_gb_s"))

    def close(self) -> None:
        pass
