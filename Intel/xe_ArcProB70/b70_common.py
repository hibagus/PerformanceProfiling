# (C) 2026 Bagus Hanindhito, Dell Technologies Inc.
"""Shared helpers of the Arc Pro B70 monitor: options, output files, sysfs access, card discovery."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, TextIO

INTEL_VENDOR = "0x8086"
INTEGRATED_BDF = "0000:00:02.0"     # Intel integrated graphics always has this PCI address
BRIDGE_CLASS = "0x0604"
_BDF = re.compile(r"^[0-9a-f]{4,}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")


def positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number") from error
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def utc_timestamp(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def note(message: str) -> None:
    """Diagnostics go to standard error; losing standard error must not stop a run."""

    try:
        print(message, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


# --------------------------------------------------------------------------------------------- sysfs
def read_text(path: str | None) -> str | None:
    """Contents of a sysfs file, or None if it cannot be read (missing, no permission, EAGAIN, device gone)."""

    if path is None:
        return None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        try:
            return os.read(fd, 4096).decode("utf-8", "replace").strip()
        finally:
            os.close(fd)
    except OSError:
        return None


def read_int(path: str | None) -> int | None:
    text = read_text(path)
    try:
        return int(text) if text else None
    except ValueError:
        return None


@dataclass
class Card:
    """One discrete Intel GPU bound to the xe driver."""

    index: int
    bdf: str
    drm_card: str
    path: str                                   # the PCI device directory
    render_node: str | None = None
    link_path: str = ""                         # the PCI device whose link is the link to the host
    files: dict[str, str] = field(default_factory=dict)     # hwmon column -> file

    @property
    def label(self) -> str:
        return f"{self.index} ({self.bdf})"

    def find_hwmon(self) -> None:
        """Map the labelled hwmon files to columns. Called again if the files stop being readable."""

        self.files = {}
        try:
            entries = sorted(os.listdir(f"{self.path}/hwmon"))
        except OSError:
            return
        for entry in entries:
            base = f"{self.path}/hwmon/{entry}"
            if read_text(f"{base}/name") != "xe":
                continue
            wanted = {("energy", "card"): "energy_card_uj", ("energy", "pkg"): "energy_package_uj",
                      ("temp", "pkg"): "gpu_temperature_c", ("temp", "vram"): "memory_temperature_c"}
            for (kind, label), column in wanted.items():
                for number in range(1, 9):
                    if read_text(f"{base}/{kind}{number}_label") == label:
                        self.files[column] = f"{base}/{kind}{number}_input"
                        break
            for column, name in (("fan_rpm", "fan1_input"), ("power_limit_w", "power1_cap")):
                if os.path.exists(f"{base}/{name}"):
                    self.files[column] = f"{base}/{name}"
            return


def host_link_device(path: str) -> str:
    """The PCI device whose link attributes describe the card's link to the host.

    A B70 has a PCIe switch on the board: slot -> switch upstream port -> switch downstream port -> GPU. The GPU and
    the downstream port report 2.5 GT/s x1; the upstream port has the real link. The upstream port is the GPU's
    grandparent, and is Intel's. Without such a switch the grandparent is missing or another vendor's: use the GPU.
    """

    parent = os.path.dirname(path)
    grandparent = os.path.dirname(parent)
    for bridge in (parent, grandparent):
        if (read_text(f"{bridge}/vendor") != INTEL_VENDOR
                or not (read_text(f"{bridge}/class") or "").startswith(BRIDGE_CLASS)):
            return path
    return grandparent


def discover_cards(sysfs_root: Path) -> list[Card]:
    """All discrete Intel GPUs bound to xe, numbered from 0 in ascending order of PCI address."""

    drm = Path(sysfs_root) / "class" / "drm"
    cards = []
    try:
        names = sorted(os.listdir(drm))
    except OSError:
        return []
    for name in names:
        if not re.fullmatch(r"card\d+", name):
            continue
        path = os.path.realpath(drm / name / "device")
        bdf = os.path.basename(path)
        if (not _BDF.match(bdf) or bdf == INTEGRATED_BDF or read_text(f"{path}/vendor") != INTEL_VENDOR
                or os.path.basename(os.path.realpath(f"{path}/driver")) != "xe"):
            continue
        try:
            render = next((n for n in sorted(os.listdir(f"{path}/drm")) if n.startswith("renderD")), None)
        except OSError:
            render = None
        card = Card(0, bdf, name, path, render, host_link_device(path))
        card.find_hwmon()
        cards.append(card)
    cards.sort(key=lambda c: tuple(int(part, 16) for part in re.split(r"[:.]", c.bdf)))
    for index, card in enumerate(cards):
        card.index = index
    return cards


def select_cards(cards: list[Card], wanted: list[str] | None) -> list[Card]:
    """Select by index (``0``) or PCI address (``0000:18:00.0`` or ``18:00.0``); commas and spaces both separate."""

    if not wanted:
        return cards
    chosen: list[Card] = []
    for item in (part for value in wanted for part in value.split(",") if part):
        want = item.lower()
        match = [c for c in cards if want in (str(c.index), c.bdf, c.bdf.split(":", 1)[1])]
        if not match:
            raise ValueError(f"no card matches {item!r} (found: {', '.join(c.label for c in cards) or 'none'})")
        chosen.extend(c for c in match if c not in chosen)
    return chosen


# --------------------------------------------------------------------------------------------- output
def open_text_file(path: Path, *, overwrite: bool, append: bool) -> tuple[TextIO, bool]:
    if path.exists() and not overwrite and not append:
        raise ValueError(f"output already exists: {path} (use --overwrite or --append)")
    had_content = append and path.exists() and path.stat().st_size > 0
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("a" if append else "w", newline="", encoding="utf-8"), had_content


class CsvSink:
    """Write rows to every output and flush them. An output that fails is reported once and dropped."""

    def __init__(self, outputs: list[tuple[TextIO, bool]], fields: Iterable[str]):
        self.failed = False
        self.outputs = []
        for handle, had_content in outputs:
            writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
            self.outputs.append((handle, writer))
            if not had_content:
                self._try(handle, writer.writeheader)

    def _try(self, handle: TextIO, action) -> None:
        try:
            action()
            handle.flush()
        except (OSError, ValueError) as error:
            self.failed = True
            self.outputs = [o for o in self.outputs if o[0] is not handle]
            note(f"Warning: cannot write to {getattr(handle, 'name', 'output')}: {error}; output dropped")
            if handle is sys.stdout:    # keep the interpreter from failing on the same pipe at exit
                try:
                    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
                except OSError:
                    pass

    def write(self, rows: list[dict]) -> None:
        for handle, writer in list(self.outputs):
            self._try(handle, lambda: writer.writerows(rows))

    def close(self) -> None:
        for handle, _ in list(self.outputs):
            if handle is not sys.stdout:
                self._try(handle, handle.flush)
                try:
                    handle.close()
                except OSError:
                    pass
