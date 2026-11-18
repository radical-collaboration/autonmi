"""The model job's GPU log: each GPU's utilization and memory, every second (`jobs/gpu.sh`).

Each line starts with the time it was read: nvidia-smi's own timestamp (`2026/11/18 01:36:41.472`),
or, for AMD's tools, which write none, the time the job's sampler put in front of the line, in the
same format.

- **NVIDIA:** the rest is nvidia-smi's `index, utilization.gpu, memory.used`, in % and MiB, without
  a header or units.
- **AMD:** the rest is a line of amd-smi's CSV (`amd-smi monitor --gfx --vram-usage --csv --watch 1`),
  or of rocm-smi's: a header naming the columns, then a line per GPU. The GPU, its utilization and
  its memory used are found by their columns' names, which differ between the two tools and their
  versions (amd-smi: `gpu`, `gfx`, `vram_used`; rocm-smi: `device`, `GPU use (%)`, `VRAM Total
  Used Memory (B)`). Memory is converted to MiB from the unit in the value or the header; without
  one it is amd-smi's MB, which it computes as bytes // 2^20. Where amd-smi writes a `timestamp`
  column (epoch seconds, in watch mode), that time is used. A tool that repeats its header every
  second is fine, and a line whose utilization is N/A is skipped.

Lines that fit neither are skipped, so a log cut short or a tool's warning costs only those lines.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

Sample = tuple[float, str, float, float]  # time (epoch s), GPU, utilization %, memory used MiB

# Column names, lower-cased, in order of preference.
GPU_COLUMNS = ("gpu", "device")
UTILIZATION_COLUMNS = ("gfx", "gfx_util", "gfx_activity", "gpu_util", "gpu use (%)")
MEMORY_COLUMNS = ("vram_used", "used_vram", "vram total used memory (b)", "vram_total_used_memory")

_MIB = {"b": 1 / 2**20, "kb": 1 / 2**10, "kib": 1 / 2**10, "mb": 1, "mib": 1, "gb": 2**10, "gib": 2**10}
_NUMBER = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?)\s*([A-Za-z%]*)\s*$")
_HEADER_UNIT = re.compile(r"\((b|kb|kib|mb|mib|gb|gib)\)")


def _time(field: str) -> float | None:
    for fmt in ("%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.strptime(field, fmt).timestamp()
        except ValueError:
            pass
    return None


def _number(field: str) -> tuple[float, str] | None:
    m = _NUMBER.match(field)
    return (float(m[1]), m[2].lower()) if m else None


def _column(header: list[str], names: tuple[str, ...]) -> int | None:
    for name in names:
        if name in header:
            return header.index(name)
    return None


def parse_gpu_log(text: str) -> list[Sample]:
    """The samples in a GPU log's text, in the order they appear."""
    samples: list[Sample] = []
    header: list[str] | None = None  # the AMD tool's columns, lower-cased
    for line in text.splitlines():
        stamp, _, rest = line.partition(",")
        t = _time(stamp.strip())
        if t is None:
            continue
        fields = [f.strip() for f in rest.split(",")]
        lowered = [f.lower() for f in fields]
        if _column(lowered, GPU_COLUMNS) is not None and (
            _column(lowered, UTILIZATION_COLUMNS) is not None or _column(lowered, MEMORY_COLUMNS) is not None
        ):  # an AMD tool's header
            header = lowered
            continue
        if header is None:  # nvidia-smi: index, utilization %, memory MiB
            if len(fields) < 3:
                continue
            util, mem = _number(fields[1]), _number(fields[2])
            if util is None or mem is None:
                continue
            samples.append((t, fields[0], util[0], mem[0]))
            continue
        if len(fields) != len(header):
            continue
        g, u, m = (_column(header, names) for names in (GPU_COLUMNS, UTILIZATION_COLUMNS, MEMORY_COLUMNS))
        if g is None or u is None or m is None:
            continue
        ts = _column(header, ("timestamp",))
        own = _number(fields[ts]) if ts is not None else None
        if own is not None and own[0] > 1e9:  # the tool's own time, epoch seconds
            t = own[0]
        util, mem = _number(fields[u]), _number(fields[m])
        if util is None or mem is None:  # N/A
            continue
        unit = mem[1] or (_HEADER_UNIT.search(header[m]) or [None, "mb"])[1]
        if unit not in _MIB:
            continue
        gpu = fields[g].removeprefix("card")  # rocm-smi names its devices card0, card1, ...
        samples.append((t, gpu, util[0], round(mem[0] * _MIB[unit], 1)))
    return samples


def read_gpu_log(path: str | Path) -> list[Sample]:
    return parse_gpu_log(Path(path).read_text(errors="replace"))
