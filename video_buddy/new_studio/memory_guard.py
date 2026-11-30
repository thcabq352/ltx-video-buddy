"""Memory guard. One heavy module on the card. Idle modules unload in order.

The order and the admit / refuse behaviour follow Imagination Studio's
``app/memory_manager.py`` (Sam Wasserman, Apache-2.0). Module names stay
``voice``, ``music``, ``comfy``, and ``bolt`` so a client of that API can
release them. Here ``bolt`` is the CPU llama.cpp brain, not TensorFold.

Thermal lines for this card are a gate at 70 °C and a stop at 85 °C. The
card's NVIDIA max is 87 °C. Imagination Studio stops at 90 °C, which is above
that max, so those lines are not copied. Thresholds were not tuned on hardware.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Callable

MODULE_ORDER = ("voice", "music", "comfy", "bolt")
LABELS = {
    "voice": "Chatterbox (or the opted-in voice)",
    "music": "ACE-Step (or the opted-in song engine)",
    "comfy": "ComfyUI and its cached models",
    "bolt": "llama.cpp brain on CPU",
}
# A job kind uses these modules, in sequence, never together.
KIND_MODULES = {
    "video": ("comfy",),
    "studio": ("comfy",),
    "long": ("comfy",),
    "scout": ("comfy",),
    "edit": ("comfy",),
    "voice": ("voice",),
    "music": ("music",),
    "sfx": ("comfy",),
    "foley": ("comfy",),
    "previs": (),
    "export": (),
    "roughcut": (),
    "qa": (),
    "graphics": (),
    "story": ("bolt",),
}
WAIT_S = 120.0
FLOOR_MB = 1024
MARGIN_MB = 512


@dataclass
class Module:
    name: str
    loaded: bool = False
    busy: bool = False
    held_mb: int = 0


@dataclass
class MemoryGuard:
    events: list[dict] = field(default_factory=list)
    modules: dict[str, Module] = field(default_factory=dict)
    reader: Callable[[], dict] | None = None
    processes: Callable[[], list[dict]] | None = None
    thermal: Callable[[], dict] | None = None
    release_hook: Callable[[str], None] | None = None
    floor_mb: int = FLOOR_MB

    def __post_init__(self) -> None:
        if not self.modules:
            self.modules = {name: Module(name) for name in MODULE_ORDER}

    def note(self, what: str, **more) -> None:
        self.events.append({"what": what, "at": time.time(), **more})
        del self.events[:-20]

    def reading(self) -> dict:
        if self.reader:
            now = dict(self.reader())
        else:
            now = _reading()
        now.setdefault("floor_mb", self.floor_mb)
        return now

    def foreign(self) -> list[dict]:
        rows = self.processes() if self.processes else []
        rows = [row for row in rows if not row.get("own")]
        rows.sort(key=lambda row: row.get("mb") or 0, reverse=True)
        return rows[:5]

    def thermal_reading(self) -> dict:
        limits = thermal_limits()
        if self.thermal:
            now = dict(self.thermal())
        else:
            now = {"gpu_c": None, "source": None}
        return {**now, "gate": True, **limits}

    def mark(self, name: str, loaded: bool, held_mb: int = 0, busy: bool = False) -> None:
        module = self.modules[name]
        module.loaded = loaded
        module.held_mb = held_mb if loaded else 0
        module.busy = busy and loaded

    def resident_heavy(self) -> list[str]:
        return [name for name in MODULE_ORDER if name != "bolt" and self.modules[name].loaded]

    def release_idle(self, why: str, keep: set[str] | None = None, names: list[str] | None = None) -> list[dict]:
        """Unload idle modules in order. Never the running job's module, never a process this studio did not start."""

        keep = keep or set()
        done = []
        for name in MODULE_ORDER:
            if names is not None and name not in names:
                continue
            module = self.modules[name]
            if name in keep or not module.loaded or module.busy:
                continue
            before = self.reading().get("available_mb")
            module.loaded = False
            module.held_mb = 0
            if self.release_hook:
                self.release_hook(name)
            after = self.reading().get("available_mb")
            row = {"module": name, "label": LABELS[name], "before_mb": before, "after_mb": after}
            done.append(row)
            self.note("released", module=name, why=why, before_mb=before, after_mb=after)
        return done

    def admit(self, job: dict, need_mb: int, wait_s: float | None = None, stopped: Callable[[], bool] | None = None) -> str:
        """Refuse a second heavy model. Wait up to two minutes for foreign programs, then name them."""

        keep = set(KIND_MODULES.get(job.get("kind") or "", ()))
        lines: list[str] = []
        others_heavy = [name for name in self.resident_heavy() if name not in keep]
        if others_heavy:
            self.release_idle(f"a {job.get('kind')} job needs the card", keep=keep)
            lines.append("[studio] memory: idle heavy modules were unloaded before this job\n")
        still = [name for name in self.resident_heavy() if name not in keep]
        if still:
            why = (
                "One heavy model at a time. "
                + ", ".join(LABELS[name] for name in still)
                + " is still resident and this job did not start it as its own module."
            )
            self.note("refused", job=job.get("id"), why=why)
            raise RuntimeError(why)

        def fits() -> bool:
            now = self.reading()
            available = now.get("available_mb")
            if available is None:
                return True
            floor = now.get("floor_mb") or self.floor_mb
            return available - floor >= need_mb + MARGIN_MB

        if fits():
            return "".join(lines)
        self.release_idle(f"a {job.get('kind')} job needs the memory", keep=keep)
        if fits():
            lines.append("[studio] memory: idle modules were unloaded and the job fits\n")
            return "".join(lines)
        wait = WAIT_S if wait_s is None else wait_s
        ends = time.monotonic() + max(0.0, wait)
        stopped = stopped or (lambda: False)
        others = self.foreign()
        while time.monotonic() < ends and not stopped() and job.get("status") not in ("cancelled", "failed", "done"):
            if others:
                job["progress"] = {"stage": "Waiting for memory: " + _said(others) + " hold it", "at": 0, "of": 1}
            time.sleep(min(0.05, max(0.0, ends - time.monotonic())))
            if fits():
                job.pop("progress", None)
                lines.append("[studio] memory: the memory came back, the job goes on\n")
                return "".join(lines)
            others = self.foreign()
        job.pop("progress", None)
        now = self.reading()
        why = (
            f"This job needs about {need_mb} MB plus {MARGIN_MB} MB margin and "
            f"{now.get('available_mb')} MB is available with {now.get('floor_mb')} MB kept free. "
        )
        if others:
            why += f"The largest other programs: {_said(others)}. This studio does not stop programs it did not start."
        else:
            why += "Free some memory and queue the job again."
        self.note("refused", job=job.get("id"), why=why)
        raise RuntimeError(why)

    def too_hot(self) -> str:
        now = self.thermal_reading()
        limits = thermal_limits()
        temp = now.get("gpu_c")
        if temp is None:
            return ""
        if temp >= limits["stop_c"]:
            return f"GPU at {temp:.0f} °C, stop line is {limits['stop_c']:.0f} °C"
        if temp >= limits["gate_c"]:
            return f"GPU at {temp:.0f} °C, gate is {limits['gate_c']:.0f} °C"
        return ""

    def state(self, jobs: list | None = None) -> dict:
        jobs = jobs or []
        running = set()
        for job in jobs:
            if job.get("status") == "running":
                running |= set(KIND_MODULES.get(job.get("kind") or "", ()))
        now = self.reading()
        listed = []
        for name in MODULE_ORDER:
            module = self.modules[name]
            listed.append({
                "name": name,
                "label": LABELS[name],
                "loaded": module.loaded,
                "held_mb": module.held_mb if module.loaded else 0,
                "idle": module.loaded and not module.busy and name not in running,
            })
        available, floor = now.get("available_mb"), now.get("floor_mb")
        headroom = None if available is None or floor is None else available - floor
        return {
            **now,
            "headroom_mb": headroom,
            "releasable_mb": sum(row["held_mb"] for row in listed if row["idle"]),
            "modules": listed,
            "others": self.foreign(),
            "events": list(self.events),
            "guard": os.environ.get("STUDIO_MEMORY_GUARD", "enforce"),
            "wait_s": WAIT_S,
            "one_heavy": True,
            "thermal": self.thermal_reading(),
        }


def thermal_limits() -> dict:
    def pick(name: str, default: float) -> float:
        try:
            return float(os.environ.get(name) or default)
        except ValueError:
            return default

    return {
        "gate_c": pick("STUDIO_THERMAL_GATE_C", 70),
        "stop_c": pick("STUDIO_THERMAL_STOP_C", 85),
        "note": "Gate 70 °C and stop 85 °C are starting lines for an RTX 5060 Ti (NVIDIA max 87 °C). Not tuned on hardware.",
    }


def _said(rows: list[dict]) -> str:
    return ", ".join(f"{row.get('name') or 'a program'} ({row.get('mb') or 0} MB)" for row in rows[:3])


def _reading() -> dict:
    if os.name == "nt":
        return _windows_reading()
    available = total = None
    try:
        text = open("/proc/meminfo", encoding="utf-8").read()
        info = {}
        for line in text.splitlines():
            key, _, rest = line.partition(":")
            info[key] = int(rest.strip().split()[0])
        total = info.get("MemTotal", 0) // 1024
        available = info.get("MemAvailable", 0) // 1024
    except OSError:
        pass
    return {"available_mb": available, "total_mb": total, "floor_mb": FLOOR_MB, "source": "proc-meminfo" if available is not None else None}


def _windows_reading() -> dict:
    """GlobalMemoryStatusEx. Used on the Windows tower. Not exercised in Linux tests."""

    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return {"available_mb": None, "total_mb": None, "floor_mb": FLOOR_MB, "source": None}
    return {
        "available_mb": int(status.ullAvailPhys // (1024 * 1024)),
        "total_mb": int(status.ullTotalPhys // (1024 * 1024)),
        "floor_mb": FLOOR_MB,
        "source": "GlobalMemoryStatusEx",
    }
