"""Independent four-category memory accounting, OS process RSS/WorkingSet, and latency percentiles."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import asdict, dataclass
import os
import sys
import time
from typing import Any
import numpy as np


@dataclass
class MemoryBreakdown:
    """Four independent memory categories required by Section 13 & 17."""
    stored_model_bytes: int = 0
    tokenizer_bytes: int = 0
    router_bytes: int = 0
    adapter_bytes: int = 0
    quant_metadata_bytes: int = 0
    external_memory_bytes: int = 0
    resident_weight_bytes: int = 0
    kv_and_history_cache_bytes: int = 0
    mutable_state_and_scratch_bytes: int = 0
    mapped_file_bytes: int = 0
    process_peak_rss_bytes: int = 0
    process_private_working_set_bytes: int = 0

    @property
    def total_package_bytes(self) -> int:
        return (
            self.stored_model_bytes
            + self.tokenizer_bytes
            + self.router_bytes
            + self.adapter_bytes
            + self.quant_metadata_bytes
            + self.external_memory_bytes
        )

    @property
    def declared_active_runtime_bytes(self) -> int:
        return (
            self.resident_weight_bytes
            + self.kv_and_history_cache_bytes
            + self.mutable_state_and_scratch_bytes
        )

    def to_dict(self) -> dict[str, int]:
        d = asdict(self)
        d["total_package_bytes"] = self.total_package_bytes
        d["declared_active_runtime_bytes"] = self.declared_active_runtime_bytes
        return d


@dataclass
class LatencyStats:
    cold_us: float
    warm_mean_us: float
    p50_us: float
    p95_us: float
    p99_us: float
    throughput_per_sec: float
    samples: int

    @classmethod
    def from_samples_us(cls, samples_us: list[float] | np.ndarray, cold_us: float | None = None) -> "LatencyStats":
        arr = np.asarray(samples_us, dtype=np.float64)
        if arr.size == 0:
            return cls(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
        c_us = float(arr[0]) if cold_us is None else float(cold_us)
        warm = arr[1:] if arr.size > 1 else arr
        mean_us = float(warm.mean())
        return cls(
            cold_us=c_us,
            warm_mean_us=mean_us,
            p50_us=float(np.percentile(warm, 50)),
            p95_us=float(np.percentile(warm, 95)),
            p99_us=float(np.percentile(warm, 99)),
            throughput_per_sec=float(1e6 / max(mean_us, 1e-9)),
            samples=int(arr.size),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_process_memory_bytes() -> dict[str, int]:
    """Query actual OS process Peak RSS and Working Set (never theoretical)."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS_EX()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        handle = k32.GetCurrentProcess()
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), ctypes.sizeof(pmc))
        if ok:
            return {
                "working_set_bytes": int(pmc.WorkingSetSize),
                "peak_rss_bytes": int(pmc.PeakWorkingSetSize),
                "private_working_set_bytes": int(pmc.PrivateUsage),
            }
    else:
        try:
            import resource
            ru = resource.getrusage(resource.RUSAGE_SELF)
            mult = 1 if sys.platform == "darwin" else 1024
            peak = int(ru.ru_maxrss * mult)
            return {"working_set_bytes": peak, "peak_rss_bytes": peak, "private_working_set_bytes": peak}
        except Exception:
            pass
    return {"working_set_bytes": 0, "peak_rss_bytes": 0, "private_working_set_bytes": 0}


class ResourceAccountant:
    """Tracks MACs, explicit energy proxy (pJ-equivalent operation proxy), wall time, and memory."""

    # Explicitly labelled CMOS 45nm-style operation proxy constants (Horowitz 2014 proxy, clearly labelled!)
    PROXY_PJ_PER_FP32_MAC = 4.6
    PROXY_PJ_PER_INT8_MAC = 0.25
    PROXY_PJ_PER_INT4_MAC = 0.12
    PROXY_PJ_PER_SRAM_BYTE = 0.5

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.fp32_macs = 0
        self.int8_macs = 0
        self.int4_macs = 0
        self.bytes_accessed = 0
        self.metacontroller_macs = 0
        self.metacontroller_time_us = 0.0
        self.total_time_us = 0.0
        self.intervention_counts: dict[str, int] = {}

    def record_ops(
        self,
        *,
        fp32_macs: int = 0,
        int8_macs: int = 0,
        int4_macs: int = 0,
        bytes_accessed: int = 0,
        is_metacontroller: bool = False,
        elapsed_us: float = 0.0,
    ) -> None:
        self.fp32_macs += int(fp32_macs)
        self.int8_macs += int(int8_macs)
        self.int4_macs += int(int4_macs)
        self.bytes_accessed += int(bytes_accessed)
        self.total_time_us += float(elapsed_us)
        if is_metacontroller:
            self.metacontroller_macs += int(fp32_macs + int8_macs + int4_macs)
            self.metacontroller_time_us += float(elapsed_us)

    def record_intervention(self, name: str) -> None:
        self.intervention_counts[name] = self.intervention_counts.get(name, 0) + 1

    @property
    def total_macs(self) -> int:
        return self.fp32_macs + self.int8_macs + self.int4_macs

    @property
    def energy_proxy_nj(self) -> float:
        pj = (
            self.fp32_macs * self.PROXY_PJ_PER_FP32_MAC
            + self.int8_macs * self.PROXY_PJ_PER_INT8_MAC
            + self.int4_macs * self.PROXY_PJ_PER_INT4_MAC
            + self.bytes_accessed * self.PROXY_PJ_PER_SRAM_BYTE
        )
        return float(pj / 1000.0)

    def summary(self) -> dict[str, Any]:
        mem = get_process_memory_bytes()
        return {
            "total_macs": self.total_macs,
            "fp32_macs": self.fp32_macs,
            "int8_macs": self.int8_macs,
            "int4_macs": self.int4_macs,
            "metacontroller_macs": self.metacontroller_macs,
            "metacontroller_share_macs": float(self.metacontroller_macs / max(1, self.total_macs)),
            "bytes_accessed": self.bytes_accessed,
            "energy_proxy_nj_labelled_op_proxy": round(self.energy_proxy_nj, 4),
            "energy_measurement_kind": "explicit_cmos_operation_proxy_not_hardware_wattmeter",
            "total_time_us": round(self.total_time_us, 2),
            "metacontroller_time_us": round(self.metacontroller_time_us, 2),
            "intervention_counts": dict(self.intervention_counts),
            "os_process_memory": mem,
        }
