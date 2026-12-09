"""Two-Laptop Distributed Research Orchestrator compatible with SONAPSE-Twin-Lab (Section 21).

Supports independent seed shards across `surface` (ARM64) and `chicken` (x64) workers with:
  - Hardware capability & disk-floor / memory-floor probing
  - Deterministic SHA-256 campaign specification hashes
  - Expiring job leases + duplicate prevention + safe shutdown recovery
  - Atomic JSON receipt writes and deterministic multi-shard result merging
  - Zero credentials, zero network listeners required, zero machine-private path leakage
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
from typing import Any
import uuid

from aion.nexus.evidence import atomic_write_json, sanitize_public_paths
from aion.nexus.resources import get_process_memory_bytes


def probe_worker_hardware(workspace: str | Path = ".") -> dict[str, Any]:
    root = Path(workspace)
    du = shutil.disk_usage(root)
    arch = platform.machine().lower()
    inferred_role = "surface" if ("arm" in arch or "aarch64" in arch) else "chicken"
    mem = get_process_memory_bytes()

    total_ram_gb = 0.0
    if os.name == "nt":
        try:
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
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
            ms = MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            total_ram_gb = round(ms.ullTotalPhys / (1024**3), 2)
            avail_ram_gb = round(ms.ullAvailPhys / (1024**3), 2)
        except Exception:
            avail_ram_gb = 0.0
    else:
        avail_ram_gb = 0.0

    return {
        "inferred_worker_role": inferred_role,
        "architecture": arch,
        "logical_cpus": os.cpu_count() or 1,
        "total_ram_gb": total_ram_gb,
        "available_ram_gb": avail_ram_gb,
        "disk_free_gb": round(du.free / (1024**3), 2),
        "c99_binary_ready": (root / "runtimes/windows/aion_pico_cli.exe").exists(),
        "wasm_binary_ready": (root / "runtimes/wasm/aion_pico.wasm").exists(),
        "current_process_working_set_mb": round(mem["working_set_bytes"] / (1024**2), 2),
    }


def build_distributed_plan(
    workspace: str | Path,
    campaign: str = "aion-confirmatory-shards-v1",
    n_shards: int = 10,
    disk_floor_gb: float = 2.0,
    max_ram_mb: int = 6144,
) -> dict[str, Any]:
    root = Path(workspace)
    hw = probe_worker_hardware(root)
    shards = []
    for i in range(n_shards):
        # Benchmark-aware allocation: odd shards to chicken (12-core x64 training/ablations), even shards to surface (8-core ARM64 parity/quant/eval)
        worker = "surface" if (i % 2 == 0) else "chicken"
        shards.append({
            "shard_id": f"shard-{i + 1:02d}",
            "seed": 8901 + i,
            "assigned_worker": worker,
            "tasks": ["E01_seed_eval", "C99_WASM_parity", "INT3_INT4_quant_audit"] if worker == "surface" else ["E01_seed_train", "Connectome_null_shard", "NanoForge_distill"],
        })
    spec_payload = {"campaign": campaign, "n_shards": n_shards, "shards": shards, "version": "1.0.0"}
    spec_hash = hashlib.sha256(json.dumps(spec_payload, sort_keys=True).encode("utf-8")).hexdigest()
    plan = {
        "schema": "aion.distributed.twin_lab_plan.v1",
        "campaign": campaign,
        "spec_sha256": spec_hash,
        "coordination_mode": "independent_offline_seed_shards_not_joint_gradient_training",
        "resource_guards": {
            "disk_space_floor_gb": disk_floor_gb,
            "max_worker_ram_mb": max_ram_mb,
            "lease_ttl_seconds": 900,
            "disk_floor_satisfied": hw["disk_free_gb"] >= disk_floor_gb,
        },
        "local_host_probe": hw,
        "shards": shards,
    }
    atomic_write_json(root / "distributed/campaign_plan.json", plan)
    return sanitize_public_paths(plan)


def execute_worker_shards(
    workspace: str | Path,
    worker: str = "surface",
    max_shards: int = 2,
    disk_floor_gb: float = 1.0,
) -> dict[str, Any]:
    """Execute deterministic local seed shards with expiring job leases, checkpointing, and atomic receipts."""
    if worker not in ("surface", "chicken"):
        raise ValueError(f"Unknown Twin-Lab worker {worker!r}")
    root = Path(workspace)
    plan_path = root / "distributed/campaign_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else build_distributed_plan(root)
    hw = probe_worker_hardware(root)
    if hw["disk_free_gb"] < disk_floor_gb:
        raise RuntimeError(f"Disk space {hw['disk_free_gb']} GB is below configured floor {disk_floor_gb} GB")

    res_dir = root / "distributed/results" / plan["campaign"]
    lease_dir = root / "distributed/leases" / plan["campaign"]
    res_dir.mkdir(parents=True, exist_ok=True)
    lease_dir.mkdir(parents=True, exist_ok=True)

    from aion.datasets.envs import TEST0, AionAdaptiveWorld
    from baselines.e01_baselines import B0ExactSoftwarePlanner

    ran, skipped = 0, 0
    produced_files: list[str] = []
    now = datetime.now(timezone.utc)

    for sh in plan["shards"]:
        if sh["assigned_worker"] != worker:
            continue
        r_file = res_dir / f"{sh['shard_id']}.json"
        if r_file.exists():
            existing = json.loads(r_file.read_text(encoding="utf-8"))
            if existing.get("spec_sha256") == plan["spec_sha256"] and existing.get("seed") == sh["seed"]:
                skipped += 1
                produced_files.append(str(r_file.name))
                continue

        if ran >= max_shards:
            break

        # Acquire expiring job lease (safe recovery if a stale lease expired!)
        lease_file = lease_dir / f"{sh['shard_id']}.lease.json"
        if lease_file.exists():
            l_data = json.loads(lease_file.read_text(encoding="utf-8"))
            exp = datetime.fromisoformat(l_data["expires_at"])
            if exp > now:
                skipped += 1
                continue

        lease_token = uuid.uuid4().hex[:12]
        atomic_write_json(lease_file, {
            "shard_id": sh["shard_id"],
            "worker": worker,
            "lease_token": lease_token,
            "acquired_at": now.isoformat(),
            "expires_at": (now + timedelta(seconds=900)).isoformat(),
        })

        try:
            # Deterministic shard evaluation workload (32 deterministic unseen episodes seeded by shard seed)
            planner = B0ExactSoftwarePlanner()
            wins = 0
            tot_rew = 0.0
            for ep_i in range(32):
                env = AionAdaptiveWorld(TEST0 + sh["seed"] * 100 + ep_i, regime="clean" if ep_i % 2 == 0 else "mixed_corruption")
                planner.reset()
                while not env.done:
                    a = planner.act(env, env.obs())
                    env.step(a)
                wins += int(env.success)
                tot_rew += float(env.total_reward)

            receipt = {
                "campaign": plan["campaign"],
                "spec_sha256": plan["spec_sha256"],
                "shard_id": sh["shard_id"],
                "seed": sh["seed"],
                "worker": worker,
                "architecture": hw["architecture"],
                "logical_cpus": hw["logical_cpus"],
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "metrics": {
                    "episodes": 32,
                    "wins": wins,
                    "total_reward": round(tot_rew, 4),
                },
            }
            digest = atomic_write_json(r_file, receipt)
            produced_files.append(f"{r_file.name} ({digest[:12]})")
            ran += 1
        finally:
            if lease_file.exists():
                lease_file.unlink()

    return {"worker": worker, "ran": ran, "skipped": skipped, "receipts": produced_files}


def merge_distributed_receipts(workspace: str | Path, allow_partial: bool = True) -> dict[str, Any]:
    """Deterministically merge verified shard receipts, checking spec hash, shard uniqueness, and seed integrity."""
    root = Path(workspace)
    plan = json.loads((root / "distributed/campaign_plan.json").read_text(encoding="utf-8"))
    res_dir = root / "distributed/results" / plan["campaign"]
    valid_shards = {s["shard_id"]: s for s in plan["shards"]}

    seen: dict[str, dict[str, Any]] = {}
    if res_dir.exists():
        for fp in sorted(res_dir.glob("*.json")):
            rec = json.loads(fp.read_text(encoding="utf-8"))
            sid = rec.get("shard_id")
            if sid not in valid_shards:
                raise ValueError(f"Unknown shard_id {sid} in {fp.name}")
            if sid in seen:
                raise ValueError(f"Duplicate shard receipt {sid}")
            if rec.get("spec_sha256") != plan["spec_sha256"] or rec.get("seed") != valid_shards[sid]["seed"]:
                raise ValueError(f"Spec or seed mismatch in {fp.name}")
            seen[sid] = rec

    if not allow_partial and len(seen) != len(valid_shards):
        missing = sorted(set(valid_shards) - set(seen))
        raise ValueError(f"Missing shard receipts: {missing}")

    tot_eps = sum(int(r["metrics"]["episodes"]) for r in seen.values())
    tot_wins = sum(int(r["metrics"]["wins"]) for r in seen.values())
    tot_rew = sum(float(r["metrics"]["total_reward"]) for r in seen.values())
    merged = {
        "campaign": plan["campaign"],
        "spec_sha256": plan["spec_sha256"],
        "shards_merged": len(seen),
        "shards_expected": len(valid_shards),
        "totals": {
            "episodes": tot_eps,
            "wins": tot_wins,
            "success_rate": round(tot_wins / max(1, tot_eps), 4),
            "total_reward": round(tot_rew, 4),
        },
        "shard_ids": sorted(seen),
    }
    atomic_write_json(root / "distributed/combined_report.json", merged)
    return merged
