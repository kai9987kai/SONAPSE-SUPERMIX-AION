"""E02 — AION-SENTINEL Predictive Multi-Hypothesis Perception Benchmark (Section 6 & 16).

Evaluates Raw PICO-1, EgoConsensus v1, Argon EgoConsensus v2, ASCENT CompactToroidal c548,
ParticleFilter (K=16), and AION-SENTINEL EgoConsensus v3 across 12 distinct sensory corruption
regimes including burst-then-clean reversible state recovery, lag=2, variable lag, moving obstacles,
and simultaneous multi-mode corruption. Separately reports map, state, metadata, and working memory bytes.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np

from aion.datasets.envs import TEST0, PicoGridWorld
from aion.nexus.evidence import EvidenceLedger, EvidenceRecord, atomic_write_json
from aion.nexus.stats import paired_bootstrap_ci
from aion.sentinel.perception import (
    CompactToroidalFilterC548,
    EgoConsensusV1,
    EgoConsensusV2,
    EgoConsensusV3Sentinel,
    ParticlePerceptionFilter,
)
from aion.streamx.pico_container import PicoNumpyAgent


def _run_regime_episode(
    seed: int,
    ag: PicoNumpyAgent,
    filt: Any,
    regime_name: str,
    regime_kw: dict[str, Any],
) -> tuple[bool, float, dict[str, Any]]:
    ag.reset(1)
    if filt is not None:
        filt.reset(1) if hasattr(filt, "B") else filt.reset()

    transient_burst = regime_name == "transient_burst_recovery"
    correlated_patch = regime_name == "correlated_spatial_patch"
    kw = {k: v for k, v in regime_kw.items() if k not in ("transient_burst", "correlated_patch")}
    env = PicoGridWorld(seed, **kw)
    corrupt_rng = np.random.default_rng(seed + 777_777)

    unlatched_at_end = False
    while not env.done:
        raw_o = env.obs()
        if transient_burst and 3 <= env.t <= 8:
            # Heavy temporary burst corruption in steps 3..8, then completely clean for steps 9..max_steps!
            vis = raw_o[:50]
            flips = corrupt_rng.random(50) < 0.35
            raw_o[:50] = np.where(flips, 1.0 - vis, vis).astype(np.float32)
        elif correlated_patch and corrupt_rng.random() < 0.30:
            # Correlated 2x2 block inversion
            vis2 = raw_o[:50].reshape(2, 5, 5)
            r0 = int(corrupt_rng.integers(0, 4))
            c0 = int(corrupt_rng.integers(0, 4))
            if r0 <= 2 <= r0 + 1 and c0 <= 2 <= c0 + 1:
                pass
            vis2[:, r0 : r0 + 2, c0 : c0 + 2] = 1.0 - vis2[:, r0 : r0 + 2, c0 : c0 + 2]
            raw_o[:50] = vis2.ravel()

        if filt is None:
            proc_o = np.where(raw_o < -0.5, 0.0, raw_o).astype(np.float32)
            diag = {}
        elif hasattr(filt, "B"):
            proc_o = filt.filter(raw_o)
            diag = {"latched_noisy": bool(filt.noisy[0])}
        else:
            res = filt.filter(raw_o)
            if isinstance(res, tuple):
                proc_o, diag = res
            else:
                proc_o, diag = res, {}
        act = int(ag.step(proc_o))
        env.step(act)

    if isinstance(filt, EgoConsensusV3Sentinel):
        unlatched_at_end = bool(filt.posterior[0] > 0.75)
    elif hasattr(filt, "noisy"):
        noisy_val = filt.noisy[0] if isinstance(filt.noisy, np.ndarray) else filt.noisy
        unlatched_at_end = not bool(noisy_val)

    return env.success, float(env.collected / max(1, env.n_res)), {"unlatched_clean_at_end": unlatched_at_end}


def run_e02(workspace: str | Path, n_episodes: int = 100) -> dict[str, Any]:
    root = Path(workspace)
    shared_teacher = PicoNumpyAgent(root / "models/upstream_baselines/pico1_teacher.pico")
    seeds = [TEST0 + i for i in range(n_episodes)]

    regimes: dict[str, dict[str, Any]] = {
        "clean_lag0": {"noise": 0.0},
        "iid_bit_flip_5pct": {"noise": 0.05},
        "iid_bit_flip_10pct": {"noise": 0.10},
        "burst_corruption": {"noise": 0.01, "burst_p": 0.12},
        "correlated_spatial_patch": {"correlated_patch": True},
        "frame_dropout_25pct": {"dropout_p": 0.25},
        "delay_lag1": {"delay_steps": 1},
        "delay_lag2": {"delay_steps": 2},
        "variable_latency_0_to_2": {"delay_steps": 2, "variable_delay": True},
        "moving_obstacles_2": {"noise": 0.03, "moving_obstacles": 2},
        "transient_burst_recovery": {"transient_burst": True},
        "simultaneous_noise_dropout_lag1": {"noise": 0.04, "dropout_p": 0.15, "delay_steps": 1},
    }

    filter_factories = {
        "Raw_Unfiltered": lambda: None,
        "EgoConsensus_v1": lambda: EgoConsensusV1(map_dim=64),
        "EgoConsensus_v2_Argon": lambda: EgoConsensusV2(map_dim=128),
        "ASCENT_Toroidal_c548": lambda: CompactToroidalFilterC548(torus_dim=16),
        "ParticleFilter_K16": lambda: ParticlePerceptionFilter(n_particles=16, map_dim=32),
        "AION_SENTINEL_v3": lambda: EgoConsensusV3Sentinel(map_dim=32),
    }

    regime_results: dict[str, dict[str, Any]] = {}
    v3_all: list[float] = []
    v2_all: list[float] = []
    v1_all: list[float] = []

    for rname, rkw in regimes.items():
        regime_results[rname] = {}
        for fname, factory in filter_factories.items():
            wins: list[float] = []
            colls: list[float] = []
            unlatched_cnt = 0
            for s in seeds:
                ok, cr, info = _run_regime_episode(s, shared_teacher, factory(), rname, rkw)
                wins.append(float(ok))
                colls.append(cr)
                unlatched_cnt += int(info["unlatched_clean_at_end"])
            sr = round(float(np.mean(wins)), 4)
            regime_results[rname][fname] = {
                "success_rate": sr,
                "collection_rate": round(float(np.mean(colls)), 4),
                "unlatched_clean_end_rate": round(unlatched_cnt / max(1, len(seeds)), 4),
            }
            if rname != "clean_lag0":
                if fname == "AION_SENTINEL_v3":
                    v3_all.extend(wins)
                elif fname == "EgoConsensus_v2_Argon":
                    v2_all.extend(wins)
                elif fname == "EgoConsensus_v1":
                    v1_all.extend(wins)

    memory_table = {
        fname: (factory().memory_bytes() if factory() is not None else {"map_bytes": 0, "state_bytes": 0, "metadata_bytes": 0, "working_bytes": 0})
        for fname, factory in filter_factories.items()
    }

    receipt = {
        "experiment_id": "E02",
        "title": "AION-SENTINEL Multi-Hypothesis Temporal Perception vs EgoConsensus v1/v2/c548/ParticleFilter",
        "classification": "Internally measured",
        "episodes_per_regime": n_episodes,
        "regimes": regime_results,
        "separate_runtime_memory_accounting_bytes": memory_table,
        "paired_corrupted_comparison": {
            "v3_vs_v2": paired_bootstrap_ci(v3_all, v2_all),
            "v3_vs_v1": paired_bootstrap_ci(v3_all, v1_all),
        },
    }

    out_path = root / "evidence/E02_sentinel_perception.json"
    digest = atomic_write_json(out_path, receipt)

    ledger = EvidenceLedger(root / "evidence/ledger.json")
    ledger.add(EvidenceRecord(
        record_id="E02-SENTINEL-PERCEPTION",
        experiment_id="E02",
        claim="Evaluated AION-SENTINEL v3 across 12 corruption regimes with separate map/state/metadata/working memory accounting and reversible burst unlatching.",
        classification="Internally measured",
        metrics={
            "clean_lag0_v3": regime_results["clean_lag0"]["AION_SENTINEL_v3"]["success_rate"],
            "clean_lag0_raw": regime_results["clean_lag0"]["Raw_Unfiltered"]["success_rate"],
            "delay_lag2_v3_vs_v2": [
                regime_results["delay_lag2"]["AION_SENTINEL_v3"]["success_rate"],
                regime_results["delay_lag2"]["EgoConsensus_v2_Argon"]["success_rate"],
            ],
            "transient_burst_unlatched_v3_vs_v2": [
                regime_results["transient_burst_recovery"]["AION_SENTINEL_v3"]["unlatched_clean_end_rate"],
                regime_results["transient_burst_recovery"]["EgoConsensus_v2_Argon"]["unlatched_clean_end_rate"],
            ],
            "overall_corrupted_v3_minus_v2_pp": round(receipt["paired_corrupted_comparison"]["v3_vs_v2"]["mean_diff"] * 100.0, 2),
        },
        artifact_hashes={"receipt_sha256": digest},
    ))
    return receipt
