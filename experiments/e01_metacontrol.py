"""E01 — Principal Scientific Experiment: Counterfactual Adaptive Neural Resource Allocation (Section 15).

Compares B0..B8, AION-LinUCB, AION-CostRL, AION-LearnedValue (with & without tree search),
and an explicitly isolated Hindsight Oracle reference across clean, mixed_corruption, and ood_four_rooms regimes.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any
import numpy as np
import torch

from baselines.e01_baselines import (
    B0ExactSoftwarePlanner,
    B1MatchedGRUAgent,
    B2MatchedTransformerAgent,
    B3StaticSpecialistEnsemble,
    B4LearnedMoEAgent,
    B5HandEngineeredAdaptiveAgent,
    B6ParticleFilterAgent,
    B7AlwaysOnWhiteMatterAgent,
    B8ExistingAscentAgent,
    train_matched_baselines,
)
from aion.core.metacontroller import (
    NUM_INTERVENTIONS,
    AionCoreAgent,
    train_aion_trunk_and_metacontroller,
)
from aion.datasets.envs import TEST0, TRAIN0, VAL0, AionAdaptiveWorld
from aion.nexus.evidence import EvidenceLedger, EvidenceRecord, atomic_write_json
from aion.nexus.stats import holm_bonferroni, paired_bootstrap_ci, paired_permutation_pvalue, pareto_frontier


def _evaluate_policy_on_seeds(
    agent: Any,
    env_seeds: list[int],
    regime: str,
) -> dict[str, Any]:
    agent.accountant.reset()
    successes: list[float] = []
    partial_successes: list[float] = []
    rewards: list[float] = []
    collections: list[float] = []
    hazards: list[int] = []
    step_latencies_us: list[float] = []

    for s in env_seeds:
        env = AionAdaptiveWorld(s, regime=regime)
        agent.reset()
        while not env.done:
            o = env.obs()
            t0 = time.perf_counter()
            act = agent.act(env, o)
            step_latencies_us.append((time.perf_counter() - t0) * 1e6)
            env.step(act)
        successes.append(float(env.success))
        partial_successes.append(float(env.partial_success))
        rewards.append(float(env.total_reward))
        collections.append(float(env.collected / max(1, env.n_res)))
        hazards.append(int(env.hazard_hits))

    acc_summary = agent.accountant.summary()
    n_eps = max(1, len(env_seeds))
    return {
        "episodes": len(env_seeds),
        "regime": regime,
        "success_rate": round(float(np.mean(successes)), 4),
        "resource_completion_rate": round(float(np.mean(partial_successes)), 4),
        "mean_collection_ratio": round(float(np.mean(collections)), 4),
        "mean_reward": round(float(np.mean(rewards)), 4),
        "mean_hazard_hits": round(float(np.mean(hazards)), 4),
        "mean_macs_per_episode": round(acc_summary["total_macs"] / n_eps, 1),
        "metacontroller_macs_per_episode": round(acc_summary["metacontroller_macs"] / n_eps, 1),
        "energy_proxy_nj_per_episode": round(acc_summary["energy_proxy_nj_labelled_op_proxy"] / n_eps, 3),
        "p50_step_us": round(float(np.percentile(step_latencies_us, 50)), 2) if step_latencies_us else 0.0,
        "p95_step_us": round(float(np.percentile(step_latencies_us, 95)), 2) if step_latencies_us else 0.0,
        "p99_step_us": round(float(np.percentile(step_latencies_us, 99)), 2) if step_latencies_us else 0.0,
        "intervention_counts": acc_summary["intervention_counts"],
        "per_episode_success": successes,
    }


def _evaluate_hindsight_oracle(trunk: Any, env_seeds: list[int], regime: str) -> dict[str, Any]:
    """Non-deployable hindsight upper bound that clones the environment at test time across candidate arms.
    Explicitly tagged as 'Theoretically derived' upper bound so it NEVER enters deployable agent claims!
    """
    probe = AionCoreAgent(trunk, policy_mode="always_zero", episode_mac_budget=10**9)
    wins = 0
    rewards: list[float] = []
    candidate_arms = (0, 2, 3, 5, 6, 10, 15)
    for s in env_seeds:
        env = AionAdaptiveWorld(s, regime=regime)
        probe.reset()
        while not env.done:
            o = env.obs()
            best_arm = 0
            best_u = -1e9
            env_snap = env.clone()
            ag_snap = probe.clone_state()
            for arm in candidate_arms:
                ec = env_snap.clone()
                probe.restore_state(ag_snap)
                a = probe.act(ec, ec.obs(), force_arm=arm)
                u = float(ec.step(a))
                for _ in range(3):
                    if ec.done:
                        break
                    a2 = probe.act(ec, ec.obs(), force_arm=0)
                    u += 0.9 * float(ec.step(a2))
                if u > best_u:
                    best_u = u
                    best_arm = arm
            probe.restore_state(ag_snap)
            act = probe.act(env, o, force_arm=best_arm)
            env.step(act)
        wins += int(env.success)
        rewards.append(float(env.total_reward))
    return {
        "non_deployable_oracle": True,
        "episodes": len(env_seeds),
        "success_rate": round(wins / max(1, len(env_seeds)), 4),
        "mean_reward": round(float(np.mean(rewards)), 4),
    }


def run_e01(workspace: str | Path, profile: str = "pilot", max_seeds: int | None = None) -> dict[str, Any]:
    root = Path(workspace)
    cfg_path = root / f"configs/{profile}.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    seeds: list[int] = cfg["seeds"][:max_seeds] if max_seeds else cfg["seeds"]
    n_train = int(cfg["train_episodes"])
    n_test = int(cfg.get("test_episodes", min(512, cfg.get("locked_final_episodes", 256))))
    epochs = int(cfg["epochs"])
    lambdas = cfg["resource_lambdas"]

    ascent_path = root / "models/upstream_baselines/ascent_core28_5k.pico"

    seed_runs: list[dict[str, Any]] = []
    agg_mixed: dict[str, list[float]] = {}
    agg_clean: dict[str, list[float]] = {}
    agg_ood: dict[str, list[float]] = {}
    agg_macs: dict[str, list[float]] = {}
    agg_lat: dict[str, list[float]] = {}
    ep_paired_aion: list[float] = []
    ep_paired_best_neural: dict[str, list[float]] = {k: [] for k in ("B1_GRU", "B2_Transformer", "B3_StaticEnsemble", "B4_LearnedMoE", "B5_HandAdaptive", "B6_ParticleFilter", "B7_WhiteMatterNoMeta", "B8_ASCENT_c548")}

    saved_flagship = False
    for run_idx, train_seed in enumerate(seeds):
        tr_env_seeds = [TRAIN0 + train_seed * 1000 + i for i in range(n_train)]
        te_env_seeds = [VAL0 + run_idx * 1000 + i for i in range(n_test)] if profile == "smoke" else [TEST0 + i for i in range(n_test)]

        trunk, val_net, bandit, rl_pol, tr_stats = train_aion_trunk_and_metacontroller(
            tr_env_seeds, epochs=epochs, horizon=6, lambdas=lambdas, seed=train_seed
        )
        b1_mod, b2_mod, b4_mod = train_matched_baselines(tr_env_seeds, epochs=epochs, seed=train_seed)

        if not saved_flagship:
            ckpt_dir = root / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save({
                "seed": train_seed,
                "profile": profile,
                "trunk_state_dict": trunk.state_dict(),
                "value_net_state_dict": val_net.state_dict(),
                "rl_policy_state_dict": rl_pol.state_dict(),
                "train_stats": tr_stats,
            }, ckpt_dir / f"aion_core_e01_{profile}.pt")
            saved_flagship = True

        systems: dict[str, Any] = {
            "B0_ExactSoftwareBFS": B0ExactSoftwarePlanner(),
            "B1_GRU": B1MatchedGRUAgent(b1_mod),
            "B2_Transformer": B2MatchedTransformerAgent(b2_mod),
            "B3_StaticEnsemble": B3StaticSpecialistEnsemble(trunk),
            "B4_LearnedMoE": B4LearnedMoEAgent(b4_mod),
            "B5_HandAdaptive": B5HandEngineeredAdaptiveAgent(trunk),
            "B6_ParticleFilter": B6ParticleFilterAgent(trunk),
            "B7_WhiteMatterNoMeta": B7AlwaysOnWhiteMatterAgent(trunk),
            "B8_ASCENT_c548": B8ExistingAscentAgent(ascent_path),
            "AION_ZeroExtraCompute": AionCoreAgent(trunk, val_net, policy_mode="always_zero", lambdas=lambdas),
            "AION_LinUCB": AionCoreAgent(trunk, val_net, policy_mode="linucb", bandit=bandit, lambdas=lambdas),
            "AION_CostRL": AionCoreAgent(trunk, val_net, policy_mode="cost_rl", rl_policy=rl_pol, lambdas=lambdas),
            "AION_LearnedValue": AionCoreAgent(trunk, val_net, policy_mode="learned_value", lambdas=lambdas, enable_tree_search=True),
        }

        per_sys: dict[str, Any] = {}
        for sname, agent in systems.items():
            res_mix = _evaluate_policy_on_seeds(agent, te_env_seeds, "mixed_corruption")
            res_cln = _evaluate_policy_on_seeds(agent, te_env_seeds[: max(16, n_test // 2)], "clean")
            res_ood = _evaluate_policy_on_seeds(agent, te_env_seeds[: max(16, n_test // 2)], "ood_four_rooms")
            agg_mixed.setdefault(sname, []).append(res_mix["success_rate"])
            agg_clean.setdefault(sname, []).append(res_cln["success_rate"])
            agg_ood.setdefault(sname, []).append(res_ood["success_rate"])
            agg_macs.setdefault(sname, []).append(res_mix["mean_macs_per_episode"])
            agg_lat.setdefault(sname, []).append(res_mix["p50_step_us"])
            if sname == "AION_LearnedValue":
                ep_paired_aion.extend(res_mix["per_episode_success"])
            elif sname in ep_paired_best_neural:
                ep_paired_best_neural[sname].extend(res_mix["per_episode_success"])

            # Strip raw episode vector in per-seed summary to keep JSON concise
            res_mix_short = {k: v for k, v in res_mix.items() if k != "per_episode_success"}
            res_cln_short = {k: v for k, v in res_cln.items() if k != "per_episode_success"}
            res_ood_short = {k: v for k, v in res_ood.items() if k != "per_episode_success"}
            per_sys[sname] = {"mixed_corruption": res_mix_short, "clean": res_cln_short, "ood_four_rooms": res_ood_short}

        oracle_res = _evaluate_hindsight_oracle(trunk, te_env_seeds[: min(32, n_test)], "mixed_corruption")
        seed_runs.append({
            "seed": train_seed,
            "train_stats": tr_stats,
            "systems": per_sys,
            "hindsight_oracle_reference": oracle_res,
        })

    # Aggregate statistics & paired hypothesis tests against all neural/adaptive baselines B1..B8
    summary_table: list[dict[str, Any]] = []
    for sname in agg_mixed:
        m_arr = np.asarray(agg_mixed[sname])
        c_arr = np.asarray(agg_clean[sname])
        o_arr = np.asarray(agg_ood[sname])
        mac_arr = np.asarray(agg_macs[sname])
        lat_arr = np.asarray(agg_lat[sname])
        summary_table.append({
            "name": sname,
            "classification": "Internally measured",
            "mixed_success_mean": round(float(m_arr.mean()), 4),
            "mixed_success_std": round(float(m_arr.std(ddof=1)) if m_arr.size > 1 else 0.0, 4),
            "clean_success_mean": round(float(c_arr.mean()), 4),
            "ood_four_rooms_mean": round(float(o_arr.mean()), 4),
            "mean_macs_per_episode": round(float(mac_arr.mean()), 1),
            "p50_step_us": round(float(lat_arr.mean()), 2),
        })

    raw_pvals: list[float] = []
    comp_names: list[str] = []
    paired_tests: dict[str, Any] = {}
    for bname, b_eps in ep_paired_best_neural.items():
        ci = paired_bootstrap_ci(ep_paired_aion, b_eps)
        pv = paired_permutation_pvalue(ep_paired_aion, b_eps)
        raw_pvals.append(pv)
        comp_names.append(bname)
        paired_tests[f"AION_LearnedValue_vs_{bname}"] = {**ci, "p_raw": round(pv, 6)}

    adj_p = holm_bonferroni(raw_pvals)
    for bname, ap in zip(comp_names, adj_p):
        paired_tests[f"AION_LearnedValue_vs_{bname}"]["p_holm"] = round(ap, 6)

    # Compute savings vs StaticEnsemble (B3)
    aion_macs = float(np.mean(agg_macs["AION_LearnedValue"]))
    b3_macs = float(np.mean(agg_macs["B3_StaticEnsemble"]))
    compute_savings_vs_b3 = 1.0 - (aion_macs / max(1.0, b3_macs))

    frontier = pareto_frontier(
        summary_table,
        maximize_keys=("mixed_success_mean",),
        minimize_keys=("mean_macs_per_episode",),
    )

    receipt = {
        "experiment_id": "E01",
        "title": "Counterfactual Adaptive Neural Resource Allocation",
        "profile": profile,
        "classification": "Internally measured",
        "seeds": seeds,
        "episodes_per_seed_mixed": n_test,
        "summary_table": summary_table,
        "paired_statistical_tests": paired_tests,
        "compute_savings_vs_static_ensemble_pct": round(compute_savings_vs_b3 * 100.0, 2),
        "pareto_frontier": [p["name"] for p in frontier],
        "seed_runs": seed_runs,
    }

    out_path = root / f"evidence/E01_metacontrol_{profile}.json"
    digest = atomic_write_json(out_path, receipt)

    ledger = EvidenceLedger(root / "evidence/ledger.json")
    ledger.assert_empirical_table_rows(summary_table)
    ledger.add(EvidenceRecord(
        record_id=f"E01-METACONTROL-{profile.upper()}",
        experiment_id="E01",
        claim=f"Evaluated AION counterfactual metacontroller ({profile}, {len(seeds)} seeds) against B0-B8 baselines including full metacontroller MAC/latency accounting.",
        classification="Internally measured",
        metrics={
            "aion_mixed_success": round(float(np.mean(agg_mixed["AION_LearnedValue"])), 4),
            "aion_clean_success": round(float(np.mean(agg_clean["AION_LearnedValue"])), 4),
            "b0_software_mixed": round(float(np.mean(agg_mixed["B0_ExactSoftwareBFS"])), 4),
            "b1_gru_mixed": round(float(np.mean(agg_mixed["B1_GRU"])), 4),
            "b3_static_ensemble_mixed": round(float(np.mean(agg_mixed["B3_StaticEnsemble"])), 4),
            "compute_savings_vs_b3_pct": round(compute_savings_vs_b3 * 100.0, 2),
        },
        seeds=seeds,
        artifact_hashes={"receipt_sha256": digest},
    ))
    return receipt
