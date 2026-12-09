"""AION command-line interface (Section 29).

Every command maps onto implemented, executable code. Commands that train or re-run experiments
never overwrite hash-verified receipts in ``evidence/``: re-runs execute inside a sandbox copy of
the inputs under ``runs/`` and are compared against the canonical receipt. Serving is loopback-only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, Callable

from aion.nexus.evidence import EvidenceLedger, sha256_file

REDISTRIBUTABLE_LICENCES = {"MIT", "CC0-1.0", "Apache-2.0", "CC-BY-4.0"}
TIMING_OR_HOST_KEYS = (
    "us", "_ms", "latency", "seconds", "wall", "time", "rss", "working_set", "throughput",
    "per_sec", "steps_per", "generated_at", "timestamp", "sha256", "path", "host", "init",
)


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------
def _ensure_import_paths(root: Path) -> None:
    for p in (root, root / "src"):
        sp = str(p.resolve())
        if sp not in sys.path:
            sys.path.insert(0, sp)


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _write_run_record(root: Path, name: str, payload: dict[str, Any]) -> Path:
    out = root / "runs" / f"{name}-{_stamp()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    return out


def verify_receipts(workspace: Path) -> dict:
    folder = workspace / "evidence"
    ledger_path = folder / "ledger.json"
    if not ledger_path.is_file():
        raise FileNotFoundError(ledger_path)
    ledger = EvidenceLedger(ledger_path)
    hashes = {sha256_file(p): p.name for p in folder.glob("E*.json")}
    verified, missing = {}, []
    for rid, row in sorted(ledger.records.items()):
        digest = row.artifact_hashes.get("receipt_sha256")
        if digest and digest in hashes:
            verified[rid] = hashes[digest]
        else:
            missing.append(rid)
    return {"verified": verified, "missing_or_mismatched": missing, "ok": bool(verified) and not missing}


def _make_sandbox(root: Path, label: str) -> Path:
    """Copy only the inputs experiments read (configs, upstream models, research, runtimes, checkpoints)."""
    sb = root / "runs" / f"sandbox-{label}-{_stamp()}"
    sb.mkdir(parents=True, exist_ok=False)
    for rel in ("configs", "models/upstream_baselines", "research", "runtimes"):
        src = root / rel
        if src.exists():
            shutil.copytree(src, sb / rel)
    (sb / "checkpoints").mkdir(parents=True, exist_ok=True)
    for ck in (root / "checkpoints").glob("*.pt"):
        shutil.copy2(ck, sb / "checkpoints" / ck.name)
    (sb / "evidence").mkdir(parents=True, exist_ok=True)
    (sb / "exports").mkdir(parents=True, exist_ok=True)
    return sb


def _numeric_leaves(obj: Any, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_numeric_leaves(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(_numeric_leaves(v, f"{prefix}[{i}]"))
    elif isinstance(obj, bool):
        out[prefix] = float(obj)
    elif isinstance(obj, (int, float)) and math.isfinite(float(obj)):
        out[prefix] = float(obj)
    return out


def _is_timing_key(path: str) -> bool:
    leaf = path.split(".")[-1].split("[")[0].lower()
    return any(tok in leaf for tok in TIMING_OR_HOST_KEYS)


def compare_receipts(canonical: dict[str, Any], rerun: dict[str, Any], rel_tol: float = 1e-6) -> dict[str, Any]:
    """Compare deterministic numeric leaves; timing / host-memory / hash fields are excluded and counted."""
    a, b = _numeric_leaves(canonical), _numeric_leaves(rerun)
    shared = sorted(set(a) & set(b))
    excluded = [k for k in shared if _is_timing_key(k)]
    compared = [k for k in shared if not _is_timing_key(k)]
    mismatches = []
    for k in compared:
        x, y = a[k], b[k]
        if abs(x - y) > rel_tol * max(1.0, abs(x), abs(y)):
            mismatches.append({"field": k, "canonical": x, "rerun": y})
    return {
        "compared_numeric_fields": len(compared),
        "excluded_timing_or_host_fields": len(excluded),
        "fields_only_in_canonical": len(set(a) - set(b)),
        "fields_only_in_rerun": len(set(b) - set(a)),
        "mismatch_count": len(mismatches),
        "first_mismatches": mismatches[:12],
        "exact_numeric_match": len(mismatches) == 0 and len(compared) > 0,
    }


# --------------------------------------------------------------------------------------
# Experiment registry (each entry points at an existing, executable harness)
# --------------------------------------------------------------------------------------
def _experiment_registry() -> dict[str, dict[str, Any]]:
    return {
        "E00": {"module": "experiments.e00_reproduce", "fn": "run_e00", "receipts": ["E00_historical_reproduction.json"]},
        "E01": {"module": "experiments.e01_metacontrol", "fn": "run_e01", "receipts": ["E01_metacontrol_{profile}.json"], "profile": True},
        "E02": {"module": "experiments.e02_sentinel", "fn": "run_e02", "receipts": ["E02_sentinel_perception.json"]},
        "E03": {"module": "experiments.e03_whitematter", "fn": "run_e03", "receipts": ["E03_whitematter_reference.json", "E03_incremental_parity_recheck.json"]},
        "E04": {"module": "experiments.e04_axon_channels", "fn": "run_e04", "receipts": ["E04_axon_channels.json"]},
        "E05": {"module": "experiments.e05_multimodal", "fn": "run_e05", "receipts": ["E05_multimodal_confluence.json"]},
        "E06": {"module": "experiments.e06_e07_rhizome", "fn": "run_e06_and_e07", "receipts": ["E06_metric_tree.json"]},
        "E07": {"module": "experiments.e06_e07_rhizome", "fn": "run_e06_and_e07", "receipts": ["E07_contextual_copying.json"]},
        "E08": {"module": "experiments.e08_to_e11_e15_e16", "fn": "run_e08_biological_topology", "receipts": ["E08_biological_topology.json"]},
        "E09": {"module": "experiments.e08_to_e11_e15_e16", "fn": "run_e09_and_e15_structural_and_morphogenesis", "receipts": ["E09_structural_adaptation.json"]},
        "E10": {"module": "experiments.e08_to_e11_e15_e16", "fn": "run_e10_e11_e16_and_axiom", "receipts": ["E10_training_mechanisms.json"]},
        "E11": {"module": "experiments.e08_to_e11_e15_e16", "fn": "run_e10_e11_e16_and_axiom", "receipts": ["E11_failure_distillation.json"]},
        "E12": {"module": "experiments.e12_e13_streamx", "fn": "run_e12_and_e13", "receipts": ["E12_dynamic_precision.json"]},
        "E13": {"module": "experiments.e12_e13_streamx", "fn": "run_e12_and_e13", "receipts": ["E13_native_memory_execution.json"]},
        "E14": {"module": "experiments.e14_e17_e18_e19", "fn": "run_e14_generative_intelligence", "receipts": ["E14_nanoforge_generative.json"]},
        "E15": {"module": "experiments.e08_to_e11_e15_e16", "fn": "run_e09_and_e15_structural_and_morphogenesis", "receipts": ["E15_embodied_morphogenesis.json"]},
        "E16": {"module": "experiments.e08_to_e11_e15_e16", "fn": "run_e10_e11_e16_and_axiom", "receipts": ["E16_continual_and_axiom.json"]},
        "E17": {"module": "experiments.e14_e17_e18_e19", "fn": "run_e17_e18_e19_flagship_transfer_and_verification", "receipts": ["E17_flagship_integration.json"]},
        "E18": {"module": "experiments.e14_e17_e18_e19", "fn": "run_e17_e18_e19_flagship_transfer_and_verification", "receipts": ["E18_cross_domain_transfer.json"]},
        "E19": {"module": "experiments.e14_e17_e18_e19", "fn": "run_e17_e18_e19_flagship_transfer_and_verification", "receipts": ["E19_external_replication.json"]},
        "E20": {"module": "experiments.e20_grounded_cutoff", "fn": "run", "receipts": ["E20_grounded_cutoff.json"]},
    }


def _receipt_status(root: Path, receipt_names: list[str]) -> list[dict[str, Any]]:
    ledger_hashes: set[str] = set()
    lp = root / "evidence/ledger.json"
    if lp.is_file():
        led = json.loads(lp.read_text(encoding="utf-8"))
        ledger_hashes = {r.get("artifact_hashes", {}).get("receipt_sha256") for r in led.get("records", [])}
    rows = []
    for name in receipt_names:
        p = root / "evidence" / name
        if not p.is_file():
            rows.append({"receipt": name, "present": False})
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        rows.append({
            "receipt": name,
            "present": True,
            "ledger_hash_verified": sha256_file(p) in ledger_hashes,
            "classification": d.get("classification"),
            "title": d.get("title"),
        })
    return rows


# --------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------
def cmd_doctor(root: Path, args: argparse.Namespace) -> int:
    def _ver(mod: str) -> str | None:
        try:
            return getattr(importlib.import_module(mod), "__version__", "installed")
        except Exception:
            return None

    gcc = shutil.which("gcc") or (r"C:\msys64\ucrt64\bin\gcc.exe" if Path(r"C:\msys64\ucrt64\bin\gcc.exe").exists() else None)
    clang = shutil.which("clang") or (r"C:\Program Files\LLVM\bin\clang.exe" if Path(r"C:\Program Files\LLVM\bin\clang.exe").exists() else None)
    node = shutil.which("node")
    du = shutil.disk_usage(root)
    exe = root / "runtimes/windows/aion_pico_cli.exe"
    wasm = root / "runtimes/wasm/aion_pico.wasm"
    forbidden = [p.relative_to(root).as_posix() for p in root.rglob("model_sub5kb.pico") if "runs" not in p.parts]
    try:
        rec = verify_receipts(root)
        receipts = {"ok": rec["ok"], "verified": len(rec["verified"]), "missing_or_mismatched": rec["missing_or_mismatched"]}
    except FileNotFoundError:
        receipts = {"ok": False, "verified": 0, "missing_or_mismatched": ["ledger.json missing"]}

    report = {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "packages": {m: _ver(m) for m in ("numpy", "torch", "scipy", "pytest")},
        "toolchains": {"c99_compiler_found": bool(gcc), "clang_wasm_found": bool(clang), "nodejs_found": bool(node)},
        "runtimes": {
            "c99_cli_present": exe.exists(),
            "c99_cli_sha256": sha256_file(exe) if exe.exists() else None,
            "wasm_present": wasm.exists(),
            "wasm_sha256": sha256_file(wasm) if wasm.exists() else None,
        },
        "disk_free_gb": round(du.free / 1024**3, 2),
        "evidence_receipts": receipts,
        "governance": {
            "model_sub5kb_pico_absent": not forbidden,
            "forbidden_artifacts_found": forbidden,
            "observatory_built": (root / "applications/observatory/index.html").exists(),
        },
    }
    required_ok = (
        report["packages"]["numpy"] is not None
        and report["packages"]["torch"] is not None
        and receipts["ok"]
        and not forbidden
    )
    report["ok"] = bool(required_ok)
    _print(report)
    return 0 if required_ok else 1


def cmd_sources_audit(root: Path, args: argparse.Namespace) -> int:
    dg_path = root / "research/dependency_graph.json"
    dg = json.loads(dg_path.read_text(encoding="utf-8"))
    deps = dg.get("dependencies", [])
    required = ("id", "repository_url", "exists", "licence", "research_contribution", "implementation_status",
                "verification_status", "known_limitations", "reuse_disposition")
    incomplete = [d.get("id", "?") for d in deps if any(k not in d for k in required)]
    raw_text = dg_path.read_text(encoding="utf-8")

    by_licence: dict[str, int] = {}
    by_reuse: dict[str, int] = {}
    missing_repos = []
    for d in deps:
        by_licence[str(d.get("licence"))] = by_licence.get(str(d.get("licence")), 0) + 1
        by_reuse[str(d.get("reuse_disposition"))] = by_reuse.get(str(d.get("reuse_disposition")), 0) + 1
        if d.get("exists") is False:
            missing_repos.append(d.get("id"))

    local = []
    for p in sorted((root / "models/upstream_baselines").glob("*")):
        if not p.is_file():
            continue
        dig = sha256_file(p)
        owner = next((d for d in deps if dig in json.dumps(d)), None)
        local.append({
            "file": p.relative_to(root).as_posix(),
            "bytes": p.stat().st_size,
            "sha256": dig,
            "hash_recorded_in_dependency_graph": dig in raw_text,
            "source_id": owner.get("id") if owner else None,
            "source_licence": owner.get("licence") if owner else None,
            "redistributable_licence": bool(owner and owner.get("licence") in REDISTRIBUTABLE_LICENCES),
        })
    forbidden = [p.relative_to(root).as_posix() for p in root.rglob("model_sub5kb.pico") if "runs" not in p.parts]
    notice = (root / "NOTICE").read_text(encoding="utf-8") if (root / "NOTICE").exists() else ""
    result = {
        "mode": "offline re-audit of recorded dependency graph (no network access performed)",
        "dependency_graph_generated_at": dg.get("generated_at"),
        "total_entries": len(deps),
        "entries_missing_required_fields": incomplete,
        "repositories_recorded_as_nonexistent": missing_repos,
        "licence_counts": dict(sorted(by_licence.items())),
        "reuse_disposition_counts": dict(sorted(by_reuse.items())),
        "critical_evidence_corrections": dg.get("critical_evidence_corrections"),
        "redistributed_local_artifacts": local,
        "model_sub5kb_pico_absent": not forbidden,
        "notice_file_present": bool(notice),
    }
    ok = (not incomplete) and all(r["hash_recorded_in_dependency_graph"] and r["redistributable_licence"] for r in local) and not forbidden
    result["ok"] = ok
    _print(result)
    return 0 if ok else 1


def _run_in_sandbox(root: Path, label: str, fn: Callable[[Path], Any]) -> tuple[Path, Any, float]:
    sb = _make_sandbox(root, label)
    t0 = time.perf_counter()
    out = fn(sb)
    return sb, out, time.perf_counter() - t0


def cmd_reproduce(root: Path, args: argparse.Namespace) -> int:
    _ensure_import_paths(root)
    targets = {"e00": ("E00", "E00_historical_reproduction.json"), "e02": ("E02", "E02_sentinel_perception.json")}
    chosen = list(targets) if args.baseline == "all" else [args.baseline.lower()]
    reg = _experiment_registry()
    summary: dict[str, Any] = {"baselines": {}}
    all_ok = True
    for key in chosen:
        eid, receipt = targets[key]
        canon_p = root / "evidence" / receipt
        if not canon_p.is_file():
            summary["baselines"][eid] = {"error": f"canonical receipt {receipt} missing"}
            all_ok = False
            continue
        mod = importlib.import_module(reg[eid]["module"])
        fn = getattr(mod, reg[eid]["fn"])
        sb, _, secs = _run_in_sandbox(root, f"reproduce-{key}", lambda w: fn(w))
        rerun_p = sb / "evidence" / receipt
        cmp = compare_receipts(json.loads(canon_p.read_text(encoding="utf-8")), json.loads(rerun_p.read_text(encoding="utf-8")))
        summary["baselines"][eid] = {
            "sandbox": sb.relative_to(root).as_posix(),
            "wall_seconds": round(secs, 1),
            **cmp,
        }
        all_ok &= cmp["exact_numeric_match"]
    summary["ok"] = all_ok
    rec = _write_run_record(root, "reproduce", summary)
    summary["run_record"] = rec.relative_to(root).as_posix()
    _print(summary)
    return 0 if all_ok else 1


def cmd_train(root: Path, args: argparse.Namespace) -> int:
    _ensure_import_paths(root)
    import torch
    from aion.core.metacontroller import train_aion_trunk_and_metacontroller
    from aion.datasets.envs import TRAIN0

    cfg = json.loads((root / f"configs/{args.profile}.json").read_text(encoding="utf-8"))
    seed = int(args.seed if args.seed is not None else cfg["seeds"][0])
    n_train = int(cfg["train_episodes"])
    tr_seeds = [TRAIN0 + seed * 1000 + i for i in range(n_train)]
    t0 = time.perf_counter()
    trunk, val_net, _bandit, rl_pol, stats = train_aion_trunk_and_metacontroller(
        tr_seeds, epochs=int(cfg["epochs"]), horizon=6, lambdas=cfg["resource_lambdas"], seed=seed
    )
    secs = time.perf_counter() - t0
    ck = root / "checkpoints" / f"cli_train_{args.profile}_seed{seed}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "seed": seed,
        "profile": args.profile,
        "trunk_state_dict": trunk.state_dict(),
        "value_net_state_dict": val_net.state_dict(),
        "rl_policy_state_dict": rl_pol.state_dict(),
        "train_stats": stats,
    }, ck)
    n_params = sum(p.numel() for p in trunk.parameters()) + sum(p.numel() for p in val_net.parameters())
    payload = {
        "command": "train",
        "profile": args.profile,
        "seed": seed,
        "train_episodes": n_train,
        "epochs": int(cfg["epochs"]),
        "wall_seconds": round(secs, 2),
        "trunk_plus_value_net_parameters": int(n_params),
        "checkpoint": ck.relative_to(root).as_posix(),
        "checkpoint_bytes": ck.stat().st_size,
        "checkpoint_sha256": sha256_file(ck),
        "train_stats": stats,
        "note": "Training run only; no evidence receipt written. Use `benchmark --experiment E01 --rerun` for evaluated comparisons.",
    }
    rec = _write_run_record(root, f"train-{args.profile}", payload)
    payload["run_record"] = rec.relative_to(root).as_posix()
    _print(payload)
    return 0


def cmd_evaluate(root: Path, args: argparse.Namespace) -> int:
    _ensure_import_paths(root)
    import torch
    from aion.core.metacontroller import AionBaseTrunk, AionCoreAgent, InterventionValueNetwork
    from aion.datasets.envs import VAL0
    from experiments.e01_metacontrol import _evaluate_policy_on_seeds
    from aion.nexus.stats import paired_bootstrap_ci, paired_permutation_pvalue

    cfg = json.loads((root / f"configs/{args.profile}.json").read_text(encoding="utf-8"))
    ck = Path(args.checkpoint) if args.checkpoint else root / f"checkpoints/aion_core_e01_{args.profile}.pt"
    if not ck.is_absolute():
        ck = root / ck
    if not ck.is_file():
        print(json.dumps({"error": f"checkpoint not found: {ck.name}. Run `train` or `benchmark --experiment E01 --rerun` first."}))
        return 2
    blob = torch.load(ck, map_location="cpu", weights_only=False)
    trunk, val_net = AionBaseTrunk(), InterventionValueNetwork()
    trunk.load_state_dict(blob["trunk_state_dict"])
    val_net.load_state_dict(blob["value_net_state_dict"])
    trunk.eval()
    val_net.eval()
    lambdas = cfg["resource_lambdas"]
    n_val = int(args.episodes or cfg.get("val_episodes", 128))
    # Validation split only (VAL0...). The locked TEST0 split is never touched by this command.
    seeds = [VAL0 + 50_000 + i for i in range(n_val)]
    systems = {
        "AION_ZeroExtraCompute": AionCoreAgent(trunk, val_net, policy_mode="always_zero", lambdas=lambdas),
        "AION_LearnedValue": AionCoreAgent(trunk, val_net, policy_mode="learned_value", lambdas=lambdas, enable_tree_search=True),
    }
    results: dict[str, Any] = {}
    per_ep: dict[str, list[float]] = {}
    for name, agent in systems.items():
        results[name] = {}
        for regime in ("clean", "mixed_corruption", "ood_four_rooms"):
            r = _evaluate_policy_on_seeds(agent, seeds, regime)
            if regime == "mixed_corruption":
                per_ep[name] = r["per_episode_success"]
            results[name][regime] = {k: v for k, v in r.items() if k != "per_episode_success"}
    paired = {
        **paired_bootstrap_ci(per_ep["AION_LearnedValue"], per_ep["AION_ZeroExtraCompute"]),
        "p_permutation": round(paired_permutation_pvalue(per_ep["AION_LearnedValue"], per_ep["AION_ZeroExtraCompute"]), 6),
    }
    payload = {
        "command": "evaluate",
        "profile": args.profile,
        "split": "validation (VAL0+50000 ..), locked test split untouched",
        "episodes_per_regime": n_val,
        "checkpoint": ck.relative_to(root).as_posix() if ck.is_relative_to(root) else ck.name,
        "checkpoint_sha256": sha256_file(ck),
        "results": results,
        "paired_mixed_corruption_learned_value_minus_zero_compute": paired,
        "classification": "Internally measured",
    }
    rec = _write_run_record(root, f"evaluate-{args.profile}", payload)
    payload["run_record"] = rec.relative_to(root).as_posix()
    _print(payload)
    return 0


def cmd_benchmark(root: Path, args: argparse.Namespace) -> int:
    _ensure_import_paths(root)
    reg = _experiment_registry()
    eid = args.experiment.upper()
    if eid not in reg:
        print(json.dumps({"error": f"unknown experiment {eid}", "available": sorted(reg)}))
        return 2
    spec = reg[eid]
    receipts = [r.format(profile=args.profile) for r in spec["receipts"]]
    status = _receipt_status(root, receipts)
    out: dict[str, Any] = {"experiment": eid, "canonical_receipts": status}
    if eid == "E01":
        p = root / "evidence" / receipts[0]
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            out["summary_table"] = d.get("summary_table")
            out["paired_tests"] = d.get("paired_tests") or d.get("paired_hypothesis_tests")
    if not args.rerun:
        out["mode"] = "verified-receipt inspection (use --rerun to execute the harness in a sandbox copy)"
        _print(out)
        return 0 if all(s.get("present") and s.get("ledger_hash_verified") for s in status) else 1

    mod = importlib.import_module(spec["module"])
    fn = getattr(mod, spec["fn"])

    def _invoke(w: Path) -> Any:
        if spec.get("profile"):
            return fn(w, profile=args.profile, max_seeds=args.max_seeds)
        return fn(w)

    sb, _, secs = _run_in_sandbox(root, f"benchmark-{eid.lower()}", _invoke)
    comparisons = {}
    for r in receipts:
        canon, rerun = root / "evidence" / r, sb / "evidence" / r
        if canon.is_file() and rerun.is_file():
            comparisons[r] = compare_receipts(json.loads(canon.read_text(encoding="utf-8")), json.loads(rerun.read_text(encoding="utf-8")))
        else:
            comparisons[r] = {"rerun_receipt_present": rerun.is_file(), "canonical_present": canon.is_file()}
    out.update({
        "mode": "sandbox re-run",
        "sandbox": sb.relative_to(root).as_posix(),
        "wall_seconds": round(secs, 1),
        "comparison_vs_canonical": comparisons,
        "note": "Differences in stochastic-training experiments are expected across hosts/thread counts; canonical receipts are unchanged.",
    })
    rec = _write_run_record(root, f"benchmark-{eid.lower()}", out)
    out["run_record"] = rec.relative_to(root).as_posix()
    _print(out)
    return 0


def cmd_compress(root: Path, args: argparse.Namespace) -> int:
    _ensure_import_paths(root)
    from aion.specialists.model_family import build_and_export_model_family

    out_dir = root / "runs" / f"compress-{args.target.lower()}-{_stamp()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    summary = build_and_export_model_family(
        root, target=args.target, out_dir=out_dir, accounting_path=out_dir / "accounting.json"
    )
    secs = time.perf_counter() - t0
    tiers = summary.get("tiers", {})
    rows = {
        name: {k: d.get(k) for k in ("artifact", "format", "total_package_bytes", "ceiling_bytes", "within_ceiling",
                                     "params", "val_clean_success_rate", "sha256") if k in d}
        for name, d in tiers.items()
    }
    ok = bool(rows) and all(r.get("within_ceiling") for r in rows.values())
    payload = {
        "command": "compress",
        "target": args.target,
        "output_dir": out_dir.relative_to(root).as_posix(),
        "wall_seconds": round(secs, 1),
        "tiers": rows,
        "separate_runtime_executable_accounting": summary.get("separate_runtime_executable_accounting"),
        "ok": ok,
        "note": "Canonical E17 artifacts in exports/family/ are not modified by this command.",
    }
    _print(payload)
    return 0 if ok else 1


def cmd_runtime_verify(root: Path, args: argparse.Namespace) -> int:
    _ensure_import_paths(root)
    from aion.streamx.pico_container import PicoNumpyAgent
    from experiments.e12_e13_streamx import _write_trace_bin

    exe = root / "runtimes/windows/aion_pico_cli.exe"
    if os.name != "nt":
        alt = root / "runtimes/c99/aion_pico_cli"
        exe = alt if alt.exists() else exe
    wasm = root / "runtimes/wasm/aion_pico.wasm"
    node = shutil.which("node")
    models = [
        root / "models/upstream_baselines/pico1_teacher.pico",
        root / "models/upstream_baselines/ascent_core28_5k.pico",
        root / "models/upstream_baselines/connectome_mixed.pico",
        root / "exports/family/AION-SEED.pic2",
        root / "exports/family/AION-NANO.pico",
    ]
    work = root / "runs" / f"runtime-verify-{_stamp()}"
    work.mkdir(parents=True, exist_ok=True)
    tol = float(args.logit_tolerance)
    results: dict[str, Any] = {}
    action_ok = True
    for m in models:
        if not m.exists():
            results[m.name] = {"skipped": "artifact not present"}
            continue
        ag = PicoNumpyAgent(m)
        in_d, out_d = int(ag.cfg["in_dim"]), int(ag.t["head_w"].shape[0])
        trace = work / f"{m.stem}.trace.bin"
        n = _write_trace_bin(trace, ag, in_d, out_d, n_episodes=6, steps_per_ep=25)
        row: dict[str, Any] = {"model_sha256": sha256_file(m), "trace_steps": n}
        if exe.exists():
            proc = subprocess.run([str(exe), "bench-json", str(m), str(trace)], capture_output=True, text=True, timeout=60)
            if proc.returncode == 0:
                c = json.loads(proc.stdout)
                strat = c.get("strategies", {})
                row["c99"] = {
                    name: {"action_matches": s.get("action_matches"), "max_logit_err": s.get("max_logit_err")}
                    for name, s in strat.items()
                }
                for s in strat.values():
                    action_ok &= s.get("action_matches") == n
            else:
                row["c99"] = {"error": proc.stderr.strip()[:300]}
                action_ok = False
        else:
            row["c99"] = {"skipped": "C99 CLI binary not built"}
        if node and wasm.exists():
            proc = subprocess.run([node, str(root / "runtimes/wasm/verify_wasm.cjs"), str(wasm), str(m), str(trace)],
                                  capture_output=True, text=True, timeout=60)
            if proc.returncode == 0:
                w = json.loads(proc.stdout)
                row["wasm"] = {"action_matches": w.get("action_matches"), "max_logit_err": w.get("max_logit_err")}
                action_ok &= w.get("action_matches") == n
            else:
                row["wasm"] = {"error": proc.stderr.strip()[:300]}
                action_ok = False
        else:
            row["wasm"] = {"skipped": "Node.js or WASM binary not available"}
        errs = [v.get("max_logit_err") for v in row.get("c99", {}).values() if isinstance(v, dict) and v.get("max_logit_err") is not None]
        if isinstance(row.get("wasm"), dict) and row["wasm"].get("max_logit_err") is not None:
            errs.append(row["wasm"]["max_logit_err"])
        row["max_logit_err_all_runtimes"] = max(errs) if errs else None
        row["within_logit_tolerance"] = (max(errs) <= tol) if errs else None
        results[m.name] = row
    tol_fail = [k for k, v in results.items() if v.get("within_logit_tolerance") is False]
    payload = {
        "command": "runtime verify",
        "greedy_action_parity_all": action_ok,
        "logit_tolerance": tol,
        "models_exceeding_logit_tolerance": tol_fail,
        "results": results,
        "note": "Action parity is the gate; logit-tolerance exceedances are reported, not hidden.",
    }
    _write_run_record(root, "runtime-verify", payload)
    _print(payload)
    return 0 if action_ok else 1


def cmd_distributed(root: Path, args: argparse.Namespace) -> int:
    _ensure_import_paths(root)
    from distributed.twin_lab import build_distributed_plan, execute_worker_shards, merge_distributed_receipts

    if args.action == "plan":
        res = build_distributed_plan(root, n_shards=args.shards, disk_floor_gb=args.disk_floor_gb)
    elif args.action == "run":
        res = execute_worker_shards(root, worker=args.worker, max_shards=args.max_shards)
    else:
        res = merge_distributed_receipts(root, allow_partial=not args.strict)
    _print(res)
    return 0


def cmd_report_generate(root: Path, args: argparse.Namespace) -> int:
    _ensure_import_paths(root)
    from aion.evaluation.report_generator import generate_all_reports

    res = generate_all_reports(root)
    if args.with_observatory:
        from aion.observatory_builder import build_observatory_applications
        res["observatory"] = build_observatory_applications(root)
    _print(res)
    return 0


def cmd_observatory_build(root: Path, args: argparse.Namespace) -> int:
    _ensure_import_paths(root)
    from aion.observatory_builder import build_observatory_applications

    _print(build_observatory_applications(root))
    return 0


def cmd_serve(root: Path, args: argparse.Namespace) -> int:
    _ensure_import_paths(root)
    from aion.server import run_observatory_server

    result = run_observatory_server(root, port=args.port, self_test=args.self_test)
    _print(result)
    return int(args.self_test and not result["self_test_passed"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aion", description="SONAPSE-SUPERMIX-AION research CLI")
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check environment, toolchains, runtimes, receipts and governance gates")
    sub.add_parser("verify", help="Verify experiment receipts against the evidence ledger")

    src = sub.add_parser("sources", help="Source and licence audit")
    src.add_argument("action", choices=["audit"])

    rep = sub.add_parser("reproduce", help="Re-run historical baselines in a sandbox and diff against canonical receipts")
    rep.add_argument("--baseline", default="all", choices=["all", "e00", "e02"])

    tr = sub.add_parser("train", help="Train the AION-CORE trunk and counterfactual value network")
    tr.add_argument("--profile", default="smoke", choices=["smoke", "pilot", "confirmatory"])
    tr.add_argument("--seed", type=int, default=None)

    bm = sub.add_parser("benchmark", help="Inspect (default) or sandbox re-run an experiment E00-E20")
    bm.add_argument("--experiment", required=True)
    bm.add_argument("--profile", default="pilot", choices=["smoke", "pilot", "confirmatory"])
    bm.add_argument("--rerun", action="store_true")
    bm.add_argument("--max-seeds", type=int, default=None)

    ev = sub.add_parser("evaluate", help="Evaluate a trained AION-CORE checkpoint on the validation split")
    ev.add_argument("--profile", default="pilot", choices=["smoke", "pilot", "confirmatory"])
    ev.add_argument("--checkpoint", default=None)
    ev.add_argument("--episodes", type=int, default=None)

    cp = sub.add_parser("compress", help="Build packed model tiers into runs/ and check byte ceilings")
    cp.add_argument("--target", default="nano", choices=["seed", "nano", "micro", "core", "prime", "atlas", "all"])

    rt = sub.add_parser("runtime", help="Native C99 / WebAssembly runtime verification")
    rt.add_argument("action", choices=["verify"])
    rt.add_argument("--logit-tolerance", default="1e-5")

    ds = sub.add_parser("distributed", help="Twin-Lab independent shard planning, execution and merging")
    ds.add_argument("action", choices=["plan", "run", "merge"])
    ds.add_argument("--shards", type=int, default=8)
    ds.add_argument("--disk-floor-gb", type=float, default=2.0)
    ds.add_argument("--worker", default="surface", choices=["surface", "chicken"])
    ds.add_argument("--max-shards", type=int, default=2)
    ds.add_argument("--strict", action="store_true")

    rg = sub.add_parser("report", help="Generate receipt-driven reports and SHA256SUMS")
    rg.add_argument("action", choices=["generate"])
    rg.add_argument("--with-observatory", action="store_true")

    ob = sub.add_parser("observatory", help="Build the offline Observatory HTML applications")
    ob.add_argument("action", choices=["build"])

    sv = sub.add_parser("serve", help="Serve the Intelligence Observatory on loopback")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--self-test", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.workspace.resolve()
    if args.command == "verify":
        result = verify_receipts(root)
        _print(result)
        return int(not result["ok"])
    dispatch: dict[str, Callable[[Path, argparse.Namespace], int]] = {
        "doctor": cmd_doctor,
        "sources": cmd_sources_audit,
        "reproduce": cmd_reproduce,
        "train": cmd_train,
        "benchmark": cmd_benchmark,
        "evaluate": cmd_evaluate,
        "compress": cmd_compress,
        "runtime": cmd_runtime_verify,
        "distributed": cmd_distributed,
        "report": cmd_report_generate,
        "observatory": cmd_observatory_build,
        "serve": cmd_serve,
    }
    return dispatch[args.command](root, args)


if __name__ == "__main__":
    raise SystemExit(main())
