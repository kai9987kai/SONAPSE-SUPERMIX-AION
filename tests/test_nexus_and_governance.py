"""Unit and governance tests for AION-NEXUS, memory accounting, and safety rules (Section 23 & AGENTS.md)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from aion.nexus.evidence import (
    EvidenceError,
    EvidenceLedger,
    EvidenceRecord,
    sanitize_public_paths,
)
from aion.nexus.resources import MemoryBreakdown, ResourceAccountant, get_process_memory_bytes
from aion.nexus.stats import (
    brier_score,
    expected_calibration_error,
    holm_bonferroni,
    paired_bootstrap_ci,
    paired_permutation_pvalue,
    pareto_frontier,
)


def test_evidence_ledger_blocks_non_empirical_classes_and_hardcoded_collection(tmp_path: Path):
    ledger = EvidenceLedger(tmp_path / "ledger.json")
    rec_sim = EvidenceRecord(
        record_id="SIM-1",
        experiment_id="E18",
        claim="Illustrative preset simulation",
        classification="Illustrative simulation",
        metrics={"acc": 0.9},
    )
    rec_real = EvidenceRecord(
        record_id="REAL-1",
        experiment_id="E02",
        claim="Measured perception benchmark",
        classification="Internally measured",
        metrics={"acc": 0.86},
    )
    ledger.add(rec_sim)
    ledger.add(rec_real)
    ledger.save()

    empirical = ledger.empirical_records()
    assert [r.record_id for r in empirical] == ["REAL-1"]

    with pytest.raises(EvidenceError):
        ledger.assert_empirical_table_rows([
            {"name": "REAL-1", "classification": "Internally measured"},
            {"name": "SIM-1", "classification": "Illustrative simulation"},
        ])

    bad_rec = EvidenceRecord(
        record_id="BAD-1",
        experiment_id="E00",
        claim="Predetermined collection number",
        classification="Internally measured",
        metrics={"predetermined_source": True},
        notes="Imported from ai-experiment-collection",
    )
    with pytest.raises(EvidenceError):
        bad_rec.validate()


def test_sanitize_public_paths_strips_home_directory():
    user_profile = os.environ.get("USERPROFILE", str(Path.home()))
    sample = {"path": f"{user_profile}\\secret\\file.json", "nested": [f"{Path.home()}/token"]}
    cleaned = sanitize_public_paths(sample)
    assert user_profile not in json.dumps(cleaned)
    assert "<LOCAL_USER_ROOT>" in cleaned["path"]


def test_four_memory_categories_and_os_rss():
    mb = MemoryBreakdown(
        stored_model_bytes=512,
        tokenizer_bytes=128,
        router_bytes=64,
        adapter_bytes=32,
        quant_metadata_bytes=16,
        resident_weight_bytes=0,
        kv_and_history_cache_bytes=2048,
        mutable_state_and_scratch_bytes=784,
    )
    assert mb.total_package_bytes == 752
    assert mb.declared_active_runtime_bytes == 2832

    os_mem = get_process_memory_bytes()
    assert os_mem["working_set_bytes"] > 0
    assert os_mem["peak_rss_bytes"] >= os_mem["working_set_bytes"]

    acc = ResourceAccountant()
    acc.record_ops(fp32_macs=100, is_metacontroller=True)
    acc.record_ops(int4_macs=400, is_metacontroller=False)
    s = acc.summary()
    assert s["total_macs"] == 500
    assert s["metacontroller_macs"] == 100
    assert s["energy_measurement_kind"] == "explicit_cmos_operation_proxy_not_hardware_wattmeter"


def test_statistical_tests_and_pareto_frontier():
    a = np.array([1.0] * 18 + [0.0] * 2)
    b = np.array([1.0] * 8 + [0.0] * 12)
    ci = paired_bootstrap_ci(a, b, n_boot=600, seed=1)
    assert ci["mean_diff"] == pytest.approx(0.5)
    assert ci["ci_low"] > 0.2
    p = paired_permutation_pvalue(a, b, n_perm=1000, seed=1)
    assert p < 0.01

    adj = holm_bonferroni([0.004, 0.03, 0.20])
    assert adj == pytest.approx([0.012, 0.06, 0.20])

    assert brier_score([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) < 0.05
    assert expected_calibration_error([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) < 0.2

    front = pareto_frontier(
        [
            {"name": "dom", "mixed_success_mean": 0.6, "mean_macs_per_episode": 500.0},
            {"name": "best", "mixed_success_mean": 0.7, "mean_macs_per_episode": 400.0},
            {"name": "cheap", "mixed_success_mean": 0.5, "mean_macs_per_episode": 100.0},
        ],
        maximize_keys=("mixed_success_mean",),
        minimize_keys=("mean_macs_per_episode",),
    )
    assert {pt["name"] for pt in front} == {"best", "cheap"}


def test_forbidden_model_sub5kb_not_redistributed():
    root = Path(__file__).resolve().parents[1]
    assert not any(root.rglob("model_sub5kb.pico"))
