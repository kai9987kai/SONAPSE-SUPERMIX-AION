"""Tests for AION-RHIZOME, AION-MEMORY, AION-BIOGENESIS, AION-AXIOM, AION-ANTIPODE, and AION-NANOFORGE."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from aion.antipode.learning import BackpropFreeTwoLayerNet, ContinualProtectionBenchmark
from aion.axiom.exact_hybrid import exact_constraint_table_solver, exact_unit_chain_interpreter
from aion.biogenesis.connectome import (
    AdaptiveLIFConnectomeSimulator,
    ShadowGraftController,
    SkillGenome,
    build_drosophila_28pop_motif,
    export_scx_connectome,
    import_scx_connectome,
    maslov_sneppen_directed_shuffle,
)
from aion.memory.hierarchy import HierarchicalMemorySystem
from aion.nanoforge.generators import export_neural_heightfield_obj_and_gltf
from aion.rhizome.metric_tree_lm import (
    ordered_k_ray_fold,
    squared_metric_tree_distance_fast,
    squared_metric_tree_distance_literal,
)


def test_rhizome_2gemm_metric_tree_identity_matches_literal_float64():
    torch.manual_seed(601)
    q = ordered_k_ray_fold(torch.randn(10, 12, 3, dtype=torch.float64))
    w = ordered_k_ray_fold(torch.randn(32, 12, 3, dtype=torch.float64))
    # Property check: at most 1 non-zero ray coordinate per tree!
    assert int(((q > 0).sum(dim=-1) <= 1).all())
    assert int(((w > 0).sum(dim=-1) <= 1).all())

    fast = squared_metric_tree_distance_fast(q, w)
    lit = squared_metric_tree_distance_literal(q, w)
    assert float((fast - lit).abs().max()) < 1e-12


def test_hierarchical_memory_eviction_and_consolidation():
    mem = HierarchicalMemorySystem(key_dim=8, working_cap=2, episodic_cap=4, semantic_cap=8)
    k1 = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    k2 = np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    k3 = np.array([0, 0, 1, 0, 0, 0, 0, 0], dtype=np.float32)
    mem.write("working", k1, "critical_fact", importance=1.8)
    mem.write("working", k2, "low_fact", importance=0.2)
    mem.write("working", k3, "new_fact", importance=3.0)
    # Overflow consolidates important evicted item into episodic
    mem.write("working", k2, "filler", importance=3.0)
    hits = mem.retrieve("episodic", k1, top_k=1)
    assert hits and hits[0][0] == "critical_fact"
    assert mem.accounting()["total_memory_bytes"] > 0


def test_biogenesis_maslov_sneppen_degree_preservation_scx_and_shadow_rollback(tmp_path: Path):
    pops, adj = build_drosophila_28pop_motif()
    shuf = maslov_sneppen_directed_shuffle(adj, seed=17)
    assert np.array_equal((adj != 0).sum(axis=0), (shuf != 0).sum(axis=0))
    assert np.array_equal((adj != 0).sum(axis=1), (shuf != 0).sum(axis=1))
    assert not np.allclose(adj, shuf)

    scx_p = tmp_path / "motif.scx.json"
    export_scx_connectome(scx_p, pops, adj)
    pops2, adj2, _ = import_scx_connectome(scx_p)
    assert pops2 == pops
    assert float(np.max(np.abs(adj - adj2))) == 0.0

    # Optogenetic clamp & acute lesion reversibility
    sim = AdaptiveLIFConnectomeSimulator(adj)
    n_cut = sim.apply_synaptic_lesion(fraction=0.5, seed=3)
    assert n_cut > 0
    sim.revert_lesion()
    assert float(np.max(np.abs(sim.adj - adj))) == 0.0

    # ShadowGraftController zero-drift rollback
    ctrl = ShadowGraftController(np.eye(4, 8, dtype=np.float32), np.zeros(4, dtype=np.float32))
    bad_g = SkillGenome("bad", 8, 2, 4, np.ones((2, 8), np.float32) * 5.0, np.ones((4, 2), np.float32) * 5.0, "test", 128, "x")
    X = np.eye(8, dtype=np.float32)[:4]
    y = np.arange(4)
    res = ctrl.evaluate_shadow_and_gate(bad_g, X, y, X, y, min_new_gain=0.05, max_host_drop=0.005)
    assert res["accepted"] is False
    assert ctrl.rollback() == 0.0


def test_antipode_backprop_free_dust_and_axiom_exact_solvers(tmp_path: Path):
    rng = np.random.default_rng(12)
    X = rng.normal(size=(64, 6)).astype(np.float32)
    y = ((X[:, 0] * X[:, 1]) > 0).astype(np.int64)
    net = BackpropFreeTwoLayerNet(6, 16, 2, activation="step", seed=4)
    l0 = net.step_qlabs_dust(X, y, K=8, rng=rng)
    for _ in range(15):
        l_now = net.step_qlabs_dust(X, y, K=8, rng=rng)
    assert l_now < l0

    val, ok = exact_unit_chain_interpreter(7, [3, 4, 2], budget=200)
    assert val == 168 and ok is True
    assert exact_constraint_table_solver([(10, 60), (20, 100), (30, 120)], cap=50) == 220

    # Valid glTF & OBJ export check
    mesh = export_neural_heightfield_obj_and_gltf(np.zeros((4, 5), dtype=np.float32), tmp_path / "a.obj", tmp_path / "a.gltf")
    assert mesh["vertices"] == 20 and mesh["triangles"] == 24
    assert ContinualProtectionBenchmark.run_four_task_suite(seed=5)["transactional_rollback_max_weight_drift"] == 0.0
