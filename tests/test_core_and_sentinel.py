"""Unit and integration tests for AION-CORE metacontroller and AION-SENTINEL v3 (Sections 4, 6, 15)."""
from __future__ import annotations

import numpy as np
import pytest

from aion.core.metacontroller import INTERVENTION_CATALOG, AionBaseTrunk, AionCoreAgent, InterventionValueNetwork
from aion.datasets.envs import TEST0, TRAIN0, AionAdaptiveWorld, PicoGridWorld, shortest_path_action
from aion.sentinel.perception import (
    CompactToroidalFilterC548,
    EgoConsensusV1,
    EgoConsensusV2,
    EgoConsensusV3Sentinel,
)


def test_aion_adaptive_world_clone_is_bit_deterministic_and_isolated():
    env = AionAdaptiveWorld(TRAIN0 + 42, regime="mixed_corruption")
    o0 = env.obs()
    snap = env.clone()
    branch_a = snap.clone()
    branch_b = snap.clone()

    for act in (0, 2, 1, 3):
        r1 = branch_a.step(act)
        r2 = branch_b.step(act)
        assert r1 == pytest.approx(r2)
        np.testing.assert_array_equal(branch_a.obs(), branch_b.obs())
        assert branch_a.pos == branch_b.pos

    # Advancing original env with a different trajectory does not touch snap
    env.step(4)
    assert snap.t == 0
    np.testing.assert_array_equal(snap.obs(), o0)


def test_metacontroller_interventions_budget_guard_and_state_clone():
    assert len(INTERVENTION_CATALOG) == 16
    assert INTERVENTION_CATALOG[0].name == "respond_current"
    assert INTERVENTION_CATALOG[0].extra_macs == 0

    trunk = AionBaseTrunk()
    val_net = InterventionValueNetwork()
    # Zero budget must force fallback to arm 0 with zero extra intervention MACs
    ag = AionCoreAgent(trunk, val_net, policy_mode="learned_value", episode_mac_budget=0)
    env = AionAdaptiveWorld(TRAIN0 + 5, regime="mixed_corruption")
    ag.reset()
    snap = ag.clone_state()
    act = ag.act(env, env.obs())
    assert 0 <= act < env.ACT_DIM
    assert ag.extra_macs_spent == 0
    assert ag.intervention_trace[-1]["arms"] == [0]

    # Budgeted metacontroller must charge its own MLP MACs into metacontroller_macs
    ag_bud = AionCoreAgent(trunk, val_net, policy_mode="learned_value", episode_mac_budget=160_000)
    ag_bud.reset()
    ag_bud.act(env, env.obs())
    assert ag_bud.accountant.metacontroller_macs > 0

    # Restoring snapshot resets agent internal state completely
    ag.restore_state(snap)
    assert ag.extra_macs_spent == 0
    assert ag.intervention_trace == []


def test_sentinel_v3_clean_passthrough_delay_and_burst_unlatching():
    v3 = EgoConsensusV3Sentinel()
    for ep_seed in range(TEST0, TEST0 + 8):
        env = PicoGridWorld(ep_seed, noise=0.0, delay_steps=0, dropout_p=0.0)
        v3.reset()
        while not env.done:
            o = env.obs()
            clean_o, info = v3.filter(o, evaluate_multi_lag=False)
            assert info["map_hypothesis"] == "clean_lag0"
            np.testing.assert_allclose(clean_o[:50], o[:50], atol=1e-6)
            env.step(shortest_path_action(env.walls, env.pos, env.res))

    # Transient burst corruption followed by 14 clean frames must allow unlatched recovery in v3 unlike v2
    rng = np.random.default_rng(99)
    v2 = EgoConsensusV2()
    v3.reset()
    v2.reset()
    base = np.zeros(55, dtype=np.float32)
    base[25 + 7] = 1.0
    for t in range(20):
        obs = base.copy()
        if 2 <= t <= 6:
            flip = rng.random(50) < 0.35
            obs[:50] = np.where(flip, 1.0 - obs[:50], obs[:50])
        v2.filter(obs)
        _, info3 = v3.filter(obs, evaluate_multi_lag=True)
    assert bool(v2.noisy[0]) is True
    assert info3["map_hypothesis"] == "clean_lag0"

    # Memory checks across historical filters
    assert EgoConsensusV1().memory_bytes()["map_bytes"] > 0
    c548_mem = CompactToroidalFilterC548().memory_bytes()
    assert c548_mem["map_bytes"] + c548_mem["state_bytes"] == 548
