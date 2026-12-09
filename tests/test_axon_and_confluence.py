"""Tests for AION-AXON WhiteMatter cross-layer communication, plasticity stability, and AION-CONFLUENCE (Sections 5 & 9)."""
from __future__ import annotations

import numpy as np
import torch

from aion.axon.specialist_bus import HeterogeneousAxonBus
from aion.axon.white_matter_ref import MiniatureWhiteMatterLM
from aion.confluence.alignment import (
    ModalityEncoderBank,
    fit_cca_projection,
    fit_orthogonal_procrustes,
    linear_cka,
)


def test_whitematter_strict_zero_future_leakage_across_all_schedules():
    torch.manual_seed(301)
    model = MiniatureWhiteMatterLM(
        vocab_size=256, hidden_size=48, num_layers=4, num_heads=4,
        num_kv_heads=2, num_kv_channels=2, ffn_dim=96, use_dummy_token=False,
    ).eval()
    tokens = torch.randint(0, 256, (1, 12))
    alt_tokens = tokens.clone()
    alt_tokens[:, 7:] = (tokens[:, 7:] + 19) % 256

    with torch.inference_mode():
        ar_a = model.forward_autoregressive(tokens)
        ar_b = model.forward_autoregressive(alt_tokens)
        cyc_a = model.forward_cyclic(tokens, num_passes=6, cyclic_groups=4)
        cyc_b = model.forward_cyclic(alt_tokens, num_passes=6, cyclic_groups=4)
        jac_a = model.forward_jacobi(tokens, num_passes=6)
        jac_b = model.forward_jacobi(alt_tokens, num_passes=6)

        assert float((ar_a[:, :7] - ar_b[:, :7]).abs().max()) == 0.0
        assert float((cyc_a[:, :7] - cyc_b[:, :7]).abs().max()) == 0.0
        assert float((jac_a[:, :7] - jac_b[:, :7]).abs().max()) == 0.0


def test_whitematter_document_id_isolation_and_right_padding():
    torch.manual_seed(302)
    model = MiniatureWhiteMatterLM(
        vocab_size=256, hidden_size=48, num_layers=4, num_heads=4,
        num_kv_heads=2, num_kv_channels=2, ffn_dim=96,
    ).eval()
    d1 = torch.randint(1, 256, (1, 6))
    d2 = torch.randint(1, 256, (1, 6))
    packed = torch.cat([d1, d2], dim=1)
    doc_ids = torch.tensor([[0] * 6 + [1] * 6])

    padded = torch.cat([d1, torch.zeros(1, 4, dtype=torch.long)], dim=1)
    mask = torch.tensor([[1] * 6 + [0] * 4], dtype=torch.bool)
    with torch.inference_mode():
        out_d1 = model.forward_autoregressive(d1)
        out_packed = model.forward_autoregressive(packed, document_ids=doc_ids)
        out_pad = model.forward_autoregressive(padded, attention_mask=mask)
        assert float((out_packed[:, :6] - out_d1).abs().max()) < 1e-5
        assert float((out_pad[:, :6] - out_d1).abs().max()) == 0.0


def test_heterogeneous_axon_bus_bounded_plasticity_and_active_channels():
    bus = HeterogeneousAxonBus(specialist_dims={"vision": 16, "audio": 12}, bus_dim=24, max_channels=4)
    bus.eval()
    feats = {"vision": torch.randn(2, 10, 16), "audio": torch.randn(2, 10, 12)}
    with torch.no_grad():
        out_r1, info_r1 = bus(feats, active_channels=1, cache_bits=8)
        out_r4, info_r4 = bus(feats, active_channels=4, cache_bits=4)
    assert out_r1.shape == (2, 10, 8) and out_r4.shape == (2, 10, 8)
    acc1 = bus.storage_accounting_bytes(seq_len=10, active_channels=1, cache_bits=8)
    acc4 = bus.storage_accounting_bytes(seq_len=10, active_channels=4, cache_bits=8)
    assert acc4["allocated_cache_bytes"] == acc1["allocated_cache_bytes"]
    assert acc4["active_cache_touched_bytes"] > acc1["active_cache_touched_bytes"]

    for mode in ("hebbian", "reward_hebbian", "oja"):
        for _ in range(25):
            stats = bus.apply_local_plasticity(
                info_r1["flat_ctx"] * 5.0,
                info_r1["alpha_v"],
                reward_signal=10.0,
                rule=mode,
            )
            assert stats["router_frobenius_norm"] <= bus.max_router_norm + 1e-4


def test_confluence_procrustes_cca_cka_and_consensus():
    rng = np.random.default_rng(901)
    Z = rng.normal(size=(120, 16)).astype(np.float32)
    Q_true, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    Z_rot = Z @ Q_true.astype(np.float32)
    Q_est = fit_orthogonal_procrustes(Z_rot, Z)
    err = float(np.linalg.norm(Z_rot @ Q_est - Z) / np.linalg.norm(Z))
    assert err < 1e-5
    assert linear_cka(Z, Z_rot) > 0.999
    Wa, Wb = fit_cca_projection(Z, Z_rot, n_comp=4)
    assert Wa.shape == (16, 4) and Wb.shape == (16, 4)

    bank = ModalityEncoderBank()
    z_f, info = bank.fuse_predictive_consensus({
        "image": torch.randn(2, 36),
        "audio": torch.full((2, 20), -99.0),
    })
    assert z_f.shape == (2, 24)
    assert float(info["confidences"]["audio"].detach().max()) == 0.0
