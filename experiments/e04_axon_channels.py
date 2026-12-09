"""E04 — Adaptive AXON Cross-Specialist Channels, Dynamic Rank, Cache Quantisation, and Plasticity (Sections 5.1-5.3 & 16)."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from aion.axon.specialist_bus import HeterogeneousAxonBus
from aion.nexus.evidence import EvidenceLedger, EvidenceRecord, atomic_write_json


def _generate_multimodule_task(n_samples: int, seq_len: int = 16, seed: int = 401) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Synthetic multi-specialist temporal reasoning task where historical cross-specialist bindings
    (early visual+language key matched with late audio+axiom trigger) determine an 8-way class label.
    """
    rng = np.random.default_rng(seed)
    dims = {"vision": 12, "audio": 8, "language": 10, "recurrent": 8, "metric_tree": 9, "exact_axiom": 6}
    seqs = {k: rng.normal(0, 0.5, size=(n_samples, seq_len, d)).astype(np.float32) for k, d in dims.items()}
    labels = np.zeros(n_samples, dtype=np.int64)
    for i in range(n_samples):
        vis_code = int(rng.integers(0, 4))
        aud_mod = int(rng.integers(0, 2))
        t_early = int(rng.integers(1, 5))
        seqs["vision"][i, t_early, vis_code * 2 : vis_code * 2 + 2] += 2.5
        seqs["language"][i, t_early, vis_code] += 2.2
        # Late trigger at final step combines audio parity + axiom flag
        seqs["audio"][i, -1, aud_mod * 3 : aud_mod * 3 + 2] += 2.5
        seqs["exact_axiom"][i, -1, aud_mod] += 2.0
        labels[i] = vis_code * 2 + aud_mod
    return {k: torch.from_numpy(v) for k, v in seqs.items()}, torch.from_numpy(labels)


class ConcatMLPSpecialistBaseline(nn.Module):
    def __init__(self, total_dim: int, out_dim: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(total_dim, 64), nn.SiLU(), nn.Linear(64, out_dim))

    def forward(self, seqs: dict[str, torch.Tensor]) -> torch.Tensor:
        cat = torch.cat([seqs[k] for k in sorted(seqs)], dim=-1)
        # Pool mean + last token
        feat = 0.5 * cat.mean(dim=1) + 0.5 * cat[:, -1, :]
        return self.net(feat)


class DenseCrossAttentionBaseline(nn.Module):
    def __init__(self, dims: dict[str, int], d_model: int = 32, out_dim: int = 8) -> None:
        super().__init__()
        self.names = tuple(dims.keys())
        self.projs = nn.ModuleDict({k: nn.Linear(d, d_model) for k, d in dims.items()})
        self.attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, seqs: dict[str, torch.Tensor]) -> torch.Tensor:
        # All-to-all token x specialist grid (T * S tokens -> quadratic O((T*S)^2)!)
        tokens = torch.cat([self.projs[k](seqs[k]) for k in self.names], dim=1)
        out, _ = self.attn(tokens, tokens, tokens)
        return self.head(out[:, -1, :])


class ConventionalMoESpecialistBaseline(nn.Module):
    def __init__(self, total_dim: int, out_dim: int = 8) -> None:
        super().__init__()
        self.gru = nn.GRU(total_dim, 40, batch_first=True)
        self.router = nn.Linear(40, 4)
        self.experts = nn.ModuleList([nn.Linear(40, out_dim) for _ in range(4)])

    def forward(self, seqs: dict[str, torch.Tensor]) -> torch.Tensor:
        cat = torch.cat([seqs[k] for k in sorted(seqs)], dim=-1)
        h, _ = self.gru(cat)
        last = h[:, -1, :]
        g = F.softmax(self.router(last), dim=-1)
        return sum(g[:, i : i + 1] * self.experts[i](last) for i in range(4))


def run_e04(workspace: str | Path, epochs: int = 45) -> dict[str, Any]:
    root = Path(workspace)
    dims = {"vision": 12, "audio": 8, "language": 10, "recurrent": 8, "metric_tree": 9, "exact_axiom": 6}
    tot_dim = sum(dims.values())

    tr_x, tr_y = _generate_multimodule_task(384, seq_len=16, seed=401)
    te_x, te_y = _generate_multimodule_task(160, seq_len=16, seed=402)

    torch.manual_seed(404)
    axon_bus = HeterogeneousAxonBus(dims, bus_dim=32, max_channels=6, out_dim=8)
    opt_ax = torch.optim.AdamW(axon_bus.parameters(), lr=4e-3, weight_decay=1e-4)
    for _ in range(epochs):
        # Nested channel dropout training so any k_active in 1..6 works at test time!
        for k_sub in (1, 2, 4, 6):
            logits, _ = axon_bus(tr_x, active_channels=k_sub)
            loss = F.cross_entropy(logits[:, -1, :], tr_y)
            opt_ax.zero_grad()
            loss.backward()
            opt_ax.step()

    baselines: dict[str, nn.Module] = {
        "Concat_MLP_Control": ConcatMLPSpecialistBaseline(tot_dim),
        "Dense_AllToAll_CrossAttn": DenseCrossAttentionBaseline(dims, d_model=32),
        "Conventional_Recurrent_MoE": ConventionalMoESpecialistBaseline(tot_dim),
    }
    comp_rows: list[dict[str, Any]] = []
    for bname, bmod in baselines.items():
        opt = torch.optim.AdamW(bmod.parameters(), lr=4e-3)
        for _ in range(epochs * 2):
            out = bmod(tr_x)
            l = F.cross_entropy(out, tr_y)
            opt.zero_grad()
            l.backward()
            opt.step()
        bmod.eval()
        with torch.no_grad():
            acc = float((bmod(te_x).argmax(dim=-1) == te_y).float().mean().item())
        comp_rows.append({
            "name": bname,
            "classification": "Internally measured",
            "test_accuracy": round(acc, 4),
            "package_bytes": sum(p.numel() * 4 for p in bmod.parameters()),
        })

    # Evaluate adaptive active channel rank & INT8/INT4 historical cache representations
    axon_bus.eval()
    rank_and_cache_rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for k_act in (1, 2, 4, 6):
            for c_bits in (32, 8, 4):
                logits, _ = axon_bus(te_x, active_channels=k_act, cache_bits=c_bits)
                acc = float((logits[:, -1, :].argmax(dim=-1) == te_y).float().mean().item())
                acct = axon_bus.storage_accounting_bytes(seq_len=16, active_channels=k_act, cache_bits=c_bits)
                rank_and_cache_rows.append({
                    "name": f"AXON_rank{k_act}_cache{c_bits}b",
                    "classification": "Internally measured",
                    "active_channels": k_act,
                    "cache_bits": c_bits,
                    "test_accuracy": round(acc, 4),
                    **acct,
                })

    # Evaluate communication plasticity stability & online adaptation under shifted specialist permutation
    plasticity_results: dict[str, Any] = {}
    te_shifted = dict(te_x)
    te_shifted["vision"] = torch.roll(te_x["vision"], shifts=2, dims=-1)
    for rule in ("frozen", "hebbian", "reward_hebbian", "oja"):
        bus_copy = HeterogeneousAxonBus(dims, bus_dim=32, max_channels=6, out_dim=8, max_router_norm=2.5)
        bus_copy.load_state_dict(axon_bus.state_dict())
        norms: list[float] = []
        for step_i in range(25):
            logits_s, aux = bus_copy(te_shifted, active_channels=4)
            acc_s = float((logits_s[:, -1, :].argmax(dim=-1) == te_y).float().mean().item())
            rew = acc_s - 0.25
            st = bus_copy.apply_local_plasticity(aux["flat_ctx"], aux["alpha_v"], reward_signal=rew, rule=rule)
            norms.append(st["router_frobenius_norm"])
        with torch.no_grad():
            final_logits, _ = bus_copy(te_shifted, active_channels=4)
            final_acc = float((final_logits[:, -1, :].argmax(dim=-1) == te_y).float().mean().item())
        plasticity_results[rule] = {
            "final_shifted_accuracy": round(final_acc, 4),
            "max_frobenius_norm": round(max(norms), 5),
            "final_frobenius_norm": norms[-1],
            "bounded_stable": max(norms) <= 2.5001,
        }

    receipt = {
        "experiment_id": "E04",
        "title": "Adaptive AXON Cross-Specialist Communication, Dynamic Rank, Cache Quantisation & Plasticity",
        "classification": "Internally measured",
        "baseline_comparisons": comp_rows,
        "adaptive_rank_and_cache_table": rank_and_cache_rows,
        "communication_plasticity": plasticity_results,
    }
    out_path = root / "evidence/E04_axon_channels.json"
    digest = atomic_write_json(out_path, receipt)

    ledger = EvidenceLedger(root / "evidence/ledger.json")
    ledger.assert_empirical_table_rows(comp_rows + rank_and_cache_rows)
    ledger.add(EvidenceRecord(
        record_id="E04-AXON-CHANNELS",
        experiment_id="E04",
        claim="Evaluated HeterogeneousAxonBus across 6 specialist types, nested active ranks {1,2,4,6}, FP32/INT8/INT4 caches, and bounded Hebbian/Oja plasticity.",
        classification="Internally measured",
        metrics={
            "axon_rank4_fp32_acc": next(r["test_accuracy"] for r in rank_and_cache_rows if r["name"] == "AXON_rank4_cache32b"),
            "axon_rank4_int8_acc": next(r["test_accuracy"] for r in rank_and_cache_rows if r["name"] == "AXON_rank4_cache8b"),
            "concat_mlp_acc": comp_rows[0]["test_accuracy"],
            "all_plasticity_bounded": all(v["bounded_stable"] for v in plasticity_results.values()),
        },
        artifact_hashes={"receipt_sha256": digest},
    ))
    return receipt
