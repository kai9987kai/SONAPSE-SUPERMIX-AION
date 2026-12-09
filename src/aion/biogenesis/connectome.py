"""AION-BIOGENESIS: Connectomes, LIF/ALIF/Dual-Soma/CPG Substrates, 100-Null Maslov-Sneppen Controls, SCX Interop, Shadow-Gated Skill Genomes, and Embodied Arena (Section 8)."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def maslov_sneppen_directed_shuffle(adj: np.ndarray, n_swaps_factor: int = 8, seed: int = 0) -> np.ndarray:
    """Degree-preserving directed Maslov-Sneppen edge swap guarding self-loops and parallel edges.
    Preserves exact in-degree and out-degree of every node while randomizing wiring topology.
    """
    rng = np.random.default_rng(seed)
    bin_mask = np.abs(adj) > 1e-9
    edges = np.argwhere(bin_mask)  # (E, 2) -> (dst, src)
    E = len(edges)
    if E < 2:
        return adj.copy()
    weights = [float(adj[int(d), int(s)]) for d, s in edges]
    edge_set = {(int(d), int(s)) for d, s in edges}
    edge_list = [(int(d), int(s)) for d, s in edges]

    n_trials = E * n_swaps_factor
    for _ in range(n_trials):
        i, j = int(rng.integers(0, E)), int(rng.integers(0, E))
        if i == j:
            continue
        d1, s1 = edge_list[i]
        d2, s2 = edge_list[j]
        if d1 == d2 or s1 == s2 or d1 == s2 or d2 == s1:
            continue
        if (d1, s2) in edge_set or (d2, s1) in edge_set:
            continue
        edge_set.remove((d1, s1))
        edge_set.remove((d2, s2))
        edge_set.add((d1, s2))
        edge_set.add((d2, s1))
        edge_list[i] = (d1, s2)
        edge_list[j] = (d2, s1)

    out = np.zeros_like(adj)
    for (d, s), w in zip(edge_list, weights):
        out[d, s] = w
    return out


def sign_preserving_shuffle(adj: np.ndarray, seed: int = 0) -> np.ndarray:
    """Degree-preserving shuffle Performed independently on excitatory (+) and inhibitory (-) subgraphs."""
    exc = np.where(adj > 0, adj, 0.0)
    inh = np.where(adj < 0, adj, 0.0)
    return maslov_sneppen_directed_shuffle(exc, seed=seed) + maslov_sneppen_directed_shuffle(inh, seed=seed + 100_000)


def density_matched_random_graph(adj: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N = adj.shape[0]
    nz = adj[np.abs(adj) > 1e-9]
    E = nz.size
    out = np.zeros_like(adj)
    candidates = [(i, j) for i in range(N) for j in range(N) if i != j]
    picks = rng.choice(len(candidates), size=min(E, len(candidates)), replace=False)
    perm_w = rng.permutation(nz)
    for idx_k, c_idx in enumerate(picks):
        r, c = candidates[int(c_idx)]
        out[r, c] = perm_w[idx_k]
    return out


def weight_permuted_graph(adj: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mask = np.abs(adj) > 1e-9
    out = np.zeros_like(adj)
    out[mask] = rng.permutation(adj[mask])
    return out


def build_drosophila_28pop_motif() -> tuple[list[str], np.ndarray]:
    """Reduced 28-population educational Drosophila sensorimotor LIF circuit motif (NOT full 139,255-cell FlyWire!).
    Populations:
      0..1: ORN_L, ORN_R (olfactory receptor neurons)
      2..3: LN_L, LN_R (antennal lobe inhibitory local interneurons)
      4..5: PN_L, PN_R (projection neurons)
      6..7: MB_Approach_L, MB_Approach_R (mushroom body attractive valence)
      8..9: LH_Avoid_L, LH_Avoid_R (lateral horn aversive valence)
      10..11: GRN_Sweet, GRN_Bitter (gustatory)
      12..13: LC4_L, LC4_R (looming visual detectors)
      14: GF_Escape (giant fiber escape)
      15..16: JO_L, JO_R (Johnston's organ antennal mechanosensors)
      17: aDN_Groom (antennal grooming descending command)
      18..19: DNa01_Steer_L, DNa02_Steer_R (descending forward steering)
      20: MDN_Moonwalker (backward reversal descending neuron)
      21: Forward_Drive (descending locomotor drive)
      22..27: CPG_L1, CPG_R1, CPG_L2, CPG_R2, CPG_L3, CPG_R3 (6-legged tripod gait oscillators)
    """
    names = [
        "ORN_L", "ORN_R", "LN_L", "LN_R", "PN_L", "PN_R",
        "MB_App_L", "MB_App_R", "LH_Av_L", "LH_Av_R",
        "GRN_Sweet", "GRN_Bitter", "LC4_L", "LC4_R", "GF_Escape",
        "JO_L", "JO_R", "aDN_Groom", "DNa01_L", "DNa02_R",
        "MDN_Back", "Fwd_Drive",
        "CPG_L1", "CPG_R1", "CPG_L2", "CPG_R2", "CPG_L3", "CPG_R3",
    ]
    W = np.zeros((28, 28), dtype=np.float32)
    # Antennal lobe lateral gain control & PN relay
    W[4, 0] = 1.35; W[5, 1] = 1.35
    W[2, 0] = 0.85; W[3, 1] = 0.85
    W[5, 2] = -0.65; W[4, 3] = -0.65  # contralateral contrast sharpening!
    # MB attractive chemotaxis -> ipsilateral steering + forward drive
    W[6, 4] = 1.20; W[7, 5] = 1.20
    W[18, 6] = 1.30; W[19, 7] = 1.30
    W[21, 6] = 0.75; W[21, 7] = 0.75
    # Gustatory sweet -> feeding/forward, bitter -> LH aversive + Moonwalker reversal
    W[21, 10] = 0.90
    W[8, 11] = 1.15; W[9, 11] = 1.15; W[20, 11] = 1.45
    W[21, 20] = -1.30  # MDN inhibits forward drive
    # Looming visual -> GF escape & contralateral turn away + Moonwalker
    W[14, 12] = 1.35; W[14, 13] = 1.35
    W[19, 12] = 1.25; W[18, 13] = 1.25  # steer away from looming side!
    W[20, 14] = 1.30
    # Antennal dust JO -> grooming suppression of locomotion
    W[17, 15] = 1.10; W[17, 16] = 1.10
    W[21, 17] = -0.95
    # Descending drive -> 6-leg Tripod A (L1, R2, L3: 22, 25, 26) vs Tripod B (R1, L2, R3: 23, 24, 27)
    tripod_a = (22, 25, 26)
    tripod_b = (23, 24, 27)
    for idx in tripod_a + tripod_b:
        W[idx, 21] = 0.95
        W[idx, 20] = 0.65
    for a in tripod_a:
        for b in tripod_b:
            W[a, b] = -0.55
            W[b, a] = -0.55
    return names, W


def scale_connectome_motif(base_w: np.ndarray, target_n: int, seed: int = 88) -> np.ndarray:
    """Controlled expansion of the 28-pop motif to 60, 256, or 1,024 neurons with documented block-stochastic structure."""
    rng = np.random.default_rng(seed)
    P = base_w.shape[0]
    out = np.zeros((target_n, target_n), dtype=np.float32)
    pop_of = np.arange(target_n) % P
    scale = P / float(target_n)
    for i in range(target_n):
        pi = pop_of[i]
        for j in range(target_n):
            if i == j:
                continue
            pj = pop_of[j]
            bw = float(base_w[pi, pj])
            if abs(bw) > 1e-6 and rng.random() < 0.55:
                out[i, j] = bw * scale * float(rng.uniform(0.7, 1.3))
    return out


def export_scx_connectome(path: str | Path, names: list[str], adj: np.ndarray, neuron_kind: str = "alif", meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """SONAPSE-SCX interoperable computational nervous system exchange container."""
    nz = np.argwhere(np.abs(adj) > 1e-9)
    edges = [{"dst": int(d), "src": int(s), "weight": round(float(adj[int(d), int(s)]), 6)} for d, s in nz]
    payload = {
        "schema": "sonapse.scx.v1",
        "neuron_kind": neuron_kind,
        "num_neurons": int(adj.shape[0]),
        "num_synapses": len(edges),
        "populations": names,
        "edges": edges,
        "metadata": meta or {},
    }
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(raw)
    return {"path": str(p), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "synapses": len(edges)}


def import_scx_connectome(path: str | Path) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if obj.get("schema") != "sonapse.scx.v1":
        raise ValueError("Invalid SCX schema")
    n = int(obj["num_neurons"])
    adj = np.zeros((n, n), dtype=np.float32)
    for e in obj["edges"]:
        adj[int(e["dst"]), int(e["src"])] = float(e["weight"])
    return list(obj["populations"]), adj, obj


class DualSomaRecurrentLayer(nn.Module):
    """Dual-soma multi-compartment synthetic neuron layer (fast perceptual soma + slow integrative soma)."""

    def __init__(self, in_dim: int, units: int) -> None:
        super().__init__()
        self.units = units
        self.dendrite_fast = nn.Linear(in_dim, units)
        self.dendrite_slow = nn.Linear(in_dim, units)
        self.cross_soma = nn.Linear(units * 2, units * 2)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_seq.shape
        s_fast = torch.zeros(B, self.units, device=x_seq.device)
        s_slow = torch.zeros(B, self.units, device=x_seq.device)
        outs = []
        for t in range(T):
            xt = x_seq[:, t, :]
            coupled = torch.tanh(self.cross_soma(torch.cat([s_fast, s_slow], dim=-1)))
            cf, cs = coupled[:, : self.units], coupled[:, self.units :]
            s_fast = 0.35 * s_fast + 0.65 * torch.tanh(self.dendrite_fast(xt) + cf)
            s_slow = 0.88 * s_slow + 0.12 * torch.tanh(self.dendrite_slow(xt) + cs)
            outs.append(0.5 * (s_fast + s_slow))
        return torch.stack(outs, dim=1)


class AdaptiveLIFConnectomeSimulator:
    """Embodied Adaptive-LIF spiking/rate simulator supporting virtual optogenetics, acute synaptic lesions,
    configurable 6-leg morphology, chemotaxis, gustation, and looming threat avoidance.
    """

    def __init__(
        self,
        adj: np.ndarray,
        *,
        leg_gains: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        antenna_span: float = 0.35,
        energy_drag: float = 0.008,
    ) -> None:
        self.base_adj = adj.astype(np.float32).copy()
        self.adj = adj.astype(np.float32).copy()
        self.N = adj.shape[0]
        self.leg_gains = np.asarray(leg_gains, dtype=np.float32)
        self.antenna_span = float(antenna_span)
        self.energy_drag = float(energy_drag)
        self.optogenetic_clamp: dict[int, float] = {}
        self.lesion_mask = np.ones_like(self.adj, dtype=np.float32)

    def apply_synaptic_lesion(self, fraction: float = 0.45, seed: int = 99) -> int:
        rng = np.random.default_rng(seed)
        nz = np.argwhere(np.abs(self.base_adj) > 1e-9)
        k = int(round(len(nz) * fraction))
        self.lesion_mask.fill(1.0)
        if k > 0 and len(nz) > 0:
            picks = rng.choice(len(nz), size=k, replace=False)
            for idx in picks:
                r, c = nz[int(idx)]
                self.lesion_mask[int(r), int(c)] = 0.0
        self.adj = self.base_adj * self.lesion_mask
        return k

    def revert_lesion(self) -> None:
        self.lesion_mask.fill(1.0)
        self.adj = self.base_adj.copy()

    def set_optogenetics(self, pop_index: int, drive: float | None) -> None:
        if drive is None:
            self.optogenetic_clamp.pop(pop_index, None)
        else:
            self.optogenetic_clamp[pop_index] = float(drive)

    def run_foraging_episode(self, seed: int, steps: int = 90) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        pos = np.array([0.0, 0.0], dtype=np.float64)
        heading = float(rng.uniform(-np.pi, np.pi))
        food = np.array([2.4, float(rng.uniform(-1.6, 1.6))], dtype=np.float64)
        threat = np.array([1.2, float(rng.uniform(-0.8, 0.8))], dtype=np.float64)

        v_mem = np.zeros(self.N, dtype=np.float32)
        adapt = np.zeros(self.N, dtype=np.float32)
        spikes_total = 0
        energy = 1.0
        min_food_dist = 999.0
        threat_collisions = 0

        for t in range(steps):
            # Left/right antenna positions
            ant_l = pos + self.antenna_span * np.array([np.cos(heading + 0.55), np.sin(heading + 0.55)])
            ant_r = pos + self.antenna_span * np.array([np.cos(heading - 0.55), np.sin(heading - 0.55)])
            c_l = float(np.exp(-0.45 * np.sum((ant_l - food) ** 2)))
            c_r = float(np.exp(-0.45 * np.sum((ant_r - food) ** 2)))

            d_threat = float(np.linalg.norm(pos - threat))
            looming = max(0.0, 1.0 - d_threat / 0.85) if (t % 18 in (8, 9, 10) or d_threat < 0.7) else 0.0
            rel_ang = float(np.arctan2(threat[1] - pos[1], threat[0] - pos[0]) - heading)
            rel_ang = (rel_ang + np.pi) % (2 * np.pi) - np.pi

            ext = np.zeros(self.N, dtype=np.float32)
            ext[0] = c_l * 1.8
            ext[1] = c_r * 1.8
            if np.linalg.norm(pos - food) < 0.55:
                ext[10] = 1.4  # sweet GRN
            if d_threat < 0.55:
                ext[11] = 1.2  # bitter/aversive warning
            if looming > 0:
                if rel_ang >= 0:
                    ext[12] = looming * 1.9  # LC4_L
                else:
                    ext[13] = looming * 1.9  # LC4_R

            for p_idx, val in self.optogenetic_clamp.items():
                if 0 <= p_idx < self.N:
                    ext[p_idx] = val

            # Adaptive LIF update over population/neuron graph (mapped modulo 28 for expanded graphs)
            firing = np.maximum(0.0, np.tanh(v_mem))
            rec = self.adj @ firing
            v_mem = 0.68 * v_mem + rec + ext - 0.25 * adapt
            spk = (v_mem > 0.45).astype(np.float32)
            spikes_total += int(spk.sum())
            adapt = 0.85 * adapt + 0.20 * spk
            v_mem = np.where(spk > 0.5, v_mem * 0.35, v_mem)

            # Read descending steering (pop 18 vs 19), Moonwalker (pop 20), Forward (pop 21), and 6-leg CPG (22..27)
            pop_rates = np.zeros(28, dtype=np.float32)
            for p_i in range(28):
                pop_rates[p_i] = float(np.maximum(0.0, v_mem[p_i::28]).mean())

            left_leg_eff = float((self.leg_gains[0] + self.leg_gains[2] + self.leg_gains[4]) / 3.0)
            right_leg_eff = float((self.leg_gains[1] + self.leg_gains[3] + self.leg_gains[5]) / 3.0)
            cpg_drive = 0.5 + 0.5 * float(pop_rates[22:28].mean())
            asym_bias = (right_leg_eff - left_leg_eff) * 0.18

            d_theta = 0.42 * float(pop_rates[18] - pop_rates[19]) + asym_bias
            fwd_speed = (0.11 * float(pop_rates[21]) * ((left_leg_eff + right_leg_eff) * 0.5) * cpg_drive) - (0.09 * float(pop_rates[20]))
            heading += d_theta
            pos += fwd_speed * np.array([np.cos(heading), np.sin(heading)])
            energy = max(0.0, energy - self.energy_drag * (abs(fwd_speed) + 0.2 * abs(d_theta)))

            df = float(np.linalg.norm(pos - food))
            min_food_dist = min(min_food_dist, df)
            if float(np.linalg.norm(pos - threat)) < 0.38:
                threat_collisions += 1
            if df < 0.42 or energy <= 0.0:
                break

        reached_food = min_food_dist < 0.48
        fitness = float((1.0 if reached_food else max(0.0, 1.0 - min_food_dist / 3.2)) - 0.35 * threat_collisions + 0.15 * energy)
        return {
            "reached_food": reached_food,
            "min_food_dist": round(min_food_dist, 4),
            "threat_collisions": threat_collisions,
            "remaining_energy": round(energy, 4),
            "total_spikes": spikes_total,
            "fitness": round(fitness, 4),
        }


@dataclass
class SkillGenome:
    """Provenance-tracked reversible neural graft operating initially in Shadow Mode (Section 8.2)."""
    genome_id: str
    in_dim: int
    rank: int
    out_dim: int
    A: np.ndarray  # (rank, in_dim)
    B: np.ndarray  # (out_dim, rank)
    provenance: str
    resource_bytes: int
    demonstrated_task: str
    failure_modes: list[str] = field(default_factory=list)
    mode: str = "shadow"  # 'shadow' | 'active' | 'rolled_back'

    def predict_delta(self, h: np.ndarray) -> np.ndarray:
        return (h @ self.A.T) @ self.B.T

    def save_npz(self, path: str | Path) -> dict[str, Any]:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta_json = json.dumps({
            "genome_id": self.genome_id,
            "in_dim": self.in_dim,
            "rank": self.rank,
            "out_dim": self.out_dim,
            "provenance": self.provenance,
            "demonstrated_task": self.demonstrated_task,
            "failure_modes": self.failure_modes,
            "mode": self.mode,
        }).encode("utf-8")
        np.savez_compressed(p, A=self.A.astype(np.float32), B=self.B.astype(np.float32), meta=np.frombuffer(meta_json, dtype=np.uint8))
        raw = p.read_bytes()
        return {"path": str(p), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


class ShadowGraftController:
    """Runs candidate SkillGenomes in shadow mode alongside frozen host, activating ONLY if preregistered
    validation gain >= min_gain and host regression <= max_host_drop, with exact 0.0-drift rollback!
    """

    def __init__(self, host_head_weight: np.ndarray, host_head_bias: np.ndarray) -> None:
        self._snapshot_w = host_head_weight.astype(np.float32).copy()
        self._snapshot_b = host_head_bias.astype(np.float32).copy()
        self.active_w = self._snapshot_w.copy()
        self.active_b = self._snapshot_b.copy()
        self.active_genome: SkillGenome | None = None
        self.shadow_logs: list[dict[str, Any]] = []

    def host_logits(self, h: np.ndarray) -> np.ndarray:
        base = h @ self.active_w.T + self.active_b
        if self.active_genome is not None and self.active_genome.mode == "active":
            return base + self.active_genome.predict_delta(h)
        return base

    def evaluate_shadow_and_gate(
        self,
        genome: SkillGenome,
        h_host_val: np.ndarray,
        y_host_val: np.ndarray,
        h_new_val: np.ndarray,
        y_new_val: np.ndarray,
        min_new_gain: float = 0.05,
        max_host_drop: float = 0.005,
    ) -> dict[str, Any]:
        # Shadow mode: production outputs remain 100% untouched while measuring shadow disagreement & gain!
        prod_host_logits = h_host_val @ self.active_w.T + self.active_b
        shad_host_logits = prod_host_logits + genome.predict_delta(h_host_val)
        prod_new_logits = h_new_val @ self.active_w.T + self.active_b
        shad_new_logits = prod_new_logits + genome.predict_delta(h_new_val)

        host_acc_before = float(np.mean(prod_host_logits.argmax(-1) == y_host_val))
        host_acc_shadow = float(np.mean(shad_host_logits.argmax(-1) == y_host_val))
        new_acc_before = float(np.mean(prod_new_logits.argmax(-1) == y_new_val))
        new_acc_shadow = float(np.mean(shad_new_logits.argmax(-1) == y_new_val))

        host_drop = host_acc_before - host_acc_shadow
        new_gain = new_acc_shadow - new_acc_before
        accepted = (new_gain >= min_new_gain) and (host_drop <= max_host_drop)

        if accepted:
            genome.mode = "active"
            self.active_genome = genome
        else:
            genome.mode = "shadow"

        rec = {
            "genome_id": genome.genome_id,
            "accepted": accepted,
            "host_acc_before": round(host_acc_before, 4),
            "host_acc_with_graft": round(host_acc_shadow, 4),
            "new_task_acc_before": round(new_acc_before, 4),
            "new_task_acc_with_graft": round(new_acc_shadow, 4),
            "new_task_gain": round(new_gain, 4),
            "host_drop": round(host_drop, 4),
        }
        self.shadow_logs.append(rec)
        return rec

    def rollback(self) -> float:
        if self.active_genome is not None:
            self.active_genome.mode = "rolled_back"
            self.active_genome = None
        self.active_w = self._snapshot_w.copy()
        self.active_b = self._snapshot_b.copy()
        drift = float(np.max(np.abs(self.active_w - self._snapshot_w)) + np.max(np.abs(self.active_b - self._snapshot_b)))
        return drift
