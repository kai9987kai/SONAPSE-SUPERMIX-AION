"""AION-CORE: Counterfactual Metacontroller, 16 Computational Interventions, LinUCB, Cost-Sensitive RL, and Bounded Tree Search."""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass
import time
from typing import Any
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from aion.datasets.envs import ACTIONS, AionAdaptiveWorld, shortest_path_action
from aion.nexus.resources import ResourceAccountant
from aion.sentinel.perception import EgoConsensusV3Sentinel


@dataclass(frozen=True)
class InterventionSpec:
    idx: int
    name: str
    extra_macs: int
    extra_mem_bytes: int
    description: str


INTERVENTION_CATALOG: tuple[InterventionSpec, ...] = (
    InterventionSpec(0, "respond_current", 0, 0, "Respond immediately using current low-precision neural state"),
    InterventionSpec(1, "reconstruct_corrupted", 14900, 548, "Reconstruct corrupted visual observation from spatial-temporal ego-map + GRU refresh"),
    InterventionSpec(2, "request_active_sensor", 18200, 768, "Request disambiguated local 5x5 active sensor scan separating resources from hazards"),
    InterventionSpec(3, "evaluate_delay_hypotheses", 16400, 1024, "Evaluate multi-lag {0,1,2} Bayesian sensory-delay hypotheses + GRU refresh"),
    InterventionSpec(4, "retrieve_episodic_memory", 2400, 256, "Retrieve early episode cue and visited hazard memory from episodic buffer"),
    InterventionSpec(5, "retrieve_semantic_knowledge", 1800, 128, "Consult semantic rule table to resolve mid-episode beacon polarity inversion"),
    InterventionSpec(6, "activate_specialist", 4200, 1024, "Activate dedicated hazard-and-bottleneck specialist neural module"),
    InterventionSpec(7, "increase_precision", 2200, 640, "Activate selective FP16 residual weight correction W_low + dW_res"),
    InterventionSpec(8, "increase_axon_channels", 5800, 512, "Expand active AXON cross-modal communication rank from 1 to 4 channels"),
    InterventionSpec(9, "extra_recurrent_cycle", 14500, 256, "Execute an additional recurrent settling cycle before action selection"),
    InterventionSpec(10, "exact_algorithmic_reasoning", 16800, 896, "Run bounded exact BFS over accumulated local ego-map (strictly non-oracle)"),
    InterventionSpec(11, "predictive_rollout", 27984, 768, "Run bounded 3-step learned latent world-model rollout across 4 candidate actions"),
    InterventionSpec(12, "activate_shadow_graft", 1600, 384, "Apply validated rank-8 skill-genome navigation graft adapter"),
    InterventionSpec(13, "switch_geometry", 1900, 288, "Switch action prototype scoring to ordered 3-ray metric-tree distance"),
    InterventionSpec(14, "reorganise_memory_residency", 600, 64, "Compact/evict stale map & cache entries to reclaim active runtime RAM"),
    InterventionSpec(15, "abstain_or_defer", 250, 32, "Emit SAFE_HOLD action under extreme unresolved adjacent hazard uncertainty"),
)

NUM_INTERVENTIONS = len(INTERVENTION_CATALOG)
META_FEATURE_DIM = 18


def ordered_three_ray_fold_np(raw3: np.ndarray) -> np.ndarray:
    """Exact GPT-6.2 Astra ordered three-ray tripod fold on shape (..., K, 3)."""
    pos = np.log1p(np.exp(np.clip(raw3, -20.0, 20.0)))
    a, b, c = pos[..., 0], pos[..., 1], pos[..., 2]
    ab_diff = np.abs(a - b)
    a_wins = a > b
    b_wins = b > a
    # Compare survivor against C
    surv = ab_diff
    c_wins = c > surv
    surv_wins = surv > c
    mag = np.abs(surv - c)
    out = np.zeros_like(pos)
    out[..., 0] = np.where(surv_wins & a_wins, mag, 0.0)
    out[..., 1] = np.where(surv_wins & b_wins, mag, 0.0)
    out[..., 2] = np.where(c_wins, mag, 0.0)
    return out


class InterventionValueNetwork(nn.Module):
    """Compact counterfactual utility predictor estimating E[dU(i,s)], E[dR(i,s)], and epistemic log_var(i,s)."""

    def __init__(self, in_dim: int = META_FEATURE_DIM, hidden: int = 32, n_int: int = NUM_INTERVENTIONS) -> None:
        super().__init__()
        self.n_int = n_int
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, n_int * 3)

    @property
    def macs_per_forward(self) -> int:
        return self.fc1.in_features * self.fc1.out_features + self.fc2.in_features * self.fc2.out_features

    def forward(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = F.silu(self.fc1(s))
        out = self.fc2(h).view(*s.shape[:-1], self.n_int, 3)
        pred_du = out[..., 0]
        pred_dr = F.softplus(out[..., 1])
        log_var = torch.clamp(out[..., 2], -6.0, 3.0)
        return pred_du, pred_dr, log_var


class ContextualLinUCBBandit:
    """Contextual ridge-regression UCB baseline for intervention selection (Section 4)."""

    def __init__(self, feat_dim: int = META_FEATURE_DIM, n_arms: int = NUM_INTERVENTIONS, alpha: float = 0.25, reg: float = 1.0) -> None:
        self.d = feat_dim + 1
        self.n_arms = n_arms
        self.alpha = float(alpha)
        self.A = np.stack([np.eye(self.d, dtype=np.float64) * reg for _ in range(n_arms)])
        self.A_inv = np.stack([np.eye(self.d, dtype=np.float64) / reg for _ in range(n_arms)])
        self.b = np.zeros((n_arms, self.d), dtype=np.float64)

    def _aug(self, s: np.ndarray) -> np.ndarray:
        return np.concatenate([np.asarray(s, dtype=np.float64), [1.0]])

    def update(self, s: np.ndarray, arm: int, net_utility: float) -> None:
        x = self._aug(s)
        # Sherman-Morrison rank-1 inverse update
        Ai = self.A_inv[arm]
        Ax = Ai @ x
        denom = 1.0 + float(x @ Ax)
        self.A_inv[arm] = Ai - np.outer(Ax, Ax) / denom
        self.A[arm] += np.outer(x, x)
        self.b[arm] += float(net_utility) * x

    def select(self, s: np.ndarray, allowed_arms: list[int], explore: bool = False) -> int:
        x = self._aug(s)
        best_arm = 0
        best_val = -1e18
        for arm in allowed_arms:
            if arm == 0:
                val = 0.0
            else:
                theta = self.A_inv[arm] @ self.b[arm]
                mean = float(theta @ x)
                bonus = self.alpha * float(np.sqrt(max(0.0, x @ self.A_inv[arm] @ x))) if explore else 0.0
                val = mean + bonus
            if val > best_val:
                best_val = val
                best_arm = arm
        return best_arm


class CostSensitivePolicyNetwork(nn.Module):
    """Cost-sensitive REINFORCE / actor-critic intervention policy baseline (Section 4)."""

    def __init__(self, in_dim: int = META_FEATURE_DIM, hidden: int = 32, n_int: int = NUM_INTERVENTIONS) -> None:
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, n_int)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(s)
        return self.actor(h), self.critic(h).squeeze(-1)


class AionBaseTrunk(nn.Module):
    """Modular adaptive neural trunk supporting INT4 base + residual FP16 delta, AXON rank-4 channels,
    specialist head, latent world-model rollout, rank-8 shadow graft, and 3-ray metric-tree readout.
    """

    def __init__(self, obs_dim: int = AionAdaptiveWorld.OBS_DIM, hidden: int = 44, act_dim: int = 5) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden = hidden
        self.act_dim = act_dim
        self.gru = nn.GRUCell(obs_dim, hidden)
        self.head = nn.Linear(hidden, act_dim)

        # Specialist module (#6): focuses on local hazard/wall disambiguation + calibrated beacon
        self.specialist = nn.Sequential(
            nn.Linear(obs_dim + hidden, 32),
            nn.SiLU(),
            nn.Linear(32, act_dim),
        )
        # AXON 4-channel cross-modal communication mixer (#8): mixes visual[50], acoustic[4], memory[4], trunk[hidden]
        self.axon_vis = nn.Linear(50, 16)
        self.axon_aud = nn.Linear(4, 16)
        self.axon_mem = nn.Linear(4, 16)
        self.axon_router = nn.Linear(hidden, 4 * 3)  # 4 channels x 3 sources signed weights
        self.axon_proj = nn.Linear(16, act_dim)

        # Latent world model (#11): predicts next h and expected immediate reward for 4 cardinal actions
        self.world_trans = nn.Linear(hidden + 4, hidden)
        self.world_rew = nn.Linear(hidden + 4, 1)

        # Reversible rank-8 skill genome graft (#12)
        self.graft_A = nn.Linear(hidden, 8, bias=False)
        self.graft_B = nn.Linear(8, act_dim, bias=False)
        nn.init.zeros_(self.graft_B.weight)

        # 3-ray metric-tree prototypes (#13): 8 tripods (24 dims)
        self.tree_query = nn.Linear(hidden, 24)
        self.tree_protos = nn.Parameter(torch.randn(act_dim, 8, 3) * 0.35)

    def quantised_base_head_logits(self, h: torch.Tensor, use_residual: bool = False) -> torch.Tensor:
        """Simulate real row-wise INT4 weight execution, adding ΔW_residual only when intervention #7 fires."""
        w = self.head.weight
        peaks = torch.clamp(w.abs().amax(dim=1, keepdim=True), min=1e-6)
        scale = (peaks / 7.0).to(torch.float16).to(w.dtype)
        q = torch.clamp(torch.round(w / scale), -7.0, 7.0)
        w_low = q * scale
        if use_residual:
            w_res = (w - w_low).to(torch.float16).to(w.dtype)
            w_eff = w_low + w_res
        else:
            w_eff = w_low
        return F.linear(h, w_eff, self.head.bias)

    def axon_channel_logits(self, obs_t: torch.Tensor, mem_vec: torch.Tensor, h: torch.Tensor, active_channels: int = 1) -> torch.Tensor:
        v = F.rms_norm(self.axon_vis(obs_t[..., :50]), (16,))
        a = F.rms_norm(self.axon_aud(obs_t[..., 55:59]), (16,))
        m = F.rms_norm(self.axon_mem(mem_vec), (16,))
        sources = torch.stack([v, a, m], dim=-2)  # (..., 3, 16)
        alpha = self.axon_router(h).view(*h.shape[:-1], 4, 3)
        # Signed cross-source mixing over active_channels (1..4)
        alpha_active = alpha[..., :active_channels, :]
        mixed = torch.einsum("...sd,...ks->...kd", sources, alpha_active)
        mixed = F.rms_norm(mixed, (16,), eps=1e-4).mean(dim=-2)
        return self.axon_proj(mixed)

    def metric_tree_logits(self, h: torch.Tensor) -> torch.Tensor:
        q_raw = self.tree_query(h).view(*h.shape[:-1], 8, 3)
        q_np = ordered_three_ray_fold_np(q_raw.detach().cpu().numpy())
        p_np = ordered_three_ray_fold_np(self.tree_protos.detach().cpu().numpy())
        q_flat = q_np.reshape(-1, 24)
        p_flat = p_np.reshape(self.act_dim, 24)
        u = q_np.sum(axis=-1).reshape(-1, 8)
        v = p_np.sum(axis=-1).reshape(self.act_dim, 8)
        # Exact Astra identity: -sum d^2 = 4 q.w - 2 u.v - ||v||^2 - ||u||^2
        scores = 4.0 * (q_flat @ p_flat.T) - 2.0 * (u @ v.T) - np.sum(v * v, axis=1, keepdims=True).T
        t = torch.from_numpy(scores.astype(np.float32)).to(h.device)
        return t.view(*h.shape[:-1], self.act_dim)


def local_ego_bfs_action(
    sentinel: EgoConsensusV3Sentinel,
    obs_vec: np.ndarray,
    corrected_beacon: np.ndarray,
) -> int:
    """Exact local BFS planner (#10) operating STRICTLY over the agent's own observed ego-map (zero oracle access!)."""
    M = sentinel.M
    sy, sx = sentinel.pos_y % M, sentinel.pos_x % M
    vis_window = obs_vec[:50].reshape(2, 5, 5)
    # Build local traversability & target scores from observed ego-map + current 5x5 window
    q: deque[tuple[int, int, int, int]] = deque()
    seen = {(sy, sx)}
    best_target_act = -1
    best_frontier_act = -1
    best_frontier_score = -1e9

    for a in range(4):
        dy, dx = int(ACTIONS[a, 0]), int(ACTIONS[a, 1])
        ny, nx = (sy + dy) % M, (sx + dx) % M
        wi, wj = 2 + dy, 2 + dx
        wt = sentinel.wall_wt[ny, nx]
        is_wall = (wt >= 0.5 and sentinel.wall_ev[ny, nx] / wt >= 0.5) or (wt < 0.5 and vis_window[0, wi, wj] > 0.5)
        is_haz = sentinel.haz_ev[ny, nx] >= 1.0
        if is_wall or is_haz:
            continue
        q.append((ny, nx, a, 1))
        seen.add((ny, nx))

    while q:
        cy, cx, first_a, dist = q.popleft()
        if dist > 10:
            continue
        is_known_res = (
            not sentinel.visited[cy, cx]
            and sentinel.haz_ev[cy, cx] < 1.0
            and sentinel.res_wt[cy, cx] >= 0.8
            and (sentinel.res_ev[cy, cx] / sentinel.res_wt[cy, cx]) >= 0.42
        )
        if is_known_res and best_target_act < 0:
            best_target_act = first_a
            break
        if not sentinel.visited[cy, cx]:
            # Score unvisited frontier by alignment with corrected acoustic beacon
            rel_dy = ((cy - sy + M // 2) % M) - M // 2
            rel_dx = ((cx - sx + M // 2) % M) - M // 2
            b_align = 0.0
            if rel_dy < 0:
                b_align += float(corrected_beacon[0])
            elif rel_dy > 0:
                b_align += float(corrected_beacon[1])
            if rel_dx < 0:
                b_align += float(corrected_beacon[2])
            elif rel_dx > 0:
                b_align += float(corrected_beacon[3])
            score = b_align * 2.0 - 0.18 * dist
            if score > best_frontier_score:
                best_frontier_score = score
                best_frontier_act = first_a

        for a in range(4):
            ny, nx = (cy + int(ACTIONS[a, 0])) % M, (cx + int(ACTIONS[a, 1])) % M
            if (ny, nx) in seen:
                continue
            wt = sentinel.wall_wt[ny, nx]
            if (wt >= 0.5 and sentinel.wall_ev[ny, nx] / wt >= 0.5) or sentinel.haz_ev[ny, nx] >= 1.0:
                continue
            seen.add((ny, nx))
            q.append((ny, nx, first_a, dist + 1))

    if best_target_act >= 0:
        return best_target_act
    if best_frontier_act >= 0:
        return best_frontier_act
    # Fallback to non-wall cardinal aligned with beacon
    order = np.argsort(-corrected_beacon)
    for idx in order:
        a = int(idx)
        dy, dx = int(ACTIONS[a, 0]), int(ACTIONS[a, 1])
        ny, nx = (sy + dy) % M, (sx + dx) % M
        wt = sentinel.wall_wt[ny, nx]
        if not (wt >= 0.5 and sentinel.wall_ev[ny, nx] / wt >= 0.5):
            return a
    return 0


class AionCoreAgent:
    """Unified AION adaptive agent controlled by the Counterfactual Metacontroller (Section 4).

    Guarantees:
      - Never runs unchosen interventions at deployment time.
      - Accounts for its own metacontroller MACs, latency, and parameter bytes.
      - Enforces per-episode compute and memory budgets with safe fallback to respond_current (arm 0).
      - Supports learned value-net, contextual LinUCB, cost-sensitive RL, bounded depth-2 tree search, and fixed-arm ablations.
    """

    COMPOSITE_TREE_PAIRS: tuple[tuple[int, int], ...] = (
        (2, 10),  # active scan -> exact local BFS
        (3, 10),  # multi-lag alignment -> exact local BFS
        (4, 5),   # episodic cue recall -> semantic rule inversion fix
        (1, 6),   # spatial-temporal denoise -> specialist module
    )

    def __init__(
        self,
        trunk: AionBaseTrunk,
        value_net: InterventionValueNetwork | None = None,
        policy_mode: str = "learned_value",
        lambdas: dict[str, float] | None = None,
        episode_mac_budget: int = 750_000,
        episode_mem_budget: int = 16_384,
        enable_tree_search: bool = True,
        graft_enabled: bool = True,
        bandit: ContextualLinUCBBandit | None = None,
        rl_policy: CostSensitivePolicyNetwork | None = None,
    ) -> None:
        self.trunk = trunk
        self.value_net = value_net or InterventionValueNetwork()
        self.policy_mode = policy_mode
        self.lambdas = lambdas or {"time": 0.08, "memory": 0.04, "energy": 0.05, "risk": 0.15}
        self.episode_mac_budget = int(episode_mac_budget)
        self.episode_mem_budget = int(episode_mem_budget)
        self.enable_tree_search = bool(enable_tree_search)
        self.graft_enabled = bool(graft_enabled)
        self.bandit = bandit or ContextualLinUCBBandit()
        self.rl_policy = rl_policy
        self.sentinel = EgoConsensusV3Sentinel(map_dim=32)
        self.accountant = ResourceAccountant()
        self.reset()

    def reset(self) -> None:
        self.h = torch.zeros(1, self.trunk.hidden, dtype=torch.float32)
        self.sentinel.reset()
        self.episodic_cue = 0  # +1 or -1 once stored from early steps t<=2
        self.episodic_steps_stored = 0
        self.semantic_inverted_known: bool | None = None
        self.extra_macs_spent = 0
        self.peak_extra_mem = 0
        self.step_idx = 0
        self.intervention_trace: list[dict[str, Any]] = []

    def clone_state(self) -> dict[str, Any]:
        return {
            "h": self.h.detach().clone(),
            "sentinel": self.sentinel.clone(),
            "episodic_cue": self.episodic_cue,
            "episodic_steps_stored": self.episodic_steps_stored,
            "semantic_inverted_known": self.semantic_inverted_known,
            "extra_macs_spent": self.extra_macs_spent,
            "peak_extra_mem": self.peak_extra_mem,
            "step_idx": self.step_idx,
            "intervention_trace": [dict(x) for x in self.intervention_trace],
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        self.h = snap["h"].detach().clone()
        self.sentinel = snap["sentinel"].clone()
        self.episodic_cue = int(snap["episodic_cue"])
        self.episodic_steps_stored = int(snap["episodic_steps_stored"])
        self.semantic_inverted_known = snap["semantic_inverted_known"]
        self.extra_macs_spent = int(snap["extra_macs_spent"])
        self.peak_extra_mem = int(snap["peak_extra_mem"])
        self.step_idx = int(snap["step_idx"])
        self.intervention_trace = [dict(x) for x in snap.get("intervention_trace", [])]

    def extract_metacontrol_features(self, raw_obs: np.ndarray, base_logits: np.ndarray) -> np.ndarray:
        """Strictly observable 18-D state summary s (never accesses hidden ground truth)."""
        vis = raw_obs[:50].reshape(2, 5, 5)
        is_dropout = float(np.any(vis < -0.5))
        center_viol = 0.0 if is_dropout > 0.5 else float(vis[0, 2, 2] > 0.5 or vis[1, 2, 2] > 0.5)
        mm0, kn0 = (0, 0) if is_dropout > 0.5 else self.sentinel._mismatch_stats(vis, self.sentinel.pos_y, self.sentinel.pos_x)
        mm_ratio = float(mm0 / max(1, kn0 + 1))

        # Check adjacent candidate targets (potential resources OR decoy hazards!)
        adj_targets = 0.0
        if is_dropout < 0.5:
            for dy, dx in ACTIONS:
                adj_targets += float(vis[1, 2 + int(dy), 2 + int(dx)] > 0.5)
        adj_targets /= 4.0

        beacon = raw_obs[55:59]
        vis_noise_telem = float(raw_obs[61])
        ac_conf_telem = float(raw_obs[62])
        rem_steps_frac = float(raw_obs[63])

        # Visual-acoustic directional disagreement
        vis_dir = np.zeros(4, dtype=np.float32)
        if is_dropout < 0.5:
            vis_dir[0] = float(vis[1, :2, :].sum())
            vis_dir[1] = float(vis[1, 3:, :].sum())
            vis_dir[2] = float(vis[1, :, :2].sum())
            vis_dir[3] = float(vis[1, :, 3:].sum())
        vn = float(np.linalg.norm(vis_dir))
        bn = float(np.linalg.norm(beacon))
        cos_agree = float(np.dot(vis_dir, beacon) / (vn * bn + 1e-6)) if (vn > 0 and bn > 0) else 0.5
        disagree = max(0.0, 1.0 - cos_agree)

        # Base policy uncertainty (entropy & top-2 margin)
        shifted = base_logits - np.max(base_logits)
        probs = np.exp(shifted)
        probs /= np.sum(probs)
        entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))) / np.log(len(probs)))
        s_probs = np.sort(probs)
        margin = float(s_probs[-1] - s_probs[-2])

        rem_mac_frac = max(0.0, 1.0 - (self.extra_macs_spent / max(1, self.episode_mac_budget)))
        rem_mem_frac = max(0.0, 1.0 - (self.peak_extra_mem / max(1, self.episode_mem_budget)))
        in_late_phase = float(rem_steps_frac <= 0.67)
        has_cue = float(self.episodic_cue != 0)
        rule_resolved = float(self.semantic_inverted_known is not None)
        p_clean_post = float(self.sentinel.posterior[0])
        p_lag_post = float(self.sentinel.posterior[3] + self.sentinel.posterior[4])

        return np.array([
            is_dropout,
            center_viol,
            min(1.0, mm_ratio),
            adj_targets,
            vis_noise_telem,
            ac_conf_telem,
            disagree,
            entropy,
            margin,
            rem_steps_frac,
            in_late_phase,
            has_cue,
            rule_resolved,
            p_clean_post,
            p_lag_post,
            rem_mac_frac,
            rem_mem_frac,
            float(raw_obs[54]),  # got_reward on previous step
        ], dtype=np.float32)

    def intervention_cost_terms(self, arm: int) -> tuple[float, float, float]:
        spec = INTERVENTION_CATALOG[arm]
        dt = spec.extra_macs / 28000.0
        dm = spec.extra_mem_bytes / 1024.0
        de = (spec.extra_macs * 0.25 + spec.extra_mem_bytes * 0.5) / 8000.0
        return dt, dm, de

    def compute_utility_vector(self, s_feat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate V(i,s) = E[dU(i,s)] - lt*dT - lm*dM - le*dE - lr*E[dR(i,s)] using ONLY the metacontroller MLP."""
        t0 = time.perf_counter()
        with torch.no_grad():
            st = torch.from_numpy(s_feat[None, :])
            pdu, pdr, lvar = self.value_net(st)
            du = pdu[0].numpy()
            dr = pdr[0].numpy()
            std = np.exp(0.5 * lvar[0].numpy())
        el_us = (time.perf_counter() - t0) * 1e6
        self.accountant.record_ops(
            int4_macs=self.value_net.macs_per_forward,
            bytes_accessed=1200,
            is_metacontroller=True,
            elapsed_us=el_us,
        )
        V = np.zeros(NUM_INTERVENTIONS, dtype=np.float64)
        V[0] = 0.0  # No-additional-computation reference point!
        for i in range(1, NUM_INTERVENTIONS):
            dt, dm, de = self.intervention_cost_terms(i)
            V[i] = (
                float(du[i])
                - self.lambdas["time"] * dt
                - self.lambdas["memory"] * dm
                - self.lambdas["energy"] * de
                - self.lambdas["risk"] * float(dr[i])
            )
        return V, du, std

    def feasible_arms(self) -> list[int]:
        rem_macs = self.episode_mac_budget - self.extra_macs_spent
        allowed = [0]
        for spec in INTERVENTION_CATALOG[1:]:
            if spec.idx == 12 and not self.graft_enabled:
                continue
            if spec.extra_macs <= rem_macs and spec.extra_mem_bytes <= self.episode_mem_budget:
                allowed.append(spec.idx)
        return allowed

    def select_interventions(
        self,
        s_feat: np.ndarray,
        force_arm: int | None = None,
        force_arms: list[int] | None = None,
    ) -> tuple[list[int], dict[str, Any]]:
        if force_arms is not None:
            return [int(a) for a in force_arms], {"forced_multi": True, "utility": 0.0}
        if force_arm is not None:
            return [int(force_arm)], {"forced": True, "utility": 0.0}

        allowed = self.feasible_arms()
        if len(allowed) == 1 or self.policy_mode == "always_zero":
            return [0], {"utility": 0.0, "mode": "fallback_zero"}

        if self.policy_mode == "linucb":
            arm = self.bandit.select(s_feat, allowed, explore=False)
            return [arm], {"utility": 0.0, "mode": "linucb"}

        if self.policy_mode == "cost_rl" and self.rl_policy is not None:
            with torch.no_grad():
                logits, _ = self.rl_policy(torch.from_numpy(s_feat[None, :]))
                scores = logits[0].numpy()
            best = max(allowed, key=lambda a: float(scores[a]))
            return [best], {"utility": float(scores[best]), "mode": "cost_rl"}

        V, du, std = self.compute_utility_vector(s_feat)
        # Adaptive stopping / safe fallback: if all predicted net utilities <= 0, conserve compute with arm 0!
        feasible_scores = [(a, V[a] - (0.015 * std[a] if a > 0 else 0.0)) for a in allowed]
        feasible_scores.sort(key=lambda item: item[1], reverse=True)
        best_arm, best_v = feasible_scores[0]
        if best_v <= 0.0:
            return [0], {"utility": 0.0, "mode": "adaptive_stop", "top_du": float(du[best_arm])}

        # Bounded depth-2 tree search over curated complementary intervention pairs when budget permits
        if (
            self.enable_tree_search
            and len(feasible_scores) >= 2
            and (self.episode_mac_budget - self.extra_macs_spent) > 40_000
        ):
            best_pair: list[int] = [best_arm]
            best_pair_v = best_v
            allowed_set = set(allowed)
            for a1, a2 in self.COMPOSITE_TREE_PAIRS:
                if a1 in allowed_set and a2 in allowed_set and V[a1] > -0.02 and V[a2] > 0.0:
                    comb_macs = INTERVENTION_CATALOG[a1].extra_macs + INTERVENTION_CATALOG[a2].extra_macs
                    if comb_macs <= (self.episode_mac_budget - self.extra_macs_spent):
                        pair_v = float(V[a1] + 0.90 * V[a2])
                        if pair_v > best_pair_v + 0.01:
                            best_pair_v = pair_v
                            best_pair = [a1, a2]
            return best_pair, {"utility": best_pair_v, "mode": "tree_search" if len(best_pair) > 1 else "learned_value"}

        return [best_arm], {"utility": float(best_v), "mode": "learned_value", "pred_du": float(du[best_arm])}

    def act(
        self,
        env: AionAdaptiveWorld,
        raw_obs: np.ndarray,
        force_arm: int | None = None,
        force_arms: list[int] | None = None,
    ) -> int:
        t0 = time.perf_counter()
        obs_work = raw_obs.copy()
        # Capture early cue automatically if currently visible in raw_obs[59:61]
        if raw_obs[59] > 0.5:
            self.episodic_cue = 1
            self.episodic_steps_stored += 1
        elif raw_obs[60] > 0.5:
            self.episodic_cue = -1
            self.episodic_steps_stored += 1

        # Base recurrent update (low-precision trunk)
        obs_sanitize = np.where(obs_work < -0.5, 0.0, obs_work).astype(np.float32)
        with torch.no_grad():
            x_t = torch.from_numpy(obs_sanitize[None, :])
            h_next = self.trunk.gru(x_t, self.h)
            base_logits_t = self.trunk.quantised_base_head_logits(h_next, use_residual=False)
            base_logits = base_logits_t[0].numpy()

        base_macs = 3 * self.trunk.hidden * (self.trunk.obs_dim + self.trunk.hidden) + self.trunk.hidden * self.trunk.act_dim
        self.accountant.record_ops(int4_macs=base_macs, bytes_accessed=base_macs // 2)

        s_feat = self.extract_metacontrol_features(raw_obs, base_logits)
        chosen_arms, meta_info = self.select_interventions(s_feat, force_arm=force_arm, force_arms=force_arms)

        # Execute ONLY the selected intervention(s) — never run unchosen ones!
        # Ensure sentinel filters at most once per physical step even if multiple interventions compose
        sentinel_filtered_this_step = False
        self.h = h_next
        logits = base_logits.copy()
        corrected_beacon = obs_work[55:59].copy()
        if self.semantic_inverted_known:
            corrected_beacon = corrected_beacon[[1, 0, 3, 2]]
            obs_work[55:59] = corrected_beacon

        mem_vec = np.array([
            float(self.episodic_cue),
            float(self.semantic_inverted_known or 0.0),
            float(self.sentinel.posterior[0]),
            float(self.step_idx / max(1, env.max_steps)),
        ], dtype=np.float32)

        forced_action: int | None = None
        for arm in chosen_arms:
            spec = INTERVENTION_CATALOG[arm]
            self.extra_macs_spent += spec.extra_macs
            self.peak_extra_mem = max(self.peak_extra_mem, spec.extra_mem_bytes)
            self.accountant.record_intervention(spec.name)
            self.accountant.record_ops(fp32_macs=spec.extra_macs, bytes_accessed=spec.extra_mem_bytes)

            if arm == 0:
                pass
            elif arm == 1:
                if not sentinel_filtered_this_step:
                    obs_work, _ = self.sentinel.filter(obs_work, evaluate_multi_lag=False)
                    sentinel_filtered_this_step = True
                with torch.no_grad():
                    self.h = self.trunk.gru(torch.from_numpy(obs_work[None, :]), self.h)
                    logits = self.trunk.quantised_base_head_logits(self.h, use_residual=False)[0].numpy()
            elif arm == 2:
                if not sentinel_filtered_this_step:
                    obs_work, _ = self.sentinel.filter(obs_work, evaluate_multi_lag=True)
                    sentinel_filtered_this_step = True
                scan = env.request_active_scan()
                self.sentinel.integrate_active_scan(scan)
                obs_work[:50] = np.stack([scan[0], scan[1]], axis=0).ravel()
                with torch.no_grad():
                    self.h = self.trunk.gru(torch.from_numpy(obs_work[None, :]), self.h)
                    logits = self.trunk.quantised_base_head_logits(self.h, use_residual=True)[0].numpy()
            elif arm == 3:
                if not sentinel_filtered_this_step:
                    obs_work, _ = self.sentinel.filter(obs_work, evaluate_multi_lag=True)
                    sentinel_filtered_this_step = True
                with torch.no_grad():
                    self.h = self.trunk.gru(torch.from_numpy(obs_work[None, :]), self.h)
                    logits = self.trunk.quantised_base_head_logits(self.h, use_residual=False)[0].numpy()
            elif arm == 4:
                # Episodic memory recall injects remembered early cue into observation slots [59:61]
                if self.episodic_cue > 0:
                    obs_work[59], obs_work[60] = 1.0, 0.0
                elif self.episodic_cue < 0:
                    obs_work[59], obs_work[60] = 0.0, 1.0
                mem_vec[0] = float(self.episodic_cue)
                with torch.no_grad():
                    logits = logits + 0.35 * self.trunk.axon_channel_logits(
                        torch.from_numpy(obs_work[None, :]),
                        torch.from_numpy(mem_vec[None, :]),
                        self.h,
                        active_channels=1,
                    )[0].numpy()
            elif arm == 5:
                rule = env.query_semantic_rule(self.episodic_cue)
                self.semantic_inverted_known = bool(rule["beacon_inverted"])
                if self.semantic_inverted_known:
                    corrected_beacon = raw_obs[55:59][[1, 0, 3, 2]].copy()
                    obs_work[55:59] = corrected_beacon
                logits[:4] += 1.15 * corrected_beacon
            elif arm == 6:
                clean_o = np.where(obs_work < -0.5, 0.0, obs_work).astype(np.float32)
                with torch.no_grad():
                    inp = torch.cat([torch.from_numpy(clean_o[None, :]), self.h], dim=-1)
                    logits = 0.45 * logits + 0.55 * self.trunk.specialist(inp)[0].numpy()
            elif arm == 7:
                with torch.no_grad():
                    logits = self.trunk.quantised_base_head_logits(self.h, use_residual=True)[0].numpy()
            elif arm == 8:
                clean_o = np.where(obs_work < -0.5, 0.0, obs_work).astype(np.float32)
                with torch.no_grad():
                    ax = self.trunk.axon_channel_logits(
                        torch.from_numpy(clean_o[None, :]),
                        torch.from_numpy(mem_vec[None, :]),
                        self.h,
                        active_channels=4,
                    )[0].numpy()
                    logits = 0.6 * logits + 0.4 * ax
            elif arm == 9:
                clean_o = np.where(obs_work < -0.5, 0.0, obs_work).astype(np.float32)
                with torch.no_grad():
                    self.h = self.trunk.gru(torch.from_numpy(clean_o[None, :]), self.h)
                    logits = self.trunk.quantised_base_head_logits(self.h, use_residual=False)[0].numpy()
            elif arm == 10:
                if not sentinel_filtered_this_step:
                    obs_work, _ = self.sentinel.filter(obs_work, evaluate_multi_lag=True)
                    sentinel_filtered_this_step = True
                bfs_a = local_ego_bfs_action(self.sentinel, obs_work, corrected_beacon)
                logits[bfs_a] += 2.8
            elif arm == 11:
                with torch.no_grad():
                    for cand_a in range(4):
                        h_sim = self.h.clone()
                        cum_r = 0.0
                        a_cur = cand_a
                        for depth in range(3):
                            a_oh = torch.zeros(1, 4)
                            a_oh[0, a_cur] = 1.0
                            ha = torch.cat([h_sim, a_oh], dim=-1)
                            r_hat = float(self.trunk.world_rew(ha)[0, 0].item())
                            h_sim = torch.tanh(self.trunk.world_trans(ha))
                            cum_r += (0.85 ** depth) * r_hat
                            next_l = self.trunk.quantised_base_head_logits(h_sim, use_residual=False)[0, :4]
                            a_cur = int(torch.argmax(next_l).item())
                        logits[cand_a] += 0.9 * cum_r
            elif arm == 12:
                with torch.no_grad():
                    graft_delta = self.trunk.graft_B(self.trunk.graft_A(self.h))[0].numpy()
                    logits = logits + graft_delta
            elif arm == 13:
                with torch.no_grad():
                    tree_l = self.trunk.metric_tree_logits(self.h)[0].numpy()
                    logits = 0.5 * logits + 0.5 * tree_l
            elif arm == 14:
                # Reorganise / compact low-weight map entries to prevent stale dynamic/noisy saturation
                stale = self.sentinel.wall_wt < 0.35
                self.sentinel.wall_ev[stale] = 0.0
                self.sentinel.wall_wt[stale] = 0.0
                self.peak_extra_mem = max(64, self.peak_extra_mem // 2)
            elif arm == 15:
                forced_action = 4  # SAFE_HOLD

        if forced_action is not None:
            action = forced_action
        else:
            # Prefer cardinal movements over SAFE_HOLD unless explicitly abstaining
            action = int(np.argmax(logits[:4]))

        elapsed_us = (time.perf_counter() - t0) * 1e6
        self.accountant.record_ops(elapsed_us=elapsed_us)
        self.intervention_trace.append({
            "step": self.step_idx,
            "arms": chosen_arms,
            "action": action,
            "meta": meta_info,
        })
        self.step_idx += 1
        return action


def train_aion_trunk_and_metacontroller(
    train_seeds: list[int],
    epochs: int = 8,
    horizon: int = 6,
    lambdas: dict[str, float] | None = None,
    seed: int = 7,
) -> tuple[AionBaseTrunk, InterventionValueNetwork, ContextualLinUCBBandit, CostSensitivePolicyNetwork, dict[str, Any]]:
    """Phase 1 Genuine Training:
    1. Unrolled trajectory BPTT + 2-round DAgger training of AionBaseTrunk on clean & corrupted development episodes.
    2. Exact state-cloned counterfactual rollout generation across all 16 interventions on development episodes.
    3. Supervised uncertainty-aware training of InterventionValueNetwork, LinUCB bandit, and CostSensitivePolicyNetwork.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    lambdas = lambdas or {"time": 0.08, "memory": 0.04, "energy": 0.05, "risk": 0.15}

    trunk = AionBaseTrunk()
    opt_trunk = torch.optim.AdamW(trunk.parameters(), lr=4e-3, weight_decay=1e-4)

    regimes = ["clean", "clean", "bit_flip", "dropout_delay", "modality_conflict", "mixed_corruption"]
    ep_obs_list: list[np.ndarray] = []
    ep_act_list: list[np.ndarray] = []
    ep_rew_list: list[np.ndarray] = []
    ep_mem_list: list[np.ndarray] = []
    ep_mask_list: list[np.ndarray] = []

    def _collect_round(beta_expert: float) -> None:
        rng_d = np.random.default_rng(seed + int(beta_expert * 1000))
        for idx, env_seed in enumerate(train_seeds):
            reg = regimes[idx % len(regimes)]
            env = AionAdaptiveWorld(env_seed + (0 if beta_expert > 0.9 else 50_000), regime=reg)
            T_max = env.max_steps
            x_seq = np.zeros((T_max, trunk.obs_dim), dtype=np.float32)
            y_seq = np.zeros(T_max, dtype=np.int64)
            r_seq = np.zeros(T_max, dtype=np.float32)
            m_seq = np.zeros((T_max, 4), dtype=np.float32)
            v_mask = np.zeros(T_max, dtype=np.float32)
            h_cur = torch.zeros(1, trunk.hidden)
            cue_mem = env.cue_polarity
            step_t = 0
            while not env.done and step_t < T_max:
                o = env.obs()
                clean_o = np.where(o < -0.5, 0.0, o).astype(np.float32)
                exp_a = shortest_path_action(env.walls, env.pos, env.res, env.hazards)
                with torch.no_grad():
                    h_cur = trunk.gru(torch.from_numpy(clean_o[None, :]), h_cur)
                    pol_a = int(trunk.head(h_cur)[0, :4].argmax().item())
                exec_a = exp_a if (rng_d.random() < beta_expert) else pol_a
                r = env.step(exec_a)
                x_seq[step_t] = clean_o
                y_seq[step_t] = exp_a
                r_seq[step_t] = r
                m_seq[step_t] = [float(cue_mem), float(reg in ("modality_conflict", "mixed_corruption")), 0.85, float(step_t / T_max)]
                v_mask[step_t] = 1.0
                step_t += 1
            ep_obs_list.append(x_seq)
            ep_act_list.append(y_seq)
            ep_rew_list.append(r_seq)
            ep_mem_list.append(m_seq)
            ep_mask_list.append(v_mask)

    trunk_losses: list[float] = []
    for dagger_round, beta in enumerate((1.0, 0.35)):
        _collect_round(beta)
        X_ep = torch.tensor(np.asarray(ep_obs_list, dtype=np.float32))
        Y_ep = torch.tensor(np.asarray(ep_act_list, dtype=np.int64))
        R_ep = torch.tensor(np.asarray(ep_rew_list, dtype=np.float32))
        M_ep = torch.tensor(np.asarray(ep_mem_list, dtype=np.float32))
        W_ep = torch.tensor(np.asarray(ep_mask_list, dtype=np.float32))
        N_ep, T_len, _ = X_ep.shape

        ep_bsz = 48
        for _ep in range(max(6, epochs)):
            perm_ep = torch.randperm(N_ep)
            for s_ep in range(0, N_ep, ep_bsz):
                b_ep = perm_ep[s_ep : s_ep + ep_bsz]
                xb_ep = X_ep[b_ep]
                yb_ep = Y_ep[b_ep]
                rb_ep = R_ep[b_ep]
                mb_ep = M_ep[b_ep]
                wb_ep = W_ep[b_ep]
                h_t = torch.zeros(b_ep.numel(), trunk.hidden)
                h_steps: list[torch.Tensor] = []
                for t in range(T_len):
                    h_t = trunk.gru(xb_ep[:, t, :], h_t)
                    h_steps.append(h_t)
                H_all = torch.stack(h_steps, dim=1)
                valid = wb_ep > 0.5
                if not bool(valid.any()):
                    continue
                xf = xb_ep[valid]
                hf = H_all[valid]
                yf = yb_ep[valid]
                rf = rb_ep[valid]
                mf = mb_ep[valid]

                l_base = trunk.head(hf)
                l_spec = trunk.specialist(torch.cat([xf, hf], dim=-1))
                l_axon = trunk.axon_channel_logits(xf, mf, hf, active_channels=4)
                a_oh = F.one_hot(torch.clamp(yf, 0, 3), num_classes=4).float()
                r_pred = trunk.world_rew(torch.cat([hf.detach(), a_oh], dim=-1)).squeeze(-1)
                loss = (
                    F.cross_entropy(l_base, yf)
                    + 0.6 * F.cross_entropy(l_spec, yf)
                    + 0.4 * F.cross_entropy(l_axon, yf)
                    + 0.25 * F.mse_loss(r_pred, rf)
                )
                opt_trunk.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trunk.parameters(), 2.0)
                opt_trunk.step()
                trunk_losses.append(float(loss.item()))

    # Fine-tune shadow graft (#12) specifically on four-room bottleneck navigation with unrolled h_t
    opt_graft = torch.optim.AdamW(list(trunk.graft_A.parameters()) + list(trunk.graft_B.parameters()), lr=5e-3)
    fr_h, fr_base, fr_y = [], [], []
    for s_id in train_seeds[: max(12, len(train_seeds) // 3)]:
        env = AionAdaptiveWorld(s_id + 500, regime="ood_four_rooms")
        hg = torch.zeros(1, trunk.hidden)
        while not env.done:
            o = np.where(env.obs() < -0.5, 0.0, env.obs()).astype(np.float32)
            exp_a = shortest_path_action(env.walls, env.pos, env.res, env.hazards)
            with torch.no_grad():
                hg = trunk.gru(torch.from_numpy(o[None, :]), hg)
                bl = trunk.head(hg)
            fr_h.append(hg[0].numpy())
            fr_base.append(bl[0].numpy())
            fr_y.append(exp_a)
            env.step(exp_a)
    if fr_h:
        Hf = torch.tensor(np.asarray(fr_h, dtype=np.float32))
        Bf = torch.tensor(np.asarray(fr_base, dtype=np.float32))
        Yf = torch.tensor(np.asarray(fr_y, dtype=np.int64))
        for _ in range(max(6, epochs)):
            lg = Bf + trunk.graft_B(trunk.graft_A(Hf))
            gl = F.cross_entropy(lg, Yf)
            opt_graft.zero_grad()
            gl.backward()
            opt_graft.step()

    total_trunk_samples = int((W_ep > 0.5).sum().item())

    # Step B: State-cloned Counterfactual Trajectory Rollouts (Section 4 Counterfactual Training!)
    value_net = InterventionValueNetwork()
    bandit = ContextualLinUCBBandit()
    rl_policy = CostSensitivePolicyNetwork()
    probe_agent = AionCoreAgent(trunk, value_net=value_net, policy_mode="always_zero", lambdas=lambdas)

    cf_states: list[np.ndarray] = []
    cf_du: list[np.ndarray] = []
    cf_dr: list[np.ndarray] = []

    cf_seeds = train_seeds[: min(len(train_seeds), 36)]
    for idx, env_seed in enumerate(cf_seeds):
        reg = regimes[idx % len(regimes)]
        env = AionAdaptiveWorld(env_seed + 10_000, regime=reg)
        probe_agent.reset()
        sample_steps = {2, 10, 20}
        while not env.done:
            raw_o = env.obs()
            if env.t in sample_steps:
                # 1. Save complete environment state, neural/sentinel state, and RNG state!
                env_snap = env.clone()
                ag_snap = probe_agent.clone_state()

                # Compute observable features s at decision point
                clean_o = np.where(raw_o < -0.5, 0.0, raw_o).astype(np.float32)
                with torch.no_grad():
                    h_cand = trunk.gru(torch.from_numpy(clean_o[None, :]), probe_agent.h)
                    b_logits = trunk.quantised_base_head_logits(h_cand, use_residual=False)[0].numpy()
                s_vec = probe_agent.extract_metacontrol_features(raw_o, b_logits)

                # 2. Roll out each candidate intervention i in 0..15 over fixed horizon H!
                # Maintain candidate arm during the short probe horizon so multi-step perception/memory benefits are measured accurately.
                outcomes = np.zeros(NUM_INTERVENTIONS, dtype=np.float32)
                for arm in range(NUM_INTERVENTIONS):
                    e_clone = env_snap.clone()
                    probe_agent.restore_state(ag_snap)
                    o_first = e_clone.obs()
                    a_first = probe_agent.act(e_clone, o_first, force_arm=arm)
                    u_sum = float(e_clone.step(a_first))
                    cont_arm = 0 if arm in (4, 5, 14, 15) else arm
                    for h_step in range(1, horizon):
                        if e_clone.done:
                            if e_clone.success:
                                u_sum += 0.8
                            break
                        o_h = e_clone.obs()
                        a_h = probe_agent.act(e_clone, o_h, force_arm=cont_arm)
                        u_sum += (0.94 ** h_step) * float(e_clone.step(a_h))
                    outcomes[arm] = u_sum

                # Restore pre-clone state and advance episode normally
                probe_agent.restore_state(ag_snap)
                u0 = float(outcomes[0])
                du_vec = outcomes - u0
                dr_vec = np.maximum(0.0, u0 - outcomes)
                cf_states.append(s_vec)
                cf_du.append(du_vec)
                cf_dr.append(dr_vec)

                # Update contextual bandit on true cost-penalized counterfactual utilities
                for arm in range(NUM_INTERVENTIONS):
                    dt, dm, de = probe_agent.intervention_cost_terms(arm)
                    net_v = float(du_vec[arm]) - lambdas["time"] * dt - lambdas["memory"] * dm - lambdas["energy"] * de - lambdas["risk"] * float(dr_vec[arm])
                    bandit.update(s_vec, arm, net_v)

            # Advance base rollout (with occasional sentinel update so map populates naturally)
            use_arm = 3 if (env.t % 4 == 0) else 0
            act = probe_agent.act(env, raw_o, force_arm=use_arm)
            env.step(act)

    S_t = torch.tensor(np.asarray(cf_states, dtype=np.float32))
    DU_t = torch.tensor(np.asarray(cf_du, dtype=np.float32))
    DR_t = torch.tensor(np.asarray(cf_dr, dtype=np.float32))

    opt_val = torch.optim.AdamW(value_net.parameters(), lr=4e-3, weight_decay=1e-4)
    opt_rl = torch.optim.AdamW(rl_policy.parameters(), lr=4e-3, weight_decay=1e-4)

    # Precompute net target utilities V*(i, s) for cost-sensitive RL policy training
    cost_penalties = np.zeros(NUM_INTERVENTIONS, dtype=np.float32)
    for arm in range(1, NUM_INTERVENTIONS):
        dt, dm, de = probe_agent.intervention_cost_terms(arm)
        cost_penalties[arm] = float(lambdas["time"] * dt + lambdas["memory"] * dm + lambdas["energy"] * de)
    CP_t = torch.tensor(cost_penalties[None, :])
    V_star = DU_t - CP_t - float(lambdas["risk"]) * DR_t

    val_losses: list[float] = []
    for _ep in range(epochs * 3):
        pdu, pdr, lvar = value_net(S_t)
        inv_var = torch.exp(-lvar)
        nll = 0.5 * (inv_var * (pdu - DU_t) ** 2 + lvar).mean()
        r_loss = F.smooth_l1_loss(pdr, DR_t)
        loss_v = nll + 0.8 * r_loss
        opt_val.zero_grad()
        loss_v.backward()
        opt_val.step()
        val_losses.append(float(loss_v.item()))

        # Cost-sensitive actor-critic update
        logits_pi, v_base = rl_policy(S_t)
        probs_pi = F.softmax(logits_pi, dim=-1)
        exp_v = (probs_pi * V_star).sum(dim=-1)
        adv = (V_star - v_base.unsqueeze(-1).detach())
        logp = F.log_softmax(logits_pi, dim=-1)
        # Maximize expected cost-sensitive counterfactual utility + entropy bonus
        rl_loss = -(probs_pi * adv).sum(dim=-1).mean() + 0.5 * F.mse_loss(v_base, exp_v.detach()) + 0.01 * (probs_pi * logp).sum(dim=-1).mean()
        opt_rl.zero_grad()
        rl_loss.backward()
        opt_rl.step()

    stats = {
        "trunk_samples": total_trunk_samples,
        "counterfactual_decision_points": int(S_t.shape[0]),
        "total_cloned_rollouts": int(S_t.shape[0] * NUM_INTERVENTIONS),
        "trunk_final_loss": round(trunk_losses[-1], 4) if trunk_losses else 0.0,
        "metacontroller_final_loss": round(val_losses[-1], 4) if val_losses else 0.0,
        "trunk_params": sum(p.numel() for p in trunk.parameters()),
        "metacontroller_params": sum(p.numel() for p in value_net.parameters()),
    }
    return trunk, value_net, bandit, rl_policy, stats
