"""AION-RHIZOME: Ordered Three-Ray & Multi-Ray Metric-Tree Neural Arithmetic, Hyperbolic/Euclidean/Ternary Controls, and Contextual Pointer Copying (Section 7)."""
from __future__ import annotations

from typing import Any
import torch
from torch import nn
import torch.nn.functional as F


def ordered_k_ray_fold(raw: torch.Tensor, third_branch_offset: float = -1.5) -> torch.Tensor:
    """Ordered k-ray metric-tree cancellation fold on shape (..., T_trees, K_rays).
    For K=3, exactly reproduces GPT-6.2 Astra's Roots tripod fold:
      1. Positive strengths via softplus (with offset on ray >= 2 so late rays do not dominate init).
      2. Sequentially collide branch 0 with branch 1 -> survivor at |a - b|, then collide survivor with branch 2, ..., K-1.
      3. Result has at most ONE non-zero ray coordinate per tree!
    """
    K = raw.shape[-1]
    if K < 2:
        raise ValueError("k-ray tree requires K >= 2 rays")
    shifted = raw.clone()
    if third_branch_offset != 0.0 and K >= 3:
        shifted[..., 2:] = shifted[..., 2:] + third_branch_offset
    strengths = F.softplus(shifted)

    # Differentiable winner-survivor sequential fold
    surv_mag = strengths[..., 0]
    # Track one-hot active ray ownership
    owner = torch.zeros_like(strengths)
    owner[..., 0] = 1.0

    for r in range(1, K):
        cand = strengths[..., r]
        diff = (surv_mag - cand).abs()
        cand_wins = (cand > surv_mag).unsqueeze(-1)
        tie = (cand == surv_mag).unsqueeze(-1)
        ray_oh = torch.zeros_like(strengths)
        ray_oh[..., r] = 1.0
        owner = torch.where(tie, torch.zeros_like(owner), torch.where(cand_wins, ray_oh, owner))
        surv_mag = diff

    return owner * surv_mag.unsqueeze(-1)


def squared_metric_tree_distance_fast(q_folded: torch.Tensor, w_folded: torch.Tensor) -> torch.Tensor:
    """Exact 2-GEMM negative squared metric-tree distance across all vocabulary prototypes!
    q_folded: (N, n_trees, K_rays), w_folded: (V, n_trees, K_rays)
    Identity: -sum_i d(q_i, w_i)^2 = 4 (q . w) - 2 (u . v) - ||v||^2 - ||u||^2
    Holds identically for ANY K_rays >= 2 because folded vectors have at most 1 non-zero ray per tree!
    """
    N, n_trees, K = q_folded.shape
    V = w_folded.shape[0]
    qf = q_folded.reshape(N, n_trees * K)
    wf = w_folded.reshape(V, n_trees * K)
    u = q_folded.sum(dim=-1)  # (N, n_trees)
    v = w_folded.sum(dim=-1)  # (V, n_trees)
    u_sq = (u * u).sum(dim=-1, keepdim=True)       # (N, 1)
    v_sq = (v * v).sum(dim=-1, keepdim=True).T     # (1, V)
    return 4.0 * (qf @ wf.T) - 2.0 * (u @ v.T) - v_sq - u_sq


def squared_metric_tree_distance_literal(q_folded: torch.Tensor, w_folded: torch.Tensor) -> torch.Tensor:
    """Literal branch-by-branch negative squared tree distance for exact numerical parity verification."""
    # Expand (N, 1, T, K) vs (1, V, T, K)
    q = q_folded.unsqueeze(1)
    w = w_folded.unsqueeze(0)
    same_ray = (q > 0) & (w > 0)
    any_same = same_ray.any(dim=-1)  # (N, V, T)
    u = q.sum(dim=-1)
    v = w.sum(dim=-1)
    dist = torch.where(any_same, (u - v).abs(), u + v)
    return -(dist * dist).sum(dim=-1)


class RhizomeLanguageAndCopyModel(nn.Module):
    """Parameter-matched compact causal sequence model supporting 4 geometry modes
    ('euclidean', 'three_ray', 'five_ray', 'hyperbolic', 'ternary') AND learned Echo-style contextual pointer copying:
      P(y) = (1 - g) P_vocab(y) + g P_copy(y)
    """

    def __init__(
        self,
        vocab_size: int,
        n_trees: int = 12,
        geometry: str = "three_ray",
        use_copy_pointer: bool = True,
        max_seq_len: int = 64,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.geometry = geometry
        self.use_copy_pointer = bool(use_copy_pointer)
        self.max_seq_len = max_seq_len

        if geometry == "three_ray":
            self.k_rays = 3
            self.n_trees = n_trees
            self.dim = n_trees * 3
        elif geometry == "five_ray":
            self.k_rays = 5
            self.n_trees = max(4, (n_trees * 3) // 5)
            self.dim = self.n_trees * 5
        else:
            self.k_rays = 1
            self.n_trees = n_trees * 3
            self.dim = n_trees * 3

        self.raw_prototypes = nn.Parameter(torch.randn(vocab_size, self.dim) * 0.4)
        self.pos_emb = nn.Embedding(max_seq_len, self.dim)
        self.gru = nn.GRU(self.dim, self.dim, batch_first=True)
        self.out_proj = nn.Linear(self.dim, self.dim)

        if self.use_copy_pointer:
            self.copy_q = nn.Linear(self.dim, self.dim)
            self.copy_k = nn.Linear(self.dim, self.dim)
            self.copy_gate = nn.Linear(self.dim, 1)

    def _fold_or_embed(self, raw: torch.Tensor) -> torch.Tensor:
        if self.geometry in ("three_ray", "five_ray"):
            shaped = raw.view(*raw.shape[:-1], self.n_trees, self.k_rays)
            return ordered_k_ray_fold(shaped).view(*raw.shape[:-1], self.dim)
        if self.geometry == "ternary":
            sc = torch.clamp(raw.abs().mean(dim=-1, keepdim=True), min=1e-5)
            q = torch.clamp(torch.round(raw / sc), -1.0, 1.0)
            return raw + (q * sc - raw).detach()
        if self.geometry == "hyperbolic":
            # Project inside Poincare ball (radius < 0.95)
            norm = raw.norm(dim=-1, keepdim=True).clamp(min=1e-5)
            scale = torch.tanh(norm) * 0.92 / norm
            return raw * scale
        return raw

    def _vocab_logits(self, q_rep: torch.Tensor, protos: torch.Tensor) -> torch.Tensor:
        # q_rep: (B*T, D), protos: (V, D)
        if self.geometry in ("three_ray", "five_ray"):
            qt = q_rep.view(-1, self.n_trees, self.k_rays)
            wt = protos.view(self.vocab_size, self.n_trees, self.k_rays)
            return squared_metric_tree_distance_fast(qt, wt)
        if self.geometry == "hyperbolic":
            # Negative Poincare ball hyperbolic distance
            q_sq = (q_rep * q_rep).sum(dim=-1, keepdim=True)
            w_sq = (protos * protos).sum(dim=-1, keepdim=True).T
            sq_euclid = (q_sq + w_sq - 2.0 * (q_rep @ protos.T)).clamp(min=1e-6)
            denom = ((1.0 - q_sq) * (1.0 - w_sq)).clamp(min=1e-5)
            arg = 1.0 + 2.0 * sq_euclid / denom
            dist = torch.acosh(arg.clamp(min=1.0 + 1e-5))
            return -dist * 2.0
        return q_rep @ protos.T

    def forward_probs(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return exact normalized token probability distribution P(y_t | x_{<=t}) of shape (B, T, V)."""
        B, T = input_ids.shape
        protos = self._fold_or_embed(self.raw_prototypes)  # (V, D)
        tok_emb = protos[input_ids]
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
        h, _ = self.gru(tok_emb + self.pos_emb(pos))

        q_out = self._fold_or_embed(self.out_proj(h))  # (B, T, D)
        v_logits = self._vocab_logits(q_out.reshape(B * T, self.dim), protos).view(B, T, self.vocab_size)
        p_vocab = F.softmax(v_logits, dim=-1)

        if not self.use_copy_pointer:
            return p_vocab, {"gate": torch.zeros((B, T), device=input_ids.device), "p_vocab": p_vocab}

        cq = self._fold_or_embed(self.copy_q(h))
        ck = self._fold_or_embed(self.copy_k(h))
        if self.geometry in ("three_ray", "five_ray"):
            # Pairwise negative squared tree distance across sequence positions
            cqt = cq.view(B, T, self.n_trees, self.k_rays)
            ckt = ck.view(B, T, self.n_trees, self.k_rays)
            u = cqt.sum(dim=-1)
            v = ckt.sum(dim=-1)
            ptr_scores = (
                4.0 * torch.matmul(cq, ck.transpose(-1, -2))
                - 2.0 * torch.matmul(u, v.transpose(-1, -2))
                - (v * v).sum(dim=-1).unsqueeze(1)
            )
        else:
            ptr_scores = torch.matmul(cq, ck.transpose(-1, -2)) * (self.dim ** -0.5)

        causal = torch.triu(torch.full((T, T), float("-inf"), device=input_ids.device), diagonal=1)
        ptr_attn = F.softmax(ptr_scores + causal, dim=-1)  # (B, T, T)

        # Aggregate pointer probability mass by source token ID!
        p_copy = torch.zeros((B, T, self.vocab_size), dtype=p_vocab.dtype, device=input_ids.device)
        src_idx = input_ids.unsqueeze(1).expand(B, T, T)
        p_copy.scatter_add_(2, src_idx, ptr_attn)

        gate = torch.sigmoid(self.copy_gate(h)).squeeze(-1)  # (B, T)
        g = gate.unsqueeze(-1)
        p_mix = (1.0 - g) * p_vocab + g * p_copy
        return p_mix, {"gate": gate, "p_vocab": p_vocab, "p_copy": p_copy}

    @torch.no_grad()
    def greedy_generate(self, prompt_ids: torch.Tensor, max_new_tokens: int = 1) -> torch.Tensor:
        """Unrestricted free-response greedy token generation (measured strictly separately from forced-choice!)."""
        cur = prompt_ids.clone()
        for _ in range(max_new_tokens):
            window = cur[:, -self.max_seq_len :]
            probs, _ = self.forward_probs(window)
            nxt = probs[:, -1, :].argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        return cur[:, prompt_ids.shape[1] :]
