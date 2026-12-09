"""AION-AXON Cross-Specialist Historical Communication Bus, Adaptive Rank, and Bounded Plasticity (Sections 5.1-5.3)."""
from __future__ import annotations

from typing import Any
import torch
from torch import nn
import torch.nn.functional as F

from .white_matter_ref import rms_norm


class HeterogeneousAxonBus(nn.Module):
    """Shared cross-specialist historical KV communication channels connecting heterogeneous specialists
    (vision, audio, language, recurrent, connectome, metric_tree, planner, exact_axiom).

    Supports:
      - Nested adaptive active channel count (1 <= k_active <= k_stored)
      - Quantised historical channel cache (FP32 / INT8 / INT4)
      - Bounded local communication plasticity:
        * frozen
        * gradient (AdamW)
        * hebbian: dw = eta * x * y - lam * w
        * reward_hebbian: dw = eta * r * x * y - lam * w
        * oja: dw = eta * y * (x - y * w)
      with strict spectral / Frobenius norm clamping (max_norm) preventing runaway feedback loops!
    """

    def __init__(
        self,
        specialist_dims: dict[str, int],
        bus_dim: int = 32,
        max_channels: int = 6,
        out_dim: int = 8,
        max_router_norm: float = 3.0,
    ) -> None:
        super().__init__()
        self.names = tuple(specialist_dims.keys())
        self.num_specialists = len(self.names)
        self.bus_dim = bus_dim
        self.max_channels = max_channels
        self.max_router_norm = float(max_router_norm)

        self.in_adapters = nn.ModuleDict({
            name: nn.Linear(dim, bus_dim) for name, dim in specialist_dims.items()
        })
        self.pre_k_gain = nn.Parameter(torch.ones(self.num_specialists, bus_dim))
        self.pre_v_gain = nn.Parameter(torch.ones(self.num_specialists, bus_dim))

        # Signed content-dependent K & V routers across heterogeneous specialists
        self.k_router = nn.Linear(self.num_specialists * bus_dim, max_channels * self.num_specialists)
        self.v_router = nn.Linear(self.num_specialists * bus_dim, max_channels * self.num_specialists)
        with torch.no_grad():
            self.k_router.weight.mul_(0.02)
            self.v_router.weight.mul_(0.02)

        self.channel_k_proj = nn.Parameter(torch.randn(max_channels, bus_dim, bus_dim) * 0.08)
        self.channel_v_proj = nn.Parameter(torch.randn(max_channels, bus_dim, bus_dim) * 0.08)
        self.query_proj = nn.Linear(self.num_specialists * bus_dim, max_channels * bus_dim)
        self.readout = nn.Linear(bus_dim, out_dim)

    def storage_accounting_bytes(self, seq_len: int, active_channels: int, cache_bits: int = 32) -> dict[str, int]:
        """Separately report stored package bytes, allocated cache bytes, and active compute MACs (Section 5.2)."""
        adapter_b = sum(p.numel() * 4 for p in self.in_adapters.parameters())
        router_b = sum(p.numel() * 4 for p in self.k_router.parameters()) + sum(p.numel() * 4 for p in self.v_router.parameters())
        channel_b = (self.channel_k_proj.numel() + self.channel_v_proj.numel()) * 4
        readout_b = sum(p.numel() * 4 for p in self.query_proj.parameters()) + sum(p.numel() * 4 for p in self.readout.parameters())

        # Note: dynamic channel activation reduces compute MACs without shrinking pre-allocated static cache unless evicted!
        elem_bits = cache_bits
        allocated_cache_b = (2 * self.max_channels * seq_len * self.bus_dim * elem_bits + 7) // 8
        active_cache_touched_b = (2 * active_channels * seq_len * self.bus_dim * elem_bits + 7) // 8
        active_macs = seq_len * (
            active_channels * self.num_specialists * self.bus_dim * 2
            + active_channels * self.bus_dim * self.bus_dim * 2
            + active_channels * seq_len * self.bus_dim
        )
        return {
            "stored_adapter_bytes": adapter_b,
            "stored_router_bytes": router_b,
            "stored_all_channels_bytes": channel_b,
            "stored_readout_bytes": readout_b,
            "total_package_bytes": adapter_b + router_b + channel_b + readout_b,
            "allocated_cache_bytes": allocated_cache_b,
            "active_cache_touched_bytes": active_cache_touched_b,
            "active_compute_macs": active_macs,
        }

    def forward(
        self,
        specialist_sequences: dict[str, torch.Tensor],
        *,
        active_channels: int | None = None,
        cache_bits: int = 32,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """specialist_sequences[name]: (B, T, dim_name) -> causal historical cross-specialist communication."""
        k_act = self.max_channels if active_channels is None else max(1, min(int(active_channels), self.max_channels))
        projected = [rms_norm(self.in_adapters[name](specialist_sequences[name])) for name in self.names]
        stacked = torch.stack(projected, dim=2)  # (B, T, S, D)
        B, T, S, D = stacked.shape

        s_k = stacked * self.pre_k_gain.view(1, 1, S, D)
        s_v = stacked * self.pre_v_gain.view(1, 1, S, D)
        flat_ctx = stacked.reshape(B, T, S * D)

        alpha_k = self.k_router(flat_ctx).view(B, T, self.max_channels, S)[:, :, :k_act, :]
        alpha_v = self.v_router(flat_ctx).view(B, T, self.max_channels, S)[:, :, :k_act, :]

        m_k = rms_norm(torch.einsum("btsd,btks->btkd", s_k, alpha_k), eps=1e-4)
        m_v = rms_norm(torch.einsum("btsd,btks->btkd", s_v, alpha_v), eps=1e-4)

        K = torch.einsum("btkd,kdo->bkto", m_k, self.channel_k_proj[:k_act])
        V = torch.einsum("btkd,kdo->bkto", m_v, self.channel_v_proj[:k_act])

        if cache_bits in (4, 8):
            qmax = 7.0 if cache_bits == 4 else 127.0
            sc_k = torch.clamp(K.abs().amax(dim=-1, keepdim=True) / qmax, min=1e-6)
            sc_v = torch.clamp(V.abs().amax(dim=-1, keepdim=True) / qmax, min=1e-6)
            K = K + (torch.clamp(torch.round(K / sc_k), -qmax, qmax) * sc_k - K).detach()
            V = V + (torch.clamp(torch.round(V / sc_v), -qmax, qmax) * sc_v - V).detach()

        Q = self.query_proj(flat_ctx).view(B, T, self.max_channels, D)[:, :, :k_act, :].permute(0, 2, 1, 3)  # (B, k_act, T, D)
        causal_mask = torch.triu(torch.full((T, T), float("-inf"), device=stacked.device), diagonal=1)
        scores = torch.matmul(Q, K.transpose(-1, -2)) * (D ** -0.5) + causal_mask
        hist_ctx = torch.matmul(F.softmax(scores, dim=-1), V)  # (B, k_act, T, D)
        pooled = hist_ctx.mean(dim=1) + stacked.mean(dim=2)
        logits = self.readout(rms_norm(pooled))
        return logits, {"flat_ctx": flat_ctx.detach(), "alpha_v": alpha_v.detach()}

    @torch.no_grad()
    def apply_local_plasticity(
        self,
        flat_ctx: torch.Tensor,
        router_out: torch.Tensor,
        reward_signal: float,
        rule: str = "reward_hebbian",
        eta: float = 0.015,
        lam: float = 0.01,
    ) -> dict[str, float]:
        """Bounded local plasticity update Δw = η r x y - λ w (or Oja) with strict norm clamping (Section 5.3)."""
        w = self.v_router.weight  # (K*S, S*D)
        x = flat_ctx.reshape(-1, flat_ctx.shape[-1]).mean(dim=0)  # (S*D,)
        y_raw = self.v_router(x.unsqueeze(0)).squeeze(0)  # (K*S,)
        y = torch.tanh(y_raw)

        if rule == "frozen":
            pass
        elif rule == "hebbian":
            dw = eta * torch.outer(y, x) - lam * w
            w.add_(dw)
        elif rule == "reward_hebbian":
            dw = eta * float(reward_signal) * torch.outer(y, x) - lam * w
            w.add_(dw)
        elif rule == "oja":
            # Oja rule: dw_ij = eta * y_i * (x_j - y_i * w_ij)
            dw = eta * (torch.outer(y, x) - (y.pow(2).unsqueeze(1) * w))
            w.add_(dw)
        else:
            raise ValueError(f"Unknown plasticity rule {rule!r}")

        # Enforce strict stability bound
        frob = float(torch.linalg.norm(w).item())
        clamped = False
        if frob > self.max_router_norm:
            w.mul_(self.max_router_norm / max(frob, 1e-8))
            frob = float(torch.linalg.norm(w).item())
            clamped = True
        return {"router_frobenius_norm": round(frob, 5), "clamped": float(clamped)}
