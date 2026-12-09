"""AION-AXON: Clean-room Miniature WhiteMatter Reference Architecture (arXiv:2608.18486 / Cy-47/White-Matter).

Implements:
  - Separate signed K and V cross-layer routers with strided context, static/dynamic/softmax/sparse/low-rank/factorised modes
  - Pre-mix RMSNorm + per-layer gains, signed source mixing, post-mix RMSNorm + channel gains, per-channel K/V projections + RoPE
  - Strict-past causal attention (token t reads ONLY tokens < t plus optional leading dummy_token)
  - Packed-document boundary isolation (document_ids) and right-padding masking
  - Exact sequential autoregressive execution, incremental KV-cached decoding, strided Cyclic prefill/training, and Jacobi sweeps
  - Quantised INT8 / INT4 historical KV cache representations with separate cache vs compute accounting
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import torch
from torch import nn
import torch.nn.functional as F


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    normed = x * torch.rsqrt(var + eps)
    return normed * weight if weight is not None else normed


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


class RotaryPositionEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: (B, T)
        freqs = torch.einsum("bt,d->btd", position_ids.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, ..., T, D), cos/sin: (B, T, D)
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return (x * cos) + (rotate_half(x) * sin)


def init_router_prior(num_channels: int, num_sources: int, prior: str = "cyclic:0.5") -> torch.Tensor:
    base, sep, peak_s = prior.partition(":")
    peak = float(peak_s) if sep else 2.0
    logits = torch.zeros(num_channels, num_sources)
    if base == "cyclic":
        bias = peak if max(num_channels, num_sources) > 1 else 0.0
        if num_channels >= num_sources:
            for r in range(num_channels):
                logits[r, r % num_sources] = bias
        else:
            for c in range(num_sources):
                logits[c % num_channels, c] = bias
        return logits
    if base == "shifted_identity":
        for r in range(num_channels):
            logits[r, min(r + 1, num_sources - 1)] = peak
        return logits
    if base == "identity":
        for r in range(min(num_channels, num_sources)):
            logits[r, r] = peak
        return logits
    if base == "top":
        logits[:, -1] = peak
        return logits
    raise ValueError(f"Unknown router prior: {prior!r}")


class CrossLayerRouter(nn.Module):
    """Cross-layer router supporting signed dynamic, static, positive-softmax, sparse top-k, low-rank, and factorised routing."""

    def __init__(
        self,
        num_sources: int,
        hidden_size: int,
        num_kv_channels: int,
        *,
        mode: str = "content_signed",
        router_prior: str = "cyclic:0.5",
        layer_stride: int = 1,
        low_rank: int = 8,
        sparse_topk: int = 2,
    ) -> None:
        super().__init__()
        if layer_stride < 1:
            raise ValueError("layer_stride must be >= 1")
        self.num_sources = num_sources
        self.hidden_size = hidden_size
        self.num_kv_channels = num_kv_channels
        self.mode = mode
        self.router_prior = router_prior
        self.layer_stride = layer_stride
        self.sparse_topk = min(sparse_topk, num_sources)
        self.source_start = (num_sources - 1) % layer_stride
        self.visible_sources = len(range(self.source_start, num_sources, layer_stride))
        in_dim = self.visible_sources * hidden_size
        out_dim = num_kv_channels * num_sources

        self.bias = nn.Parameter(init_router_prior(num_kv_channels, num_sources, router_prior).reshape(-1))
        if mode == "static_signed":
            self.proj: nn.Module | None = None
        elif mode == "low_rank":
            r = max(2, min(low_rank, out_dim))
            self.proj = nn.Sequential(nn.Linear(in_dim, r, bias=False), nn.Linear(r, out_dim, bias=False))
            with torch.no_grad():
                self.proj[1].weight.zero_()
        elif mode == "factorised":
            # Factorises across source token mean -> channel x source
            self.src_compress = nn.Linear(hidden_size, low_rank, bias=False)
            self.proj = nn.Linear(self.visible_sources * low_rank, out_dim, bias=False)
            with torch.no_grad():
                self.proj.weight.zero_()
        else:
            self.proj = nn.Linear(in_dim, out_dim, bias=False)
            with torch.no_grad():
                self.proj.weight.zero_()

    def forward(self, stacked: torch.Tensor) -> torch.Tensor:
        # stacked: (B, T, S, D)
        B, T, S, D = stacked.shape
        if (S, D) != (self.num_sources, self.hidden_size):
            raise ValueError(f"Expected (*, *, {self.num_sources}, {self.hidden_size}), got {tuple(stacked.shape)}")
        if self.mode == "lckv_fixed":
            logits = stacked.new_zeros((B, T, self.num_kv_channels, S))
            logits[..., -1] = 2.0
            return logits
        if self.mode == "static_signed" or self.proj is None:
            logits = self.bias.view(1, 1, self.num_kv_channels, S).expand(B, T, -1, -1)
        elif self.mode == "factorised":
            sel = stacked[:, :, self.source_start :: self.layer_stride, :]
            comp = self.src_compress(sel).reshape(B, T, -1)
            logits = (self.proj(comp) + self.bias).view(B, T, self.num_kv_channels, S)
        else:
            sel = stacked[:, :, self.source_start :: self.layer_stride, :].reshape(B, T, -1)
            logits = (self.proj(sel) + self.bias).view(B, T, self.num_kv_channels, S)

        if self.mode == "content_softmax":
            return F.softmax(logits, dim=-1)
        if self.mode == "sparse_topk":
            top_v, top_i = torch.topk(logits.abs(), k=self.sparse_topk, dim=-1)
            mask = torch.zeros_like(logits, dtype=torch.bool)
            mask.scatter_(-1, top_i, True)
            return torch.where(mask, logits, torch.zeros_like(logits))
        return logits


class SharedKVPool(nn.Module):
    """WhiteMatter-style shared rank-k KV channel pool with separate K and V signed source mixers."""

    def __init__(
        self,
        hidden_size: int,
        num_kv_heads: int,
        head_dim: int,
        num_sources: int,
        num_kv_channels: int,
        *,
        routing_mode: str = "content_signed",
        router_prior: str = "cyclic:0.5",
        layer_stride: int = 1,
        low_rank: int = 8,
    ) -> None:
        super().__init__()
        if not (1 <= num_kv_channels <= num_sources):
            raise ValueError(f"num_kv_channels must be in [1, {num_sources}]")
        self.hidden_size = hidden_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_sources = num_sources
        self.num_kv_channels = num_kv_channels

        self.k_router = CrossLayerRouter(
            num_sources, hidden_size, num_kv_channels,
            mode=routing_mode, router_prior=router_prior, layer_stride=layer_stride, low_rank=low_rank,
        )
        self.v_router = CrossLayerRouter(
            num_sources, hidden_size, num_kv_channels,
            mode=routing_mode, router_prior=router_prior, layer_stride=layer_stride, low_rank=low_rank,
        )
        self.pre_mix_k_weight = nn.Parameter(torch.ones(num_sources, hidden_size))
        self.pre_mix_v_weight = nn.Parameter(torch.ones(num_sources, hidden_size))
        self.post_k_gain = nn.Parameter(torch.ones(num_kv_channels, hidden_size))
        self.post_v_gain = nn.Parameter(torch.ones(num_kv_channels, hidden_size))

        kv_dim = num_kv_heads * head_dim
        self.k_proj_weight = nn.Parameter(torch.randn(num_kv_channels, kv_dim, hidden_size) * 0.02)
        self.v_proj_weight = nn.Parameter(torch.randn(num_kv_channels, kv_dim, hidden_size) * 0.02)
        self.k_norm_weight = nn.Parameter(torch.ones(num_kv_channels, head_dim))

    def project(
        self,
        stacked: torch.Tensor,
        k_rope: tuple[torch.Tensor, torch.Tensor],
        *,
        dummy_token: torch.Tensor | None = None,
        cache_bits: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project (B, T, S, D) layer states into (B, K, H_kv, T_ext, d_head) shared K/V channels."""
        if dummy_token is not None:
            B, _, S, D = stacked.shape
            d_tok = dummy_token.view(1, 1, 1, D).expand(B, 1, S, D)
            stacked = torch.cat((d_tok, stacked), dim=1)

        B, T_ext, S, D = stacked.shape
        normed = rms_norm(stacked, eps=1e-6)
        stacked_K = normed * self.pre_mix_k_weight.view(1, 1, S, D)
        stacked_V = normed * self.pre_mix_v_weight.view(1, 1, S, D)

        alpha_K = self.k_router(stacked_K)
        alpha_V = self.v_router(stacked_V)
        m_K = torch.einsum("btsd,btks->btkd", stacked_K, alpha_K)
        m_V = torch.einsum("btsd,btks->btkd", stacked_V, alpha_V)

        m_K = rms_norm(m_K, eps=1e-4) * self.post_k_gain.view(1, 1, self.num_kv_channels, D)
        m_V = rms_norm(m_V, eps=1e-4) * self.post_v_gain.view(1, 1, self.num_kv_channels, D)

        # Channel-specific projection via bmm: (K, B*T_ext, D) @ (K, D, kv_dim)
        k_in = m_K.permute(2, 0, 1, 3).reshape(self.num_kv_channels, B * T_ext, D)
        v_in = m_V.permute(2, 0, 1, 3).reshape(self.num_kv_channels, B * T_ext, D)
        K_raw = torch.bmm(k_in, self.k_proj_weight.transpose(1, 2))
        V_raw = torch.bmm(v_in, self.v_proj_weight.transpose(1, 2))

        c_shape = (self.num_kv_channels, B, T_ext, self.num_kv_heads, self.head_dim)
        K_ch = K_raw.view(c_shape).permute(1, 0, 3, 2, 4).contiguous()  # (B, K, H, T_ext, d)
        V_ch = V_raw.view(c_shape).permute(1, 0, 3, 2, 4).contiguous()

        K_ch = rms_norm(K_ch, eps=1e-6) * self.k_norm_weight.view(1, self.num_kv_channels, 1, 1, self.head_dim)
        K_ch = apply_rope(K_ch, k_rope[0], k_rope[1])

        if cache_bits in (4, 8):
            qmax = 7.0 if cache_bits == 4 else 127.0
            for ten in (K_ch, V_ch):
                sc = torch.clamp(ten.abs().amax(dim=-1, keepdim=True) / qmax, min=1e-6)
                q = torch.clamp(torch.round(ten / sc), -qmax, qmax)
                ten.copy_(q * sc)

        return K_ch, V_ch


def document_relative_positions(document_ids: torch.Tensor) -> torch.Tensor:
    """Compute per-document 0-based token positions; negative IDs mark padding."""
    B, T = document_ids.shape
    pos = torch.zeros_like(document_ids, dtype=torch.long)
    for b in range(B):
        cur_doc = None
        p = 0
        for t in range(T):
            d = int(document_ids[b, t].item())
            if d < 0:
                pos[b, t] = 0
            elif d != cur_doc:
                cur_doc = d
                p = 0
                pos[b, t] = 0
                p += 1
            else:
                pos[b, t] = p
                p += 1
    return pos


def strict_past_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    query_positions: torch.Tensor,
    use_dummy_token: bool = False,
    document_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Strict-past causal attention: query at real token index q_idx reads ONLY real key tokens k_idx < q_idx
    (within the same non-negative document_id and valid attention_mask), plus optional leading dummy slot 0.
    If a query has ZERO visible past keys (e.g., t=0 with use_dummy_token=False), returns exact zero!
    """
    # query: (B, H_q, T_q, D), key/value: (B, H_kv, N_k, D), query_positions: (T_q,) real token indices
    B, H_q, T_q, D = query.shape
    H_kv = key.shape[1]
    N_k = key.shape[2]
    if T_q == 0 or N_k == 0:
        return query.new_zeros((B, T_q, H_q, D))

    if H_q != H_kv:
        rep = H_q // H_kv
        key = key.repeat_interleave(rep, dim=1)
        value = value.repeat_interleave(rep, dim=1)

    offset = int(use_dummy_token)
    n_real_keys = N_k - offset
    q_idx = query_positions.view(1, T_q, 1)  # real token index of each query

    # Build strict-past visibility mask: (B, T_q, N_k)
    if n_real_keys > 0:
        k_real_idx = torch.arange(n_real_keys, device=query.device).view(1, 1, n_real_keys)
        real_vis = (k_real_idx < q_idx).expand(B, T_q, n_real_keys).clone()
        if attention_mask is not None:
            k_valid = attention_mask[:, :n_real_keys].bool().unsqueeze(1)
            q_valid = attention_mask.bool()[:, query_positions].unsqueeze(-1)
            real_vis = real_vis & k_valid & q_valid
        if document_ids is not None:
            q_doc = document_ids[:, query_positions].unsqueeze(-1)
            k_doc = document_ids[:, :n_real_keys].unsqueeze(1)
            same_doc = (q_doc >= 0) & (q_doc == k_doc)
            real_vis = real_vis & same_doc
    else:
        real_vis = torch.zeros((B, T_q, 0), dtype=torch.bool, device=query.device)

    if use_dummy_token:
        dummy_vis = torch.ones((B, T_q, 1), dtype=torch.bool, device=query.device)
        if document_ids is not None:
            dummy_vis = dummy_vis & (document_ids[:, query_positions].unsqueeze(-1) >= 0)
        if attention_mask is not None:
            dummy_vis = dummy_vis & attention_mask.bool()[:, query_positions].unsqueeze(-1)
        vis = torch.cat((dummy_vis, real_vis), dim=-1)
    else:
        vis = real_vis

    has_any = vis.any(dim=-1)  # (B, T_q)
    scores = torch.matmul(query, key.transpose(-1, -2)) * (D ** -0.5)  # (B, H_q, T_q, N_k)
    # Safe softmax: for rows with zero visible keys, temporarily unmask slot 0 then zero output!
    safe_vis = vis.clone()
    safe_vis[~has_any, 0] = True
    scores = scores.masked_fill(~safe_vis.unsqueeze(1), float("-inf"))
    probs = F.softmax(scores, dim=-1)
    probs = probs * has_any.unsqueeze(1).unsqueeze(-1).to(probs.dtype)
    out = torch.matmul(probs, value)  # (B, H_q, T_q, D)
    return out.transpose(1, 2).contiguous()  # (B, T_q, H_q, D)


class FeedbackDecoderLayer(nn.Module):
    """Single decoder layer reading from its assigned shared KV channel via strict-past attention + SwiGLU MLP."""

    def __init__(self, hidden_size: int, num_heads: int, head_dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.in_norm_w = nn.Parameter(torch.ones(hidden_size))
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.q_norm_w = nn.Parameter(torch.ones(head_dim))
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.post_norm_w = nn.Parameter(torch.ones(hidden_size))
        self.gate_proj = nn.Linear(hidden_size, ffn_dim, bias=False)
        self.up_proj = nn.Linear(hidden_size, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        K_ch: torch.Tensor,
        V_ch: torch.Tensor,
        q_rope: tuple[torch.Tensor, torch.Tensor],
        query_positions: torch.Tensor,
        *,
        use_dummy_token: bool = False,
        document_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        layer_input = x
        h = rms_norm(x, self.in_norm_w)
        q = self.q_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        q = rms_norm(q, self.q_norm_w)
        q = apply_rope(q, q_rope[0], q_rope[1])
        attn_out = strict_past_attention(
            q,
            K_ch,
            V_ch,
            query_positions=query_positions,
            use_dummy_token=use_dummy_token,
            document_ids=document_ids,
            attention_mask=attention_mask,
        )
        x = x + self.o_proj(attn_out.reshape(B, T, self.num_heads * self.head_dim))
        m = rms_norm(x, self.post_norm_w)
        x = x + self.down_proj(F.silu(self.gate_proj(m)) * self.up_proj(m))
        return x, layer_input


@dataclass
class AxonCache:
    """Explicit shared-channel KV cache with reset, document tracking, and measured byte accounting."""
    keys: torch.Tensor    # (B, K, H_kv, N, d)
    values: torch.Tensor  # (B, K, H_kv, N, d)
    use_dummy_token: bool
    cache_bits: int = 32

    @property
    def real_length(self) -> int:
        return int(self.keys.shape[3]) - int(self.use_dummy_token)

    @property
    def allocated_tensor_bytes(self) -> int:
        return int(self.keys.element_size() * self.keys.numel() + self.values.element_size() * self.values.numel())

    @property
    def packed_storage_bytes(self) -> int:
        elems = int(self.keys.numel() + self.values.numel())
        n_rows = int(self.keys.shape[0] * self.keys.shape[1] * self.keys.shape[2] * self.keys.shape[3]) * 2
        if self.cache_bits == 8:
            return elems + n_rows * 2
        if self.cache_bits == 4:
            return (elems + 1) // 2 + n_rows * 2
        return self.allocated_tensor_bytes


class MiniatureWhiteMatterLM(nn.Module):
    """CPU-first Miniature WhiteMatter Language & Sequence Model (4-8 layers, width 64-128, 1-8 shared KV channels)."""

    def __init__(
        self,
        vocab_size: int = 256,
        hidden_size: int = 64,
        num_layers: int = 4,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        num_kv_channels: int = 2,
        ffn_dim: int = 128,
        *,
        routing_mode: str = "content_signed",
        router_prior: str = "cyclic:0.5",
        layer_stride: int = 1,
        use_dummy_token: bool = False,
        include_top_output: bool = True,
        num_passes: int = 3,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.num_kv_channels = num_kv_channels
        self.use_dummy_token = bool(use_dummy_token)
        self.include_top_output = bool(include_top_output)
        self.num_sources = num_layers + int(include_top_output)
        self.num_passes = num_passes

        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.rope = RotaryPositionEmbedding(self.head_dim)
        self.dummy_token = nn.Parameter(torch.zeros(hidden_size)) if use_dummy_token else None
        self.layers = nn.ModuleList([
            FeedbackDecoderLayer(hidden_size, num_heads, self.head_dim, ffn_dim)
            for _ in range(num_layers)
        ])
        self.kv_pool = SharedKVPool(
            hidden_size=hidden_size,
            num_kv_heads=num_kv_heads,
            head_dim=self.head_dim,
            num_sources=self.num_sources,
            num_kv_channels=num_kv_channels,
            routing_mode=routing_mode,
            router_prior=router_prior,
            layer_stride=layer_stride,
        )
        self.final_norm_w = nn.Parameter(torch.ones(hidden_size))
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # weight tying

    def package_accounting(self) -> dict[str, int]:
        router_params = sum(p.numel() for p in self.kv_pool.k_router.parameters()) + sum(p.numel() for p in self.kv_pool.v_router.parameters())
        pool_proj_params = sum(p.numel() for p in self.kv_pool.parameters()) - router_params
        total_params = sum(p.numel() for p in self.parameters())
        return {
            "total_params": total_params,
            "router_params": router_params,
            "kv_pool_projection_params": pool_proj_params,
            "decoder_and_embed_params": total_params - router_params - pool_proj_params,
            "fp32_package_bytes": total_params * 4,
        }

    def _prepare_positions(self, B: int, T: int, device: torch.device, document_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        offset = int(self.use_dummy_token)
        if document_ids is None:
            q_pos = torch.arange(offset, T + offset, device=device).unsqueeze(0).expand(B, T)
            k_pos = torch.arange(0, T + offset, device=device).unsqueeze(0).expand(B, T + offset)
        else:
            rel = document_relative_positions(document_ids)
            q_pos = rel + offset
            k_pos = torch.cat([torch.zeros((B, offset), dtype=torch.long, device=device), q_pos], dim=1) if offset else q_pos
        return q_pos, k_pos

    def init_cache(self, batch_size: int, device: torch.device | None = None, cache_bits: int = 32) -> AxonCache:
        dev = device or self.embed.weight.device
        if self.use_dummy_token and self.dummy_token is not None:
            d = self.dummy_token.view(1, 1, 1, self.hidden_size).expand(batch_size, 1, self.num_sources, self.hidden_size)
            k_rope = self.rope(torch.zeros((batch_size, 1), dtype=torch.long, device=dev), dtype=d.dtype)
            K, V = self.kv_pool.project(d, k_rope, dummy_token=None, cache_bits=cache_bits if cache_bits < 32 else None)
        else:
            K = torch.empty((batch_size, self.num_kv_channels, self.num_kv_heads, 0, self.head_dim), device=dev)
            V = torch.empty_like(K)
        return AxonCache(keys=K, values=V, use_dummy_token=self.use_dummy_token, cache_bits=cache_bits)

    def reset_cache(self, cache: AxonCache) -> AxonCache:
        return self.init_cache(cache.keys.shape[0], device=cache.keys.device, cache_bits=cache.cache_bits)

    def _run_layers_on_slice(
        self,
        x_slice: torch.Tensor,
        K_bank: torch.Tensor,
        V_bank: torch.Tensor,
        q_rope: tuple[torch.Tensor, torch.Tensor],
        query_positions: torch.Tensor,
        *,
        active_channels: int | None = None,
        document_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k_act = self.num_kv_channels if active_channels is None else max(1, min(int(active_channels), self.num_kv_channels))
        sources: list[torch.Tensor] = []
        h = x_slice
        for idx, layer in enumerate(self.layers):
            ch = idx % k_act
            h, l_in = layer(
                h,
                K_bank[:, ch],
                V_bank[:, ch],
                q_rope,
                query_positions,
                use_dummy_token=self.use_dummy_token,
                document_ids=document_ids,
                attention_mask=attention_mask,
            )
            sources.append(l_in)
        if self.include_top_output:
            sources.append(h)
        return h, torch.stack(sources, dim=2)  # h: (B, T_s, D), stacked: (B, T_s, S, D)

    def forward_autoregressive(
        self,
        input_ids: torch.Tensor,
        *,
        document_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        active_channels: int | None = None,
        cache_bits: int | None = None,
        return_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, AxonCache]:
        """Exact sequential autoregressive execution (ground-truth causal reference)."""
        if attention_mask is not None:
            valid = attention_mask.bool()
            if bool(((~valid[:, :-1]) & valid[:, 1:]).any()):
                raise NotImplementedError("forward_autoregressive requires unpadded or right-padded inputs")
        x = self.embed(input_ids)
        B, T, _ = x.shape
        q_pos_all, _ = self._prepare_positions(B, T, x.device, document_ids)
        cache = self.init_cache(B, device=x.device, cache_bits=cache_bits or 32)
        K_cur, V_cur = cache.keys, cache.values

        outputs: list[torch.Tensor] = []
        for t in range(T):
            xt = x[:, t : t + 1, :]
            qp = q_pos_all[:, t : t + 1]
            q_rope = self.rope(qp, dtype=xt.dtype)
            q_idx = torch.tensor([t], dtype=torch.long, device=x.device)
            doc_prefix = None if document_ids is None else document_ids[:, : t + 1]
            mask_prefix = None if attention_mask is None else attention_mask[:, : t + 1]

            ht, stacked_t = self._run_layers_on_slice(
                xt,
                K_cur,
                V_cur,
                q_rope,
                q_idx,
                active_channels=active_channels,
                document_ids=doc_prefix,
                attention_mask=mask_prefix,
            )
            k_new, v_new = self.kv_pool.project(stacked_t, q_rope, dummy_token=None, cache_bits=cache_bits)
            K_cur = torch.cat((K_cur, k_new), dim=3)
            V_cur = torch.cat((V_cur, v_new), dim=3)
            outputs.append(ht)

        if self.training:
            # Keep the batched training projection and its existing behavior.
            logits = self.lm_head(rms_norm(torch.cat(outputs, dim=1), self.final_norm_w))
        else:
            # Use the same single-token projection shape as step_decode.
            # Dense CPU kernels round differently for [B, T, H] and [B, 1, H].
            logits = torch.cat([
                self.lm_head(rms_norm(h, self.final_norm_w)) for h in outputs
            ], dim=1)
        if return_cache:
            return logits, AxonCache(keys=K_cur, values=V_cur, use_dummy_token=self.use_dummy_token, cache_bits=cache_bits or 32)
        return logits

    def step_decode(
        self,
        next_token_id: torch.Tensor,
        cache: AxonCache,
        *,
        active_channels: int | None = None,
    ) -> tuple[torch.Tensor, AxonCache]:
        """Incremental single-token decoding continuing seamlessly from an existing AxonCache."""
        B = next_token_id.shape[0]
        t_idx = cache.real_length
        xt = self.embed(next_token_id.view(B, 1))
        pos = torch.full((B, 1), t_idx + int(self.use_dummy_token), dtype=torch.long, device=xt.device)
        q_rope = self.rope(pos, dtype=xt.dtype)
        # Expand temporary dummy trailing slot check: cache currently has t_idx real tokens -> q_idx = [t_idx]
        q_idx = torch.tensor([t_idx], dtype=torch.long, device=xt.device)
        ht, stacked_t = self._run_layers_on_slice(xt, cache.keys, cache.values, q_rope, q_idx, active_channels=active_channels)
        cb = cache.cache_bits if cache.cache_bits < 32 else None
        k_new, v_new = self.kv_pool.project(stacked_t, q_rope, dummy_token=None, cache_bits=cb)
        new_cache = AxonCache(
            keys=torch.cat((cache.keys, k_new), dim=3),
            values=torch.cat((cache.values, v_new), dim=3),
            use_dummy_token=self.use_dummy_token,
            cache_bits=cache.cache_bits,
        )
        logits = self.lm_head(rms_norm(ht, self.final_norm_w))
        return logits, new_cache

    def forward_jacobi(
        self,
        input_ids: torch.Tensor,
        *,
        num_passes: int | None = None,
        num_gradient_passes: int | None = None,
        document_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        active_channels: int | None = None,
        return_trajectory: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Token-parallel Jacobi fixed-point sweeps preserving strict-past causality."""
        n_iter = self.num_passes if num_passes is None else int(num_passes)
        n_grad = n_iter if num_gradient_passes is None else min(n_iter, int(num_gradient_passes))
        n_det = n_iter - n_grad

        x = self.embed(input_ids)
        B, T, D = x.shape
        q_pos, k_pos = self._prepare_positions(B, T, x.device, document_ids)
        q_rope = self.rope(q_pos, dtype=x.dtype)
        k_rope = self.rope(k_pos, dtype=x.dtype)
        q_indices = torch.arange(T, dtype=torch.long, device=x.device)

        stacked = x.unsqueeze(2).expand(B, T, self.num_sources, D).contiguous()
        traj: list[torch.Tensor] = []

        with torch.no_grad():
            for _ in range(n_det):
                K, V = self.kv_pool.project(stacked, k_rope, dummy_token=self.dummy_token)
                h, stacked = self._run_layers_on_slice(
                    x, K, V, q_rope, q_indices,
                    active_channels=active_channels, document_ids=document_ids, attention_mask=attention_mask,
                )
                if return_trajectory:
                    traj.append(self.lm_head(rms_norm(h, self.final_norm_w)).detach())

        for _ in range(max(1, n_grad) if n_grad > 0 else 0):
            K, V = self.kv_pool.project(stacked, k_rope, dummy_token=self.dummy_token)
            h, stacked = self._run_layers_on_slice(
                x, K, V, q_rope, q_indices,
                active_channels=active_channels, document_ids=document_ids, attention_mask=attention_mask,
            )
            if return_trajectory:
                traj.append(self.lm_head(rms_norm(h, self.final_norm_w)).detach())

        if n_grad == 0 and n_det == 0:
            K, V = self.kv_pool.project(stacked, k_rope, dummy_token=self.dummy_token)
            h, _ = self._run_layers_on_slice(
                x, K, V, q_rope, q_indices,
                active_channels=active_channels, document_ids=document_ids, attention_mask=attention_mask,
            )

        logits = self.lm_head(rms_norm(h, self.final_norm_w))
        return (logits, traj) if return_trajectory else logits

    def forward_cyclic(
        self,
        input_ids: torch.Tensor,
        *,
        num_passes: int | None = None,
        cyclic_groups: int = 4,
        document_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        active_channels: int | None = None,
        return_trajectory: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """WhiteMatter strided Cyclic sweeps refreshing shared K/V channels after each strided token group."""
        n_iter = self.num_passes if num_passes is None else int(num_passes)
        G = max(1, int(cyclic_groups))
        x = self.embed(input_ids)
        B, T, D = x.shape
        offset = int(self.use_dummy_token)
        q_pos, k_pos = self._prepare_positions(B, T, x.device, document_ids)
        q_rope_all = self.rope(q_pos, dtype=x.dtype)
        k_rope_all = self.rope(k_pos, dtype=x.dtype)

        init_stacked = x.unsqueeze(2).expand(B, T, self.num_sources, D).contiguous()
        K, V = self.kv_pool.project(init_stacked, k_rope_all, dummy_token=self.dummy_token)

        groups = [torch.arange(g, T, G, dtype=torch.long, device=x.device) for g in range(min(G, T))]
        traj: list[torch.Tensor] = []
        h_out = torch.empty_like(x)

        for _p in range(n_iter):
            h_chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
            for grp in groups:
                xg = x[:, grp, :]
                q_r = (q_rope_all[0][:, grp, :], q_rope_all[1][:, grp, :])
                hg, stacked_g = self._run_layers_on_slice(
                    xg, K, V, q_r, grp,
                    active_channels=active_channels, document_ids=document_ids, attention_mask=attention_mask,
                )
                k_slots = grp + offset
                k_r = (k_rope_all[0][:, k_slots, :], k_rope_all[1][:, k_slots, :])
                kg, vg = self.kv_pool.project(stacked_g, k_r, dummy_token=None)
                # Functional index_copy preserves autograd compatibility!
                K = K.index_copy(3, k_slots, kg)
                V = V.index_copy(3, k_slots, vg)
                h_chunks.append((grp, hg))
            h_pass = torch.zeros_like(x)
            for grp, hg in h_chunks:
                h_pass = h_pass.index_copy(1, grp, hg)
            h_out = h_pass
            if return_trajectory:
                traj.append(self.lm_head(rms_norm(h_out, self.final_norm_w)).detach())

        logits = self.lm_head(rms_norm(h_out, self.final_norm_w))
        return (logits, traj) if return_trajectory else logits

    forward = forward_cyclic


class VanillaDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, head_dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.in_w = nn.Parameter(torch.ones(hidden_size))
        self.q = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.post_w = nn.Parameter(torch.ones(hidden_size))
        self.gate = nn.Linear(hidden_size, ffn_dim, bias=False)
        self.up = nn.Linear(hidden_size, ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, hidden_size, bias=False)


class StandardVanillaTransformerLM(nn.Module):
    """Parameter/layer-matched conventional per-layer KV Transformer control for E03."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 64, num_layers: int = 4, num_heads: int = 4, num_kv_heads: int = 2, ffn_dim: int = 128) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.rope = RotaryPositionEmbedding(self.head_dim)
        self.layers = nn.ModuleList([
            VanillaDecoderLayer(hidden_size, num_heads, num_kv_heads, self.head_dim, ffn_dim)
            for _ in range(num_layers)
        ])
        self.final_w = nn.Parameter(torch.ones(hidden_size))
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def kv_cache_bytes_for_length(self, batch: int, seq_len: int, elem_bytes: int = 4) -> int:
        return batch * self.num_layers * 2 * self.num_kv_heads * seq_len * self.head_dim * elem_bytes

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        cos, sin = self.rope(pos, dtype=x.dtype)
        causal = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
        rep = self.num_heads // self.num_kv_heads
        for lyr in self.layers:
            h = rms_norm(x, lyr.in_w)
            q = apply_rope(lyr.q(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2), cos, sin)
            k = apply_rope(lyr.k(h).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2), cos, sin).repeat_interleave(rep, dim=1)
            v = lyr.v(h).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2).repeat_interleave(rep, dim=1)
            sc = torch.matmul(q, k.transpose(-1, -2)) * (self.head_dim ** -0.5) + causal
            att = torch.matmul(F.softmax(sc, dim=-1), v).transpose(1, 2).reshape(B, T, -1)
            x = x + lyr.o(att)
            m = rms_norm(x, lyr.post_w)
            x = x + lyr.down(F.silu(lyr.gate(m)) * lyr.up(m))
        return self.lm_head(rms_norm(x, self.final_w))
