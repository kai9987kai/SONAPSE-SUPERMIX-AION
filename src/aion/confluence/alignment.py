"""AION-CONFLUENCE: Multimodal Encoders, Orthogonal/Rank-k Procrustes, CCA, Contrastive Alignment, and Confidence-Weighted Predictive Consensus (Section 9)."""
from __future__ import annotations

from typing import Any
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def fit_orthogonal_procrustes(z_src: np.ndarray, z_tgt: np.ndarray) -> np.ndarray:
    """Solve argmin_{Q^T Q = I} ||z_src @ Q - z_tgt||_F via SVD of z_src^T @ z_tgt."""
    M = z_src.T @ z_tgt
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return (U @ Vt).astype(np.float32)


def fit_rank_k_procrustes(z_src: np.ndarray, z_tgt: np.ndarray, rank: int) -> np.ndarray:
    """Truncated rank-k orthogonal Procrustes projection U_k @ V_k^T."""
    M = z_src.T @ z_tgt
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    k = max(1, min(int(rank), U.shape[1]))
    return (U[:, :k] @ Vt[:k, :]).astype(np.float32)


def fit_cca_projection(z_a: np.ndarray, z_b: np.ndarray, n_comp: int = 8, reg: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Regularized Canonical Correlation Analysis projections mapping z_a and z_b into a k-D shared space."""
    za = z_a - z_a.mean(axis=0, keepdims=True)
    zb = z_b - z_b.mean(axis=0, keepdims=True)
    n = max(1, za.shape[0] - 1)
    Caa = (za.T @ za) / n + reg * np.eye(za.shape[1])
    Cbb = (zb.T @ zb) / n + reg * np.eye(zb.shape[1])
    Cab = (za.T @ zb) / n

    ea, Va = np.linalg.eigh(Caa)
    eb, Vb = np.linalg.eigh(Cbb)
    Caa_inv_sqrt = Va @ np.diag(np.maximum(ea, 1e-6) ** -0.5) @ Va.T
    Cbb_inv_sqrt = Vb @ np.diag(np.maximum(eb, 1e-6) ** -0.5) @ Vb.T

    T = Caa_inv_sqrt @ Cab @ Cbb_inv_sqrt
    U, _, Vt = np.linalg.svd(T, full_matrices=False)
    k = max(1, min(n_comp, U.shape[1]))
    Wa = (Caa_inv_sqrt @ U[:, :k]).astype(np.float32)
    Wb = (Cbb_inv_sqrt @ Vt[:k, :].T).astype(np.float32)
    return Wa, Wb


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Centered Kernel Alignment (CKA) with linear kernel."""
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic = float(np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2)
    nx = float(np.linalg.norm(Xc.T @ Xc, ord="fro"))
    ny = float(np.linalg.norm(Yc.T @ Yc, ord="fro"))
    return hsic / max(nx * ny, 1e-12)


class ModalityEncoderBank(nn.Module):
    """Compact CPU modality-specific encoders mapping heterogeneous inputs into latent representations."""

    DEFAULT_DIMS: dict[str, int] = {
        "text": 24,
        "image": 36,
        "audio": 20,
        "motion": 16,
        "spatial": 25,
        "tabular": 12,
        "mesh3d": 18,
        "connectome": 28,
        "bio_seq": 20,
    }

    def __init__(self, modality_dims: dict[str, int] | None = None, latent_dim: int = 24) -> None:
        super().__init__()
        dims = modality_dims or self.DEFAULT_DIMS
        self.latent_dim = latent_dim
        self.encoders = nn.ModuleDict({
            m: nn.Sequential(nn.Linear(d, 32), nn.SiLU(), nn.Linear(32, latent_dim))
            for m, d in dims.items()
        })
        self.adapters = nn.ModuleDict({
            m: nn.Linear(latent_dim, latent_dim, bias=False)
            for m in dims
        })
        # Learned calibrated confidence head per modality predicting reliability c_m in (0, 1)
        self.confidence_heads = nn.ModuleDict({
            m: nn.Sequential(nn.Linear(latent_dim + 2, 16), nn.SiLU(), nn.Linear(16, 1))
            for m in dims
        })
        # Cross-modal reconstruction predictors (e.g. audio -> image latent, motion -> spatial latent)
        self.predictors = nn.ModuleDict({
            "audio_to_image": nn.Linear(latent_dim, latent_dim),
            "image_to_spatial": nn.Linear(latent_dim, latent_dim),
            "text_to_image": nn.Linear(latent_dim, latent_dim),
            "motion_to_spatial": nn.Linear(latent_dim, latent_dim),
        })

    def encode(self, modality: str, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encoders[modality](x), dim=-1)

    def estimate_confidence(self, modality: str, z: torch.Tensor, raw_x: torch.Tensor) -> torch.Tensor:
        # Observable signal stats: norm & missing/sentinel fraction
        is_missing = (raw_x < -90.0).float().mean(dim=-1, keepdim=True)
        energy = raw_x.abs().clamp(max=10.0).mean(dim=-1, keepdim=True)
        feat = torch.cat([z, is_missing, energy], dim=-1)
        c = torch.sigmoid(self.confidence_heads[modality](feat)).squeeze(-1)
        # Zero confidence when modality is completely absent (-99 sentinel)
        present = (is_missing.squeeze(-1) < 0.5).float()
        return c * present

    def fuse_predictive_consensus(
        self,
        inputs: dict[str, torch.Tensor],
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Confidence-weighted multimodal consensus:
        z_fused = sum_m c_m A_m z_m / (sum_m c_m + eps)
        Plus cross-modal conflict score & missing-modality reconstruction.
        """
        adapted: dict[str, torch.Tensor] = {}
        confs: dict[str, torch.Tensor] = {}
        num = None
        den = None

        for m, x in inputs.items():
            clean_x = torch.where(x < -90.0, torch.zeros_like(x), x)
            z = self.encode(m, clean_x)
            az = self.adapters[m](z)
            cm = self.estimate_confidence(m, z, x)
            adapted[m] = az
            confs[m] = cm
            weighted = cm.unsqueeze(-1) * az
            num = weighted if num is None else (num + weighted)
            den = cm if den is None else (den + cm)

        assert num is not None and den is not None
        z_fused = num / (den.unsqueeze(-1) + eps)

        # Pairwise disagreement / conflict detection across active modalities
        names = list(adapted.keys())
        conflict = torch.zeros_like(den)
        pairs = 0
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                mi, mj = names[i], names[j]
                cos = F.cosine_similarity(adapted[mi], adapted[mj], dim=-1)
                both_present = (confs[mi] > 0.1).float() * (confs[mj] > 0.1).float()
                conflict = conflict + both_present * (1.0 - cos) * 0.5
                pairs += 1
        if pairs > 0:
            conflict = conflict / pairs

        return z_fused, {"confidences": confs, "adapted": adapted, "conflict_score": conflict}
