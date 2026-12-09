"""AION-NANOFORGE: Ultra-Compact Learned VAEs, Conditional SPADE/U-Net, Rectified Flow World Models, and 3D OBJ/glTF Exports (Section 10)."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import struct
from typing import Any
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def generate_synthetic_sign_dataset(n: int = 1024, seed: int = 7301) -> np.ndarray:
    """20x16 (320-pixel) grayscale structured station signs/glyphs varying border, crossbar, disc, diagonal, and noise."""
    rng = np.random.default_rng(seed)
    H, W = 16, 20
    imgs = np.zeros((n, H, W), dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    for i in range(n):
        kind = i % 5
        bg = float(rng.uniform(0.04, 0.14))
        fg = float(rng.uniform(0.75, 0.96))
        canvas = np.full((H, W), bg, dtype=np.float32)
        pad = int(rng.integers(1, 3))
        # Outer sign border
        canvas[pad, pad : W - pad] = fg * 0.7
        canvas[H - 1 - pad, pad : W - pad] = fg * 0.7
        cx = int(rng.integers(7, 13))
        cy = int(rng.integers(6, 10))
        if kind == 0:  # Station circle + bar
            mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= 20
            canvas[mask] = fg
            canvas[cy - 1 : cy + 2, pad + 2 : W - pad - 2] = fg
        elif kind == 1:  # Diamond beacon
            mask = (np.abs(xx - cx) + np.abs(yy - cy)) <= 5
            canvas[mask] = fg
        elif kind == 2:  # Cross / junction sign
            canvas[cy - 1 : cy + 2, 4:16] = fg
            canvas[3:13, cx - 1 : cx + 2] = fg
        elif kind == 3:  # Twin pillars
            canvas[3:13, 5:8] = fg
            canvas[3:13, 12:15] = fg
            canvas[3:5, 5:15] = fg
        else:  # Chevron / arrow
            for r in range(4, 12):
                off = abs(r - 8)
                c0 = max(3, cx - off)
                canvas[r, c0 : min(W - 3, c0 + 3)] = fg
        canvas += rng.normal(0, 0.025, size=(H, W)).astype(np.float32)
        imgs[i] = np.clip(canvas, 0.0, 1.0)
    return imgs.reshape(n, 320)


class CompactSignVAE(nn.Module):
    """Exact Station Sign Foundry 320 -> 64 -> (4 mu, 4 logvar) -> 64 -> 320 VAE architecture (Section 10.1)."""

    def __init__(self, latent_dim: int = 4, hidden_dim: int = 64, pixels: int = 320) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.enc_h = nn.Linear(pixels, hidden_dim)
        self.enc_mu = nn.Linear(hidden_dim, latent_dim)
        self.enc_lv = nn.Linear(hidden_dim, latent_dim)
        self.dec_w = nn.Linear(latent_dim, hidden_dim)
        self.dec_v = nn.Linear(hidden_dim, pixels)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.tanh(self.enc_h(x))
        return self.enc_mu(h), self.enc_lv(h).clamp(-8.0, 4.0)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.dec_v(torch.tanh(self.dec_w(z))))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, lv = self.encode(x)
        if self.training:
            std = torch.exp(0.5 * lv)
            z = mu + std * torch.randn_like(std)
        else:
            z = mu
        return self.decode(z), mu, lv

    def audit_quantisation_formats(self, seed: int = 7304) -> dict[str, Any]:
        """GPT-6.2 Sol protocol: 4,096 Gaussian latent samples + 625-point [-5,-3,0,3,5]^4 slider grid."""
        w = self.dec_w.weight.detach().cpu().numpy().astype(np.float64)  # (64, 4)
        b = self.dec_w.bias.detach().cpu().numpy().astype(np.float64)    # (64,)
        v = self.dec_v.weight.detach().cpu().numpy().astype(np.float64)  # (320, 64)
        c = self.dec_v.bias.detach().cpu().numpy().astype(np.float64)    # (320,)

        rng = np.random.default_rng(seed)
        grid = np.stack(np.meshgrid(*([[-5.0, -3.0, 0.0, 3.0, 5.0]] * 4)), axis=-1).reshape(-1, 4)
        z = np.concatenate([rng.standard_normal((4096, 4)), grid], axis=0)
        dec_np = lambda z_in, wm, vm: 1.0 / (1.0 + np.exp(-(np.tanh(z_in @ wm.T + b) @ vm.T + c)))
        y_ref = dec_np(z, w, v)

        out: dict[str, Any] = {}
        for label, limit, per_row in [("matrix_INT4", 7, False), ("row_INT4", 7, True), ("row_INT8", 127, True)]:
            parts: list[bytes] = []
            mats: list[np.ndarray] = []
            for mat in (w, v):
                scales = np.maximum(np.max(np.abs(mat), axis=1 if per_row else None, keepdims=True) / limit, 1e-20).astype("<f4")
                q = np.rint(mat / scales).clip(-limit, limit).astype(np.int8)
                mats.append(q.astype(np.float64) * scales.astype(np.float64))
                flat = q.ravel()
                if flat.size % 2 == 1 and limit != 127:
                    flat = np.concatenate([flat, np.zeros(1, dtype=np.int8)])
                packed = flat.tobytes() if limit == 127 else ((flat[::2] & 15) | ((flat[1::2] & 15) << 4)).astype(np.uint8).tobytes()
                parts.extend([scales.tobytes(), packed])
            raw_payload = b"".join(parts) + np.concatenate([b, c]).astype("<f4").tobytes()
            err = np.abs(dec_np(z, mats[0], mats[1]) - y_ref) * 255.0
            out[label] = {
                "packed_payload_bytes": len(raw_payload),
                "gaussian_mae_255": round(float(err[:4096].mean()), 4),
                "gaussian_p95_255": round(float(np.percentile(err[:4096], 95)), 4),
                "gaussian_p99_255": round(float(np.percentile(err[:4096], 99)), 4),
                "slider_grid_mae_255": round(float(err[4096:].mean()), 4),
                "slider_grid_max_255": round(float(err[4096:].max()), 4),
            }
        return out


class SPADEModulation(nn.Module):
    """Spatially-Adaptive Normalization (SPADE) conditioned on semantic organ map + species/palette embedding."""

    def __init__(self, norm_channels: int, cond_channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=min(4, norm_channels), num_channels=norm_channels, affine=False)
        self.shared = nn.Sequential(nn.Conv2d(cond_channels, 24, kernel_size=3, padding=1), nn.SiLU())
        self.gamma = nn.Conv2d(24, norm_channels, kernel_size=3, padding=1)
        self.beta = nn.Conv2d(24, norm_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, cond_map: torch.Tensor) -> torch.Tensor:
        c = F.interpolate(cond_map, size=x.shape[-2:], mode="nearest")
        act = self.shared(c)
        return self.norm(x) * (1.0 + self.gamma(act)) + self.beta(act)


class CompactConditionalSPADEGenerator(nn.Module):
    """ChimeraCrucible-inspired Conditional U-Net + SPADE generator mapping 5-organ semantic masks + species + palette -> RGB creature sprite (16x16x3)."""

    def __init__(self, num_organs: int = 5, num_species: int = 6, num_palettes: int = 4) -> None:
        super().__init__()
        self.species_emb = nn.Embedding(num_species, 6)
        self.palette_emb = nn.Embedding(num_palettes, 4)
        cond_ch = num_organs + 6 + 4

        self.enc1 = nn.Conv2d(num_organs, 16, kernel_size=3, padding=1)
        self.enc2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)  # 8x8
        self.spade_bot = SPADEModulation(32, cond_ch)
        self.dec1 = nn.Conv2d(32 + 16, 24, kernel_size=3, padding=1)
        self.spade_top = SPADEModulation(24, cond_ch)
        self.to_rgb = nn.Conv2d(24, 3, kernel_size=3, padding=1)

    def forward(self, organ_mask: torch.Tensor, species_id: torch.Tensor, palette_id: torch.Tensor) -> torch.Tensor:
        # organ_mask: (B, 5, H, W)
        B, _, H, W = organ_mask.shape
        sp = self.species_emb(species_id).view(B, 6, 1, 1).expand(B, 6, H, W)
        pa = self.palette_emb(palette_id).view(B, 4, 1, 1).expand(B, 4, H, W)
        cond = torch.cat([organ_mask, sp, pa], dim=1)

        e1 = F.silu(self.enc1(organ_mask))
        e2 = F.silu(self.enc2(e1))
        b = F.silu(self.spade_bot(e2, cond))
        up = F.interpolate(b, size=(H, W), mode="bilinear", align_corners=False)
        d1 = F.silu(self.dec1(torch.cat([up, e1], dim=1)))
        d1 = F.silu(self.spade_top(d1, cond))
        return torch.sigmoid(self.to_rgb(d1))


class MiniPatchGANDiscriminator(nn.Module):
    def __init__(self, in_ch: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(24, 1, kernel_size=3, padding=1),
        )

    def forward(self, rgb: torch.Tensor, organ_mask: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([rgb, organ_mask], dim=1))


def gram_matrix(feat: torch.Tensor) -> torch.Tensor:
    B, C, H, W = feat.shape
    f = feat.view(B, C, H * W)
    return torch.bmm(f, f.transpose(1, 2)) / float(C * H * W)


class CompactRectifiedFlowWorldModel(nn.Module):
    """Straight-line Rectified Flow ODE generative latent trajectory model:
    Trains v_theta(z_t, t, context) on linear interpolants z_t = (1-t) z_0 + t z_1 to match target velocity (z_1 - z_0).
    """

    def __init__(self, latent_dim: int = 16, cond_dim: int = 6) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.Linear(latent_dim + cond_dim + 1, 48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, latent_dim),
        )

    def velocity(self, z_t: torch.Tensor, t_scalar: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_t, cond, t_scalar], dim=-1))

    def flow_matching_loss(self, z0: torch.Tensor, z1: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t = torch.rand((z0.shape[0], 1), device=z0.device)
        zt = (1.0 - t) * z0 + t * z1
        v_pred = self.velocity(zt, t, cond)
        return F.mse_loss(v_pred, z1 - z0)

    @torch.no_grad()
    def sample_euler(self, z0: torch.Tensor, cond: torch.Tensor, steps: int = 8) -> torch.Tensor:
        z = z0.clone()
        dt = 1.0 / max(1, steps)
        for s in range(steps):
            t_col = torch.full((z.shape[0], 1), s * dt, device=z.device)
            z = z + dt * self.velocity(z, t_col, cond)
        return z


def export_neural_heightfield_obj_and_gltf(
    latent_grid: np.ndarray,
    obj_path: str | Path,
    gltf_path: str | Path,
) -> dict[str, Any]:
    """Export a generated 2D neural height/SDF surface (G x G) to standards-compliant Wavefront .obj AND Khronos glTF 2.0 (.gltf) for Unity/Blender (Section 10.5)."""
    hmap = np.asarray(latent_grid, dtype=np.float32)
    G_r, G_c = hmap.shape
    verts: list[tuple[float, float, float]] = []
    normals: list[tuple[float, float, float]] = []
    for r in range(G_r):
        for c in range(G_c):
            x = (c / max(1, G_c - 1) - 0.5) * 2.0
            z = (r / max(1, G_r - 1) - 0.5) * 2.0
            y = float(hmap[r, c]) * 0.65
            verts.append((x, y, z))
            normals.append((0.0, 1.0, 0.0))

    tris: list[tuple[int, int, int]] = []
    for r in range(G_r - 1):
        for c in range(G_c - 1):
            i0 = r * G_c + c
            i1 = i0 + 1
            i2 = i0 + G_c
            i3 = i2 + 1
            tris.append((i0, i2, i1))
            tris.append((i1, i2, i3))

    # 1. Wavefront .obj
    obj_lines = ["# SONAPSE-SUPERMIX-AION NanoForge 3D Neural Surface Asset (CC0-1.0 / MIT)", "o AionNeuralMorphSurface"]
    for vx, vy, vz in verts:
        obj_lines.append(f"v {vx:.5f} {vy:.5f} {vz:.5f}")
    for f0, f1, f2 in tris:
        obj_lines.append(f"f {f0 + 1} {f1 + 1} {f2 + 1}")
    obj_bytes = ("\n".join(obj_lines) + "\n").encode("utf-8")
    op = Path(obj_path)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_bytes(obj_bytes)

    # 2. Khronos glTF 2.0 single-file embedded binary buffer
    v_arr = np.asarray(verts, dtype="<f4")
    idx_arr = np.asarray(tris, dtype="<u2").ravel()
    v_bytes = v_arr.tobytes()
    i_bytes = idx_arr.tobytes()
    if len(i_bytes) % 4 != 0:
        i_bytes += b"\x00" * (4 - (len(i_bytes) % 4))
    bin_blob = v_bytes + i_bytes
    uri = "data:application/octet-stream;base64," + base64.b64encode(bin_blob).decode("ascii")

    gltf_doc = {
        "asset": {"version": "2.0", "generator": "SONAPSE-SUPERMIX-AION NanoForge"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "AionNeuralMorphSurface"}],
        "meshes": [{"name": "AionSurfaceMesh", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": len(bin_blob), "uri": uri}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(v_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(v_bytes), "byteLength": len(idx_arr) * 2, "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(verts),
                "type": "VEC3",
                "min": [float(v_arr[:, 0].min()), float(v_arr[:, 1].min()), float(v_arr[:, 2].min())],
                "max": [float(v_arr[:, 0].max()), float(v_arr[:, 1].max()), float(v_arr[:, 2].max())],
            },
            {
                "bufferView": 1,
                "componentType": 5123,
                "count": int(idx_arr.size),
                "type": "SCALAR",
            },
        ],
    }
    gltf_bytes = (json.dumps(gltf_doc, indent=2) + "\n").encode("utf-8")
    gp = Path(gltf_path)
    gp.parent.mkdir(parents=True, exist_ok=True)
    gp.write_bytes(gltf_bytes)

    return {
        "vertices": len(verts),
        "triangles": len(tris),
        "obj_bytes": len(obj_bytes),
        "obj_sha256": hashlib.sha256(obj_bytes).hexdigest(),
        "gltf_bytes": len(gltf_bytes),
        "gltf_sha256": hashlib.sha256(gltf_bytes).hexdigest(),
    }
