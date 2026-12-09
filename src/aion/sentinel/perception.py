"""AION-SENTINEL: Historical EgoConsensus v1/v2, Compact Toroidal c548, Particle Filter, and Multi-Hypothesis EgoConsensus v3."""
from __future__ import annotations

import copy
from typing import Any
import numpy as np

from aion.datasets.envs import ACTIONS


class EgoConsensusV1:
    """Historical EgoConsensus v1 (reproduces clean parity, +59pp 5% noise lift, and NR-PROM-001 -20pp 1-step lag failure)."""

    def __init__(self, map_dim: int = 64) -> None:
        self.map_dim = int(map_dim)
        self.reset(1)

    def reset(self, batch: int = 1) -> None:
        self.B = int(batch)
        c = self.map_dim // 2
        self.pos = np.full((self.B, 2), c, dtype=np.int32)
        self.wall_sum = np.zeros((self.B, self.map_dim, self.map_dim), dtype=np.float32)
        self.wall_cnt = np.zeros((self.B, self.map_dim, self.map_dim), dtype=np.float32)
        self.res_sum = np.zeros((self.B, self.map_dim, self.map_dim), dtype=np.float32)
        self.res_cnt = np.zeros((self.B, self.map_dim, self.map_dim), dtype=np.float32)
        self.visited = np.zeros((self.B, self.map_dim, self.map_dim), dtype=bool)
        self.noisy = np.zeros(self.B, dtype=bool)

    def memory_bytes(self) -> dict[str, int]:
        map_b = int(self.wall_sum.nbytes + self.wall_cnt.nbytes + self.res_sum.nbytes + self.res_cnt.nbytes + self.visited.nbytes)
        state_b = int(self.pos.nbytes + self.noisy.nbytes)
        return {"map_bytes": map_b, "state_bytes": state_b, "metadata_bytes": 32, "working_bytes": 220}

    def filter(self, obs_batch: np.ndarray) -> np.ndarray:
        x = np.asarray(obs_batch, dtype=np.float32).copy()
        single = x.ndim == 1
        if single:
            x = x[None, :]
        v, W, M = 2, 5, self.map_dim
        for b in range(x.shape[0]):
            o = np.maximum(0.0, x[b, :50].reshape(2, W, W))
            la = x[b, 50:55]
            last_a = int(np.argmax(la[:4])) if np.any(la[:4] > 0.5) else -1
            py, px = int(self.pos[b, 0]), int(self.pos[b, 1])
            ny, nx = py, px
            if last_a >= 0:
                cy = (py + int(ACTIONS[last_a, 0])) % M
                cx = (px + int(ACTIONS[last_a, 1])) % M
                wc = self.wall_cnt[b, cy, cx]
                if not (wc > 0 and (self.wall_sum[b, cy, cx] / wc >= 0.5)):
                    ny, nx = cy, cx
            self.pos[b] = (ny, nx)
            self.visited[b, ny, nx] = True
            if o[0, 2, 2] > 0.5 or o[1, 2, 2] > 0.5:
                self.noisy[b] = True
            if not self.noisy[b]:
                for i in range(W):
                    for j in range(W):
                        gy, gx = (ny + i - v) % M, (nx + j - v) % M
                        if self.wall_cnt[b, gy, gx] >= 1.0:
                            pw = 1.0 if (self.wall_sum[b, gy, gx] / self.wall_cnt[b, gy, gx] >= 0.5) else 0.0
                            if abs(o[0, i, j] - pw) > 0.5:
                                self.noisy[b] = True
                        if not self.visited[b, gy, gx] and self.res_cnt[b, gy, gx] >= 1.0:
                            pr = 1.0 if (self.res_sum[b, gy, gx] / self.res_cnt[b, gy, gx] >= 0.5) else 0.0
                            if abs(o[1, i, j] - pr) > 0.5:
                                self.noisy[b] = True
            for i in range(W):
                for j in range(W):
                    gy, gx = (ny + i - v) % M, (nx + j - v) % M
                    if i == 2 and j == 2:
                        self.wall_sum[b, gy, gx] = 0.0
                        self.wall_cnt[b, gy, gx] = 100.0
                        self.res_sum[b, gy, gx] = 0.0
                        self.res_cnt[b, gy, gx] = 100.0
                    else:
                        self.wall_sum[b, gy, gx] += o[0, i, j]
                        self.wall_cnt[b, gy, gx] += 1.0
                        if self.visited[b, gy, gx]:
                            self.res_sum[b, gy, gx] = 0.0
                            self.res_cnt[b, gy, gx] = 100.0
                        else:
                            self.res_sum[b, gy, gx] += o[1, i, j]
                            self.res_cnt[b, gy, gx] += 1.0
            if self.noisy[b]:
                out = np.zeros((2, W, W), dtype=np.float32)
                for i in range(W):
                    for j in range(W):
                        if i == 2 and j == 2:
                            continue
                        gy, gx = (ny + i - v) % M, (nx + j - v) % M
                        wc = self.wall_cnt[b, gy, gx]
                        if wc > 0:
                            out[0, i, j] = 1.0 if (self.wall_sum[b, gy, gx] / wc >= 0.5) else 0.0
                        if not self.visited[b, gy, gx] and out[0, i, j] < 0.5:
                            rc, rs = self.res_cnt[b, gy, gx], self.res_sum[b, gy, gx]
                            if rc > 0:
                                out[1, i, j] = 1.0 if (rs >= 1.5 and (rs / rc) >= 0.35) else 0.0
                x[b, :50] = out.ravel()
        return x[0] if single else x


class EgoConsensusV2:
    """Exact Argon EgoConsensus v2 (adds -1 dropout reconstruction & 1-step lag latch, still permanently latched)."""

    def __init__(self, map_dim: int = 128) -> None:
        self.map_dim = int(map_dim)
        self.reset(1)

    def reset(self, batch: int = 1) -> None:
        self.B = int(batch)
        c = self.map_dim // 2
        self.pos = np.full((self.B, 2), c, dtype=np.int32)
        self.wall_sum = np.zeros((self.B, self.map_dim, self.map_dim), dtype=np.float32)
        self.wall_cnt = np.zeros((self.B, self.map_dim, self.map_dim), dtype=np.float32)
        self.res_sum = np.zeros((self.B, self.map_dim, self.map_dim), dtype=np.float32)
        self.res_cnt = np.zeros((self.B, self.map_dim, self.map_dim), dtype=np.float32)
        self.visited = np.zeros((self.B, self.map_dim, self.map_dim), dtype=bool)
        self.noisy = np.zeros(self.B, dtype=bool)
        self.lagged = np.zeros(self.B, dtype=bool)

    def memory_bytes(self) -> dict[str, int]:
        map_b = int(self.wall_sum.nbytes + self.wall_cnt.nbytes + self.res_sum.nbytes + self.res_cnt.nbytes + self.visited.nbytes)
        state_b = int(self.pos.nbytes + self.noisy.nbytes + self.lagged.nbytes)
        return {"map_bytes": map_b, "state_bytes": state_b, "metadata_bytes": 40, "working_bytes": 240}

    def _count_mismatch(self, b: int, o: np.ndarray, cy: int, cx: int) -> tuple[int, int]:
        v, W, M = 2, 5, self.map_dim
        mm, kn = 0, 0
        if o[0, 2, 2] > 0.5 or (self.visited[b, cy, cx] and o[1, 2, 2] > 0.5):
            mm += 2
        for i in range(W):
            for j in range(W):
                gy, gx = (cy + i - v) % M, (cx + j - v) % M
                if self.wall_cnt[b, gy, gx] >= 1.0:
                    kn += 1
                    pw = 1.0 if (self.wall_sum[b, gy, gx] / self.wall_cnt[b, gy, gx] >= 0.5) else 0.0
                    if abs(o[0, i, j] - pw) > 0.5:
                        mm += 1
                if not self.visited[b, gy, gx] and self.res_cnt[b, gy, gx] >= 1.0:
                    pr = 1.0 if (self.res_sum[b, gy, gx] / self.res_cnt[b, gy, gx] >= 0.5) else 0.0
                    if abs(o[1, i, j] - pr) > 0.5:
                        mm += 1
        return mm, kn

    def _render(self, b: int, cy: int, cx: int, fallback: np.ndarray | None = None) -> np.ndarray:
        v, W, M = 2, 5, self.map_dim
        out = np.zeros((2, W, W), dtype=np.float32)
        for i in range(W):
            for j in range(W):
                if i == 2 and j == 2:
                    continue
                gy, gx = (cy + i - v) % M, (cx + j - v) % M
                wc, ws = self.wall_cnt[b, gy, gx], self.wall_sum[b, gy, gx]
                if wc > 0:
                    out[0, i, j] = 1.0 if (ws / wc >= 0.5) else 0.0
                elif fallback is not None:
                    out[0, i, j] = max(0.0, fallback[0, i, j])
                if not self.visited[b, gy, gx] and out[0, i, j] < 0.5:
                    rc, rs = self.res_cnt[b, gy, gx], self.res_sum[b, gy, gx]
                    if self.noisy[b]:
                        out[1, i, j] = 1.0 if (rs >= 1.5 and (rs / rc) >= 0.35) else 0.0
                    elif rc > 0:
                        out[1, i, j] = 1.0 if (rs / rc >= 0.5) else 0.0
                    elif fallback is not None:
                        out[1, i, j] = max(0.0, fallback[1, i, j])
        return out

    def filter(self, obs_batch: np.ndarray) -> np.ndarray:
        x = np.asarray(obs_batch, dtype=np.float32).copy()
        single = x.ndim == 1
        if single:
            x = x[None, :]
        v, W, M = 2, 5, self.map_dim
        for b in range(x.shape[0]):
            o = x[b, :50].reshape(2, W, W)
            la = x[b, 50:55]
            last_a = int(np.argmax(la[:4])) if np.any(la[:4] > 0.5) else -1
            py, px = int(self.pos[b, 0]), int(self.pos[b, 1])
            ny, nx = py, px
            if last_a >= 0:
                cy, cx = (py + int(ACTIONS[last_a, 0])) % M, (px + int(ACTIONS[last_a, 1])) % M
                wc = self.wall_cnt[b, cy, cx]
                if not (wc > 0 and (self.wall_sum[b, cy, cx] / wc >= 0.5)):
                    ny, nx = cy, cx
            if bool(np.any(o < -0.5)):
                self.pos[b] = (ny, nx)
                self.visited[b, ny, nx] = True
                x[b, :50] = self._render(b, ny, nx).ravel()
                continue
            if (ny != py or nx != px) and not self.noisy[b]:
                m0, _ = self._count_mismatch(b, o, ny, nx)
                m1, k1 = self._count_mismatch(b, o, py, px)
                if k1 >= 4 and m1 == 0 and m0 >= 2:
                    self.lagged[b] = True
            if self.lagged[b]:
                self.pos[b] = (ny, nx)
                self.visited[b, py, px] = True
                self.visited[b, ny, nx] = True
                for i in range(W):
                    for j in range(W):
                        gy, gx = (py + i - v) % M, (px + j - v) % M
                        if i == 2 and j == 2:
                            self.wall_sum[b, gy, gx] = 0.0
                            self.wall_cnt[b, gy, gx] = 100.0
                        else:
                            self.wall_sum[b, gy, gx] += o[0, i, j]
                            self.wall_cnt[b, gy, gx] += 1.0
                            if self.visited[b, gy, gx]:
                                self.res_sum[b, gy, gx] = 0.0
                                self.res_cnt[b, gy, gx] = 100.0
                            else:
                                self.res_sum[b, gy, gx] += o[1, i, j]
                                self.res_cnt[b, gy, gx] += 1.0
                x[b, :50] = self._render(b, ny, nx, fallback=o).ravel()
                continue

            self.pos[b] = (ny, nx)
            self.visited[b, ny, nx] = True
            if o[0, 2, 2] > 0.5 or o[1, 2, 2] > 0.5:
                self.noisy[b] = True
            if not self.noisy[b]:
                mm, _ = self._count_mismatch(b, o, ny, nx)
                if mm > 0:
                    self.noisy[b] = True
            for i in range(W):
                for j in range(W):
                    gy, gx = (ny + i - v) % M, (nx + j - v) % M
                    if i == 2 and j == 2:
                        self.wall_sum[b, gy, gx] = 0.0
                        self.wall_cnt[b, gy, gx] = 100.0
                        self.res_sum[b, gy, gx] = 0.0
                        self.res_cnt[b, gy, gx] = 100.0
                    else:
                        self.wall_sum[b, gy, gx] += o[0, i, j]
                        self.wall_cnt[b, gy, gx] += 1.0
                        if self.visited[b, gy, gx]:
                            self.res_sum[b, gy, gx] = 0.0
                            self.res_cnt[b, gy, gx] = 100.0
                        else:
                            self.res_sum[b, gy, gx] += o[1, i, j]
                            self.res_cnt[b, gy, gx] += 1.0
            if self.noisy[b]:
                x[b, :50] = self._render(b, ny, nx).ravel()
        return x[0] if single else x


class CompactToroidalFilterC548:
    """ASCENT-style 548-byte compact toroidal saturating-counter sensory consensus filter.
    Exact byte layout per single agent:
      wall_packed: 16x16 uint8 (high nibble=count 0..15, low nibble=ones 0..15) -> 256 B
      res_packed:  16x16 uint8 (bit7=visited, bits4..6=count 0..7, bits0..3=ones 0..7) -> 256 B
      ego_state:   36 B (pos_y, pos_x, noisy_flag, step_count, mismatch_ema, reserved)
      Total filter state = 548 B (note: code/runtime reported separately per Section 19!).
    """

    def __init__(self, torus_dim: int = 16) -> None:
        self.M = int(torus_dim)
        self.reset()

    def reset(self) -> None:
        self.wall_packed = np.zeros((self.M, self.M), dtype=np.uint8)
        self.res_packed = np.zeros((self.M, self.M), dtype=np.uint8)
        self.pos_y = self.M // 2
        self.pos_x = self.M // 2
        self.noisy = False
        self.steps = 0

    def memory_bytes(self) -> dict[str, int]:
        return {
            "map_bytes": int(self.wall_packed.nbytes + self.res_packed.nbytes),
            "state_bytes": 36,
            "metadata_bytes": 0,
            "working_bytes": 200,
        }

    def _wall_prob(self, y: int, x: int) -> tuple[int, float]:
        v = int(self.wall_packed[y % self.M, x % self.M])
        cnt = (v >> 4) & 0x0F
        ones = v & 0x0F
        return cnt, (ones / cnt) if cnt > 0 else 0.0

    def _add_wall(self, y: int, x: int, bit: int, force_empty: bool = False) -> None:
        yy, xx = y % self.M, x % self.M
        if force_empty:
            self.wall_packed[yy, xx] = np.uint8(0xF0)
            return
        v = int(self.wall_packed[yy, xx])
        cnt = (v >> 4) & 0x0F
        ones = v & 0x0F
        if cnt < 15:
            cnt += 1
            ones += int(bit > 0)
        else:
            ones = max(0, min(15, ((ones * 7) // 8) + int(bit > 0)))
        self.wall_packed[yy, xx] = np.uint8((cnt << 4) | ones)

    def _res_info(self, y: int, x: int) -> tuple[bool, int, int]:
        v = int(self.res_packed[y % self.M, x % self.M])
        vis = bool(v & 0x80)
        cnt = (v >> 4) & 0x07
        ones = v & 0x0F
        return vis, cnt, ones

    def _add_res(self, y: int, x: int, bit: int, mark_visited: bool = False) -> None:
        yy, xx = y % self.M, x % self.M
        if mark_visited:
            self.res_packed[yy, xx] = np.uint8(0x80)
            return
        vis, cnt, ones = self._res_info(yy, xx)
        if vis:
            return
        if cnt < 7:
            cnt += 1
            ones = min(15, ones + int(bit > 0))
        self.res_packed[yy, xx] = np.uint8((cnt << 4) | (ones & 0x0F))

    def filter(self, obs_1d: np.ndarray) -> np.ndarray:
        x = np.asarray(obs_1d, dtype=np.float32).copy()
        o = x[:50].reshape(2, 5, 5)
        la = x[50:55]
        last_a = int(np.argmax(la[:4])) if np.any(la[:4] > 0.5) else -1
        if last_a >= 0:
            cy = (self.pos_y + int(ACTIONS[last_a, 0])) % self.M
            cx = (self.pos_x + int(ACTIONS[last_a, 1])) % self.M
            cnt, wp = self._wall_prob(cy, cx)
            if not (cnt > 0 and wp >= 0.5):
                self.pos_y, self.pos_x = cy, cx

        if bool(np.any(o < -0.5)):
            self._add_res(self.pos_y, self.pos_x, 0, mark_visited=True)
            self.noisy = True
        else:
            if o[0, 2, 2] > 0.5 or o[1, 2, 2] > 0.5:
                self.noisy = True
            self._add_res(self.pos_y, self.pos_x, 0, mark_visited=True)
            for i in range(5):
                for j in range(5):
                    gy, gx = (self.pos_y + i - 2) % self.M, (self.pos_x + j - 2) % self.M
                    if i == 2 and j == 2:
                        self._add_wall(gy, gx, 0, force_empty=True)
                    else:
                        cnt, wp = self._wall_prob(gy, gx)
                        if cnt >= 1 and abs(o[0, i, j] - (1.0 if wp >= 0.5 else 0.0)) > 0.5:
                            self.noisy = True
                        self._add_wall(gy, gx, int(o[0, i, j] > 0.5))
                        self._add_res(gy, gx, int(o[1, i, j] > 0.5))

        if self.noisy:
            out = np.zeros((2, 5, 5), dtype=np.float32)
            for i in range(5):
                for j in range(5):
                    if i == 2 and j == 2:
                        continue
                    gy, gx = (self.pos_y + i - 2) % self.M, (self.pos_x + j - 2) % self.M
                    cnt, wp = self._wall_prob(gy, gx)
                    if cnt > 0:
                        out[0, i, j] = 1.0 if wp >= 0.5 else 0.0
                    vis, rcnt, rones = self._res_info(gy, gx)
                    if not vis and out[0, i, j] < 0.5 and rcnt > 0:
                        out[1, i, j] = 1.0 if (rones >= 2 or (rcnt == 1 and rones == 1 and not bool(np.any(o < -0.5)))) else 0.0
            x[:50] = out.ravel()
        self.steps += 1
        return x


class EgoConsensusV3Sentinel:
    """AION-SENTINEL (EgoConsensus v3): Bayesian Multi-Hypothesis Temporal Perception.

    Maintains an explicit posterior P(h_t | o_{1:t}) over 7 joint sensory hypotheses:
      H0: (lag=0, clean)
      H1: (lag=0, bit_flip_noise)
      H2: (lag=0, burst_corruption)
      H3: (lag=1, clean_or_noisy)
      H4: (lag=2, clean_or_noisy)
      H5: (lag=0, frame_dropout)
      H6: (action_slip_or_dynamic_obstacle)

    Key improvements over EgoConsensus v1/v2:
      1. Reversible state detection: non-zero transition probability back to H0 (clean, lag=0),
         allowing full recovery after temporary burst noise or intermittent lag!
      2. Exponential map confidence decay (gamma=0.965) so moving obstacles and non-stationary changes update cleanly.
      3. Multi-lag pose ring buffer (lags 0, 1, 2) registering delayed observations at the MAP historical coordinate
         and projecting belief forward to the current post-move coordinate.
      4. Zero clean degradation: when MAP hypothesis is H0 with zero local invariant violations, passes raw observation untouched.
    """

    NUM_HYPOTHESES = 7
    HYPOTHESIS_NAMES = (
        "clean_lag0",
        "noisy_lag0",
        "burst_lag0",
        "delayed_lag1",
        "delayed_lag2",
        "frame_dropout",
        "slip_or_dynamic",
    )

    def __init__(self, map_dim: int = 32, decay: float = 0.975) -> None:
        self.M = int(map_dim)
        self.decay = float(decay)
        # Markov transition matrix T[j -> k] = P(h_t = k | h_{t-1} = j) supporting reversible recovery to H0!
        T = np.full((7, 7), 0.015, dtype=np.float64)
        np.fill_diagonal(T, 0.84)
        T[1, 0] = 0.08  # noisy -> clean recovery
        T[2, 0] = 0.14  # burst -> clean recovery
        T[2, 1] = 0.08
        T[5, 0] = 0.20  # dropout -> clean recovery
        T[6, 0] = 0.18  # slip -> clean recovery
        T /= T.sum(axis=1, keepdims=True)
        self.transition = T
        self.reset()

    def reset(self) -> None:
        c = self.M // 2
        self.pos_y = c
        self.pos_x = c
        self.pose_history: list[tuple[int, int]] = [(c, c)] * 4  # [t-3, t-2, t-1, t]
        self.wall_ev = np.zeros((self.M, self.M), dtype=np.float32)
        self.wall_wt = np.zeros((self.M, self.M), dtype=np.float32)
        self.res_ev = np.zeros((self.M, self.M), dtype=np.float32)
        self.res_wt = np.zeros((self.M, self.M), dtype=np.float32)
        self.haz_ev = np.zeros((self.M, self.M), dtype=np.float32)
        self.visited = np.zeros((self.M, self.M), dtype=bool)
        self.posterior = np.array([0.91, 0.02, 0.01, 0.02, 0.01, 0.02, 0.01], dtype=np.float64)
        self.clean_streak = 0
        self.steps = 0

    def clone(self) -> "EgoConsensusV3Sentinel":
        return copy.deepcopy(self)

    def memory_bytes(self) -> dict[str, int]:
        map_b = int(
            self.wall_ev.nbytes + self.wall_wt.nbytes + self.res_ev.nbytes + self.res_wt.nbytes + self.haz_ev.nbytes + self.visited.nbytes
        )
        state_b = int(self.posterior.nbytes + 4 * 8 + 24)
        meta_b = int(self.transition.nbytes)
        return {"map_bytes": map_b, "state_bytes": state_b, "metadata_bytes": meta_b, "working_bytes": 320}

    def _mismatch_stats(self, o: np.ndarray, cy: int, cx: int) -> tuple[int, int]:
        v, W, M = 2, 5, self.M
        mm, kn = 0, 0
        if o[0, 2, 2] > 0.5 or o[1, 2, 2] > 0.5:
            mm += 2
            kn += 1
        for i in range(W):
            for j in range(W):
                if i == 2 and j == 2:
                    continue
                gy, gx = (cy + i - v) % M, (cx + j - v) % M
                wt = self.wall_wt[gy, gx]
                if wt >= 0.8:
                    kn += 1
                    pw = 1.0 if (self.wall_ev[gy, gx] / wt >= 0.5) else 0.0
                    if abs(o[0, i, j] - pw) > 0.5:
                        mm += 1
                if not self.visited[gy, gx] and self.res_wt[gy, gx] >= 0.8:
                    pr = 1.0 if (self.res_ev[gy, gx] / self.res_wt[gy, gx] >= 0.5) else 0.0
                    if abs(o[1, i, j] - pr) > 0.5:
                        mm += 1
        return mm, kn

    def integrate_active_scan(self, scan_3x5x5: np.ndarray) -> None:
        """Fuse high-confidence active sensor scan separating resources from hazards."""
        v, W, M = 2, 5, self.M
        for i in range(W):
            for j in range(W):
                gy, gx = (self.pos_y + i - v) % M, (self.pos_x + j - v) % M
                self.wall_ev[gy, gx] = 12.0 * float(scan_3x5x5[0, i, j])
                self.wall_wt[gy, gx] = 12.0
                if float(scan_3x5x5[2, i, j]) > 0.5:
                    self.haz_ev[gy, gx] = 10.0
                    self.res_ev[gy, gx] = 0.0
                    self.res_wt[gy, gx] = 12.0
                elif not self.visited[gy, gx]:
                    self.res_ev[gy, gx] = 12.0 * float(scan_3x5x5[1, i, j])
                    self.res_wt[gy, gx] = 12.0

    def _render_window(self, cy: int, cx: int, fallback: np.ndarray | None = None, conservative_res: bool = False) -> np.ndarray:
        v, W, M = 2, 5, self.M
        out = np.zeros((2, W, W), dtype=np.float32)
        for i in range(W):
            for j in range(W):
                if i == 2 and j == 2:
                    continue
                gy, gx = (cy + i - v) % M, (cx + j - v) % M
                wt = self.wall_wt[gy, gx]
                if wt > 0.25:
                    out[0, i, j] = 1.0 if (self.wall_ev[gy, gx] / wt >= 0.5) else 0.0
                elif fallback is not None:
                    out[0, i, j] = max(0.0, fallback[0, i, j])

                if self.visited[gy, gx] or out[0, i, j] > 0.5 or self.haz_ev[gy, gx] >= 1.0:
                    out[1, i, j] = 0.0
                else:
                    rwt, rev = self.res_wt[gy, gx], self.res_ev[gy, gx]
                    if conservative_res:
                        out[1, i, j] = 1.0 if (rev >= 1.35 and (rev / max(rwt, 1e-6)) >= 0.36) else 0.0
                    elif rwt > 0.25:
                        out[1, i, j] = 1.0 if (rev / rwt >= 0.5) else 0.0
                    elif fallback is not None:
                        out[1, i, j] = max(0.0, fallback[1, i, j])
        return out

    def filter(self, obs_1d: np.ndarray, evaluate_multi_lag: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
        x = np.asarray(obs_1d, dtype=np.float32).copy()
        o = x[:50].reshape(2, 5, 5)
        la = x[50:55]
        last_a = int(np.argmax(la[:4])) if np.any(la[:4] > 0.5) else -1
        M = self.M

        prev_y, prev_x = self.pos_y, self.pos_x
        ny, nx = prev_y, prev_x
        if last_a >= 0:
            cy, cx = (prev_y + int(ACTIONS[last_a, 0])) % M, (prev_x + int(ACTIONS[last_a, 1])) % M
            wt = self.wall_wt[cy, cx]
            if not (wt >= 0.8 and (self.wall_ev[cy, cx] / wt >= 0.5)):
                ny, nx = cy, cx

        self.pose_history.append((ny, nx))
        if len(self.pose_history) > 4:
            self.pose_history.pop(0)
        self.pos_y, self.pos_x = ny, nx

        # Gentle decay for dynamic/non-stationary obstacle adaptation
        self.wall_ev *= self.decay
        self.wall_wt *= self.decay
        self.res_ev *= self.decay
        self.res_wt *= self.decay

        is_dropout = bool(np.any(o < -0.5))
        prior = self.posterior @ self.transition

        if is_dropout:
            lik = np.array([1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 0.99, 1e-4], dtype=np.float64)
            m0 = m1 = m2 = 25
            k0 = k1 = k2 = 0
        else:
            p_lag0 = self.pose_history[-1]
            p_lag1 = self.pose_history[-2]
            p_lag2 = self.pose_history[-3]
            m0, k0 = self._mismatch_stats(o, p_lag0[0], p_lag0[1])
            if evaluate_multi_lag:
                m1, k1 = self._mismatch_stats(o, p_lag1[0], p_lag1[1])
                m2, k2 = self._mismatch_stats(o, p_lag2[0], p_lag2[1])
            else:
                m1, k1, m2, k2 = m0 + 2, 0, m0 + 3, 0

            n_chk = max(4, k0 + 2)
            # Binomial-style observation likelihoods P(o_t | h_t)
            lik_clean = (0.995 ** (n_chk - m0)) * (0.002 ** m0)
            lik_noisy = (0.91 ** max(0, n_chk - m0)) * (0.09 ** m0)
            lik_burst = (0.68 ** max(0, n_chk - m0)) * (0.32 ** m0)
            moved1 = p_lag0 != p_lag1
            moved2 = p_lag0 != p_lag2
            lik_lag1 = ((0.96 ** max(0, max(4, k1) - m1)) * (0.04 ** m1)) if (moved1 and k1 >= 3 and m1 < m0) else 1e-4
            lik_lag2 = ((0.95 ** max(0, max(4, k2) - m2)) * (0.05 ** m2)) if (moved2 and k2 >= 3 and m2 < min(m0, m1)) else 5e-5
            lik_slip = ((0.93 ** max(0, max(4, k1) - m1)) * (0.07 ** m1) * 0.5) if (moved1 and la[4] == 0.0 and m0 >= 2 and m1 == 0) else 2e-4
            lik = np.array([lik_clean, lik_noisy, lik_burst, lik_lag1, lik_lag2, 1e-6, lik_slip], dtype=np.float64)

        post = prior * lik
        s = float(post.sum())
        self.posterior = (post / s) if s > 0 else np.array([1.0, 0, 0, 0, 0, 0, 0], dtype=np.float64)

        if not is_dropout and m0 == 0:
            self.clean_streak += 1
            # Reversible state recovery: sustained zero-violation streak restores clean unlatched mode!
            if self.clean_streak >= 6 and self.posterior[3] < 0.35 and self.posterior[4] < 0.35:
                self.posterior = np.array([0.92, 0.03, 0.01, 0.01, 0.01, 0.01, 0.01], dtype=np.float64)
        else:
            self.clean_streak = 0

        map_idx = int(np.argmax(self.posterior))
        self.visited[ny, nx] = True

        if is_dropout:
            x[:50] = self._render_window(ny, nx, conservative_res=True).ravel()
        else:
            # Determine registration coordinate based on MAP lag hypothesis
            if map_idx == 3:
                reg_y, reg_x = self.pose_history[-2]
                obs_weight = 0.9
            elif map_idx == 4:
                reg_y, reg_x = self.pose_history[-3]
                obs_weight = 0.85
            elif map_idx == 2:
                reg_y, reg_x = ny, nx
                obs_weight = 0.25  # down-weight burst-corrupted frame!
            else:
                reg_y, reg_x = ny, nx
                obs_weight = 1.0

            self.visited[reg_y, reg_x] = True
            for i in range(5):
                for j in range(5):
                    gy, gx = (reg_y + i - 2) % M, (reg_x + j - 2) % M
                    if i == 2 and j == 2:
                        self.wall_ev[gy, gx] = 0.0
                        self.wall_wt[gy, gx] = 50.0
                        self.res_ev[gy, gx] = 0.0
                        self.res_wt[gy, gx] = 50.0
                    else:
                        self.wall_ev[gy, gx] += obs_weight * float(o[0, i, j])
                        self.wall_wt[gy, gx] += obs_weight
                        if self.visited[gy, gx]:
                            self.res_ev[gy, gx] = 0.0
                            self.res_wt[gy, gx] = 50.0
                        else:
                            self.res_ev[gy, gx] += obs_weight * float(o[1, i, j])
                            self.res_wt[gy, gx] += obs_weight

            # Preserve exact clean-path behaviour when MAP is clean_lag0 and m0 == 0!
            if not (map_idx == 0 and m0 == 0):
                # For lag=1/2, shift fallback observation into current ego frame so newly visible border cells align!
                fb = None
                if map_idx in (3, 4):
                    dy_shift = ny - reg_y
                    dx_shift = nx - reg_x
                    shifted = np.zeros((2, 5, 5), dtype=np.float32)
                    for si in range(5):
                        for sj in range(5):
                            oi, oj = si + dy_shift, sj + dx_shift
                            if 0 <= oi < 5 and 0 <= oj < 5:
                                shifted[:, si, sj] = np.maximum(0.0, o[:, oi, oj])
                    fb = shifted
                x[:50] = self._render_window(ny, nx, fallback=fb, conservative_res=(map_idx in (1, 2))).ravel()

        self.steps += 1
        diag = {
            "map_hypothesis": self.HYPOTHESIS_NAMES[map_idx],
            "p_clean": float(self.posterior[0]),
            "reliability": float(self.posterior[0] + 0.5 * self.posterior[3] + 0.4 * self.posterior[4]),
            "entropy": float(-np.sum(self.posterior * np.log(np.clip(self.posterior, 1e-12, 1.0)))),
            "mismatches_lag0": int(m0),
            "clean_streak": int(self.clean_streak),
        }
        return x, diag


class ParticlePerceptionFilter:
    """Particle-filter sensory baseline (B6) tracking K ego-pose & lag particles."""

    def __init__(self, n_particles: int = 16, map_dim: int = 32) -> None:
        self.K = int(n_particles)
        self.M = int(map_dim)
        self.rng = np.random.default_rng(9001)
        self.reset()

    def reset(self) -> None:
        c = self.M // 2
        self.particles = np.tile(np.array([[c, c, 0]], dtype=np.int32), (self.K, 1))  # (y, x, lag)
        for k in range(self.K):
            self.particles[k, 2] = k % 3
        self.weights = np.full(self.K, 1.0 / self.K, dtype=np.float64)
        self.prev_poses = self.particles[:, :2].copy()
        self.wall_votes = np.zeros((self.M, self.M), dtype=np.float32)
        self.wall_seen = np.zeros((self.M, self.M), dtype=np.float32)
        self.res_votes = np.zeros((self.M, self.M), dtype=np.float32)
        self.res_seen = np.zeros((self.M, self.M), dtype=np.float32)
        self.visited = np.zeros((self.M, self.M), dtype=bool)

    def memory_bytes(self) -> dict[str, int]:
        return {
            "map_bytes": int(self.wall_votes.nbytes + self.wall_seen.nbytes + self.res_votes.nbytes + self.res_seen.nbytes + self.visited.nbytes),
            "state_bytes": int(self.particles.nbytes + self.weights.nbytes + self.prev_poses.nbytes),
            "metadata_bytes": 32,
            "working_bytes": 256,
        }

    def filter(self, obs_1d: np.ndarray) -> np.ndarray:
        x = np.asarray(obs_1d, dtype=np.float32).copy()
        o = x[:50].reshape(2, 5, 5)
        la = x[50:55]
        last_a = int(np.argmax(la[:4])) if np.any(la[:4] > 0.5) else -1
        self.prev_poses = self.particles[:, :2].copy()
        if last_a >= 0:
            dy, dx = int(ACTIONS[last_a, 0]), int(ACTIONS[last_a, 1])
            for k in range(self.K):
                cy = (int(self.particles[k, 0]) + dy) % self.M
                cx = (int(self.particles[k, 1]) + dx) % self.M
                if not (self.wall_seen[cy, cx] >= 1.0 and self.wall_votes[cy, cx] / self.wall_seen[cy, cx] >= 0.5):
                    self.particles[k, 0], self.particles[k, 1] = cy, cx

        best_k = int(np.argmax(self.weights))
        by, bx = int(self.particles[best_k, 0]), int(self.particles[best_k, 1])
        self.visited[by, bx] = True

        if not bool(np.any(o < -0.5)):
            for k in range(self.K):
                lag = int(self.particles[k, 2])
                py = int(self.prev_poses[k, 0]) if lag >= 1 else int(self.particles[k, 0])
                px = int(self.prev_poses[k, 1]) if lag >= 1 else int(self.particles[k, 1])
                mm = 0
                for i in range(5):
                    for j in range(5):
                        gy, gx = (py + i - 2) % self.M, (px + j - 2) % self.M
                        if self.wall_seen[gy, gx] >= 1.0:
                            pw = 1.0 if (self.wall_votes[gy, gx] / self.wall_seen[gy, gx] >= 0.5) else 0.0
                            if abs(o[0, i, j] - pw) > 0.5:
                                mm += 1
                self.weights[k] *= 0.72 ** mm
            s = float(self.weights.sum())
            self.weights = (self.weights / s) if s > 1e-12 else np.full(self.K, 1.0 / self.K)
            best_k = int(np.argmax(self.weights))
            lag = int(self.particles[best_k, 2])
            ry = int(self.prev_poses[best_k, 0]) if lag >= 1 else by
            rx = int(self.prev_poses[best_k, 1]) if lag >= 1 else bx
            for i in range(5):
                for j in range(5):
                    gy, gx = (ry + i - 2) % self.M, (rx + j - 2) % self.M
                    self.wall_votes[gy, gx] += 0.0 if (i == 2 and j == 2) else float(o[0, i, j])
                    self.wall_seen[gy, gx] += 1.0
                    if not self.visited[gy, gx] and not (i == 2 and j == 2):
                        self.res_votes[gy, gx] += float(o[1, i, j])
                        self.res_seen[gy, gx] += 1.0

        out = np.zeros((2, 5, 5), dtype=np.float32)
        for i in range(5):
            for j in range(5):
                if i == 2 and j == 2:
                    continue
                gy, gx = (by + i - 2) % self.M, (bx + j - 2) % self.M
                if self.wall_seen[gy, gx] > 0:
                    out[0, i, j] = 1.0 if (self.wall_votes[gy, gx] / self.wall_seen[gy, gx] >= 0.5) else 0.0
                if not self.visited[gy, gx] and out[0, i, j] < 0.5 and self.res_seen[gy, gx] > 0:
                    out[1, i, j] = 1.0 if (self.res_votes[gy, gx] / self.res_seen[gy, gx] >= 0.4) else 0.0
        x[:50] = out.ravel()
        return x
