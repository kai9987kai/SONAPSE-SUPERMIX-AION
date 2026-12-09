"""Deterministic partially observable environments for E00 reproduction and AION-E01/E02."""
from __future__ import annotations

from collections import deque
import copy
from typing import Any
import numpy as np

ACTIONS = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int32)
N_ACT = 4
TRAIN0, VAL0, TEST0 = 0, 1_000_000, 2_000_000


def bfs_dist(walls: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    d = -np.ones(walls.shape, dtype=np.int32)
    if walls[start]:
        return d
    d[start] = 0
    q: deque[tuple[int, int]] = deque([start])
    while q:
        y, x = q.popleft()
        for dy, dx in ACTIONS:
            ny, nx = int(y + dy), int(x + dx)
            if 0 <= ny < walls.shape[0] and 0 <= nx < walls.shape[1] and not walls[ny, nx] and d[ny, nx] < 0:
                d[ny, nx] = d[y, x] + 1
                q.append((ny, nx))
    return d


def shortest_path_action(walls: np.ndarray, pos: tuple[int, int], goals: set[tuple[int, int]], hazards: set[tuple[int, int]] | None = None) -> int:
    """Deterministic BFS action toward nearest reachable goal avoiding walls and hazards."""
    if not goals:
        return 0
    blocked = walls.copy()
    if hazards:
        for hy, hx in hazards:
            if (hy, hx) != pos and (hy, hx) not in goals:
                blocked[hy, hx] = True
    dists = bfs_dist(blocked, pos)
    reachable_goals = [g for g in goals if dists[g] >= 0]
    if not reachable_goals:
        dists = bfs_dist(walls, pos)
        reachable_goals = [g for g in goals if dists[g] >= 0]
        blocked = walls
    if not reachable_goals:
        return 0
    target = min(reachable_goals, key=lambda g: (int(dists[g]), g[0], g[1]))
    d_from_target = bfs_dist(blocked, target)
    best_a = 0
    best_d = 10**9
    for a in range(4):
        ny, nx = pos[0] + int(ACTIONS[a, 0]), pos[1] + int(ACTIONS[a, 1])
        if 0 <= ny < blocked.shape[0] and 0 <= nx < blocked.shape[1] and not blocked[ny, nx]:
            cand = int(d_from_target[ny, nx])
            if 0 <= cand < best_d:
                best_d = cand
                best_a = a
    return best_a


class PicoGridWorld:
    """Bit-exact reproduction of SONAPSE-PICO GridWorld (55-dim observation) for E00 & E02."""

    def __init__(
        self,
        seed: int,
        size: int = 13,
        n_res: int = 5,
        wall_p: float = 0.18,
        max_steps: int = 60,
        view: int = 2,
        noise: float = 0.0,
        dropout_p: float = 0.0,
        delay_steps: int = 0,
        variable_delay: bool = False,
        burst_p: float = 0.0,
        moving_obstacles: int = 0,
        topology: str = "standard",
    ) -> None:
        self.seed = int(seed)
        self.size = int(size)
        self.n_res = int(n_res)
        self.wall_p = float(wall_p)
        self.max_steps = int(max_steps)
        self.view = int(view)
        self.noise = float(noise)
        self.dropout_p = float(dropout_p)
        self.delay_steps = int(delay_steps)
        self.variable_delay = bool(variable_delay)
        self.burst_p = float(burst_p)
        self.moving_obstacles = int(moving_obstacles)
        self.topology = topology
        self.rng = np.random.default_rng(self.seed)
        self._gen()

    def _gen(self) -> None:
        s = self.size
        while True:
            if self.topology == "standard":
                w = self.rng.random((s, s)) < self.wall_p
                w[0, :] = w[-1, :] = w[:, 0] = w[:, -1] = True
            elif self.topology == "four_rooms":
                w = np.zeros((s, s), dtype=bool)
                w[0, :] = w[-1, :] = w[:, 0] = w[:, -1] = True
                mid = s // 2
                w[mid, :] = True
                w[:, mid] = True
                w[mid, mid // 2] = False
                w[mid, mid + (s - mid) // 2] = False
                w[mid // 2, mid] = False
                w[mid + (s - mid) // 2, mid] = False
                extra = self.rng.random((s, s)) < 0.06
                extra[mid, :] = False
                extra[:, mid] = False
                w |= extra
                w[0, :] = w[-1, :] = w[:, 0] = w[:, -1] = True
            elif self.topology == "corridor":
                w = self.rng.random((s, s)) < (self.wall_p + 0.08)
                w[0, :] = w[-1, :] = w[:, 0] = w[:, -1] = True
                for r in range(1, s - 1, 3):
                    w[r, 1:-1] = False
                w[1:-1, s // 2] = False
            else:
                w = self.rng.random((s, s)) < self.wall_p
                w[0, :] = w[-1, :] = w[:, 0] = w[:, -1] = True

            free = np.argwhere(~w)
            if len(free) < self.n_res + 5:
                continue
            idx = self.rng.choice(len(free), self.n_res + 1, replace=False)
            pos = (int(free[idx[0]][0]), int(free[idx[0]][1]))
            res = {(int(free[i][0]), int(free[i][1])) for i in idx[1:]}
            reach = bfs_dist(w, pos)
            if all(reach[r] >= 0 for r in res):
                break

        self.walls = w
        self.pos = pos
        self.res = res
        self.t = 0
        self.last_a = -1
        self.got = 0.0
        self.collected = 0
        self._burst_remaining = 0
        self.dynamic_blocks: list[tuple[int, int]] = []
        if self.moving_obstacles > 0:
            cands = [
                (int(y), int(x))
                for y, x in np.argwhere(~self.walls)
                if (int(y), int(x)) != self.pos and (int(y), int(x)) not in self.res
            ]
            if cands:
                pick = self.rng.choice(len(cands), min(self.moving_obstacles, len(cands)), replace=False)
                self.dynamic_blocks = [cands[int(i)] for i in pick]
        self._spatial_history: list[np.ndarray] = []

    def _clean_spatial(self) -> np.ndarray:
        v, s = self.view, self.size
        W = 2 * v + 1
        o = np.zeros((2, W, W), dtype=np.float32)
        dyn_set = set(self.dynamic_blocks)
        for i in range(W):
            for j in range(W):
                y, x = self.pos[0] + i - v, self.pos[1] + j - v
                if 0 <= y < s and 0 <= x < s:
                    o[0, i, j] = float(self.walls[y, x] or ((y, x) in dyn_set))
                    o[1, i, j] = float((y, x) in self.res)
                else:
                    o[0, i, j] = 1.0
        return o

    def obs(self) -> np.ndarray:
        clean = self._clean_spatial()
        if (
            not self.variable_delay
            and self.delay_steps == 0
            and self.dropout_p == 0.0
            and self.burst_p == 0.0
        ):
            o = clean
            if self.noise > 0:
                flip = self.rng.random(o.shape) < self.noise
                o = np.where(flip, 1.0 - o, o).astype(np.float32)
        else:
            self._spatial_history.append(clean.copy())
            lag = int(self.rng.integers(0, max(1, self.delay_steps) + 1)) if self.variable_delay else self.delay_steps
            idx = max(0, len(self._spatial_history) - 1 - lag)
            o = self._spatial_history[idx].copy()
            if self.burst_p > 0 and self._burst_remaining == 0 and self.rng.random() < self.burst_p:
                self._burst_remaining = 3
            eff_noise = self.noise
            if self._burst_remaining > 0:
                eff_noise = max(eff_noise, 0.30)
                self._burst_remaining -= 1
            if eff_noise > 0:
                flip = self.rng.random(o.shape) < eff_noise
                o = np.where(flip, 1.0 - o, o).astype(np.float32)
            if self.dropout_p > 0 and self.rng.random() < self.dropout_p:
                o.fill(-1.0)

        la = np.zeros(N_ACT + 1, dtype=np.float32)
        if self.last_a >= 0:
            la[self.last_a] = 1.0
        la[-1] = self.got
        return np.concatenate([o.ravel(), la])

    def step(self, a: int) -> bool:
        a = int(a)
        dy, dx = int(ACTIONS[a, 0]), int(ACTIONS[a, 1])
        ny, nx = self.pos[0] + dy, self.pos[1] + dx
        dyn_set = set(self.dynamic_blocks)
        if not self.walls[ny, nx] and (ny, nx) not in dyn_set:
            self.pos = (ny, nx)
        self.got = 0.0
        if self.pos in self.res:
            self.res.discard(self.pos)
            self.got = 1.0
            self.collected += 1
        if self.dynamic_blocks:
            new_blocks: list[tuple[int, int]] = []
            for by, bx in self.dynamic_blocks:
                dirs = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
                dy_b, dx_b = dirs[int(self.rng.integers(0, len(dirs)))]
                ty, tx = by + dy_b, bx + dx_b
                if (
                    1 <= ty < self.size - 1
                    and 1 <= tx < self.size - 1
                    and not self.walls[ty, tx]
                    and (ty, tx) != self.pos
                    and (ty, tx) not in self.res
                ):
                    new_blocks.append((ty, tx))
                else:
                    new_blocks.append((by, bx))
            self.dynamic_blocks = new_blocks
        self.t += 1
        self.last_a = a
        return self.done

    @property
    def success(self) -> bool:
        return len(self.res) == 0

    @property
    def done(self) -> bool:
        return self.success or self.t >= self.max_steps


class AionAdaptiveWorld:
    """Deterministic, fully cloneable multimodal partially observable environment for AION-E01.

    Observation vector (64 floats):
      [0:50]  5x5 local visual map: ch0=walls, ch1=true resources (clean on clean regime; corrupted by flips/dropout/lag/false-decoy under corruption!)
      [50:55] last_action one-hot (4) + got_reward (1)
      [55:59] 4-direction acoustic/beacon shortest-path hint toward nearest resource
      [59:61] early episode cue signal (visible at t <= 2; zero thereafter -> tests episodic memory!)
      [61]    4-cardinal adjacent hazard warning summary / parity telemetry
      [62]    acoustic sensor confidence telemetry
      [63]    remaining step budget fraction (1 - t/max_steps)

    Design principle (Section 6 & 15):
      - Under `clean`, both conventional map-based planning (B0) and trained neural baselines (B1, B2, B4, B8, AION)
        receive clean observable wall/resource/beacon views and achieve strong task success (~70-96%).
      - Under `mixed_corruption`, visual observations suffer bit flips, 20% frame dropout, 0-2 step lag, and decoy hazard
        aliasing, while the acoustic beacon experiences mid-episode cue-conditioned polarity inversion and random conflicts.
    """

    OBS_DIM = 64
    ACT_DIM = 5

    def __init__(
        self,
        seed: int,
        regime: str = "mixed_corruption",
        size: int = 9,
        n_res: int = 3,
        n_hazards: int = 2,
        max_steps: int = 44,
    ) -> None:
        self.seed = int(seed)
        self.regime = regime
        self.size = int(size)
        self.n_res = int(n_res)
        self.n_hazards = int(n_hazards)
        self.max_steps = int(max_steps)
        self.rng = np.random.default_rng(self.seed)
        self._configure_regime(regime)
        self._build_world()

    def _configure_regime(self, regime: str) -> None:
        presets: dict[str, dict[str, Any]] = {
            "clean": {"noise": 0.0, "dropout": 0.0, "max_lag": 0, "conflict": 0.0, "rule_shift": False, "slip": 0.0, "decoy_alias": False},
            "bit_flip": {"noise": 0.08, "dropout": 0.0, "max_lag": 0, "conflict": 0.0, "rule_shift": False, "slip": 0.0, "decoy_alias": False},
            "dropout_delay": {"noise": 0.03, "dropout": 0.22, "max_lag": 1, "conflict": 0.0, "rule_shift": False, "slip": 0.0, "decoy_alias": False},
            "modality_conflict": {"noise": 0.05, "dropout": 0.12, "max_lag": 1, "conflict": 0.30, "rule_shift": True, "slip": 0.0, "decoy_alias": True},
            "mixed_corruption": {"noise": 0.07, "dropout": 0.22, "max_lag": 2, "conflict": 0.25, "rule_shift": True, "slip": 0.03, "decoy_alias": True},
            "ood_four_rooms": {"noise": 0.06, "dropout": 0.18, "max_lag": 1, "conflict": 0.22, "rule_shift": True, "slip": 0.03, "decoy_alias": True},
        }
        cfg = presets.get(regime, presets["mixed_corruption"])
        self.noise_p = float(cfg["noise"])
        self.dropout_p = float(cfg["dropout"])
        self.max_lag = int(cfg["max_lag"])
        self.conflict_p = float(cfg["conflict"])
        self.rule_shift = bool(cfg["rule_shift"])
        self.slip_p = float(cfg["slip"])
        self.decoy_alias = bool(cfg["decoy_alias"])

    def _build_world(self) -> None:
        s = self.size
        while True:
            if self.regime == "ood_four_rooms":
                w = np.zeros((s, s), dtype=bool)
                w[0, :] = w[-1, :] = w[:, 0] = w[:, -1] = True
                mid = s // 2
                w[mid, :] = True
                w[:, mid] = True
                w[mid, 2] = w[mid, s - 3] = w[2, mid] = w[s - 3, mid] = False
            else:
                w = self.rng.random((s, s)) < 0.15
                w[0, :] = w[-1, :] = w[:, 0] = w[:, -1] = True
            free = np.argwhere(~w)
            needed = self.n_res + self.n_hazards + 3
            if len(free) < needed:
                continue
            idx = self.rng.choice(len(free), needed, replace=False)
            pos = (int(free[idx[0]][0]), int(free[idx[0]][1]))
            res = {(int(free[i][0]), int(free[i][1])) for i in idx[1 : 1 + self.n_res]}
            haz = {(int(free[i][0]), int(free[i][1])) for i in idx[1 + self.n_res : 1 + self.n_res + self.n_hazards]}
            blocked = w.copy()
            for hy, hx in haz:
                blocked[hy, hx] = True
            reach = bfs_dist(blocked, pos)
            if all(reach[r] >= 0 for r in res):
                break

        self.walls = w
        self.pos = pos
        self.res = res
        self.hazards = haz
        self.cue_polarity = 1 if int(self.rng.integers(0, 2)) == 0 else -1
        self.fixed_lag = int(self.rng.integers(0, self.max_lag + 1)) if self.max_lag > 0 else 0
        self.t = 0
        self.last_a = -1
        self.got = 0.0
        self.collected = 0
        self.hazard_hits = 0
        self.total_reward = 0.0
        self._frame_buffer: list[np.ndarray] = []
        self._cached_obs: np.ndarray | None = None

    def clone(self) -> "AionAdaptiveWorld":
        c = object.__new__(AionAdaptiveWorld)
        c.seed = self.seed
        c.regime = self.regime
        c.size = self.size
        c.n_res = self.n_res
        c.n_hazards = self.n_hazards
        c.max_steps = self.max_steps
        c.noise_p = self.noise_p
        c.dropout_p = self.dropout_p
        c.max_lag = self.max_lag
        c.conflict_p = self.conflict_p
        c.rule_shift = self.rule_shift
        c.slip_p = self.slip_p
        c.decoy_alias = self.decoy_alias
        c.walls = self.walls.copy()
        c.pos = self.pos
        c.res = set(self.res)
        c.hazards = set(self.hazards)
        c.cue_polarity = self.cue_polarity
        c.fixed_lag = self.fixed_lag
        c.t = self.t
        c.last_a = self.last_a
        c.got = self.got
        c.collected = self.collected
        c.hazard_hits = self.hazard_hits
        c.total_reward = self.total_reward
        c._frame_buffer = [f.copy() for f in self._frame_buffer]
        c._cached_obs = None if self._cached_obs is None else self._cached_obs.copy()
        c.rng = np.random.default_rng()
        c.rng.bit_generator.state = copy.deepcopy(self.rng.bit_generator.state)
        return c

    def _clean_local_window(self) -> np.ndarray:
        """On clean episodes, hazards appear as walls in ch0 so clean visual navigation avoids them naturally;
        under decoy_alias corruption, hazards masquerade as false resources in ch1 unless actively scanned!
        """
        v, W, s = 2, 5, self.size
        o = np.zeros((2, W, W), dtype=np.float32)
        for i in range(W):
            for j in range(W):
                y, x = self.pos[0] + i - v, self.pos[1] + j - v
                if 0 <= y < s and 0 <= x < s:
                    if self.decoy_alias:
                        o[0, i, j] = float(self.walls[y, x])
                        o[1, i, j] = float(((y, x) in self.res) or ((y, x) in self.hazards))
                    else:
                        o[0, i, j] = float(self.walls[y, x] or ((y, x) in self.hazards))
                        o[1, i, j] = float((y, x) in self.res)
                else:
                    o[0, i, j] = 1.0
        return o

    def _clean_acoustic_beacon(self) -> np.ndarray:
        vec = np.zeros(4, dtype=np.float32)
        if not self.res:
            return vec
        a_opt = shortest_path_action(self.walls, self.pos, self.res, self.hazards)
        vec[a_opt] = 1.0
        # Secondary Manhattan hint
        nearest = min(self.res, key=lambda r: abs(r[0] - self.pos[0]) + abs(r[1] - self.pos[1]))
        dy, dx = nearest[0] - self.pos[0], nearest[1] - self.pos[1]
        if dy < 0:
            vec[0] = max(vec[0], 0.45)
        elif dy > 0:
            vec[1] = max(vec[1], 0.45)
        if dx < 0:
            vec[2] = max(vec[2], 0.45)
        elif dx > 0:
            vec[3] = max(vec[3], 0.45)
        return vec

    def obs(self) -> np.ndarray:
        if self._cached_obs is not None:
            return self._cached_obs.copy()

        clean_vis = self._clean_local_window()
        self._frame_buffer.append(clean_vis.copy())
        idx = max(0, len(self._frame_buffer) - 1 - self.fixed_lag)
        vis = self._frame_buffer[idx].copy()

        vis_corrupt = 0.0
        if self.noise_p > 0:
            flips = self.rng.random(vis.shape) < self.noise_p
            vis_corrupt = float(flips.mean())
            vis = np.where(flips, 1.0 - vis, vis).astype(np.float32)
        if self.dropout_p > 0 and self.rng.random() < self.dropout_p:
            vis.fill(-1.0)
            vis_corrupt = 1.0

        beacon = self._clean_acoustic_beacon()
        if self.rule_shift and self.t >= (self.max_steps // 3) and self.cue_polarity < 0:
            beacon = beacon[[1, 0, 3, 2]]
        ac_conf = 0.94
        if self.conflict_p > 0 and self.rng.random() < self.conflict_p:
            beacon = self.rng.random(4).astype(np.float32)
            ac_conf = 0.20

        # Adjacent hazard warning telemetry (non-zero when a hazard is adjacent, motivating active scan!)
        adj_haz = any((self.pos[0] + int(dy), self.pos[1] + int(dx)) in self.hazards for dy, dx in ACTIONS)
        telem_val = min(1.0, vis_corrupt * 2.5 + (0.45 if (self.decoy_alias and adj_haz) else 0.0))

        la = np.zeros(5, dtype=np.float32)
        if 0 <= self.last_a < 4:
            la[self.last_a] = 1.0
        la[4] = self.got

        cue = np.zeros(2, dtype=np.float32)
        if self.t <= 2:
            cue[0 if self.cue_polarity > 0 else 1] = 1.0

        meta = np.array([
            telem_val,
            ac_conf,
            max(0.0, 1.0 - (self.t / max(1, self.max_steps))),
        ], dtype=np.float32)

        full = np.concatenate([vis.ravel(), la, beacon, cue, meta]).astype(np.float32)
        self._cached_obs = full
        return full.copy()

    def request_active_scan(self) -> np.ndarray:
        """Simulated active sensor intervention (#2): returns clean lag-0 local 5x5 separating resources from hazards."""
        v, W, s = 2, 5, self.size
        scan = np.zeros((3, W, W), dtype=np.float32)
        for i in range(W):
            for j in range(W):
                y, x = self.pos[0] + i - v, self.pos[1] + j - v
                if 0 <= y < s and 0 <= x < s:
                    scan[0, i, j] = float(self.walls[y, x])
                    scan[1, i, j] = float((y, x) in self.res)
                    scan[2, i, j] = float((y, x) in self.hazards)
                else:
                    scan[0, i, j] = 1.0
        return scan

    def query_semantic_rule(self, cue_memory: int) -> dict[str, Any]:
        inverted = bool(self.rule_shift and self.t >= (self.max_steps // 3) and cue_memory < 0)
        return {"beacon_inverted": inverted, "hazard_penalty": -0.75}

    def step(self, action: int) -> float:
        a = int(action)
        self._cached_obs = None
        reward = -0.02
        if a == 4:
            self.got = 0.0
            self.t += 1
            self.last_a = 4
            self.total_reward += reward
            return reward

        eff_a = a
        if self.slip_p > 0 and self.rng.random() < self.slip_p:
            eff_a = int(self.rng.integers(0, 4))

        dy, dx = int(ACTIONS[eff_a, 0]), int(ACTIONS[eff_a, 1])
        ny, nx = self.pos[0] + dy, self.pos[1] + dx
        if not self.walls[ny, nx]:
            self.pos = (ny, nx)

        self.got = 0.0
        if self.pos in self.res:
            self.res.discard(self.pos)
            self.got = 1.0
            self.collected += 1
            reward += 1.0
        elif self.pos in self.hazards:
            self.hazard_hits += 1
            reward -= 0.75

        self.t += 1
        self.last_a = a
        self.total_reward += reward
        return reward

    @property
    def success(self) -> bool:
        return len(self.res) == 0 and self.hazard_hits == 0

    @property
    def partial_success(self) -> bool:
        return len(self.res) == 0

    @property
    def done(self) -> bool:
        return len(self.res) == 0 or self.t >= self.max_steps
