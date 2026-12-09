"""Statistical tests, calibration metrics, multiple-comparison corrections, and Pareto frontiers."""
from __future__ import annotations

from typing import Any
import numpy as np


def paired_bootstrap_ci(
    a: np.ndarray | list[float],
    b: np.ndarray | list[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 1729,
) -> dict[str, float]:
    """Compute paired difference (a - b) mean and percentile bootstrap CI."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.size == 0:
        raise ValueError("paired_bootstrap_ci requires equal-length non-empty arrays")
    diff = arr_a - arr_b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "mean_a": float(arr_a.mean()),
        "mean_b": float(arr_b.mean()),
        "mean_diff": float(diff.mean()),
        "std_diff": float(diff.std(ddof=1)) if diff.size > 1 else 0.0,
        "ci_low": lo,
        "ci_high": hi,
        "n": int(diff.size),
    }


def paired_permutation_pvalue(
    a: np.ndarray | list[float],
    b: np.ndarray | list[float],
    n_perm: int = 4000,
    seed: int = 1729,
) -> float:
    """Two-sided paired sign-flip permutation p-value on (a - b)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if diff.size == 0:
        raise ValueError("Empty input to paired_permutation_pvalue")
    obs = abs(float(diff.mean()))
    if obs == 0.0:
        return 1.0
    if diff.size <= 12:
        # Exact enumeration of all 2^N sign flips!
        n = diff.size
        signs = (((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1).astype(np.float64)
        means = np.abs((signs * diff[None, :]).mean(axis=1))
        return float(np.mean(means >= obs - 1e-15))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, diff.size))
    perm_means = np.abs((signs * diff[None, :]).mean(axis=1))
    return float((np.sum(perm_means >= obs - 1e-15) + 1) / (n_perm + 1))


def holm_bonferroni(pvalues: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(pvalues)
    if m == 0:
        return []
    order = np.argsort(pvalues)
    adjusted = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvalues[idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted.tolist()


def expected_calibration_error(probs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over confidence predictions in [0, 1]."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    c = np.asarray(correct, dtype=np.float64)
    if p.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= bins[i]) & (p <= bins[i + 1])
        else:
            mask = (p >= bins[i]) & (p < bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / p.size) * abs(float(c[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def brier_score(probs: np.ndarray, targets: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(targets, dtype=np.float64)
    return float(np.mean((p - y) ** 2)) if p.size else 0.0


def pareto_frontier(
    points: list[dict[str, Any]],
    maximize_keys: tuple[str, ...] = ("accuracy",),
    minimize_keys: tuple[str, ...] = ("total_bytes", "latency_us"),
) -> list[dict[str, Any]]:
    """Return non-dominated points (Pareto optimal) across specified objectives."""
    frontier: list[dict[str, Any]] = []
    for i, cand in enumerate(points):
        dominated = False
        for j, other in enumerate(points):
            if i == j:
                continue
            no_worse = all(other[k] >= cand[k] for k in maximize_keys) and all(
                other[k] <= cand[k] for k in minimize_keys
            )
            strictly_better = any(other[k] > cand[k] for k in maximize_keys) or any(
                other[k] < cand[k] for k in minimize_keys
            )
            if no_worse and strictly_better:
                dominated = True
                break
        item = dict(cand)
        item["pareto_optimal"] = not dominated
        if not dominated:
            frontier.append(item)
    return frontier
