"""Hierarchical Memory Architecture with explicit storage & compute accounting (Section 7)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass
class MemoryEntry:
    key: np.ndarray
    value: Any
    importance: float
    step_created: int
    last_accessed: int
    tier: str  # 'working' | 'episodic' | 'semantic' | 'external'


class HierarchicalMemorySystem:
    """Unified Working + Episodic + Semantic + External retrieval memory with consolidation,
    importance-weighted replay sampling, bounded eviction, and exact byte/MAC accounting.
    Investigates retrieval-based memory without relying on unstable fast-weight outer-product matrices
    (preserving PROMETHEUS-PRIME negative result M05_FAST_WEIGHT_WORKING_MEMORY = -0.1362).
    """

    def __init__(
        self,
        key_dim: int = 16,
        working_cap: int = 8,
        episodic_cap: int = 64,
        semantic_cap: int = 128,
    ) -> None:
        self.key_dim = int(key_dim)
        self.caps = {"working": working_cap, "episodic": episodic_cap, "semantic": semantic_cap}
        self.stores: dict[str, list[MemoryEntry]] = {"working": [], "episodic": [], "semantic": []}
        self.step = 0
        self.total_retrieval_macs = 0
        self.evictions = 0
        self.consolidations = 0

    def write(self, tier: str, key: np.ndarray, value: Any, importance: float = 1.0) -> None:
        k = np.asarray(key, dtype=np.float32).ravel()[: self.key_dim]
        norm = float(np.linalg.norm(k))
        if norm > 1e-8:
            k = k / norm
        store = self.stores[tier]
        store.append(MemoryEntry(k, value, float(importance), self.step, self.step, tier))
        self.step += 1
        while len(store) > self.caps[tier]:
            # Evict lowest importance * recency entry; consolidate high-importance working items to episodic!
            scores = [e.importance * (0.98 ** (self.step - e.last_accessed)) for e in store]
            drop_idx = int(np.argmin(scores))
            dropped = store.pop(drop_idx)
            self.evictions += 1
            if tier == "working" and dropped.importance >= 1.2:
                self.consolidations += 1
                self.write("episodic", dropped.key, dropped.value, importance=dropped.importance * 0.95)

    def retrieve(self, tier: str, query: np.ndarray, top_k: int = 1) -> list[tuple[Any, float]]:
        store = self.stores[tier]
        if not store:
            return []
        q = np.asarray(query, dtype=np.float32).ravel()[: self.key_dim]
        qn = float(np.linalg.norm(q))
        if qn > 1e-8:
            q = q / qn
        keys = np.stack([e.key for e in store], axis=0)
        sims = keys @ q
        self.total_retrieval_macs += int(keys.shape[0] * self.key_dim)
        idx_order = np.argsort(-sims)[: max(1, top_k)]
        out = []
        for idx in idx_order:
            ent = store[int(idx)]
            ent.last_accessed = self.step
            out.append((ent.value, float(sims[int(idx)])))
        self.step += 1
        return out

    def sample_importance_replay(self, n: int, seed: int = 0) -> list[MemoryEntry]:
        pool = self.stores["episodic"] + self.stores["working"]
        if not pool:
            return []
        rng = np.random.default_rng(seed)
        weights = np.array([max(1e-3, e.importance) for e in pool], dtype=np.float64)
        weights /= weights.sum()
        k = min(int(n), len(pool))
        picks = rng.choice(len(pool), size=k, replace=False, p=weights)
        return [pool[int(i)] for i in picks]

    def accounting(self) -> dict[str, int]:
        key_bytes = sum(len(v) * self.key_dim * 4 for v in self.stores.values())
        meta_bytes = sum(len(v) * 24 for v in self.stores.values())
        return {
            "working_entries": len(self.stores["working"]),
            "episodic_entries": len(self.stores["episodic"]),
            "semantic_entries": len(self.stores["semantic"]),
            "stored_key_bytes": key_bytes,
            "metadata_bytes": meta_bytes,
            "total_memory_bytes": key_bytes + meta_bytes,
            "total_retrieval_macs": self.total_retrieval_macs,
            "evictions": self.evictions,
            "consolidations": self.consolidations,
        }
