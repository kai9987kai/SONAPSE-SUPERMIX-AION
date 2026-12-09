"""AION-NEXUS: Reproducibility, evidence classification, statistical verification, and resource accounting."""
from .evidence import (
    EVIDENCE_CLASSES,
    NON_EMPIRICAL_CLASSES,
    EvidenceError,
    EvidenceLedger,
    EvidenceRecord,
    sha256_file,
    sha256_bytes,
    atomic_write_json,
)
from .stats import (
    paired_bootstrap_ci,
    paired_permutation_pvalue,
    holm_bonferroni,
    expected_calibration_error,
    brier_score,
    pareto_frontier,
)
from .resources import (
    MemoryBreakdown,
    LatencyStats,
    ResourceAccountant,
    get_process_memory_bytes,
)

__all__ = [
    "EVIDENCE_CLASSES",
    "NON_EMPIRICAL_CLASSES",
    "EvidenceError",
    "EvidenceLedger",
    "EvidenceRecord",
    "sha256_file",
    "sha256_bytes",
    "atomic_write_json",
    "paired_bootstrap_ci",
    "paired_permutation_pvalue",
    "holm_bonferroni",
    "expected_calibration_error",
    "brier_score",
    "pareto_frontier",
    "MemoryBreakdown",
    "LatencyStats",
    "ResourceAccountant",
    "get_process_memory_bytes",
]
