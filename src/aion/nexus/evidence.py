"""Evidence classification, receipt validation, and anti-fabrication guards (Section 19)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any
import uuid

EVIDENCE_CLASSES = frozenset({
    "Independently reproduced",
    "Internally measured",
    "Externally reported",
    "Theoretically derived",
    "Illustrative simulation",
    "Experimental hypothesis",
    "Inconclusive",
    "Contradictory",
    "Failed",
    "Unsupported",
})

# Never permitted inside empirical benchmark tables unless explicitly segregated as negative/failed/reproduced:
NON_EMPIRICAL_CLASSES = frozenset({
    "Illustrative simulation",
    "Experimental hypothesis",
    "Unsupported",
    "Theoretically derived",
    "Externally reported",
})

EMPIRICAL_TABLE_ALLOWED = frozenset({
    "Independently reproduced",
    "Internally measured",
    "Inconclusive",
    "Contradictory",
    "Failed",
})


class EvidenceError(ValueError):
    """Raised when an unverified or illustrative claim attempts to enter an empirical table."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize_public_paths(obj: Any) -> Any:
    """Strip machine-private user paths or tokens from public JSON receipts (Section 21)."""
    if isinstance(obj, str):
        for prefix in (os.environ.get("USERPROFILE", ""), str(Path.home())):
            if prefix and prefix in obj:
                obj = obj.replace(prefix, "<LOCAL_USER_ROOT>")
            norm_p = prefix.replace("\\", "/") if prefix else ""
            if norm_p and norm_p in obj:
                obj = obj.replace(norm_p, "<LOCAL_USER_ROOT>")
        return obj
    if isinstance(obj, dict):
        return {k: sanitize_public_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_public_paths(v) for v in obj]
    return obj


def atomic_write_json(path: str | Path, payload: Any) -> str:
    """Atomically write JSON receipt and return its SHA-256 digest."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    clean_payload = sanitize_public_paths(payload)
    encoded = (json.dumps(clean_payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex[:10]}.tmp")
    tmp.write_bytes(encoded)
    tmp.replace(target)
    return sha256_bytes(encoded)


@dataclass
class EvidenceRecord:
    record_id: str
    experiment_id: str
    claim: str
    classification: str
    metrics: dict[str, Any]
    seeds: list[int] = field(default_factory=list)
    artifact_hashes: dict[str, str] = field(default_factory=dict)
    notes: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def validate(self) -> None:
        if self.classification not in EVIDENCE_CLASSES:
            raise EvidenceError(f"Unknown evidence classification: {self.classification!r}")
        if not self.record_id or not self.experiment_id:
            raise EvidenceError("EvidenceRecord requires non-empty record_id and experiment_id")
        # Guard against importing hardcoded Carbon-Argon 4-model figures
        if "ai-experiment-collection" in self.notes.lower() and self.classification in EMPIRICAL_TABLE_ALLOWED:
            if self.metrics.get("predetermined_source"):
                raise EvidenceError("Hardcoded ai-experiment-collection figures prohibited in empirical evidence")


class EvidenceLedger:
    """Central verified receipt store enforcing empirical table gates."""

    def __init__(self, ledger_path: str | Path) -> None:
        self.ledger_path = Path(ledger_path)
        self.records: dict[str, EvidenceRecord] = {}
        if self.ledger_path.exists():
            raw = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            for item in raw.get("records", []):
                rec = EvidenceRecord(**item)
                rec.validate()
                self.records[rec.record_id] = rec

    def add(self, record: EvidenceRecord, save: bool = True) -> None:
        record.validate()
        self.records[record.record_id] = record
        if save:
            self.save()

    def empirical_records(self, experiment_id: str | None = None) -> list[EvidenceRecord]:
        """Return strictly empirical records, rejecting illustrative/theoretical simulations."""
        out: list[EvidenceRecord] = []
        for rec in self.records.values():
            rec.validate()
            if rec.classification in NON_EMPIRICAL_CLASSES:
                continue
            if rec.classification not in EMPIRICAL_TABLE_ALLOWED:
                raise EvidenceError(f"Record {rec.record_id} has non-empirical class {rec.classification}")
            if experiment_id is None or rec.experiment_id == experiment_id:
                out.append(rec)
        return sorted(out, key=lambda r: r.record_id)

    def assert_empirical_table_rows(self, rows: list[dict[str, Any]]) -> None:
        """Raise EvidenceError if any table row carries a non-empirical classification."""
        for idx, row in enumerate(rows):
            cls = row.get("classification")
            if cls not in EMPIRICAL_TABLE_ALLOWED:
                raise EvidenceError(
                    f"Row {idx} ({row.get('name', 'unnamed')}) blocked from empirical table: classification={cls!r}"
                )

    def save(self) -> str:
        payload = {
            "schema": "aion.nexus.evidence_ledger.v1",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "count": len(self.records),
            "records": [asdict(self.records[k]) for k in sorted(self.records)],
        }
        return atomic_write_json(self.ledger_path, payload)
