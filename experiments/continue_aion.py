"""Run remaining AION stages locally; skip only complete, hash-verified receipts."""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import traceback

STAGES = {
    "e06-e07": ("e06_e07_rhizome", "run_e06_and_e07", (6, 7)),
    "e08": ("e08_to_e11_e15_e16", "run_e08_biological_topology", (8,)),
    "e09-e15": ("e08_to_e11_e15_e16", "run_e09_and_e15_structural_and_morphogenesis", (9, 15)),
    "e10-e11-e16": ("e08_to_e11_e15_e16", "run_e10_e11_e16_and_axiom", (10, 11, 16)),
    "e12-e13": ("e12_e13_streamx", "run_e12_and_e13", (12, 13)),
    "e14": ("e14_e17_e18_e19", "run_e14_generative_intelligence", (14,)),
    "e17-e19": ("e14_e17_e18_e19", "run_e17_e18_e19_flagship_transfer_and_verification", (17, 18, 19)),
}


def audited_receipts(root: Path, ids: tuple[int, ...]) -> tuple[bool, bool]:
    """Return (complete, any existing result). Fail closed on partial/corrupt data."""
    path = root / "evidence" / "ledger.json"
    ledger = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    results = []
    existing = False
    for n in ids:
        eid = f"E{n:02d}"
        files = list(path.parent.glob(f"{eid}_*.json"))
        records = [r for r in ledger.get("records", []) if r.get("experiment_id") == eid]
        existing |= bool(files or records)
        digests = {r.get("artifact_hashes", {}).get("receipt_sha256") for r in records}
        results.append(len(files) == 1 and sha256(files[0].read_bytes()).hexdigest() in digests)
    return all(results), existing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, action="append")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.threads <= 8:
        parser.error("--threads must be between 1 and 8")
    root = Path(__file__).resolve().parents[1]
    import torch
    torch.set_num_threads(args.threads)
    failed = []
    for name in args.stage or STAGES:
        module, fn, ids = STAGES[name]
        complete, existing = audited_receipts(root, ids)
        if complete:
            print(f"{name}: skipped (verified receipts)", flush=True)
            continue
        if existing:
            print(f"{name}: blocked (partial or hash-mismatched prior results; preserve and investigate)", flush=True)
            failed.append(name)
            continue
        if name == "e17-e19" and not all(audited_receipts(root, s[2])[0] for key, s in STAGES.items() if key != name):
            print(f"{name}: blocked (earlier continuation receipts not verified)", flush=True)
            failed.append(name)
            continue
        print(f"{name}: started", flush=True)
        try:
            getattr(import_module(f"experiments.{module}"), fn)(root)
            if not audited_receipts(root, ids)[0]:
                raise RuntimeError("stage returned without a complete set of hash-verified receipts")
            print(f"{name}: verified", flush=True)
        except Exception:
            traceback.print_exc()
            failed.append(name)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
