"""Frozen spatial policy on executable toy ledger reconciliation, not preset success rates."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from random import Random

import torch

from aion.core.metacontroller import InterventionValueNetwork
from aion.nexus.evidence import atomic_write_json, sha256_file

SEEDS = (23101, 23113, 23119, 23131, 23143)
CASES_PER_SEED = 128


def cases(seed: int):
    rng = Random(seed)
    for i in range(CASES_PER_SEED):
        count = (5, 9, 17, 25)[i % 4]
        cutoff = 18
        bank = [(rng.randint(1, 35), rng.randint(40, 980)) for _ in range(count)]
        actual = sum(amount for day, amount in bank if day <= cutoff)
        # Balance the sign of the margin without leaking it to the selector.
        limit = actual + rng.choice((-1, 1)) * rng.choice((30, 70, 130, 320))
        regime = ("clean", "missing", "flagged_misread", "silent_misread")[(i // 4) % 4]
        ocr = list(bank)
        j = rng.randrange(count)
        day, amount = ocr[j]
        if regime == "missing":
            ocr[j] = (day, 0)
        elif regime in ("flagged_misread", "silent_misread"):
            ocr[j] = (day, max(1, amount + rng.choice((-230, 230))))
        yield bank, ocr, cutoff, limit, regime in ("missing", "flagged_misread"), regime


def session(net: InterventionValueNetwork, seed: int) -> dict:
    rows = []
    for bank, ocr, cutoff, limit, flag, regime in cases(seed):
        read = sum(amount for day, amount in ocr if day <= cutoff)
        missing = any(amount == 0 for _, amount in ocr)
        margin = min(1.0, abs(read - limit) / 500.0)
        # Selector gets OCR-only diagnostics. The bank is the paid-for second source.
        feat = [float(missing), float(flag), 0.0, 0.0, 0.0, 1.0 - float(flag), float(flag),
                1.0 - margin, margin, 0.0, 0.0, 1.0, 0.0, margin, 0.0, 1.0, 1.0, 0.0]
        with torch.inference_mode():
            utility, risk, _ = net(torch.tensor([feat], dtype=torch.float32))
            fetch = bool((utility[0, 10] - 0.12 * risk[0, 10]).item() > 0.0)
        # Offline evaluator executes both counterfactuals after the choice. Nothing
        # from the bank (including correctness) is fed to the frozen network.
        reconciled = sum(amount for day, amount in bank if day <= cutoff)
        rows.append((read == reconciled, (read <= limit) == (reconciled <= limit), fetch, flag, margin, len(bank), regime))
    rng = Random(seed + 100000)
    random_fetch = set(rng.sample(range(len(rows)), sum(row[2] for row in rows)))
    rated = {}
    for name in ("ocr_only", "always_reconcile", "random_matched_fetches", "visible_flag_or_near_boundary", "frozen_aion"):
        totals = Counter()
        for i, (amount_ok, verdict_ok, fetch, flag, margin, line_count, _) in enumerate(rows):
            selected = {"ocr_only": False, "always_reconcile": True, "random_matched_fetches": i in random_fetch,
                        "visible_flag_or_near_boundary": flag or margin <= 0.15, "frozen_aion": fetch}[name]
            totals.update({"exact_amount_correct": int(selected or amount_ok),
                           "cutoff_verdict_correct": int(selected or verdict_ok),
                           "secondary_fetches": int(selected),
                           "secondary_rows_examined": line_count if selected else 0,
                           "selector_dense_macs": net.macs_per_forward if name == "frozen_aion" else 0})
        rated[name] = dict(totals)
    return rated


def run(workspace: Path) -> dict:
    checkpoint = workspace / "checkpoints/aion_core_e01_pilot.pt"
    net = InterventionValueNetwork().eval()
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["value_net_state_dict"])
    per_seed = {str(s): session(net, s) for s in SEEDS}
    names = next(iter(per_seed.values()))
    aggregate = {m: {k: sum(r[m][k] for r in per_seed.values()) for k in names[m]} for m in names}
    return {"experiment_id": "E20", "classification": "Internally measured",
            "scope": "Exploratory synthetic integer-ledger task. No real customer records, no estimated end-to-end MACs, no general transfer claim.",
            "checkpoint_sha256": sha256_file(checkpoint), "seeds": list(SEEDS), "cases_per_seed": CASES_PER_SEED,
            "cases": len(SEEDS) * CASES_PER_SEED, "metrics": aggregate, "by_seed": per_seed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    torch.set_num_threads(2)
    r = run(Path(__file__).resolve().parents[1])
    print(atomic_write_json(args.output, r))
    print(r["metrics"])
