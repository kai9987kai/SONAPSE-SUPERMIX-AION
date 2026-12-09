"""Archive a WhiteMatter parity recheck without changing the historical E03 result."""
from pathlib import Path
import json
import torch

from aion.nexus.evidence import atomic_write_json, sha256_file
from experiments.e03_whitematter import verify_whitematter_invariants


def main() -> int:
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[1]
    path = root / "evidence/E03_incremental_parity_recheck.json"
    if path.exists():
        raise FileExistsError(path)
    result = verify_whitematter_invariants()
    historical = root / "evidence/E03_whitematter_reference.json"
    atomic_write_json(path, {
        "experiment_id": "E03", "classification": "Internally measured",
        "torch_version": str(torch.__version__), "seed": 1234,
        "historical_receipt_sha256": sha256_file(historical),
        "runtime_source_sha256": sha256_file(root / "src/aion/axon/white_matter_ref.py"),
        "invariants": result,
    })
    print(json.dumps(result, indent=2))
    return int(not result["all_strict_invariants_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
