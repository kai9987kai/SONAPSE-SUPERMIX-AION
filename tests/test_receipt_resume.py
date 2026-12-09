import json
from hashlib import sha256

from experiments.continue_aion import audited_receipts
from aion.cli import main


def test_resume_does_not_skip_missing_or_changed_receipts(tmp_path, capsys):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    assert audited_receipts(tmp_path, (6, 7)) == (False, False)
    receipts, records = [], []
    for n in (6, 7):
        eid = f"E{n:02d}"
        f = evidence / f"{eid}_result.json"
        f.write_text(json.dumps({"experiment_id": eid}), encoding="utf-8")
        receipts.append(f)
        records.append({"record_id": eid, "experiment_id": eid, "claim": "test",
                        "classification": "Internally measured", "metrics": {},
                        "artifact_hashes": {"receipt_sha256": sha256(f.read_bytes()).hexdigest()}})
    (evidence / "ledger.json").write_text(json.dumps({"records": records}), encoding="utf-8")
    assert audited_receipts(tmp_path, (6, 7)) == (True, True)
    assert main(["--workspace", str(tmp_path), "verify"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    receipts[1].write_text("{}", encoding="utf-8")
    assert audited_receipts(tmp_path, (6, 7)) == (False, True)
    assert main(["--workspace", str(tmp_path), "verify"]) == 1
    assert json.loads(capsys.readouterr().out)["missing_or_mismatched"] == ["E07"]
