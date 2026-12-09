from collections import Counter

from experiments.e20_grounded_cutoff import CASES_PER_SEED, cases


def test_cutoff_fixture_is_paired_balanced_and_changes_inputs_not_labels():
    batch = list(cases(23101))
    assert batch == list(cases(23101))
    assert len(batch) == CASES_PER_SEED
    counts = Counter(regime for *_, regime in batch)
    assert set(counts.values()) == {CASES_PER_SEED // 4}
    for bank, ocr, _, _, flag, regime in batch:
        edits = sum(a != b for a, b in zip(bank, ocr, strict=True))
        assert edits == (regime != "clean")
        assert flag == (regime in {"missing", "flagged_misread"})
