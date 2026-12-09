"""Security, malformed-input, native C99/WASM parity, and CLI integration tests for AION-STREAM-X & Observatory."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from aion.cli import main as aion_main
from aion.streamx.pico_container import (
    DiskBackedPromPack,
    PicoFormatError,
    PicoNumpyAgent,
    export_pico_v1,
    export_pico_v2,
    pack_bitstream_signed,
    parse_pico,
    unpack_bitstream_signed,
    write_prompk01,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("bits", [2, 3, 4, 5])
@pytest.mark.parametrize("n_elems", [1, 7, 13, 33, 64])
def test_odd_dimension_bitstream_exact_roundtrip(bits: int, n_elems: int):
    rng = np.random.default_rng(bits * 100 + n_elems)
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    arr = rng.integers(qmin, qmax + 1, size=n_elems, dtype=np.int8)
    packed = pack_bitstream_signed(arr, bits)
    unpacked = unpack_bitstream_signed(packed, n_elems, bits)
    np.testing.assert_array_equal(arr, unpacked)


def test_pico_v1_pic2_and_prompk01_reject_malformed_and_corrupted_files(tmp_path: Path):
    src = ROOT / "models/upstream_baselines/ascent_core28_5k.pico"
    ag = PicoNumpyAgent(src)

    pic2_p = tmp_path / "valid.pic2"
    export_pico_v2(pic2_p, 55, 28, 4, ag.t, default_weight_bits=3, default_bias_bits=16)
    raw = bytearray(pic2_p.read_bytes())

    # 1. Valid parse succeeds
    _, _ = parse_pico(bytes(raw), verify=True)

    # 2. 1-bit flip inside payload must be rejected cleanly by SHA-256 verification
    flipped = bytearray(raw)
    flipped[len(flipped) // 2] ^= 0x01
    with pytest.raises(PicoFormatError):
        parse_pico(bytes(flipped), verify=True)

    # 3. Truncated files & bad magic rejected
    with pytest.raises(PicoFormatError):
        parse_pico(bytes(raw[:20]), verify=True)
    with pytest.raises(PicoFormatError):
        parse_pico(b"BAD!" + bytes(raw[4:]), verify=True)

    # PROMPK01 LRU bound and tamper rejection
    pk_p = tmp_path / "pack.prompk"
    res = {"r": np.ones((4, 4), dtype=np.float32)}
    exps = {f"e{i}": {"w": np.full((8, 8), float(i), dtype=np.float32)} for i in range(4)}
    write_prompk01(pk_p, res, exps)
    pack = DiskBackedPromPack(pk_p, max_cached_experts=2)
    for i in range(4):
        assert np.allclose(pack.get_expert(f"e{i}")["w"], float(i), atol=1e-2)
    assert len(pack._lru) == 2
    assert pack.evictions == 2
    pack.close()

    # Corrupt PROMPK01 footer byte -> must raise PicoFormatError
    bad_pk = tmp_path / "bad.prompk"
    b = bytearray(pk_p.read_bytes())
    b[80] ^= 0xFF
    bad_pk.write_bytes(bytes(b))
    with pytest.raises(PicoFormatError):
        DiskBackedPromPack(bad_pk)


def test_c99_and_wasm_reject_corrupted_models_and_match_actions(tmp_path: Path):
    exe = ROOT / "runtimes/windows/aion_pico_cli.exe"
    wasm = ROOT / "runtimes/wasm/aion_pico.wasm"
    node = shutil.which("node")
    if not exe.exists():
        pytest.skip("C99 Windows binary not built")

    model = ROOT / "models/upstream_baselines/ascent_core28_5k.pico"
    r_ok = subprocess.run([str(exe), "selftest", str(model)], capture_output=True, text=True, check=False)
    assert r_ok.returncode == 0 and "SELFTEST_OK" in r_ok.stdout

    # Truncated file passed to native C99 runtime must exit non-zero cleanly
    trunc = tmp_path / "trunc.pico"
    trunc.write_bytes(model.read_bytes()[:64])
    r_bad = subprocess.run([str(exe), "selftest", str(trunc)], capture_output=True, text=True, check=False)
    assert r_bad.returncode != 0

    if node and wasm.exists():
        from experiments.e12_e13_streamx import _write_trace_bin
        ag = PicoNumpyAgent(model)
        tr = tmp_path / "tr.bin"
        n_st = _write_trace_bin(tr, ag, 55, 4, n_episodes=2, steps_per_ep=10)
        w_out = subprocess.check_output([node, str(ROOT / "runtimes/wasm/verify_wasm.cjs"), str(wasm), str(model), str(tr)], text=True)
        w_json = json.loads(w_out)
        assert w_json["action_matches"] == n_st


def test_cli_doctor_and_sources_audit_pass(capsys):
    assert aion_main(["--workspace", str(ROOT), "doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] is True and doc["evidence_receipts"]["ok"] is True

    assert aion_main(["--workspace", str(ROOT), "sources", "audit"]) == 0
    aud = json.loads(capsys.readouterr().out)
    assert aud["ok"] is True and aud["model_sub5kb_pico_absent"] is True

    assert aion_main(["--workspace", str(ROOT), "serve", "--self-test"]) == 0
    srv = json.loads(capsys.readouterr().out)
    assert srv["self_test_passed"] is True
    assert srv["counterfactual_branch_isolation"] is True
