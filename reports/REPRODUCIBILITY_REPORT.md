# Reproducibility & Environment Verification Report

## 1. Preregistered Protocol (`research/preregistration.json`)
- Seed partitions fixed prior to data generation: `TRAIN0 = 0`, `VAL0 = 1,000,000`, `TEST0 = 2,000,000`.
- Confirmatory targets registered prior to opening locked test episodes: `{"robust_task_success_gain_pp": 10.0, "max_clean_degradation_pp": 1.0, "compute_savings_at_matched_perf_pct": 30.0, "pilot_min_seeds": 5, "confirmatory_min_seeds": 10, "principal_final_unseen_episodes": 4096, "c99_wasm_python_logit_tol": 1e-05, "c99_wasm_python_greedy_action_parity": 1.0}`

## 2. Historical Reproduction & Parity Rechecks (`E00`, `E03_incremental_parity_recheck`, `E21`)
- `SONAPSE-PICO-1` (`129,896` B, `sha256: 96d2bff1aaeb945320215af62a3177dcd7e0a8044672be3bb8895ea24dfc12a5`): reproduced `166/200` (`83.0%`) clean, `20/200 -> 138/200` (`10.0% -> 69.0%`) paired 5% noise, `17/200 -> 147/200` (`8.5% -> 73.5%`) official 5% noise, and `28/100 -> 8/100` (`v1`) vs `69/100` (`v2`) 1-step delay.
- `E03_incremental_parity_recheck.json`: `all_strict_invariants_passed = True`, incremental decode diff `0.0` (`no_dummy` and `with_dummy`).
- `E21_quantization_scale_floor.json`: `np.errstate(all="raise")` scale-floor rebuilds (`exports/family_scale_floor/`) verified `64/64` same-input actions and `0.0` logit diff on `AION-SEED` and `AION-NANO`.
- `E19` Manifest Note: `evidence/E19_external_replication.json` is a locally generated SHA-256 artifact inventory on Windows ARM64 (`21` verified artifacts); unaffiliated external replication remains pending.

## 3. Cross-Runtime Bit-Parity (`E13`)
| Model | Steps | C99 S1 FP32 Parity | C99 S4 Win32 MMAP Parity | Max |Δlogit| (C99) | WASM S6 Parity | Max |Δlogit| (WASM) |
| --- | ---: | --- | --- | --- | --- | --- |
| PIC2_v2_Core28_INT3 | 150 | 150/150 | 150/150 | 2.86e-06 | 150/150 | 2.86e-06 |
| PICO_v1_ASCENT_Core28 | 150 | 150/150 | 150/150 | 5.01e-06 | 150/150 | 5.01e-06 |
| PICO_v1_Connectome_Mixed | 150 | 150/150 | 150/150 | 3.60e-07 | 150/150 | 3.60e-07 |
| PICO_v1_Teacher_241k | 150 | 150/150 | 150/150 | 7.63e-06 | 150/150 | 7.63e-06 |


## 4. Two-Laptop Offline Shard Determinism (`SONAPSE-Twin-Lab` Integration)
`distributed/twin_lab.py` pins campaign SHA-256 specifications, uses atomic temporary-file renames and expiring job leases, and merges `surface` (ARM64) and `chicken` (x64) seed shards deterministically.
