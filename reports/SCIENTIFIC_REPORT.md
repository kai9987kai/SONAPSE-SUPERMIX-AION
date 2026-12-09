# Scientific Report — SONAPSE-SUPERMIX-AION

**Principal Investigator:** Kai William Piper (`GentleSnipe` / `kai9987kai`)  
**Programme:** Adaptive Intelligence through Online Neural Reorganisation (`SONAPSE-SUPERMIX-AION`)  
**Verified Empirical Ledger Records:** `23`

## 1. Central Research Question & Methodology
We investigate whether a CPU-first adaptive neural architecture (`AION`) that learns counterfactual intervention utility $V(i, s) = \mathbb{E}[\Delta U(i, s)] - \lambda_t \Delta T - \lambda_m \Delta M - \lambda_e \Delta E - \lambda_r \Delta R$ across 16 computational mechanisms—spanning perception, shared cross-layer/specialist KV communication (`AXON`), contextual copying (`RHIZOME`), multimodal fusion (`CONFLUENCE`), exact algorithmic reasoning (`AXIOM`), dynamic precision (`STREAM-X`), and reversible structural grafts (`BIOGENESIS`)—achieves a superior robustness–accuracy–memory–latency Pareto trade-off compared with matched conventional baselines (`B0`–`B8`). All metacontroller MACs, latency, and parameter bytes are included in AION's budget, and zero oracle access is permitted at deployment.

## 2. Principal Experimental Results (`E01` Profile: `pilot`, Seeds: `[7, 19, 31, 43, 59]`)
| System | Evidence Class | Mixed Corruption | Clean | OOD 4-Rooms | Mean MACs/Ep | P50 Step (µs) |
| --- | --- | --- | --- | --- | --- | --- |
| B0_ExactSoftwareBFS | Internally measured | 12.89% ± 0.00% | 76.56% | 17.97% | 77533 | 894.7 |
| B1_GRU | Internally measured | 61.64% ± 0.70% | 99.53% | 60.31% | 435517 | 447.5 |
| B2_Transformer | Internally measured | 57.97% ± 1.76% | 97.81% | 53.44% | 3272034 | 4017.1 |
| B3_StaticEnsemble | Internally measured | 93.83% ± 0.33% | 99.06% | 93.75% | 1550070 | 13359.1 |
| B4_LearnedMoE | Internally measured | 61.72% ± 3.40% | 99.53% | 57.66% | 283025 | 881.6 |
| B5_HandAdaptive | Internally measured | 61.72% ± 2.69% | 99.53% | 58.91% | 454520 | 1292.8 |
| B6_ParticleFilter | Internally measured | 63.28% ± 1.91% | 99.53% | 60.00% | 327622 | 1864.5 |
| B7_WhiteMatterNoMeta | Internally measured | 63.36% ± 1.90% | 99.69% | 60.47% | 444124 | 2301.6 |
| B8_ASCENT_c548 | Internally measured | 9.77% ± 0.00% | 94.53% | 7.81% | 235737 | 560.5 |
| AION_ZeroExtraCompute | Internally measured | 62.34% ± 3.06% | 99.53% | 57.81% | 314548 | 983.5 |
| AION_LinUCB | Internally measured | 61.41% ± 9.38% | 79.06% | 54.53% | 483866 | 1578.5 |
| AION_CostRL | Internally measured | 61.88% ± 3.06% | 99.38% | 57.03% | 368061 | 1463.1 |
| AION_LearnedValue | Internally measured | 65.78% ± 5.58% | 99.22% | 61.72% | 478610 | 1990.2 |

- **Pareto-Optimal Frontier Systems:** `['B0_ExactSoftwareBFS', 'B3_StaticEnsemble', 'B4_LearnedMoE', 'B6_ParticleFilter', 'B7_WhiteMatterNoMeta', 'AION_ZeroExtraCompute', 'AION_LearnedValue']`
- **Compute vs Always-On Static Ensemble (`B3`):** `AION_LearnedValue` used `69.12%` fewer MACs than `B3_StaticEnsemble` while trailing `B3_StaticEnsemble` in mixed-corruption success (`-28.05 pp`), so matched-performance compute savings against `B3` are **not** established; `AION_LearnedValue` outperformed single-path neural/adaptive controls `B1_GRU`, `B2_Transformer`, `B4_LearnedMoE`, `B5_HandAdaptive`, `B6_ParticleFilter`, and `B7_WhiteMatterNoMeta` on the Pareto frontier.

## 3. Summary of Key Subsystem Findings (`E00`–`E21`)
- **`E00` Historical Reproduction:** Verified `SONAPSE-PICO-1` contains `241412` actual tensor parameters (correcting external `219,092` misreports), reproduced `166/200` (`83.0%`) clean navigation, `NR-PROM-001` `-20.0 pp` 1-step delay failure on EgoConsensus v1 (`28.0% -> 8.0%`), and `NR-PROM-003` matrix-scaled INT4 degradation on `ASCENT Core28` (`-23.0 pp`).
- **`E02` Multi-Hypothesis Perception (`AION-SENTINEL v3`):** Preserved `0.0 pp` clean degradation (`83.0%`) while improving paired corrupted navigation over EgoConsensus v2 by `+4.09 pp` and achieving `86.0%` reversible burst-noise unlatching versus `0.0%` for permanently latched v1/v2.
- **`E03`–`E04` Miniature WhiteMatter & AXON Channels:** Verified `0.0` future-token leakage across exact autoregressive, cyclic, and Jacobi schedules. While the initial historical `E03` receipt failed cached-decode parity (`all_strict_invariants_passed = False`, max diff `1.1444091796875e-05`), `E03_incremental_parity_recheck.json` after matching the single-token router projection achieved `all_strict_invariants_passed = True` (`0.0` prefill/decode diff; `1.53e-5` residual cyclic/Jacobi numerical diff; parity check only, not a speed claim).
- **`E05` Multimodal Confluence:** Closed-form Orthogonal Procrustes lifted zero-shot frozen-readout transfer (`Audio -> Image`) from `18.0%` to `51.0%`, while analytically confirming `0.0` change (`max |Δ| = 6.35e-10`) on unconstrained newly trained linear readouts.
- **`E06`–`E07` Metric-Tree & Pointer Copying:** Verified GPT-6.2 Astra's 2-GEMM squared metric-tree distance identity to `7.105427357601002e-15` in float64, while showing fixed-vocabulary geometries alone fail unrestricted generation on novel entities unless paired with a learned contextual pointer gate (`24/24` paired counterfactual edits vs `0/24` without pointer on synthetic split).
- **`E08`–`E09` Connectome Topology & Shadow Grafting:** Confirmed innate signed Drosophila sensorimotor reflex wiring beats 100 degree-preserving Maslov–Sneppen shuffles (`p = 0.0099`), whereas gradient-trained sequence reasoning confirms `R-CNS-006` (`BioConnectome28_FixedMask` `48.0%` vs `Conventional_GRU_Control` `100.0%`). Shadow-mode skill genomes rejected destructive grafts with `0.0` rollback weight drift.
- **`E12`–`E13`, `E21` Native C99, Win32 `CreateFileMappingW`, WebAssembly & Scale Floor:** Achieved `100%` greedy action parity across all 600 reference trace steps in `E13` (`< 1e-5` max logit error on packed C99 `S2`–`S4` and WASM `S6`, and `1.144e-5` on teacher `S1_FP32` alongside higher packed decode latency than expanded `S1`). `E21_quantization_scale_floor.json` verified `np.errstate(all="raise")` clean scale-floor rebuilds with `0.0` same-input logit diff on `AION-SEED`/`AION-NANO`.
- **`E18` Quarantine & `E20` Executable Grounded Cutoff:** `E18_cross_domain_transfer.json` (`Illustrative simulation` with preset outcome probabilities) is excluded from empirical evaluation and never used for promotion. In the executable `E20` synthetic ledger audit (`N=640`), frozen `AION` fetched `0` secondary records and tied `ocr_only` (`559/640`) while adding `1351680` controller MACs, whereas `visible_flag_or_near_boundary` scored `619/640` (`437` fetches).

## 4. Limitations & Negative Findings
All negative, boundary, and null findings (including `E01` trailing `B3_StaticEnsemble`, `E03` initial cached-decode mismatch, `E20` frozen-policy non-transfer, `R-CNS-006`, `NR-PROM-001`, `NR-PROM-003`, packed-vs-expanded `S1` latency trade-off, matrix-INT4 VAE/SPADE distortion, AXIOM compiled-graph latency overhead vs software interpreters, and smooth-layer AdamW superiority over forward-only `Dust`) are preserved in `reports/NEGATIVE_RESULTS.md` and excluded from default promotion (`gate_decisions_are_provisional = True`).
