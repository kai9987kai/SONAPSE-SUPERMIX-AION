# Comprehensive Benchmark Report (`E00`–`E19`)

All figures below are generated directly from machine-readable receipts in `evidence/`.

## 1. `E00` — Historical PICO-1 & Rebuilt 4-Model Micro-Benchmark
- Verified `pico1_teacher.pico` parameters: `241412` (`sha256: 96d2bff1aaeb9453...`)
- Clean (`N=200`): Raw `83.0%` | Sentinel v3 `83.0%`
- 20% Frame Dropout (`N=100`): Raw `44.0%` | Ego v2 `67.0%` | Sentinel v3 `75.0%`
- Rebuilt Genuine 4-Model 2-Spiral Benchmark (replacing hardcoded upstream display): `{"balanced_ternary_ste": {"measured_zero_weight_sparsity": 0.3082, "median_batch400_ms": 0.4721, "params": 1474, "test_accuracy": 1.0, "test_loss": 0.0003}, "fp32_two_spiral_mlp": {"median_batch400_ms": 0.2271, "params": 1474, "test_accuracy": 1.0, "test_loss": 0.0001}, "rectified_euler_flow4": {"median_batch400_ms": 0.5998, "params": 1538, "test_accuracy": 1.0, "test_loss": 0.0}, "row_int4_recurrent_gru": {"median_batch400_ms": 0.7894, "params": 2642, "test_accuracy": 1.0, "test_loss": 0.0003}}`

## 2. `E01` — Principal Counterfactual Resource Allocation Benchmark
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


### Paired Statistical Tests (`AION_LearnedValue` vs Matched Baselines, Holm-Bonferroni Adjusted)
| Comparison | Mean Diff | 95% Bootstrap CI | Raw p | Holm p |
| --- | --- | --- | ---: | ---: |
| AION_LearnedValue_vs_B1_GRU | +4.14 pp | [+1.72, +6.64] pp | 0.002 | 0.005999 |
| AION_LearnedValue_vs_B2_Transformer | +7.81 pp | [+4.77, +10.94] pp | 0.00025 | 0.002 |
| AION_LearnedValue_vs_B3_StaticEnsemble | -28.05 pp | [-30.70, -25.39] pp | 0.00025 | 0.002 |
| AION_LearnedValue_vs_B4_LearnedMoE | +4.06 pp | [+1.64, +6.41] pp | 0.001 | 0.003999 |
| AION_LearnedValue_vs_B5_HandAdaptive | +4.06 pp | [+2.03, +6.17] pp | 0.0005 | 0.002499 |
| AION_LearnedValue_vs_B6_ParticleFilter | +2.50 pp | [+0.23, +4.92] pp | 0.049738 | 0.049738 |
| AION_LearnedValue_vs_B7_WhiteMatterNoMeta | +2.42 pp | [+0.54, +4.38] pp | 0.018245 | 0.036491 |
| AION_LearnedValue_vs_B8_ASCENT_c548 | +56.02 pp | [+53.20, +58.91] pp | 0.00025 | 0.002 |


## 3. `E03` — Miniature WhiteMatter Reference Comparison
| Architecture | Params | KV/State Bytes | Bits/Byte | Perplexity | Token Acc |
| --- | ---: | ---: | ---: | ---: | --- |
| Vanilla_Transformer_L4 | 164416 | 81920 | 4.0096 | 16.107 | 49.6% |
| Matched_GRU_2Layer | 136320 | 768 | 3.3848 | 10.446 | 51.4% |
| WhiteMatter_LCKV_Fixed_k1 | 156186 | 20480 | 5.0614 | 33.391 | 35.0% |
| WhiteMatter_StaticSigned_k2 | 157236 | 40960 | 4.5657 | 23.682 | 46.6% |
| WhiteMatter_Softmax_k2 | 163636 | 40960 | 4.7828 | 27.528 | 40.7% |
| WhiteMatter_Signed_k1 | 156186 | 20480 | 4.1514 | 17.77 | 47.2% |
| WhiteMatter_Signed_k2 | 163636 | 40960 | 3.9446 | 15.397 | 49.4% |
| WhiteMatter_Signed_k4 | 178536 | 81920 | 4.0492 | 16.555 | 49.1% |


## 4. `E20` — Executable Grounded Cutoff Ledger Audit (`N=640` Paired Cases; `E18` Quarantined)
> **Evidence Gate Notice:** `E18_cross_domain_transfer.json` has classification `"Illustrative simulation"` with preset outcome probabilities and is **excluded** from empirical result tables per `AGENTS.md` Rule 2. Table 4 below reports only the executable synthetic `E20` evaluation (`E20_grounded_cutoff.json`, `Internally measured`).

| Policy | Cutoff Verdict Correct | Exact Amount Correct | Secondary Fetches | Secondary Rows Examined | Selector Dense MACs |
| --- | ---: | ---: | ---: | ---: | ---: |
| always_reconcile | 640 | 640 | 640 | 8960 | 0 |
| frozen_aion | 559 | 405 | 0 | 0 | 1351680 |
| ocr_only | 559 | 405 | 0 | 0 | 0 |
| random_matched_fetches | 559 | 405 | 0 | 0 | 0 |
| visible_flag_or_near_boundary | 619 | 562 | 437 | 6057 | 0 |
