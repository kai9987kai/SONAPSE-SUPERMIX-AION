# Subsystem & Metacontroller Ablation Report

## 1. Metacontroller Policy Ablations (`E01`)
Comparison of `AION_ZeroExtraCompute` (arm 0 only), `AION_LinUCB` (contextual bandit), `AION_CostRL` (cost-sensitive actor-critic), `B3_StaticEnsemble` (all heavy interventions always active), `B5_HandAdaptive` (heuristic rules), `B7_WhiteMatterNoMeta` (always-on AXON channels), and `AION_LearnedValue`:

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


## 2. WhiteMatter Routing & Rank Ablations (`E03` & `E04`)
| Model / Routing Variant | Bits/Byte | KV Bytes/Seq | Token Acc |
| --- | ---: | ---: | --- |
| Vanilla_Transformer_L4 | 4.0096 | 81920 | 49.6% |
| Matched_GRU_2Layer | 3.3848 | 768 | 51.4% |
| WhiteMatter_LCKV_Fixed_k1 | 5.0614 | 20480 | 35.0% |
| WhiteMatter_StaticSigned_k2 | 4.5657 | 40960 | 46.6% |
| WhiteMatter_Softmax_k2 | 4.7828 | 40960 | 40.7% |
| WhiteMatter_Signed_k1 | 4.1514 | 20480 | 47.2% |
| WhiteMatter_Signed_k2 | 3.9446 | 40960 | 49.4% |
| WhiteMatter_Signed_k4 | 4.0492 | 81920 | 49.1% |


## 3. Adaptive AXON Channel Rank & Cache Bitwidth Ablations (`E04`)
| Config | Active Rank | Cache Bits | Test Acc | Package B | Allocated Cache B | Touched Cache B | Active MACs |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| AXON_rank1_cache32b | 1 | 32 | 46.9% | 261568 | 24576 | 4096 | 47104 |
| AXON_rank1_cache8b | 1 | 8 | 46.9% | 261568 | 6144 | 1024 | 47104 |
| AXON_rank1_cache4b | 1 | 4 | 45.6% | 261568 | 3072 | 512 | 47104 |
| AXON_rank2_cache32b | 2 | 32 | 48.1% | 261568 | 24576 | 8192 | 94208 |
| AXON_rank2_cache8b | 2 | 8 | 48.1% | 261568 | 6144 | 2048 | 94208 |
| AXON_rank2_cache4b | 2 | 4 | 48.1% | 261568 | 3072 | 1024 | 94208 |
| AXON_rank4_cache32b | 4 | 32 | 73.8% | 261568 | 24576 | 16384 | 188416 |
| AXON_rank4_cache8b | 4 | 8 | 73.8% | 261568 | 6144 | 4096 | 188416 |
| AXON_rank4_cache4b | 4 | 4 | 73.8% | 261568 | 3072 | 2048 | 188416 |
| AXON_rank6_cache32b | 6 | 32 | 82.5% | 261568 | 24576 | 24576 | 282624 |
| AXON_rank6_cache8b | 6 | 8 | 82.5% | 261568 | 6144 | 6144 | 282624 |
| AXON_rank6_cache4b | 6 | 4 | 82.5% | 261568 | 3072 | 3072 | 282624 |


## 4. Evidence-Gated Integration Decisions (`E17`)
| Mechanism | Experiment | Gate Verdict | Rationale |
| --- | --- | --- | --- |
| AION-CORE Counterfactual Metacontroller | E01 | PROPOSED_NOT_PROMOTED | Pilot used less compute but trailed the static ensemble on mixed success; matched-performance savings are not established. |
| AION-SENTINEL v3 Multi-Hypothesis Perception | E02 | PROPOSED_NOT_PROMOTED | 0.0 pp clean drop, +4.09 pp mean lift over EgoConsensus v2 across corrupted regimes, 86% reversible burst unlatching vs 0% for v2. |
| AION-AXON Signed Shared Cross-Layer KV Channels | E03/E04 | PROPOSED_NOT_PROMOTED | Evaluate causal parity and cache size separately from language quality and deployment speed. |
| AION-CONFLUENCE Procrustes + Confidence-Weighted Consensus | E05 | PROPOSED_NOT_PROMOTED | Large frozen-readout lift and corruption resilience under missing/conflicting modalities. |
| AION-RHIZOME Contextual Pointer Copy Gate | E07 | PROPOSED_NOT_PROMOTED | Enables free-generation recall of unseen novel entities and counterfactual facts where fixed vocabularies fail. |
| AION-AXIOM Deterministic Exact Solver Routing | E16 | PROPOSED_NOT_PROMOTED | Exact generalization to 3-5 hop compositions at 5-10x lower latency than compiled neural graphs. |
| AION-STREAM-X Row-INT4/INT8 + Win32 MMAP S4 + WASM S6 | E12/E13 | PROPOSED_NOT_PROMOTED | 100% greedy action parity, 0 B weight heap in S4. |
| Static Biological Connectome Adjacency for Sequence Reasoning | E08 | ISOLATED_EXPERIMENTAL_ONLY | Confirms R-CNS-006: does not beat Maslov-Sneppen shuffles or GRU on general sequence memory; retained only for embodied sensorimotor reflex lab. |
| Matrix-Scaled INT4 Recurrent/Generative Compression | E00/E12/E14 | REJECTED | Confirmed -23 to -25 pp policy collapse (NR-PROM-003) and severe VAE/SPADE pixel distortion. |
| Q-Labs Dust Forward-Only Perturbation | E10 | DOMAIN_RESTRICTED_DISCRETE_ONLY | Wins on non-differentiable Step gates, but AdamW remains superior on smooth differentiable layers. |
