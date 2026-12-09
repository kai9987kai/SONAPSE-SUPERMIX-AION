# Counterfactual Metacontroller & Metric-Tree Memory Routing Report (`E01`, `E06`, `E07`, `E18`)

## 1. State-Cloned Counterfactual Value Formulation (`AION-CORE`)
During development episodes (`TRAIN0`), AION saves `(env.clone(), agent.clone_state())`, executes candidate interventions $i \in \{0..15\}$ over fixed horizon $H$, and trains `InterventionValueNetwork` (`2,192` params, `2,112` MACs/step) to predict $\mathbb{E}[\Delta U(i,s)]$, regression risk $\mathbb{E}[\Delta R(i,s)]$, and epistemic log-variance. At test time (`VAL0`/`TEST0`), no cloning or oracle access occurs, and controller MACs are charged to every step.

## 2. `E01` Intervention Utility Results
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


## 3. `E06` & `E07` — Metric-Tree Geometries & Contextual Pointer Gate (Forced-Choice vs Free Generation)
| Model | Geometry | Copy Gate | Params | 4-Way Forced-Choice | Unrestricted Free Generation | Counterfactual Free Gen | Mean Gate g |
| --- | --- | ---: | ---: | --- | --- | --- | ---: |
| Euclidean_NoCopy | euclidean | False | 9000 | 25.0% | 0.0% | 0.0% | 0.0 |
| ThreeRay_Roots_NoCopy | three_ray | False | 9000 | 0.0% | 0.0% | 0.0% | 0.0 |
| FiveRay_MultiTree_NoCopy | five_ray | False | 9000 | 0.0% | 0.0% | 0.0% | 0.0 |
| Hyperbolic_Poincare_NoCopy | hyperbolic | False | 9000 | 0.0% | 0.0% | 0.0% | 0.0 |
| Ternary_STE_NoCopy | ternary | False | 9000 | 0.0% | 0.0% | 0.0% | 0.0 |
| Euclidean_WithCopyPointer | euclidean | True | 10891 | 100.0% | 100.0% | 100.0% | 0.9978 |
| ThreeRay_Echo_WithCopyPointer | three_ray | True | 10891 | 100.0% | 100.0% | 100.0% | 0.9964 |
| FiveRay_WithCopyPointer | five_ray | True | 10891 | 100.0% | 100.0% | 100.0% | 0.9957 |
