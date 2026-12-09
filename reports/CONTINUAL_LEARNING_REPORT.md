# Continual Learning, Forward-Only Training, Failure-Guided Distillation & AXIOM Report (`E10`, `E11`, `E16`)

## 1. Four-Task Sequential Continual Learning (`E16`)
| Strategy | Final 4-Task Mean Acc | Mean Old-Task Forgetting | Per-Task Final Accuracies |
| --- | --- | --- | --- |
| ewc_diagonal_fisher | 45.00% | 31.67 pp | [0.46, 0.33, 0.47, 0.54] |
| failure_guided_replay | 37.00% | 44.00 pp | [0.31, 0.13, 0.44, 0.6] |
| low_rank_adapters | 58.25% | 0.00 pp | [0.88, 0.56, 0.44, 0.45] |
| naive_sequential | 38.50% | 50.67 pp | [0.27, 0.15, 0.42, 0.7] |
| uniform_replay | 41.25% | 35.33 pp | [0.36, 0.25, 0.48, 0.56] |

- **Transactional Rollback Max Weight Drift:** `0.0`

## 2. Training Mechanisms: AdamW Backprop vs 100% Backprop-Free Q-Labs `Dust`, ES & Hebbian (`E10`)
| Activation | AdamW Backprop | Q-Labs Dust (100% BP-Free) | Parameter ES (BP-Free) | Reward Hebbian |
| --- | --- | --- | --- | --- |
| relu | 81.25% | 71.25% | 63.12% | 23.75% |
| step | 54.37% | 61.88% | 53.75% | 21.88% |
| quant4 | 64.38% | 74.38% | 71.88% | 19.38% |


## 3. Failure-Guided Counterfactual Multi-Teacher Distillation (`E11`)
- Mined teacher/BFS disagreement states: `1693`
- Standard Logit KD (`H=24`): `{"val_collection_rate": 0.385, "val_success_rate": 0.0375}`
- Failure-Guided Counterfactual KD (`H=24`): `{"val_collection_rate": 0.2775, "val_success_rate": 0.0125}`

## 4. `AION-AXIOM` Hybrid Neuro-Symbolic Routing (`E16`)
- Unshifted test (`2..5` hops): `{"aion_metacontrolled_hybrid_acc": 0.9, "decoder_plus_compiled_neural_graph_acc": 1.0, "decoder_plus_software_interpreter_acc": 1.0, "episodes": 60, "known_codebook_control_acc": 1.0, "longer_than_train_3to5hop_aion_acc": 0.9787, "longer_than_train_3to5hop_e2e_acc": 0.6596, "median_aion_metacontrolled_us": 148.65, "median_compiled_neural_graph_us": 771.85, "median_software_interpreter_us": 221.85, "pure_e2e_gru_acc": 0.5833, "software_speedup_over_compiled_graph_x": 3.48}`
- Sensor-shifted test: `{"aion_metacontrolled_hybrid_acc": 1.0, "decoder_plus_compiled_neural_graph_acc": 0.6333, "decoder_plus_software_interpreter_acc": 0.6333, "episodes": 60, "known_codebook_control_acc": 1.0, "longer_than_train_3to5hop_aion_acc": 1.0, "longer_than_train_3to5hop_e2e_acc": 0.5957, "median_aion_metacontrolled_us": 275.1, "median_compiled_neural_graph_us": 640.9, "median_software_interpreter_us": 165.05, "pure_e2e_gru_acc": 0.5333, "software_speedup_over_compiled_graph_x": 3.88}`
