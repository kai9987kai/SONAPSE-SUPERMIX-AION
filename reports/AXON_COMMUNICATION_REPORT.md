# Heterogeneous AXON Cross-Specialist Communication & Plasticity Report (`E04`)

## 1. Cross-Specialist Historical Channels vs Conventional Baselines
| Baseline Architecture | Test Accuracy | Package Bytes |
| --- | --- | ---: |
| Concat_MLP_Control | 35.62% | 15904 |
| Dense_AllToAll_CrossAttn | 98.75% | 25504 |
| Conventional_Recurrent_MoE | 60.00% | 51504 |


## 2. Nested Active Channel Rank & INT8/INT4 Historical Cache Quantisation
| Variant | Active Channels | Cache Bits | Test Acc | Total Package B | Allocated Cache B | Touched Cache B | Active MACs |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| AXON_rank1_cache32b | 1 | 32 | 46.88% | 261568 | 24576 | 4096 | 47104 |
| AXON_rank1_cache8b | 1 | 8 | 46.88% | 261568 | 6144 | 1024 | 47104 |
| AXON_rank1_cache4b | 1 | 4 | 45.63% | 261568 | 3072 | 512 | 47104 |
| AXON_rank2_cache32b | 2 | 32 | 48.12% | 261568 | 24576 | 8192 | 94208 |
| AXON_rank2_cache8b | 2 | 8 | 48.12% | 261568 | 6144 | 2048 | 94208 |
| AXON_rank2_cache4b | 2 | 4 | 48.12% | 261568 | 3072 | 1024 | 94208 |
| AXON_rank4_cache32b | 4 | 32 | 73.75% | 261568 | 24576 | 16384 | 188416 |
| AXON_rank4_cache8b | 4 | 8 | 73.75% | 261568 | 6144 | 4096 | 188416 |
| AXON_rank4_cache4b | 4 | 4 | 73.75% | 261568 | 3072 | 2048 | 188416 |
| AXON_rank6_cache32b | 6 | 32 | 82.50% | 261568 | 24576 | 24576 | 282624 |
| AXON_rank6_cache8b | 6 | 8 | 82.50% | 261568 | 6144 | 6144 | 282624 |
| AXON_rank6_cache4b | 6 | 4 | 82.50% | 261568 | 3072 | 3072 | 282624 |


## 3. Bounded Local Communication Plasticity ($\Delta w = \eta r x y - \lambda w$ vs Oja)
| Plasticity Rule | Shifted Test Accuracy | Max Frobenius Norm | Final Norm | Bounded Stable |
| --- | --- | ---: | ---: | ---: |
| frozen | 23.13% | 2.5 | 2.5 | True |
| hebbian | 19.37% | 2.5 | 2.5 | True |
| oja | 19.37% | 2.5 | 2.5 | True |
| reward_hebbian | 23.75% | 2.5 | 1.92767 | True |
