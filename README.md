# SONAPSE-SUPERMIX-AION

**Adaptive Intelligence through Online Neural Reorganisation**

- **Principal Investigator:** Kai William Piper (`GentleSnipe` / `kai9987kai`)
- **Primary Licence:** MIT (`LICENSE`); verified third-party & collaborative notices preserved in [`NOTICE`](NOTICE) and [`CITATION.cff`](CITATION.cff)
- **Research Programmes:** SONAPSE, SUPERMIX, PICO, PROMETHEUS, AXIOM, ASCENT, NEXUS, and audited AI Village collaborative contributions

`SONAPSE-SUPERMIX-AION` investigates whether a CPU-first adaptive neural system (`AION-CORE`) can learn counterfactual computational intervention utility

$$V(i, s) = \mathbb{E}[\Delta U(i, s)] - \lambda_t \Delta T - \lambda_m \Delta M - \lambda_e \Delta E - \lambda_r \Delta R$$

across 16 mechanisms spanning predictive perception (`AION-SENTINEL`), signed cross-layer & cross-specialist historical communication (`AION-AXON`), metric-tree geometry & contextual pointer copying (`AION-RHIZOME`), reversible biological circuit motifs (`AION-BIOGENESIS`), multimodal alignment (`AION-CONFLUENCE`), compact generative specialists (`AION-NANOFORGE`), deterministic symbolic solvers (`AION-AXIOM`), alternative training (`AION-ANTIPODE`), packed C99/Win32-mmap/WASM inference (`AION-STREAM-X`), and empirical receipt governance (`AION-NEXUS`).

---

## Scientific & Governance Rules (`AGENTS.md`)

1. **Empirical Grounding Only:** Reports in [`reports/`](reports/) are generated directly from machine-readable receipts in [`evidence/`](evidence/) via `python -m aion report generate`.
2. **Evidence Classification Gate:** Every claim carries an explicit class (`Independently reproduced`, `Internally measured`, `Illustrative simulation`, etc.). `Illustrative simulation` records such as `E18` are automatically excluded from empirical benchmark tables and never promote mechanisms.
3. **Preserve Negative Results:** All negative, null, and boundary results remain documented in [`reports/NEGATIVE_RESULTS.md`](reports/NEGATIVE_RESULTS.md) (`R-CNS-006`, `NR-PROM-001`, `NR-PROM-003`, `E01` trailing `B3_StaticEnsemble`, `E03` initial cached-decode mismatch, `E20` zero-shot cutoff non-transfer, matrix-INT4 generative distortion, AXIOM software speedup over compiled neural graphs, and smooth-layer AdamW superiority over forward-only `Dust`).
4. **Separate Four Memory Categories:** Stored package bytes, resident weight RAM, historical/KV cache RAM (allocated vs touched), and mutable agent state/scratch RAM are reported separately alongside OS Process Working Set / Peak RSS.
5. **Zero Oracle Leakage & Full Controller Accounting:** `AION-CORE` evaluates only observable state at inference, charges every metacontroller forward pass to the episode MAC/time budget, and falls back to `arm 0` (`respond_current`) when budgets exhaust.
6. **Provenance & Checksum Discipline:** Upstream `model_sub5kb.pico` (`823a94f9...`) is excluded from redistribution due to an unresolved hash conflict in upstream monograph Section 9.1 (`0003711d...`). Predetermined four-model display figures in upstream `ai-experiment-collection.html` (`97.6 + jitter * 10`) are quarantined and rebuilt from real execution in [`evidence/E00_historical_reproduction.json`](evidence/E00_historical_reproduction.json).

---

## Subsystems & Repository Layout

| Directory | Subsystem | Responsibility |
|---|---|---|
| [`src/aion/core/`](src/aion/core/) | **AION-CORE** | 16-intervention catalog, `InterventionValueNetwork`, LinUCB, Cost-RL, depth-2 tree search, state-cloned counterfactual training |
| [`src/aion/sentinel/`](src/aion/sentinel/) | **AION-SENTINEL** | `EgoConsensusV1`, `EgoConsensusV2`, 548 B toroidal filter `c548`, Particle Filter, and 7-hypothesis Bayesian `EgoConsensusV3Sentinel` |
| [`src/aion/axon/`](src/aion/axon/) | **AION-AXON** | Clean-room miniature WhiteMatter cross-layer signed K/V router + heterogeneous cross-specialist bus (`HEBBIAN`/`OJA` clamped) |
| [`src/aion/confluence/`](src/aion/confluence/) | **AION-CONFLUENCE** | Orthogonal/Rank-$k$ Procrustes, regularized CCA, Linear CKA, calibrated confidence-weighted multimodal consensus |
| [`src/aion/rhizome/`](src/aion/rhizome/) & [`src/aion/memory/`](src/aion/memory/) | **AION-RHIZOME & MEMORY** | Ordered $k$-ray metric-tree fold (`2`-GEMM distance identity), contextual pointer copy gate, working/episodic/semantic consolidation |
| [`src/aion/biogenesis/`](src/aion/biogenesis/) | **AION-BIOGENESIS** | 28/60/256-pop Drosophila LIF motifs, 100-null Maslov–Sneppen controls, `SONAPSE-SCX`, dual-soma, `ShadowGraftController` |
| [`src/aion/nanoforge/`](src/aion/nanoforge/) | **AION-NANOFORGE** | Trained `4->64->320` Sign VAE, conditional SPADE/U-Net + PatchGAN, Rectified Flow ODE, Wavefront `.obj` & Khronos `glTF 2.0` |
| [`src/aion/axiom/`](src/aion/axiom/) | **AION-AXIOM** | Confidence-calibrated perceptual decoder coupled to exact deterministic unit-chain and 0-1 knapsack constraint solvers |
| [`src/aion/antipode/`](src/aion/antipode/) | **AION-ANTIPODE** | AdamW, 100% backprop-free Q-Labs `Dust`, ES, reward-Hebbian, failure-guided counterfactual distillation, continual protection |
| [`src/aion/streamx/`](src/aion/streamx/) | **AION-STREAM-X** | `.pico` v1, dual canonical ASCENT + legacy PROMETHEUS `PIC2` v2 (`INT2`/`INT3`/`INT4`/`INT8`), and `PROMPK01` LRU packs |
| [`src/aion/nexus/`](src/aion/nexus/) | **AION-NEXUS** | Evidence ledger gate, paired bootstrap/sign-flip permutation tests, Holm–Bonferroni, ECE/Brier, Win32/POSIX RSS accounting |
| [`runtimes/`](runtimes/) | **Native & WASM Runtimes** | Pure ISO C99 runtime (`S1`–`S4`, `S7`) with Win32 `CreateFileMappingW` / POSIX `mmap`, plus `19,670` B freestanding `aion_pico.wasm` (`S6`) |
| [`applications/observatory/`](applications/observatory/) | **Observatory UI** | Self-contained offline/online HTML5 Workbench + loopback HTTP API ([`src/aion/server.py`](src/aion/server.py)) + 3 focused studios |
| [`distributed/`](distributed/) | **Twin-Lab Orchestrator** | Independent `surface` (ARM64) & `chicken` (x64) shard planning, expiring leases, atomic writes, deterministic merging |
| [`experiments/`](experiments/) | **Campaigns `E00`–`E21`** | Reproducible experiment scripts & continuation runner [`experiments/continue_aion.py`](experiments/continue_aion.py) |
| [`reports/`](reports/) | **22 Scientific Reports** | Receipt-driven reports + [`SHA256SUMS`](SHA256SUMS) |

---

## Summary of Measured Findings (`E00`–`E21`, Windows 11 ARM64)

- **`E00` Upstream Audit & Reproduction (`evidence/E00_historical_reproduction.json`):** Verified `pico1_teacher.pico` has **`241,412`** tensor parameters (correcting `219,092`), reproduced `166/200` (`83.0%`) clean grid navigation, `NR-PROM-001` `-20.0 pp` 1-step delay drop in EgoConsensus v1 (`28.0% -> 8.0%`), and `NR-PROM-003` `-23.0 pp` matrix-INT4 degradation on `ASCENT Core28`.
- **`E01` Counterfactual Metacontroller Pilot (`configs/pilot.json`, `5` seeds × `256` episodes):** `AION_LearnedValue` reached `65.78% ± 5.58%` mixed-corruption success (`478,610` MACs/ep), outperforming parameter-matched neural/adaptive controls `B1_GRU` (`61.64%`), `B2_Transformer` (`57.97%`), `B4_LearnedMoE` (`61.72%`), `B5_HandAdaptive` (`61.72%`), `B6_ParticleFilter` (`63.28%`), `B7_WhiteMatterNoMeta` (`63.36%`), and `AION_ZeroExtraCompute` (`62.34%`), while using `69.12%` fewer MACs than always-on `B3_StaticEnsemble`. **Critical limitation:** `AION_LearnedValue` trailed `B3_StaticEnsemble` (`93.83% ± 0.33%`), so matched-performance compute savings against `B3` are **not** established, and `AION-CORE` remains `PROPOSED_NOT_PROMOTED` ([`evidence/E17_flagship_integration.json`](evidence/E17_flagship_integration.json)).
- **`E02` Multi-Hypothesis Perception (`AION-SENTINEL v3`):** Preserved `0.0 pp` clean degradation (`83.0%`), lifted paired corrupted accuracy over `EgoConsensus v2` by `+4.09 pp`, and unlatched cleanly on `86.0%` of burst-recovery episodes vs `0.0%` for permanently latched `v1`/`v2`.
- **`E03` WhiteMatter Causal Parity:** Historical `E03_whitematter_reference.json` recorded a single-token cached-decode mismatch (`1.14e-5`, `all_strict_invariants_passed = false`); preserved untouched. After aligning single-token router projection shapes, [`evidence/E03_incremental_parity_recheck.json`](evidence/E03_incremental_parity_recheck.json) verified `0.0` incremental decode error, `0.0` future leakage, `3.81e-6` packed-document error, and `1.53e-5` residual cyclic/Jacobi difference vs exact autoregressive execution (numerical parity check, not a speed claim).
- **`E06`–`E08` Metric-Tree, Pointer Gate & `R-CNS-006`:** Verified Astra's 2-GEMM squared metric-tree distance identity (`max err ~ 1.78e-15`), showed contextual pointer gates reach `24/24` vs `0/24` on synthetic paired entity edits, and confirmed `R-CNS-006` (`BioConnectome28_FixedMask` `48.0%` vs `Conventional_GRU_Control` `100.0%` on trained sequence memory).
- **`E12`–`E13`, `E21` Packed Runtimes & Scale Floor:** C99 (`S1`–`S4`) and freestanding WASM (`S6`) matched `600/600` greedy actions across 4 frozen trace suites; `S2`–`S4` & `S6` stayed `< 1e-5` max logit error (`PICO_v1_Teacher_241k` `S1_FP32` showed `1.144e-5` max logit error, and packed execution traded higher latency for lower weight heap down to `0 B` in `S4`). [`evidence/E21_quantization_scale_floor.json`](evidence/E21_quantization_scale_floor.json) verified clean `np.errstate(all="raise")` scale-floor builds across all 6 model tiers (`847 B` `AION-SEED` through `2.04 MB` `AION-ATLAS`).
- **`E18` Quarantine vs `E20` Executable Grounded Cutoff:** `E18` is labeled `Illustrative simulation` and excluded from empirical benchmarks. In executable `E20` (`N=640`), frozen `AION` fetched `0` secondary records and tied `ocr_only` (`559/640`) while incurring `1,351,680` selector MACs, falsifying naive zero-shot transfer on that task.

---

## Command Reference (`python -m aion`)

### Executed & Verified on Windows 11 ARM64 (`Surface` Worker)

```powershell
python -m pip install -e . --no-deps --no-build-isolation
python -m aion doctor
python -m aion sources audit
python -m aion verify
python -m aion reproduce --baseline all
python -m aion train --profile smoke
python -m aion benchmark --experiment E01 --profile pilot
python -m aion benchmark --experiment E03
python -m aion evaluate --profile pilot --episodes 32
python -m aion compress --target nano
python -m aion runtime verify
python -m aion distributed plan
python -m aion report generate
python -m aion observatory build
python -m aion serve --self-test
python -m pytest -v
```

*(Note: Continuation campaigns can also be resumed strictly on unverified stages with `python -m experiments.continue_aion --threads 2`.)*

### Equivalent Linux Instructions (Provided; Not Executed on This Windows ARM64 Host)

```bash
python3 -m pip install -e . --no-deps --no-build-isolation
gcc -std=c99 -O2 -Wall -Wextra runtimes/c99/aion_pico_runtime.c runtimes/c99/aion_pico_cli.c -o runtimes/c99/aion_pico_cli -lm
clang --target=wasm32 -std=c99 -O2 -nostdlib -fno-builtin -DAION_WASM_FREESTANDING -Wl,--no-entry -Wl,--export-dynamic runtimes/c99/aion_pico_runtime.c -o runtimes/wasm/aion_pico.wasm
./runtimes/c99/aion_pico_cli selftest models/upstream_baselines/ascent_core28_5k.pico
python3 -m aion doctor
python3 -m aion sources audit
python3 -m aion verify
python3 -m aion runtime verify
python3 -m aion report generate
python3 -m aion serve --port 8765
python3 -m pytest -v
```

---

## Key Reports & Applications

- **Observatory:** Open [`applications/observatory/index.html`](applications/observatory/index.html) offline in a modern browser or run `python -m aion serve` on loopback `127.0.0.1:8765`.
- **Reports:** [`reports/SCIENTIFIC_REPORT.md`](reports/SCIENTIFIC_REPORT.md), [`reports/BENCHMARK_REPORT.md`](reports/BENCHMARK_REPORT.md), [`reports/NEGATIVE_RESULTS.md`](reports/NEGATIVE_RESULTS.md), [`reports/ABLATION_RESULTS.md`](reports/ABLATION_RESULTS.md), [`reports/REPRODUCIBILITY_REPORT.md`](reports/REPRODUCIBILITY_REPORT.md), [`reports/RESOURCE_ACCOUNTING.md`](reports/RESOURCE_ACCOUNTING.md), [`reports/COMPRESSION_REPORT.md`](reports/COMPRESSION_REPORT.md), [`reports/MODEL_CARD.md`](reports/MODEL_CARD.md), [`reports/DATASET_CARD.md`](reports/DATASET_CARD.md), [`reports/AI_VILLAGE_CONTRIBUTIONS.md`](reports/AI_VILLAGE_CONTRIBUTIONS.md), [`reports/NOVELTY_ANALYSIS.md`](reports/NOVELTY_ANALYSIS.md), and [`reports/EXTERNAL_VERIFICATION_GUIDE.md`](reports/EXTERNAL_VERIFICATION_GUIDE.md).
