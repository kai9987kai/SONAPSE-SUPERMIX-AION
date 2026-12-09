# Model Card — SONAPSE-SUPERMIX-AION Family (`AION-SEED` to `AION-ATLAS`)

## 1. Intended Use & Scope Limitations
The AION model family (`1 KiB` to `32 MiB`) investigates resource-bounded adaptive computation, predictive sensory filtering, shared cross-layer KV routing, and neuro-symbolic task routing on CPUs, browsers/WebAssembly, and constrained devices. **These compact models are bounded research specialists and do NOT provide unrestricted general-purpose world knowledge or open-ended LLM capabilities.**

## 2. Released Artifacts & Package Accounting
| Tier | Artifact | Format | Package Bytes | Ceiling Bytes | SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| AION-ATLAS | exports/family/AION-ATLAS.prompk | PROMPK01_DiskBacked_12Specialist_Bank | 2042112 | 33554432 | f51769ef47bc94b92a5f... |
| AION-CORE | exports/family/AION-CORE.prompk | PROMPK01_INT8_Multimodal_AXON | 224256 | 1048576 | ac537ba3082959cd37e9... |
| AION-MICRO | exports/family/AION-MICRO.prompk | PROMPK01_INT4_INT8 | 19712 | 102400 | 5b3adc80fd82bc80a23a... |
| AION-NANO | exports/family/AION-NANO.pico | PICO_v1_RowINT4_FP16Bias | 4918 | 5120 | b10bd8a89a94d0745624... |
| AION-PRIME | exports/family/AION-PRIME.prompk | PROMPK01_Flagship_Multimodal | 719552 | 5242880 | fcf906f48f9631172c5c... |
| AION-SEED | exports/family/AION-SEED.pic2 | PIC2_ASCENT_v2_INT3 | 847 | 1024 | 1f35227a542baa5f407a... |


## 3. Licensing & Excluded Upstream Binaries
All newly trained AION checkpoints and code are released under the **MIT License**. Upstream `pico1_teacher.pico` (`SONAPSE-PICO`, **MIT**) and `ascent_core28_5k.pico` (`SONAPSE-SUPERMIX-PROMETHEUS-PRIME`, **Apache-2.0**, Kai William Piper / `kai9987kai`) are redistributed under their verified licences (see `NOTICE`). Upstream `model_sub5kb.pico` (`823a94f9...`) is **not** redistributed due to an unresolved hash discrepancy in upstream monograph Section 9.1 (`0003711d...`). All six E17 tiers are bounded experimental specialists and have scale-floor rebuilds tracked in `evidence/E21_quantization_scale_floor.json`.
