# Four-Category Memory & Computational Resource Accounting

Per Section 13 & 17, AION accounts independently for:
1. **Stored Model Package Bytes** (all weights, scales, residual tensors, routers, adapters, vocabularies, headers, and checksums).
2. **Resident Weight Heap RAM** (`0 B` under Strategy-S4 Win32 `CreateFileMappingW` / POSIX `mmap` / WASM borrowed views).
3. **Historical Representation & KV Cache Memory** (measured separately between allocated buffer capacity and dynamically touched channels).
4. **Mutable Agent State & Working Scratch Memory** (recurrent hidden state, gate buffers, and sensory consensus maps).

## 1. Graduated Model Family Package & Residency Audit
| Tier | Container Format | Total Package (B) | Target Ceiling (B) | Status | Active Resident Weight Heap (B) |
| --- | --- | ---: | ---: | --- | ---: |
| AION-ATLAS | PROMPK01_DiskBacked_12Specialist_Bank | 2042112 | 33554432 | PASS | 1414672 |
| AION-CORE | PROMPK01_INT8_Multimodal_AXON | 224256 | 1048576 | PASS | 104976 |
| AION-MICRO | PROMPK01_INT4_INT8 | 19712 | 102400 | PASS | 67872 |
| AION-NANO | PICO_v1_RowINT4_FP16Bias | 4918 | 5120 | PASS | 0 |
| AION-PRIME | PROMPK01_Flagship_Multimodal | 719552 | 5242880 | PASS | 2308248 |
| AION-SEED | PIC2_ASCENT_v2_INT3 | 847 | 1024 | PASS | 0 |


- **Separate Executable & Runtime Accounting:** `{"freestanding_wasm_runtime_bytes": 19670, "native_c99_windows_cli_bytes": 164703, "scope_disclaimer": "All 1 KiB - 32 MiB AION tiers are bounded domain & adaptive-routing specialists, NOT unrestricted general-purpose billion-parameter LLMs."}`

## 2. Sensory Filter Runtime Memory Breakdown (`E02`, Zero Weight Bytes != Zero Runtime RAM)
| Filter | Map Bytes | State Bytes | Metadata Bytes | Working Scratch Bytes |
| --- | ---: | ---: | ---: | ---: |
| AION_SENTINEL_v3 | 21504 | 112 | 392 | 320 |
| ASCENT_Toroidal_c548 | 512 | 36 | 0 | 200 |
| EgoConsensus_v1 | 69632 | 9 | 32 | 220 |
| EgoConsensus_v2_Argon | 278528 | 10 | 40 | 240 |
| ParticleFilter_K16 | 17408 | 448 | 32 | 256 |
| Raw_Unfiltered | 0 | 0 | 0 | 0 |
