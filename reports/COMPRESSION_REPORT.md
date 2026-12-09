# Extreme Compression, Functional Sensitivity & Native Runtime Report (`AION-STREAM-X`)

## 1. Twelve-Format Quantisation & Functional Sensitivity Audit (`E12`)
| Format | Packed Bytes | Sq. Weight Error | Logit KL Div | Action Disagreement | 2%-Noise Task Success |
| --- | ---: | ---: | ---: | --- | --- |
| FP32_Row | 28680 | 0.0 | -0.0 | 0.00% | 32.0% |
| FP16_Row | 14512 | 0.0001 | 0.0 | 0.00% | 32.0% |
| BF16_Row | 14512 | 0.0205 | 2e-05 | 0.00% | 32.0% |
| INT8_Row | 7772 | 0.0571 | 0.0001 | 0.00% | 33.0% |
| INT5_Row_Packed | 5116 | 4.09 | 0.00693 | 0.00% | 33.0% |
| INT4_Row_Packed | 4230 | 0.0 | -0.0 | 0.00% | 32.0% |
| INT4_Group16 | 4910 | 5.3929 | 0.00312 | 0.00% | 33.0% |
| INT4_Matrix_NR_PROM_003 | 4230 | 111.8743 | 0.15216 | 10.94% | 30.0% |
| INT3_PIC2_Packed | 3345 | 141.86 | 0.09737 | 6.25% | 21.0% |
| INT2_PIC2_Packed | 2459 | 920.1519 | 0.79747 | 28.12% | 6.0% |
| Balanced_Ternary_1p58b | 2459 | 703.6779 | 0.70725 | 32.81% | 5.0% |
| Binary_1b_Control | 1574 | 959.8527 | 5.50045 | 71.88% | 0.0% |


## 2. State-Gated Adaptive Residual Precision ($W_{\text{eff}} = W_{\text{low}} + g(s)\Delta W_{\text{res}}$)
- Base INT3 Low-Precision Package Bytes: `3345` B
- Selective INT4 Residual Correction Bytes (counted in full package!): `64` B
- Total Counted Package Bytes: `3409` B
- Task Success: INT3-Only `21.0%` -> State-Gated Residual `24.0%` (activated on `21.1%` of steps).

## 3. Native C99 (`S1`–`S4`, `S7`), Python (`S5`), WebAssembly (`S6`), and `PROMPK01` (`S8`) Audit (`E13`)
- C99 Windows Executable Size: `164703` B | Freestanding WASM Size: `19670` B
- `PROMPK01` `S8` Specialist Paging (`max_cached_experts=2`): `{"active_resident_ram_bytes_lru2": 147456, "cache_hits": 2, "cold_first_touch_sha256_load_us": 996.0, "evictions": 4, "total_disk_package_bytes": 61888, "warm_lru_hit_us": 421.1}`
