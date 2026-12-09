# WhiteMatter Miniature CPU Reproduction & Schedule Verification (`E03`)

## 1. Upstream Mechanism Audited (`arXiv:2608.18486`, `Cy-47/White-Matter @ 049743c`)
We inspected `routing.py`, `kv_pool.py`, `white_matter.py`, `autoregressive.py`, `cyclic.py`, `jacobi.py`, and `strict_causal_attention.py`, reproducing separate signed K/V source routers, pre-mix RMSNorm + per-source gains, post-mix RMSNorm (`eps=1e-4`) + channel gains, per-channel K/V projections, and strict-past attention where token $t$ attends strictly to tokens $< t$.

## 2. Ten Mandatory Strict Causality & Schedule Invariants
- Future-token leakage (AR / Cyclic / Jacobi): `0.0` / `0.0` / `0.0`
- Historical `E03_whitematter_reference.json` receipt (`all_strict_invariants_passed = False`): Incremental decode parity (`no_dummy` / `with_dummy`): `1.1444091796875e-05` / `1.1444091796875e-05`
- Post-fix `E03_incremental_parity_recheck.json` (`all_strict_invariants_passed = True`): Incremental decode parity (`no_dummy` / `with_dummy`): `0.0` / `0.0`; Packed-document isolation `3.814697265625e-06`; Jacobi pass 8 diff `[1.53e-05]`; Cyclic ($G=4$) pass 8 diff `[1.53e-05]` (parity check only, not a speed claim).

## 3. Miniature CPU Scale Findings
| Model | Params | Router Bytes | KV Bytes/Seq | Bits/Byte | Perplexity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vanilla_Transformer_L4 | 164416 | 0 | 81920 | 4.0096 | 16.107 |
| Matched_GRU_2Layer | 136320 | 0 | 768 | 3.3848 | 10.446 |
| WhiteMatter_LCKV_Fixed_k1 | 156186 | 12840 | 20480 | 5.0614 | 33.391 |
| WhiteMatter_StaticSigned_k2 | 157236 | 80 | 40960 | 4.5657 | 23.682 |
| WhiteMatter_Softmax_k2 | 163636 | 25680 | 40960 | 4.7828 | 27.528 |
| WhiteMatter_Signed_k1 | 156186 | 12840 | 20480 | 4.1514 | 17.77 |
| WhiteMatter_Signed_k2 | 163636 | 25680 | 40960 | 3.9446 | 15.397 |
| WhiteMatter_Signed_k4 | 178536 | 51360 | 81920 | 4.0492 | 16.555 |
