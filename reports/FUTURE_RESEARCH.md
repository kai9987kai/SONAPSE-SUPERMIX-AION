# Limitations & Future Research Directions

1. **Native SIMD / ARM64 NEON Sub-Byte Bitstream Kernels:** While `runtimes/c99/aion_pico_runtime.c` executes `PIC2` `INT2`/`INT3` bitstreams with zero heap copies (`S4`) and bit-exact parity, vectorizing `INT3` 8-lane unpacking with ARM64 NEON `tbl` / x86 AVX2 `pshufb` LUTs will eliminate scalar bit-extraction overhead.
2. **Multi-Turn Cyclic Suffix Prefill in `AION-AXON`:** Extend strided cyclic prefill to incremental multi-turn prompt suffixes over quantised `INT8` shared KV channels.
3. **Hardware Wattmeter Energy Calibration:** Replace our explicitly labelled CMOS operation energy proxy (`ResourceAccountant`) with direct Windows EMI / RAPL / USB-C hardware power-rail sampling across Surface ARM64 and Chicken x64 workers.
4. **Independent Unaffiliated `E19` External Replication:** Execute `EXTERNAL_VERIFICATION_GUIDE.md` on a clean third machine outside the Surface/Chicken Twin-Lab pair.
