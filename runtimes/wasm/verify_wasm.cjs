'use strict';
/*
 * verify_wasm.cjs — Node.js WebAssembly Packed Inference Verifier & Benchmark (Strategy S6)
 * Loads compiled runtimes/wasm/aion_pico.wasm, runs exact step-by-step trace parity against Python,
 * and outputs JSON metrics.
 */
const fs = require('node:fs');

async function main() {
  const [wasmPath, modelPath, tracePath] = process.argv.slice(2);
  if (!wasmPath || !modelPath || !tracePath) {
    console.error('Usage: node verify_wasm.cjs <aion_pico.wasm> <model.pico|pic2> <trace.bin>');
    process.exit(1);
  }
  const wasmBytes = fs.readFileSync(wasmPath);
  const modelBytes = fs.readFileSync(modelPath);
  const traceBuf = fs.readFileSync(tracePath);

  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const ex = instance.exports;
  const memBuf = ex.memory.buffer;

  const modelPtr = ex.aion_wasm_model_ptr();
  new Uint8Array(ex.memory.buffer, modelPtr, modelBytes.length).set(modelBytes);

  // Mode 4 = AION_MODE_ZERO_COPY_MMAP (streams packed weights+scales+biases directly from WASM linear memory with 0 B heap copy!)
  const tInit0 = performance.now();
  const status = ex.aion_wasm_init(modelBytes.length, 4);
  const initUs = (performance.now() - tInit0) * 1000.0;
  if (status !== 0) {
    console.error('WASM init failed with status:', status);
    process.exit(2);
  }

  const nSteps = traceBuf.readUInt32LE(0);
  const inDim = traceBuf.readUInt32LE(4);
  const outDim = traceBuf.readUInt32LE(8);
  const obsPtr = ex.aion_wasm_obs_ptr();
  const logPtr = ex.aion_wasm_logits_ptr();

  let off = 12;
  let matches = 0;
  let maxErr = 0.0;
  const lats = [];

  for (let i = 0; i < nSteps; i++) {
    const resetFlag = traceBuf.readUInt8(off); off += 1;
    if (resetFlag) ex.aion_wasm_reset();

    const obsView = new Float32Array(ex.memory.buffer, obsPtr, inDim);
    for (let j = 0; j < inDim; j++) {
      obsView[j] = traceBuf.readFloatLE(off);
      off += 4;
    }
    const refAct = traceBuf.readUInt32LE(off); off += 4;

    const t0 = performance.now();
    const act = ex.aion_wasm_step();
    lats.push((performance.now() - t0) * 1000.0);

    if (act === refAct) matches++;
    const logView = new Float32Array(ex.memory.buffer, logPtr, outDim);
    for (let k = 0; k < outDim; k++) {
      const refL = traceBuf.readFloatLE(off); off += 4;
      const err = Math.abs(logView[k] - refL);
      if (err > maxErr) maxErr = err;
    }
  }

  lats.sort((a, b) => a - b);
  const p50 = lats[Math.floor(lats.length * 0.50)];
  const p95 = lats[Math.floor(lats.length * 0.95)];
  const p99 = lats[Math.floor(lats.length * 0.99)];

  console.log(JSON.stringify({
    strategy: 'S6_WASM_PACKED_ZEROCOPY',
    wasm_binary_bytes: wasmBytes.length,
    wasm_linear_memory_bytes: memBuf.byteLength,
    weight_heap_bytes: ex.aion_wasm_weight_heap_bytes(),
    state_plus_scratch_bytes: ex.aion_wasm_state_bytes(),
    init_us: Number(initUs.toFixed(2)),
    steps: nSteps,
    action_matches: matches,
    max_logit_err: Number(maxErr.toFixed(8)),
    p50_us: Number(p50.toFixed(3)),
    p95_us: Number(p95.toFixed(3)),
    p99_us: Number(p99.toFixed(3))
  }));
}

main().catch(err => { console.error(err); process.exit(1); });
