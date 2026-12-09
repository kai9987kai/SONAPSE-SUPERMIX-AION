# AION benchmark continuation findings

- E06–E19 now have generated receipts, including the separately labeled
  illustrative E18 simulation. Receipt completion is not a scientific pass.
- E08's educational 28-population fly-inspired motif reached 48% in the
  sequence-memory control versus 100% for the conventional GRU; this is a
  negative result for that topology on this task, not a biological claim.
- E13 compared four frozen model files on 150 inputs each. Packed C99 and WASM
  matched all 600 reference decisions on those traces; this is action parity,
  not a universal accuracy claim. The teacher's C99 FP32 path matched actions
  but reached 1.144e-5 maximum logit error, above the 1e-5 target.
- E17's original six artifacts fit their byte ceilings but are experimental.
  The first build warned about f16 scale underflow on tiny/zero weights. Keep
  that run's artifacts, and use the scale-floor recheck to track the fix.
- E18 used preset probabilities. Use the E20 executed synthetic ledger task
  to judge what was actually measured; the frozen policy did not improve it.
- E19 is a reproducibility manifest produced locally, not an independent
  replication. The rebuilt Windows CLI is retained alongside the existing
  binary instead of replacing it.
