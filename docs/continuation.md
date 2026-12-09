# AION continuation, 9 December 2026

- **E03:** Fixed CPU cached-decoding mismatch using the same single-token
  projection shape as incremental decoding. Training retains its batched
  projection. The historical failed receipt is unchanged. The new receipt
  records zero prefill/decode error, unchanged zero future leakage, and the
  remaining approximately 1.53e-5 difference for the alternative cyclic and
  Jacobi schedules versus the exact sequential path. It is not a speed claim.
- **E06–E07:** The memory audit used to read an empty episodic store. It now
  creates eviction pressure and counts empty retrievals as misses. All 3 target
  entries were recalled after consolidation. Added paired fact edits that keep
  the entity, query and override flag fixed. Each of the three pointer models
  got both sides right in 24/24 pairs, and each no-pointer baseline got 0/24.
  The synthetic split contains repeated templates and only four held-out
  entity names; 24 pairs are not 24 independent real-world examples.
- **E18/E20:** The original preset-probability simulation is explicitly
  illustrative. In the executable synthetic cutoff replacement, the frozen
  policy fetched no secondary records, tying OCR-only at 559/640 correct
  verdicts while adding 2,112 dense MACs per case. Visible-flag/near-boundary
  triage got 619/640 using 437 fetches; always reconciling got 640/640 using
  640 fetches. Report second-source rows separately from neural compute.
  Do not promote the frozen policy for this task.
- **Observatory:** Fixed Python template generation, JavaScript boot parsing,
  and stale Sentinel, intervention trace, PICO, and Rhizome API calls.
  Counterfactual branches use separate controller copies and cannot advance
  the live episode or consume its compute budget. Compression now separates
  same-input parity from each policy's closed-loop run.
