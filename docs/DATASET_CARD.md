# Dataset Card — SONAPSE-SUPERMIX-AION

## 1. SUPERMIX Dataproject Provenance Audit
- **Audited GitHub `main` (`950ad8e`, v31):** `268202` rows across `38` public configurations.
- **Local Machine Checkout Inspection (Read-Only):** Present=`True`, verified non-staging rows=`150724` across `29` configuration directories (corresponding to snapshot v22). Both counts are documented transparently rather than conflated.

## 2. AION-Specific Provenance-Tracked Benchmark Datasets (`CC0-1.0`)
`{
  "contextual_copy_qa": {
    "license": "CC0-1.0",
    "path": "contextual_copy_qa.jsonl",
    "rows": 96,
    "sha256": "08c2f5739a133ca6762668cab89f7495f193e16f9e6659817c8b455aad9a4ece"
  },
  "exact_compositional": {
    "license": "CC0-1.0",
    "path": "exact_compositional.jsonl",
    "rows": 220,
    "sha256": "18b95d5f73c2ac865c67e0da77bc3ea214f7fe7a20550c0ee778a4d5e195ba24"
  },
  "lexical_controlled": {
    "license": "CC0-1.0",
    "path": "lexical_controlled.jsonl",
    "rows": 14,
    "sha256": "6ca424e56f93d5662c658011e7f1f9897a2dfc6013d2c12722bfd63cc7829820"
  }
}`

## 3. Leakage & Shortcut Controls
- Group/seed range partition before generation (`TRAIN0=0`, `VAL0=1,000,000`, `TEST0=2,000,000`).
- Split-disjoint entity pools for `contextual_copy_qa` and counterfactual answer balancing (`50%` override flip).
- Explicit zero-character-trigram-overlap lexical stratum (`trigram_jaccard == 0.0`) alongside surface-overlap stratum.
- Held-out longer-than-training (`3..5` hop vs `2` hop) compositions in `exact_compositional`.
