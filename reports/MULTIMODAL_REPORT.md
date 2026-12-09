# Multimodal Representation Alignment & Predictive Consensus Report (`E05`)

## 1. Zero-Shot Frozen Readout Transfer vs Newly Trained Unconstrained Readout Invariance
- **Zero-Shot Frozen Image Readout (`Audio -> Image`):**
  - Unaligned: `18.00%`
  - Orthogonal Procrustes: `51.00%`
  - Truncated Rank-8 Procrustes: `51.00%`
  - Linear CKA: `0.7469` -> `0.7469` | Top CCA Corr: `0.5247`
- **Newly Trained Unconstrained Linear Readout Rotation Invariance:**
  - Accuracy before rotation: `55.50%` vs after orthogonal rotation: `55.50%` (`max |Δlogit| = 6.35e-10`).

## 2. Calibrated Confidence-Weighted Predictive Consensus ($z_{\text{fused}}$)
- Unimodal test accuracies: `{"audio": 0.515, "image": 0.75, "motion": 0.495, "spatial": 0.83, "text": 0.54}`
- Clean multimodal fusion accuracy: `87.00%`
- Held-out Missing (`Image` + `Text`) + Corrupted (`Audio`) combination:
  - Confidence-weighted $z_{\text{fused}}$: `77.00%`
  - Unweighted mean control: `68.00%`
- Cross-modal conflict detector score (clean vs shuffled contradictory pairs): `0.1552` vs `0.2184`.
