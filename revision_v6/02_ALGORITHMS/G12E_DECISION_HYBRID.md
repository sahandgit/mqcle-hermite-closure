# G12-E decision: hybrid CCT reporting (S20261120-02)

Researcher decision (2026-11-20 20:14 Toronto): "Okay. Then, we can use both of these. Exact CCT for high momenta and the other
one for the low momenta if useful."  Basis: G12-E result (`13_PIPELINE_RESULTS/g12e/`, STATE `b745e18c…`) and G12-D.

## Reporting rule (reference-free, per momentum; fixed before any manuscript text)
* At each P0, use the exact-density CCT (G12-D, CCT = r11 + Δ̄) if its tail certificate (top-1 share ≤ 0.10, n99 ≥ 0.05 N)
  passes at every gate time; otherwise use PF-CCT with the primary shell n1* = 3/2 (G12-E).
* Result: PF-CCT at P10 and P20 (exact-density certificate fails at P10 all times and P20 t = 3000); exact-density CCT at
  P30, P40, P70, P100.  The same split follows from the dwell diagnostics (no dwell tail at P0 ≥ 30), which do not use the
  reference.  The certificate thresholds were read off the G12-D data; this is stated as post hoc.
* Not allowed: switching representation per cell or per observable according to agreement with QCLE.
* Both representations converge to the same exact QCLE; they are different first-order truncations, so the paper states which
  one is used at each momentum.

## What is reported with it
* P10/P20: PF-PBME and PF-CCT (primary) with the registered labels (P10 U, U, U, I; P20 U, U, I, I), tail certificates, the
  n1*-spread test (reduction at 6 of 8 cells, no growth), S1/S2 stability, and the exact-density failure (labels X) as evidence.
* Limitations, stated explicitly: first-order remainder at low momentum (P10 t = 3600: +0.018 ± 0.008; P20 t = 3000:
  −0.014 ± 0.002; common to all shells); n1* = 2 resolved regression at P20 t = 1800; coherences unresolved; the registered
  interpretation of G12-E is "undetermined".
* P30–P100: G12-D exact-density CCT with its original R2 labels (unchanged) and, side by side, the post-hoc joint-region labels.
