# G12-F summary (registration 02_ALGORITHMS/G12F_REGISTRATION.md)

Units 393/393; platforms {'win32': 393}; fingerprints {'061323358481187a': 393}; non-finite 0; trace violations 0; infrastructure **PASS**.

**Resolved 4/5** (I improves, E within 0.005, N correction negligible, W regression, U unresolved, X tail failed); PBME consistency PASS; h refinement PASS.

| P0 | t | QCLE | PBME ref ± SE (N) | mean correction ± SE (N) | CCT − QCLE ± SE | PBME − QCLE | label 95 % / Bonf (5) | tail top-1 / n99 | consistency z | G12-E label |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 3000 | 0.5115 | 0.5056 ± 0.0003 (2,000,000) | -0.0029 ± 0.0014 (48,000) | -0.0088 ± 0.0014 | -0.0059 | U / U | 0.1% / 31973 | -0.61 | U |
| 10 | 3600 | 0.0466 | 0.0181 ± 0.0001 (2,000,000) | +0.0318 ± 0.0027 (48,000) | +0.0032 ± 0.0027 | -0.0285 | I / I | 0.0% / 34184 | -1.13 | U |
| 10 | 2400 | 0.1609 | 0.1550 ± 0.0002 (2,000,000) | +0.0035 ± 0.0007 (12,000) | -0.0024 ± 0.0007 | -0.0059 | I / I | 1.3% / 2247 | -0.33 | U |
| 20 | 1200 | 0.0734 | 0.0732 ± 0.0001 (2,000,000) | +0.0004 ± 0.0001 (6,000) | +0.0002 ± 0.0002 | -0.0003 | E / E | 4.3% / 769 | +0.30 | U |
| 20 | 1500 | 0.7242 | 0.7323 ± 0.0003 (2,000,000) | -0.0083 ± 0.0010 (6,000) | -0.0001 ± 0.0011 | +0.0082 | I / I | 0.3% / 4422 | +0.31 | U |

## h refinement

- P10 t=3000 group A: mean dO(h)-dO(h/2) -2.7e-07, O 3.4e-08, threshold 3.5e-04: PASS
- P10 t=3600 group A: mean dO(h)-dO(h/2) -2.0e-07, O 1.4e-08, threshold 6.8e-04: PASS
- P10 t=2400 group B: mean dO(h)-dO(h/2) -5.0e-09, O -7.9e-09, threshold 1.7e-04: PASS
- P20 t=1200 group C: mean dO(h)-dO(h/2) -2.1e-10, O -3.2e-09, threshold 1.0e-04: PASS
- P20 t=1500 group C: mean dO(h)-dO(h/2) -2.0e-08, O -1.5e-08, threshold 2.6e-04: PASS
