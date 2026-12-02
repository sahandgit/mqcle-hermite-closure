# G09-O tables (VM runs, S20261115-03)

## O2 short-time orders (deterministic quadrature L1 vs exact)

| observable | class | max floor | order PBME | order CCT | (max-floor rule: PBME / CCT) | E_PBME(0.0125) | E_CCT(0.0125) | E_PBME(0.4) | E_CCT(0.4) |
|---|---|---|---|---|---|---|---|---|---|
| Sz*1 | integrated | 1.0e-12 | 5.95 | 11.4 | 5.95 / 11.4 | 9.21e-15 | 5.55e-16 | 9.95e-06 | 1.13e-10 |
| Sx*1 | integrated | 9.6e-12 | 4 | 9.65 | 4 / 9.65 | 5.86e-10 | 8.91e-16 | 5.60e-04 | 1.15e-08 |
| Sy*1 | integrated | 1.9e-12 | 5.01 | 10.2 | 5 / 10.2 | 5.88e-12 | 3.64e-16 | 1.81e-04 | 4.47e-09 |
| Sz*R | position | 5.4e-12 | 2 | 9.67 | 2 / 9.67 | 2.34e-05 | 4.44e-16 | 2.31e-02 | 9.66e-09 |
| psi0*R | position | 1.0e-12 | 2 | below floor | 2 / — | 1.17e-05 | 1.11e-15 | 1.18e-02 | 7.75e-11 |
| Sz*cosP | momentum | 1.2e-04 | 0.957 | 3.06 | 1.3 / — | 1.29e-03 | 3.30e-08 | 6.41e-02 | 2.16e-03 |
| Sz*sinP | momentum | 1.1e-04 | 1.01 | 3.06 | 0.771 / — | 2.62e-03 | 6.77e-08 | 6.70e-02 | 1.24e-03 |
| psi0*cosP | momentum | 1.2e-04 | 0.936 | 3.72 | 1.07 / — | 6.23e-04 | 2.06e-08 | 5.67e-02 | 1.84e-03 |
| psi0*sinP | momentum | 1.5e-04 | 1.02 | 3.07 | 0.985 / — | 1.32e-03 | 4.33e-08 | 2.45e-02 | 5.43e-04 |
| psi4*P2 | density | 5.3e-07 | 0.965 | 2 | 0.965 / 2 | 1.69e-01 | 5.06e-04 | 5.42e+00 | 4.81e-01 |

## O3 Monte Carlo vs deterministic (max |z| per time and sampler; median s.e. ratio CCT/PBME)

| t | sampler | max abs z (PBME) | max abs z (CCT) | median s.e. ratio |
|---|---|---|---|---|
| 0.4 | standard | 1.69 | 1.87 | 1.00 |
| 0.4 | signopt | 1.75 | 1.81 | 1.00 |
| 1.6 | standard | 2.48 | 2.53 | 1.11 |
| 1.6 | signopt | 1.73 | 1.71 | 1.11 |

## Errors vs exact at longer times (det. L1 at 1.6; Monte Carlo N = 2400 otherwise; ± s.e.)

| t | observable | exact | PBME error | CCT error |
|---|---|---|---|---|
| 1.6 | Sz*1 | 0.5491 | 5.62e-03 ± 0.0e+00 | 4.35e-05 ± 0.0e+00 |
| 1.6 | Sz*R | -0.2793 | 1.86e-01 ± 0.0e+00 | 5.99e-03 ± 0.0e+00 |
| 1.6 | Sz*sinP | -0.4218 | 1.49e-01 ± 0.0e+00 | 2.04e-02 ± 0.0e+00 |
| 1.6 | psi0*cosP | -0.1537 | 1.86e-02 ± 0.0e+00 | 1.42e-02 ± 0.0e+00 |
| 1.6 | psi4*P2 | 0.0000 | 4.79e+01 ± 0.0e+00 | 3.55e+00 ± 0.0e+00 |
| 0.8 | Sz*1 | 0.8342 | 3.04e-02 ± 6.6e-02 | 3.00e-02 ± 6.6e-02 |
| 0.8 | Sz*R | 0.6539 | 1.25e-01 ± 5.2e-02 | 4.96e-02 ± 5.3e-02 |
| 0.8 | Sz*sinP | -0.5814 | 5.61e-02 ± 4.8e-02 | 3.18e-02 ± 5.6e-02 |
| 0.8 | psi0*cosP | 0.4243 | 1.82e-01 ± 5.0e-02 | 8.78e-02 ± 5.9e-02 |
| 0.8 | psi4*P2 | 0.0000 | 2.79e+01 ± 1.3e+01 | 1.96e+00 ± 9.2e+00 |
| 1.6 | Sz*1 | 0.5491 | 5.76e-02 ± 5.2e-02 | 5.47e-02 ± 5.2e-02 |
| 1.6 | Sz*R | -0.2793 | 7.27e-02 ± 8.0e-02 | 1.15e-01 ± 7.6e-02 |
| 1.6 | Sz*sinP | -0.4218 | 1.42e-01 ± 3.2e-02 | 2.07e-02 ± 4.5e-02 |
| 1.6 | psi0*cosP | -0.1537 | 3.48e-02 ± 4.8e-02 | 3.93e-02 ± 6.3e-02 |
| 1.6 | psi4*P2 | 0.0000 | 2.69e+01 ± 1.4e+01 | 1.93e+01 ± 7.3e+00 |
| 3.142 | Sz*1 | 0.1313 | 1.18e-01 ± 6.0e-02 | 1.55e-02 ± 1.1e-01 |
| 3.142 | Sz*R | -1.0623 | 4.13e-01 ± 2.3e-01 | 2.05e-01 ± 4.0e-01 |
| 3.142 | Sz*sinP | -0.3393 | 7.82e-03 ± 4.4e-02 | 1.22e-01 ± 1.2e-01 |
| 3.142 | psi0*cosP | 0.6319 | 1.30e-01 ± 4.9e-02 | 4.31e-02 ± 1.1e-01 |
| 3.142 | psi4*P2 | 0.0000 | 1.50e+00 ± 1.9e+00 | 1.18e+01 ± 1.5e+01 |
| 6.283 | Sz*1 | 0.2679 | 1.26e-01 ± 6.4e-02 | 4.28e-01 ± 7.9e+00 |
| 6.283 | Sz*R | -0.1264 | 3.29e-01 ± 1.0e-01 | 4.47e+01 ± 2.3e+01 |
| 6.283 | Sz*sinP | -0.0183 | 8.56e-03 ± 5.1e-02 | 4.60e+00 ± 2.5e+01 |
| 6.283 | psi0*cosP | 0.4600 | 1.43e-01 ± 3.8e-02 | 1.56e+01 ± 2.0e+01 |
| 6.283 | psi4*P2 | 0.0000 | 7.80e+00 ± 4.0e+00 | 3.90e+03 ± 3.1e+03 |

Conservation: trace correction max |dO| 0.0e+00; trace drift 1.1e-15; dt/node change (t ≤ 0.4) 2.8e-12; Monte Carlo dt change at 1.6 7.5e-08.

```
{
 "O0": {
  "O0a": true,
  "O0b": true,
  "O0c": true
 },
 "O1": {
  "O1_quantum_basis": true,
  "O1_qcle_pop": true,
  "O1_qcle_mom": true
 },
 "O2": true,
 "O3": true,
 "O4": true,
 "O5": true
}
```
