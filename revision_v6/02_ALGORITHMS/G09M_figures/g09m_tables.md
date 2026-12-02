# G09-M tables (VM runs, S20261115-01)

## Table 1. M-A / M-B structure

| check | value | gate |
|---|---|---|
| sympy identities (126 monomials, degree <= 5) | nonzero differences 0 | True |
| He(z) -> chi(y) two routes | 1.8e-15 | True |
| submitted generator: off-grade blocks (rel, max) | 1.7e-16 | True |
| force = a + Gamma/2 (source form), rel max | 1.1e-16 | trace convention: source |
| spec form (+ tr H/4), rel at P2 | 0.278 | spec Eq. 2.1 corrected |
| rotation B (grade-1 block) | +JH | |
| Sym^K(e^tC) vs expm(t Gamma_K), K <= 4, rel max | 2.3e-15 | True |
| B_2 polys vs submitted frame; Gram - I/2 | 0.0e+00; 2.2e-16 | True |
| Liouville factorisation / physical block vs u-space | 1.6e-17 / 2.9e-16 | True |

## Table 2. M-C reproduction (dt 0.05, T 0.2, tol 0.0125)

| case | spec | VM | deviation | births |
|---|---|---|---|---|
| K2_unadapted (rule a) | 0.066494673 | 0.0664946732 | +1.9e-10 | 0 |
| K2_adaptive (rule a) | 0.0076614405 | 0.0076614405 | -1.7e-11 | 1 |
| K4_unadapted (rule a) | 0.38169195 | 0.3816919536 | +3.6e-09 | 0 |
| K4_adaptive (rule a) | 0.04607286 | 0.0460728603 | +2.5e-10 | 3 |
| K4_adaptive (rule b) | 0.04607286 | 0.0348281855 | -1.1e-02 | 3 |

S7 (total-degree shells): trace drift M=1 -0.00441496 (spec -0.00441); M=1 error 0.00765162 -> QLQ 0.19903215; M=3 0.000107828 -> QLQ 0.139847. C-EQ: identical birth sequences, lift deviation 1.1e-16.

## Table 3. M-D D1 tolerance refinement (dt 0.05; error at T = 0.2 / 0.5 / 1; modes at T = 1)

| K | rule | tol | e(0.2) | e(0.5) | e(1) | modes |
|---|---|---|---|---|---|---|
| 2 | a | 1.25e-02 | 7.66e-03 | 4.67e-02 | 1.48e-01 | 3 |
| 2 | a | 6.25e-03 | 7.66e-03 | 4.13e-02 | 8.92e-02 | 5 |
| 2 | a | 3.13e-03 | 7.66e-03 | 1.68e-02 | 4.71e-02 | 9 |
| 2 | a | 1.56e-03 | 3.03e-03 | 1.08e-02 | 2.56e-02 | 14 |
| 2 | a | 7.81e-04 | 1.47e-03 | 6.41e-03 | 1.38e-02 | 18 |
| 2 | a | 3.91e-04 | 1.47e-03 | 3.58e-03 | 1.02e-02 | 20 |
| 2 | b | 1.25e-02 | 7.66e-03 | 4.67e-02 | 1.48e-01 | 3 |
| 2 | b | 6.25e-03 | 7.66e-03 | 4.13e-02 | 8.40e-02 | 7 |
| 2 | b | 3.13e-03 | 7.66e-03 | 1.68e-02 | 4.51e-02 | 9 |
| 2 | b | 1.56e-03 | 3.03e-03 | 9.91e-03 | 2.32e-02 | 14 |
| 2 | b | 7.81e-04 | 1.47e-03 | 5.65e-03 | 1.21e-02 | 20 |
| 2 | b | 3.91e-04 | 1.04e-03 | 2.84e-03 | 6.58e-03 | 24 |
| 2 | static M=0 | - | 6.65e-02 | 1.64e-01 | 3.14e-01 | 1 |
| 2 | static M=1 | - | 7.65e-03 | 4.64e-02 | 1.69e-01 | 3 |
| 2 | static M=2 | - | 8.62e-04 | 1.27e-02 | 8.47e-02 | 6 |
| 2 | static M=3 | - | 1.08e-04 | 3.85e-03 | 4.61e-02 | 10 |
| 2 | static M=4 | - | 1.38e-05 | 1.20e-03 | 2.59e-02 | 15 |
| 2 | static M=5 | - | 1.73e-06 | 3.66e-04 | 1.45e-02 | 21 |
| 2 | static M=6 | - | 2.09e-07 | 1.08e-04 | 7.90e-03 | 28 |
| 4 | a | 1.25e-02 | 4.61e-02 | 1.13e-01 | 2.65e-01 | 14 |
| 4 | a | 6.25e-03 | 4.14e-02 | 7.23e-02 | 1.62e-01 | 20 |
| 4 | a | 3.13e-03 | 4.14e-02 | 6.23e-02 | 1.49e-01 | 21 |
| 4 | a | 1.56e-03 | 4.14e-02 | 6.23e-02 | 1.49e-01 | 21 |
| 4 | a | 7.81e-04 | 4.14e-02 | 6.23e-02 | 1.49e-01 | 21 |
| 4 | a | 3.91e-04 | 4.14e-02 | 6.23e-02 | 1.49e-01 | 21 |
| 4 | b | 1.25e-02 | 3.48e-02 | 9.64e-02 | 2.49e-01 | 16 |
| 4 | b | 6.25e-03 | 1.66e-02 | 4.86e-02 | 1.15e-01 | 26 |
| 4 | b | 3.13e-03 | 1.33e-02 | 2.78e-02 | 5.98e-02 | 33 |
| 4 | b | 1.56e-03 | 8.60e-03 | 1.56e-02 | 3.25e-02 | 42 |
| 4 | b | 7.81e-04 | 7.40e-03 | 1.03e-02 | 1.77e-02 | 49 |
| 4 | b | 3.91e-04 | 7.13e-03 | 8.07e-03 | 1.09e-02 | 58 |
| 4 | static M=0 | - | 3.82e-01 | 8.70e-01 | 1.31e+00 | 1 |
| 4 | static M=1 | - | 1.01e-01 | 5.35e-01 | 1.24e+00 | 3 |
| 4 | static M=2 | - | 2.18e-02 | 2.76e-01 | 1.07e+00 | 6 |
| 4 | static M=3 | - | 4.08e-03 | 1.25e-01 | 8.67e-01 | 10 |
| 4 | static M=4 | - | 6.84e-04 | 5.13e-02 | 6.55e-01 | 15 |
| 4 | static M=5 | - | 1.05e-04 | 1.93e-02 | 4.65e-01 | 21 |
| 4 | static M=6 | - | 1.49e-05 | 6.79e-03 | 3.11e-01 | 28 |

## Table 4. M-D D2 time step (T = 1; tol 0.0125 fixed, or rate form 0.25 dt)

| K | dt | e (a) | modes | e (c, two-level) | e (a, rate tol) | modes | top-1 agree | dt‖L‖ | bound viol. |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.025 | 3.14e-01 | 1 | 3.14e-01 | 1.44e-01 | 3 | 40/40 | 0.00 | 0/80 |
| 2 | 0.05 | 1.48e-01 | 3 | 1.41e-01 | 1.48e-01 | 3 | 20/20 | 0.10 | 0/61 |
| 2 | 0.1 | 9.32e-02 | 4 | 8.62e-02 | 1.55e-01 | 3 | 9/10 | 0.20 | 0/33 |
| 2 | 0.2 | 6.61e-02 | 6 | 6.61e-02 | 1.72e-01 | 2 | 5/5 | 0.67 | 0/19 |
| 4 | 0.025 | 4.61e-01 | 9 | 4.52e-01 | 2.40e-01 | 16 | 34/40 | 0.21 | 0/231 |
| 4 | 0.05 | 2.65e-01 | 14 | 2.42e-01 | 2.65e-01 | 14 | 16/20 | 0.43 | 0/121 |
| 4 | 0.1 | 3.72e-01 | 11 | 3.84e-01 | 3.72e-01 | 11 | 8/10 | 0.78 | 0/51 |
| 4 | 0.2 | 5.90e-01 | 6 | 5.90e-01 | 5.90e-01 | 6 | 5/5 | 1.25 | 0/20 |

## Table 5. M-D D3-D6 (rule b unless stated; error at T = 1, modes)

| case | tol | e(1) | modes |
|---|---|---|---|
| D3 K2 with_removal_tol10 (removals 0) | 3.13e-03 | 4.514e-02 | 9 |
| D3 K2 with_removal_tol1 (removals 0) | 3.13e-03 | 4.514e-02 | 9 |
| D3 K2 with_removal_x10 (removals 20) | 3.13e-03 | 3.133e-01 | 1 |
| D3 K2 without (removals 0) | 3.13e-03 | 4.514e-02 | 9 |
| D3 K4 with_removal_tol10 (removals 0) | 3.13e-03 | 5.976e-02 | 33 |
| D3 K4 with_removal_tol1 (removals 0) | 3.13e-03 | 5.976e-02 | 33 |
| D3 K4 with_removal_x10 (removals 20) | 3.13e-03 | 4.778e-01 | 8 |
| D3 K4 without (removals 0) | 3.13e-03 | 5.976e-02 | 33 |
| K2_lam0.05 | 1.25e-02 | 3.22e-02 | 1 |
| K2_lam0.05 | 1.56e-03 | 1.47e-02 | 2 |
| K2_lam0.05 | 3.91e-04 | 3.01e-03 | 4 |
| K2_lam0.25 | 1.25e-02 | 1.60e-01 | 1 |
| K2_lam0.25 | 1.56e-03 | 2.05e-02 | 8 |
| K2_lam0.25 | 3.91e-04 | 5.64e-03 | 15 |
| K2_lam0.5 | 1.25e-02 | 1.48e-01 | 3 |
| K2_lam0.5 | 1.56e-03 | 2.32e-02 | 14 |
| K2_lam0.5 | 3.91e-04 | 6.58e-03 | 24 |
| K2_lam1.0 | 1.25e-02 | 1.85e-01 | 8 |
| K2_lam1.0 | 1.56e-03 | 2.57e-02 | 30 |
| K2_lam1.0 | 3.91e-04 | 7.84e-03 | 47 |
| K4_lam0.05 | 1.25e-02 | 1.05e-01 | 10 |
| K4_lam0.05 | 1.56e-03 | 2.51e-02 | 18 |
| K4_lam0.05 | 3.91e-04 | 8.59e-03 | 24 |
| K4_lam0.25 | 1.25e-02 | 2.43e-01 | 10 |
| K4_lam0.25 | 1.56e-03 | 2.88e-02 | 28 |
| K4_lam0.25 | 3.91e-04 | 1.02e-02 | 39 |
| K4_lam0.5 | 1.25e-02 | 2.49e-01 | 16 |
| K4_lam0.5 | 1.56e-03 | 3.25e-02 | 42 |
| K4_lam0.5 | 3.91e-04 | 1.09e-02 | 58 |
| K4_lam1.0 | 1.25e-02 | 2.37e-01 | 35 |
| K4_lam1.0 | 1.56e-03 | 3.96e-02 | 72 |
| K4_lam1.0 | 3.91e-04 | 1.36e-02 | 99 |
| narrow_w0.25 | 1.25e-02 | 3.04e-01 | 52 |
| narrow_w0.25 | 1.56e-03 | 1.48e-01 | 127 |
| narrow_w0.25 | 3.91e-04 | 1.38e-01 | 157 |
| strong_kappa3 | 1.25e-02 | 1.39e-01 | 7 |
| strong_kappa3 | 1.56e-03 | 4.12e-02 | 41 |
| strong_kappa3 | 3.91e-04 | 2.69e-02 | 62 |
| D6 rotation K2 rule a | 1.25e-02 | 1.69e-01 | 5 |
| D6 rotation K2 rule a | 3.91e-04 | 1.10e-02 | 21 |
| D6 rotation K2 rule b | 1.25e-02 | 1.69e-01 | 5 |
| D6 rotation K2 rule b | 3.91e-04 | 6.36e-03 | 27 |
| D6 rotation K4 rule a | 1.25e-02 | 2.63e-01 | 14 |
| D6 rotation K4 rule a | 3.91e-04 | 1.43e-01 | 21 |
| D6 rotation K4 rule b | 1.25e-02 | 2.46e-01 | 16 |
| D6 rotation K4 rule b | 3.91e-04 | 1.10e-02 | 57 |

## Table 6. Registered criteria

| criterion | rule a | rule b |
|---|---|---|
| M-D (a) | False | True |
| M-D (b) | True | True |
| M-D (c) | True | True |
| M-D (d) | True | True |
| M-D ratios max | 0.562 | 0.084 |
| M-D wins vs static | [36, 36] | [34, 36] |

Norm drift max 1.3e-15; grid change max 5.6e-16; removal ledger 2.2e-16; bound violations 0/616; E1 1.55e-15 (registered <= 1e-15: False).

Labels: PROVED MATHEMATICS PASS; TOY NUMERICAL PASS; DYNAMIC ADAPTIVITY PARTIAL; falsifiers (i) True, (ii) True.
