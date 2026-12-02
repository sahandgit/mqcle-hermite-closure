### Table P. Logged experiment runs (host `claude`, Linux VM; 2 threads; per-run limits 120 s, 2 GB; table-generation runs excluded)

| stage | runs | DONE | not DONE (preserved) | max wall [s] | max peak RSS [MB] |
|---|---|---|---|---|---|
| A | 1 | 1 | - | 10.7 | 265 |
| B | 9 | 9 | - | 61.9 | 1105 |
| C | 5 | 5 | - | 43.4 | 306 |
| DE | 26 | 25 | DE_Ewidth_0.0625 (RUNNING) | 67.3 | 1042 |
| F | 8 | 8 | - | 45.6 | 478 |
| G | 23 | 23 | - | 26.2 | 1048 |
| audit | 1 | 1 | - | 1.1 | 75 |

### Table A. Stage A identities

| check | PASS | residual / value |
|---|---|---|
| A1 force system, wave equation, symbol, rotation (SymPy) | True | exact 0 |
| A2 G_H,j B_u = B_u G_j and exp-intertwining, 11 Hermite modes, submitted generator | True | 1.8e-15 |
| A3 spectrum of Gamma = squared singular values; symbol vs FFT | True | 1.6e-14 |
| A4 closed-form multiplier vs expm and reference.py | True | 1.3e-14 |
| A5 reconstruction identity; stable sinc limits at w -> 0 | True | 4.3e-15 |
| A6 Poisson kernel: constants, plane waves (w t <= 45.7), Gaussians; Bessel J0 check | True | 4.3e-15; 1.1e-16 |
| A7 unitarity / reversibility / semigroup | True | 1.2e-15 / 2.2e-15 / 7.3e-15 |
| A8 transverse (normal) component stationary | True | 4.5e-16 |
| A9 small-t Taylor remainder order | True | orders 3.994, 3.999, 4.000, 4.000 |
| A10 rank 0 / rank-1 channels / E4 bound (max diff/bound) | True | 0.0e+00 / 2.1e-15 / 0.99999 |
| A11 two-block product: antisymmetric u-u block (single block) | True | 1.536 (0) |

### Table B1. Fixed-order wave-kernel quadrature versus exact Fourier reference (relative max error)

| geometry | t | rule | best error | nodes at best | nodes for error < 1e-12 |
|---|---|---|---|---|---|
| iso | 0.5 | uniform | 2.0e-15 | 4096 | 1024 |
| iso | 0.5 | geometric | 2.0e-15 | 4096 | 1024 |
| iso | 2.0 | uniform | 2.6e-15 | 9216 | 9216 |
| iso | 2.0 | geometric | 2.5e-15 | 9216 | 9216 |
| iso | 8.0 | uniform | 5.5e-09 | 65536 | not reached |
| iso | 8.0 | geometric | 8.2e-15 | 147456 | 16384 |
| aniso_rot30 | 0.5 | uniform | 1.4e-15 | 4096 | 1024 |
| aniso_rot30 | 0.5 | geometric | 1.4e-15 | 4096 | 1024 |
| aniso_rot30 | 2.0 | uniform | 3.0e-15 | 9216 | 9216 |
| aniso_rot30 | 2.0 | geometric | 2.7e-15 | 9216 | 9216 |
| aniso_rot30 | 8.0 | uniform | 2.6e-11 | 65536 | not reached |
| aniso_rot30 | 8.0 | geometric | 1.8e-14 | 65536 | 65536 |
| near_singular | 0.5 | uniform | 1.5e-15 | 4096 | 1024 |
| near_singular | 0.5 | geometric | 1.6e-15 | 4096 | 1024 |
| near_singular | 2.0 | uniform | 3.8e-15 | 9216 | 9216 |
| near_singular | 2.0 | geometric | 3.8e-15 | 9216 | 9216 |
| near_singular | 8.0 | uniform | 6.1e-13 | 65536 | 65536 |
| near_singular | 8.0 | geometric | 1.8e-14 | 147456 | 65536 |

### Table B2. Adaptive evaluation versus propagation time (tol 1e-10)

| t | rule | max error | evaluations / point | seconds |
|---|---|---|---|---|
| 1.0 | geometric | 2.3e-13 | 4161 | 0.16 |
| 1.0 | uniform | 2.3e-13 | 4161 | 0.14 |
| 4.0 | geometric | 7.1e-15 | 22667 | 0.72 |
| 4.0 | uniform | 7.1e-15 | 32139 | 0.86 |
| 16.0 | geometric | 2.5e-14 | 14598 | 0.62 |
| 16.0 | uniform | 1.5e-01 | 278961 | 13.18 |

### Table B3. Ladder indicator eta_Q: achieved error versus requested tolerance

| geometry | tol | mode | max error | fraction > tol | max err/eta | evaluations / point |
|---|---|---|---|---|---|---|
| iso | 0.0001 | iso | 1.6e-05 | 0.0 | 2.1e-01 | 5861 |
| iso | 1e-06 | iso | 9.1e-10 | 0.0 | 1.8e-03 | 9829 |
| iso | 1e-08 | iso | 2.1e-12 | 0.0 | 9.1e-01 | 11961 |
| iso | 1e-10 | iso | 3.9e-15 | 0.0 | 2.5e+00 | 18858 |
| iso | 1e-12 | iso | 2.6e-15 | 0.0 | 6.7e+00 | 21735 |
| iso | 0.0001 | aniso | 9.9e-05 | 0.0 | 1.6e+00 | 7459 |
| iso | 1e-06 | aniso | 9.6e-07 | 0.0 | 1.6e+00 | 13409 |
| iso | 1e-08 | aniso | 1.0e-08 | 0.0033333333333333335 | 1.6e+00 | 18547 |
| iso | 1e-10 | aniso | 9.9e-11 | 0.0 | 1.6e+00 | 26522 |
| iso | 1e-12 | aniso | 9.6e-13 | 0.0 | 1.1e+01 | 32927 |
| aniso_rot30 | 0.0001 | iso | 2.0e-05 | 0.0 | 4.3e-01 | 5387 |
| aniso_rot30 | 1e-06 | iso | 1.6e-09 | 0.0 | 3.6e-03 | 7980 |
| aniso_rot30 | 1e-08 | iso | 8.8e-12 | 0.0 | 3.9e-02 | 12080 |
| aniso_rot30 | 1e-10 | iso | 7.0e-15 | 0.0 | 4.4e+00 | 16224 |
| aniso_rot30 | 1e-12 | iso | 7.2e-15 | 0.0 | 2.7e+01 | 22489 |
| aniso_rot30 | 0.0001 | aniso | 9.7e-05 | 0.0 | 1.1e+00 | 6538 |
| aniso_rot30 | 1e-06 | aniso | 9.7e-07 | 0.0 | 1.1e+00 | 11762 |
| aniso_rot30 | 1e-08 | aniso | 9.3e-09 | 0.0 | 1.0e+00 | 16978 |
| aniso_rot30 | 1e-10 | aniso | 9.9e-11 | 0.0 | 2.1e+00 | 24226 |
| aniso_rot30 | 1e-12 | aniso | 9.9e-13 | 0.0 | 1.7e+01 | 33890 |
| near_singular | 0.0001 | iso | 1.3e-04 | 0.0033333333333333335 | 3.4e+00 | 4294 |
| near_singular | 1e-06 | iso | 2.6e-08 | 0.0 | 6.9e-02 | 6412 |
| near_singular | 1e-08 | iso | 2.2e-11 | 0.0 | 3.8e-03 | 10325 |
| near_singular | 1e-10 | iso | 3.3e-15 | 0.0 | 2.1e+00 | 13004 |
| near_singular | 1e-12 | iso | 7.6e-15 | 0.0 | 1.1e+01 | 19431 |
| near_singular | 0.0001 | aniso | 1.0e-04 | 0.0033333333333333335 | 1.2e+00 | 6591 |
| near_singular | 1e-06 | aniso | 9.6e-07 | 0.0 | 1.2e+00 | 11887 |
| near_singular | 1e-08 | aniso | 9.6e-09 | 0.0 | 1.0e+00 | 18596 |
| near_singular | 1e-10 | aniso | 9.7e-11 | 0.0 | 1.0e+00 | 22114 |
| near_singular | 1e-12 | aniso | 9.8e-13 | 0.0 | 3.7e+00 | 34426 |

### Table B4. Independent quadrature (QUADPACK dblquad) and the compact-support bump

| quantity | value |
|---|---|
| max abs difference of S_t f, CDAWP vs QUADPACK | 2.5e-14 |
| max abs difference of I_t f, CDAWP vs QUADPACK | 8.9e-14 |
| QUADPACK seconds per point (range) | 7.9-18.2 |
| CDAWP seconds per point (range) | 0.017-0.020 |
| bump: reference self-convergence 768 vs 1536 | 6.2e-07 |
| bump geometric n = 32 | 1.6e-03 (1024 nodes) |
| bump geometric n = 64 | 4.3e-05 (4096 nodes) |
| bump geometric n = 128 | 8.7e-07 (16384 nodes) |
| bump geometric n = 192 | 3.9e-08 (36864 nodes) |
| bump geometric-de n = 32 | 3.4e-03 (1024 nodes) |
| bump geometric-de n = 64 | 1.5e-04 (4096 nodes) |
| bump geometric-de n = 128 | 2.2e-06 (16384 nodes) |
| bump geometric-de n = 192 | 1.5e-07 (36864 nodes) |

### Table C1. Rank transition s2 -> 0 (no threshold switching)

| s2 | CDAWP vs Fourier | evals/pt | CDAWP(F) vs rank-1 channels | E4 bound (rel) | measured truncation (rel) | CDAWP(F1) vs channels |
|---|---|---|---|---|---|---|
| 1.0 | 2.1e-15 | 20192 | 5.6e-01 | 1.8e+00 | 9.6e-01 | 1.3e-11 |
| 0.3 | 1.9e-15 | 16001 | 2.8e-01 | 1.4e+00 | 5.4e-01 | 8.1e-15 |
| 0.1 | 7.7e-15 | 15553 | 9.0e-02 | 5.8e-01 | 2.0e-01 | 7.8e-15 |
| 0.03 | 6.9e-15 | 14837 | 2.8e-02 | 1.7e-01 | 6.2e-02 | 8.2e-15 |
| 0.01 | 8.3e-15 | 14943 | 9.5e-03 | 5.8e-02 | 2.1e-02 | 8.4e-15 |
| 0.001 | 8.6e-15 | 15755 | 9.5e-04 | 5.8e-03 | 2.1e-03 | 8.4e-15 |
| 0.0001 | 7.5e-15 | 14413 | 9.5e-05 | 5.8e-04 | 2.1e-04 | 7.0e-15 |
| 1e-06 | 7.7e-15 | 14335 | 9.5e-07 | 5.8e-06 | 2.1e-06 | 7.9e-15 |
| 0.0 | 7.6e-15 | 14137 | 7.7e-15 | 0.0e+00 | 0.0e+00 | 7.7e-15 |

### Table C2. Full four-component reconstruction on a full field (versus exact Fourier)

| t | points | evals/pt | rel L2 (all) | rel L2 rho11 / rho22 / coherence | trace drift | norm drift | n.u translation |
|---|---|---|---|---|---|---|---|
| 0.7 | 1869 | 13606 | 2.7e-10 | 1.5e-10 / 4.0e-10 / 2.9e-10 | 5.9e-11 | 2.3e-15 | 1.1e-16 |
| 1.6 | 3318 | 42719 | 1.3e-10 | 8.3e-11 / 2.1e-10 / 1.2e-10 | 9.0e-11 | 2.2e-16 | 1.1e-16 |

### Table C3. Reversibility and semigroup through a two-level evaluation tree (5 targets, t = 0.6)

| n (nodes per direction) | reversibility max abs | semigroup max abs | leaf points |
|---|---|---|---|
| 24 | 5.2e-07 | 4.0e-11 | 1664645 |
| 32 | 1.4e-10 | 1.5e-13 | 5253125 |

### Table D1. Benchmark suite: 60 cases (8 force configurations x 4 data families x T = 1, 3; bump at 6 forces)

| data family | cases | max rel error (points) | max rel error (cuts) | max coherence error | evals/pt (range) | nonconverged |
|---|---|---|---|---|---|---|
| bump | 12 | 7.8e-06 | 5.1e-06 | 1.8e-06 | 6696-196072 | 0 |
| gauss | 16 | 2.0e-13 | 8.5e-11 | 7.7e-15 | 3780-44096 | 0 |
| mixed | 16 | 2.0e-13 | 1.1e-10 | 4.6e-15 | 14396-203651 | 0 |
| signed | 16 | 3.9e-13 | 1.2e-10 | 2.9e-14 | 4234-62579 | 0 |

### Table D2. Signed structure of the exact solution (Gaussian data, ratios to the conserved trace)

| force | singular values | T | negative mass / trace | L1(u0) / trace | TV(u0) |
|---|---|---|---|---|---|
| generic_a | 0.924/0.493 | 1.0 | 0.201 | 1.402 | 3.09 |
| generic_a | 0.924/0.493 | 3.0 | 0.900 | 2.801 | 5.13 |
| generic_b | 1.64/0.27 | 1.0 | 0.115 | 1.229 | 2.88 |
| generic_b | 1.64/0.27 | 3.0 | 0.654 | 2.308 | 4.69 |
| ci_1_1 | 1/1 | 1.0 | 0.437 | 1.874 | 3.75 |
| ci_1_1 | 1/1 | 3.0 | 1.345 | 3.690 | 6.43 |
| ci_1_0.5 | 1/0.5 | 1.0 | 0.230 | 1.460 | 3.25 |
| ci_1_0.5 | 1/0.5 | 3.0 | 0.947 | 2.894 | 5.29 |
| ci_1_0.1 | 1/0.1 | 1.0 | 0.027 | 1.055 | 2.47 |
| ci_1_0.1 | 1/0.1 | 3.0 | 0.210 | 1.419 | 3.30 |
| ci_1_1_rot36 | 1/1 | 1.0 | 0.437 | 1.874 | 3.75 |
| ci_1_1_rot36 | 1/1 | 3.0 | 1.345 | 3.690 | 6.43 |
| ci_1_0.5_rot36 | 1/0.5 | 1.0 | 0.230 | 1.460 | 3.25 |
| ci_1_0.5_rot36 | 1/0.5 | 3.0 | 0.947 | 2.894 | 5.29 |
| ci_1_0.1_rot36 | 1/0.1 | 1.0 | 0.027 | 1.055 | 2.47 |
| ci_1_0.1_rot36 | 1/0.1 | 3.0 | 0.210 | 1.419 | 3.30 |

### Table D3. Full-field evaluation (all metrics from the CDAWP field versus the exact field)

| force | data | T | points | rel L2 | abs L1 error (all comps) | neg mass CDAWP / exact | TV CDAWP / exact |
|---|---|---|---|---|---|---|---|
| ci_1_0.5 | gauss | 3.0 | 3695 | 6.3e-11 | 1.2e-10 | 0.534807 / 0.534807 | 5.13332 / 5.13332 |
| ci_1_0.1_rot36 | mixed | 1.0 | 1363 | 1.1e-10 | 1.1e-10 | 0.001419 / 0.001419 | 1.82871 / 1.82871 |

### Table D4. PBME (closed-form fiber propagator, Weyl readout) versus the exact solution at the CI (1, 1)

| T | populations exact | populations PBME | rel L2 rho11 | rel L2 rho22 | rel L2 coherence | neg mass exact | neg mass PBME |
|---|---|---|---|---|---|---|---|
| 1.0 | 0.5089/0.0565 | 0.5089/0.0565 | 0.773 | 0.958 | 0.697 | 0.1303 | 0.0012 |
| 3.0 | 0.5089/0.0565 | 0.5089/0.0565 | 0.958 | 1.006 | 0.934 | 0.5355 | 0.0029 |

### Table E1. Narrow-width series (CI (1, 0.5), T = 2, sigma = 0.3 eps)

| eps | ref N | geometric max error (points / cut) | geometric evals/pt | uniform max error | uniform evals/pt | L1/trace | neg/trace | full-field points (est.) |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 192 | 6.2e-15 / 2.2e-15 | 9889 | 1.8e-15 | 10099 | 2.25 | 0.62 | 4.07e+03 |
| 0.5 | 384 | 8.5e-15 / 7.3e-15 | 22275 | 8.4e-15 | 31562 | 3.45 | 1.23 | 7.25e+03 |
| 0.25 | 512 | 8.1e-15 / 2.1e-13 | 19827 | 1.6e-14 | 96033 | 5.21 | 2.10 | 1.62e+04 |
| 0.125 | 1024 | 1.4e-14 / 2.6e-13 | 12905 | 1.5e-04 | 132611 | 7.72 | 3.36 | 4.46e+04 |
| 0.0625 | 1536 | 3.2e-14 / 2.1e-13 | 8952 | 7.7e-01 | 132193 | 11.30 | 5.15 | 1.43e+05 |

### Table E2. Signed oscillatory data cos(k0.x) Gaussian (geometric rule)

| k0 magnitude | max error | evals/pt | norm2 (conserved) | L1(u0) of exact | negative mass of exact | TV(u0) of exact |
|---|---|---|---|---|---|---|
| 4.0 | 2.2e-15 | 14441 | 0.3497 | 0.8335 | 0.2791 | 3.92 |
| 8.0 | 8.7e-15 | 17708 | 0.2836 | 0.5022 | 0.2353 | 4.30 |
| 16.0 | 3.5e-14 | 29996 | 0.2827 | 0.3844 | 0.1922 | 5.98 |
| 32.0 | 1.4e-13 | 55606 | 0.2827 | 0.3659 | 0.1829 | 8.68 |

### Table E3. eta_Q stress test (155 targets, tol_rel 1e-10, generic force, mixed data, T = 3)

| ladder start | max error | targets with error > tol | eta at worst target | order at worst | max err/eta (err > 1e-13) | evals/pt |
|---|---|---|---|---|---|---|
| start8 | 1.2e-08 | 3 | 9.3e-11 | 12 | 417.4 | 147367 |
| start16 | 1.1e-10 | 1 | 9.5e-11 | 48 | 1.2 | 150125 |

### Table F1. Strang splitting e^{tau Om/2} U_F(tau) e^{tau Om/2} versus exp[T(Om + i k.G)], T = 3

| n | tau | rel L2 (noncommuting) | observed order | rel L2 (commuting) |
|---|---|---|---|---|
| 1 | 3.0 | 5.5e-01 | - | 4.6e-16 |
| 2 | 1.5 | 3.1e-01 | 0.84 | 6.2e-16 |
| 4 | 0.75 | 6.0e-02 | 2.36 | 9.3e-16 |
| 8 | 0.375 | 1.2e-02 | 2.29 | 1.1e-15 |
| 16 | 0.1875 | 3.0e-03 | 2.03 | 9.6e-16 |
| 32 | 0.09375 | 7.4e-04 | 2.01 | 1.2e-15 |
| 64 | 0.046875 | 1.8e-04 | 2.00 | 4.9e-15 |
| 128 | 0.0234375 | 4.6e-05 | 2.00 | 4.7e-15 |

### Table F2. Exact evaluation tree for n steps (constant F, T = 1.2): leaf evaluations per target

| N_q | n | leaf evaluations / target | (N_q + 1)^n | seconds / target | max rel error |
|---|---|---|---|---|---|
| 144 | 1 | 145 | 145 | 0.000365 | 6.7e-04 |
| 144 | 2 | 21025 | 21025 | 0.0597 | 6.0e-06 |
| 144 | 3 | 3048625 | 3048625 | 5.2 | 6.4e-08 |
| 256 | 1 | 257 | 257 | 0.00031 | 1.4e-04 |
| 256 | 2 | 66049 | 66049 | 0.0684 | 6.5e-08 |
| 256 | 3 | 16974593 | 16974593 | 25.7 | 6.1e-11 |
| 576 | 1 | 577 | 577 | 0.00178 | 2.5e-07 |
| 576 | 2 | 332929 | 332929 | 0.279 | 3.0e-12 |

### Table F3. Force + rotation through the tree (b = (-0.1, 0, 0.3), T = 1.2) and changing force blocks

| case | nq | n / blocks | leaf / target | s / target | max rel error | splitting error of the symbol |
|---|---|---|---|---|---|---|
| force+rotation | 16 | 1 | 257 | 0.000952 | 1.9e-01 | 1.6e-01 |
| force+rotation | 16 | 2 | 66049 | 0.0695 | 2.8e-02 | 3.2e-02 |
| force+rotation | 16 | 3 | 16974593 | 25.6 | 1.2e-02 | 1.3e-02 |
| force+rotation | 20 | 1 | 401 | 0.000401 | 1.9e-01 | 1.6e-01 |
| force+rotation | 20 | 2 | 160801 | 0.133 | 2.8e-02 | 3.2e-02 |
| 3 changing blocks | 12 | 2 | 21025 | 0.0187 | 7.4e-06 | 0 (exact composition) |
| 3 changing blocks | 12 | 3 | 3048625 | 4.96 | 1.3e-06 | 0 (exact composition) |
| 3 changing blocks | 16 | 2 | 66049 | 0.0662 | 1.0e-07 | 0 (exact composition) |
| 3 changing blocks | 16 | 3 | 16974593 | 25.7 | 1.0e-08 | 0 (exact composition) |
| 3 changing blocks | 20 | 2 | 160801 | 0.142 | 5.8e-10 | 0 (exact composition) |

### Table F4. Controlled reconstruction (quintic spline on a sub-lattice; force + rotation, T = 1.2)

| steps | stride (h) | grid | s / step | quadrature nodes | rel L2 at T | symbol splitting error | local recon+quad loss | interpolation loss (off-lattice) |
|---|---|---|---|---|---|---|---|---|
| 1 | 3 (0.1406) | 65^2 | 8.16 | 1081600 | 1.6e-01 | 1.6e-01 | 1.8e-03 | 2.1e-05 |
| 2 | 3 (0.1406) | 65^2 | 8.54 | 2163200 | 3.2e-02 | 3.2e-02 | 1.4e-04 | 2.1e-05 |
| 4 | 3 (0.1406) | 65^2 | 8.58 | 4326400 | 7.4e-03 | 7.4e-03 | 1.3e-05 | 2.1e-05 |
| 1 | 2 (0.09375) | 97^2 | 20.07 | 2408704 | 1.6e-01 | 1.6e-01 | 1.8e-03 | 1.5e-06 |

### Table G1. G07 test problem (bump, CI-type F, T = 1, periodic box 12 x 12): matched-accuracy cost on the same adaptive mesh

| method | e_tot | e_dyn | source evaluations | wall [s] | DOF / component |
|---|---|---|---|---|---|
| G07 DG-Chebyshev (L2, p 2-4) | 2.7e-04 | 2.6e-04 | - | 9.5 | 13544 |
| G07 DG-Chebyshev (L2, p 4-6) | 9.2e-05 | 9.2e-05 | - | 24.5 | 26913 |
| CDAWP -> p 2-4 mesh, tol 1e-6 | 6.4e-05 | 6.5e-06 | 6.34e+07 | 17.2 | 13544 |
| CDAWP -> p 4-6 mesh, tol 1e-4 | 1.2e-04 | 1.2e-04 | 2.04e+07 | 5.2 | 26913 |
| CDAWP -> p 4-6 mesh, tol 1e-6 | 1.1e-05 | 1.9e-06 | 1.12e+08 | 28.7 | 26913 |
| Fourier (torus N = 256) -> p 4-6 mesh | 1.2e-05 | 5.0e-06 | - | 1.05 | 26913 |
| Fourier (torus N = 512) -> p 4-6 mesh | 1.1e-05 | 0.0e+00 | - | 1.52 | 26913 |

### Table G2. Force + noncommuting rotation (T = 1.2): DG+Omega Chebyshev, CDAWP reconstruction, Fourier

| method | error at T | wall [s] | DOF | note |
|---|---|---|---|---|
| DG+Omega L1 p4 | 7.6e-03 | 1.61 | 14400 | Chebyshev degree 84, tail 4.0e-11 |
| DG+Omega L1 p6 | 1.3e-04 | 5.40 | 28224 | Chebyshev degree 135, tail 4.8e-11 |
| DG+Omega L2 p4 | 2.3e-04 | 8.90 | 57600 | Chebyshev degree 144, tail 6.5e-11 |
| CDAWP recon n = 1, stride 3 | 1.6e-01 | 8.2 | 65^2 | splitting-limited |
| CDAWP recon n = 2, stride 3 | 3.2e-02 | 17.1 | 65^2 | splitting-limited |
| CDAWP recon n = 4, stride 3 | 7.4e-03 | 34.3 | 65^2 | splitting-limited |
| Fourier N = 128 | 3.5e-16 | 0.10 | 128^2 | exact exponential per mode |
| Fourier N = 256 | 3.5e-16 | 0.33 | 256^2 | exact exponential per mode |
| Fourier N = 512 | reference | 1.24 | 512^2 | exact exponential per mode |

### Table G3. Point-query workloads (CI (1, 0.5), T = 2, sigma = 0.3 eps)

| eps | targets | CDAWP s | CDAWP evals/pt | CDAWP error | k-space quadrature s | k-space nodes/pt | FFT full grid s (N) | FFT error |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 1 | 0.023 | 8256 | 6.3e-17 | 0.029 | 15129 | 0.009 (128) | 2.4e-15 |
| 1.0 | 10 | 0.057 | 9690 | 8.0e-16 | 0.034 | 17956 | 0.009 (128) | 2.4e-15 |
| 1.0 | 100 | 0.473 | 10465 | 1.4e-15 | 0.131 | 18769 | 0.009 (128) | 2.4e-15 |
| 0.0625 | 1 | 0.022 | 8256 | 3.7e-15 | 0.931 | 630436 | 1.041 (1024) | 1.6e-14 |
| 0.0625 | 10 | 0.073 | 10816 | 5.1e-15 | 1.895 | 1054729 | 1.041 (1024) | 1.6e-14 |
| 0.0625 | 100 | 0.292 | 8399 | 2.4e-14 | 7.858 | 1199025 | 1.041 (1024) | 1.6e-14 |

### Table N. Structural audit (novelty-relevant identities)

| identity | residual | PASS |
|---|---|---|
| S1 U_F = exp(i t a.k) T^T [U_acoustic(Mk) (+) 1] T (200 random F, a, k, t) | 1.8e-14 | True |
| S2 det(lam - H) = lam^4 - lam^2 (w.w + 4 b.b) + 4 (b.w)^2, w = Fk (500 random) | 4.0e-15 | True |
| S3 real Hamiltonians: max abs cos(b, n) (200 random) | 0.0e+00 | True |
| S4 Klein-Gordon Poisson-type kernel vs Fourier | 4.0e-15 | True |
| S5 smallest max-norm of [Om, A(f_j)] over the LVC configurations | 8.0e-02 | True |
