# G09-J tables (generated from VM run outputs)

Task 2 run `S20261114-03_G09J_T2`; Task 3 runs: `S20261114-03_G09J_T3_gauss_coarse`, `S20261114-03_G09J_T3_bump_coarse`, `S20261114-03_G09J_T3_osc_coarse`, `S20261114-03_G09J_T3_narrow_coarse`, `S20261114-03_G09J_T3_gauss_e16`, `S20261114-03_G09J_T3_bump_e16`, `S20261114-03_G09J_T3_osc_e16`, `S20261114-03_G09J_T3_narrow_e16_R1a`, `S20261114-03_G09J_T3_narrow_e16_R1r`, `S20261114-03_G09J_T3_narrow_e16_C2`, `S20261114-03_G09J_T3_narrow_e16_NC`, `S20261114-03_G09J_T3_res`, `S20261114-03_G09J_T3_adapted`, `S20261114-03_G09J_T3_comoving`.

## Table A1. Generator from the submitted operator (200 configurations × 16 k)

| check | full | traceless |
|---|---|---|
| $\Vert M_H B_u - B_u M\Vert_{\max}$ | 7.1e-15 | 3.6e-15 |
| $\Vert D_W M_H B_u - M\Vert_{\max}$ | 7.1e-15 | 7.1e-15 |
| G-skewness of $M_H$ on $V_2$ | 2.1e-14 | 1.8e-14 |

$B_u^T G B_u - I/2$: 6.7e-16; `u_form` against $M$: 3.6e-15. PASS = True.

## Table A2. Exponential of $M(k)$ against scipy `expm`

| form | max abs. error | max error / $\epsilon(1+\vert t\vert\rho)$ |
|---|---|---|
| two-sided SU(2) × SU(2) | 3.2e-13 | 1.20 |
| Newton matrix polynomial | 3.3e-13 | 2.92 |
| Hermitian eigendecomposition | 4.9e-13 | 4.87 |

6000 random (configuration, k, t) with $\vert t\vert\le 60$. Frequencies $c\cdot k\pm\vert\beta_+\vert\pm\vert\beta_-\vert$ agree with eig$(-iM)$ to 7.8e-14.

| special case (t ∈ {0.3, −2, 25, −60}) | max error, both closed forms |
|---|---|
| w=+2b | 1.1e-14 |
| w=-2b | 1.1e-14 |
| b.w=0 | 4.0e-14 |
| b=0 (at CI) | 9.2e-15 |
| k=0 | 8.2e-15 |
| b=0,k=0 | 0 |
| near-degenerate ladder (gap 1e-1 … 1e-13, t = 0.7, −25) | 1.1e-14 |

## Table A3. Invariants (100 configurations)

| property | max deviation |
|---|---|
| unitarity $U^\dagger U=I$ | 3.7e-15 |
| reality $U(-k)=\overline{U(k)}$ | 0 |
| $k=0$ block (trace) | 8.9e-16 |
| $\det U=e^{4itc\cdot k}$ | 7.0e-15 |
| semigroup | 6.9e-15 |
| reversibility | 3.7e-15 |
| $e^{tM_H}B_u=B_uU$ (full) | 9.1e-15 |
| $e^{tM_H}B_u=B_uU$ (traceless) | 1.4e-14 |
| G-norm on $V_2$ (relative) | 2.9e-15 |

## Table A4. Strang splitting of rotation and force (G09-H CI model, T = 6)

| $\vert k\vert$ | n = 6 | n = 60 | n = 600 | n = 6000 | order |
|---|---|---|---|---|---|
| 1 | 1.9e-2 | 1.9e-4 | 1.9e-6 | 1.9e-8 | 2.000 |
| 4 | 7.6e-2 | 7.0e-4 | 6.9e-6 | 6.9e-8 | 2.000 |
| 16 | 6.1e-2 | 2.8e-3 | 2.8e-5 | 2.8e-7 | 2.003 |

The unsplit two-sided step is exact in one step (Table A2).

## Table A5. Cost on $2^{20}$ k-points (median of 3, two threads)

| route | wall s | speed-up vs eigh | max rel. diff. vs eigh |
|---|---|---|---|
| two-sided apply | 1.23 | 4.31 | 2.7e-14 |
| Newton polynomial (4×4) | 1.78 | 2.98 | 2.9e-14 |
| G09-H eigh (`u_propagate`) | 5.30 | 1.00 | — |

## Table B1. Gate G-T3 (NC, τ = 1e-3, t = T = 6)

| family | N | $r^{lb}$ (m1, m2) | $r$ HOSVD (m1, m2) | dense $n$ | CR | rank fraction |
|---|---|---|---|---|---|---|
| gauss | 896 | 61, 65 | 63, 67 | 140 × 97 | 1.687 | 0.691 |
| bump | 896 | 89, 90 | 99, 100 | 250 × 170 | 2.090 | 0.588 |
| narrow | 1792 | 119, 119 | 122, 122 | 275 × 186 | 1.767 | 0.656 |
| osc | 896 | 85, 86 | 88, 88 | 192 × 121 | 1.588 | 0.727 |

(a) CR ≥ 10 for every family at ε = 1/16: **fail**. (b) gauss CR(1/16) = 1.687 ≥ CR(1/4) = 1.472: **pass**. G-T3: **FAIL**. N1 (CR < 3 and fraction at 1/16 not below 1/4: 0.691 vs 0.710): **not met**.

## Table B2. Common-basis ranks at ε = 1/16, t = T (HOSVD m1/m2 at τ = 1e-2, 1e-3, 1e-4)

| regime | family | τ=1e-2 | τ=1e-3 | τ=1e-4 | dense $n$ (1e-3) | CR (1e-3) | fraction |
|---|---|---|---|---|---|---|---|
| R1a | gauss | 4/1 | 4/1 | 4/1 | 135 × 9 | 8.60 | 0.111 |
| R1a | bump | 6/2 | 10/4 | 19/7 | 250 × 11 | 4.07 | 0.364 |
| R1a | narrow | 4/1 | 4/1 | 4/1 | 276 × 9 | 8.80 | 0.111 |
| R1a | osc | 5/2 | 7/2 | 8/2 | 183 × 11 | 5.92 | 0.182 |
| R1r | gauss | 32/31 | 50/49 | 63/62 | 111 × 82 | 1.88 | 0.598 |
| R1r | bump | 46/45 | 65/63 | 104/101 | 204 × 152 | 3.16 | 0.414 |
| R1r | narrow | 71/70 | 103/102 | 128/127 | 225 × 166 | 1.82 | 0.614 |
| R1r | osc | 53/52 | 77/75 | 92/90 | 152 × 101 | 1.45 | 0.743 |
| C2 | gauss | 36/35 | 57/56 | 73/71 | 135 × 92 | 1.94 | 0.609 |
| C2 | bump | 52/50 | 74/71 | 116/112 | 250 × 170 | 3.30 | 0.418 |
| C2 | narrow | 80/80 | 119/117 | 148/146 | 276 × 187 | 1.87 | 0.626 |
| C2 | osc | 58/57 | 87/86 | 105/103 | 186 × 114 | 1.52 | 0.754 |
| NC | gauss | 49/54 | 63/67 | 76/78 | 140 × 97 | 1.69 | 0.691 |
| NC | bump | 57/57 | 99/100 | 188/189† | 250 × 170 | 2.09 | 0.588 |
| NC | narrow | 98/99 | 122/122 | 143/142 | 275 × 186 | 1.77 | 0.656 |
| NC | osc | 71/72 | 88/88 | 102/101 | 192 × 121 | 1.59 | 0.727 |

† resolution-limited at τ = 1e-4 (Table B6).

## Table B3. Component ranks (own norm, τ = 1e-3), norms and signed structure at ε = 1/16, t = T

| regime | family | $u_0$ | $u_x$ | $u_y$ | $u_z$ | $\Vert u_x\Vert,\Vert u_y\Vert$ / $\Vert u\Vert$ | neg. mass / trace | $L^1$/trace |
|---|---|---|---|---|---|---|---|---|
| R1a | gauss | 1 | 1 | 1 | 1 | 0.122, 0.097 | 0.091 | 1.183 |
| R1a | bump | 3 | 3 | 3 | 3 | 0.158, 0.422 | 0.214 | 1.429 |
| R1a | narrow | 1 | 1 | 1 | 1 | 0.251, 0.351 | 0.243 | 1.487 |
| R1a | osc | 2 | 2 | 2 | 2 | 0.045, 0.037 | 1.318 | 3.636 |
| R1r | gauss | 41 | 45 | 50 | 42 | 0.122, 0.097 | 0.091 | 1.183 |
| R1r | bump | 56 | 59 | 55 | 57 | 0.158, 0.422 | 0.214 | 1.429 |
| R1r | narrow | 91 | 99 | 96 | 93 | 0.251, 0.351 | 0.243 | 1.487 |
| R1r | osc | 66 | 69 | 77 | 68 | 0.101, 0.081 | 1.468 | 3.937 |
| C2 | gauss | 46 | 53 | 58 | 48 | 0.112, 0.088 | 0.095 | 1.190 |
| C2 | bump | 63 | 68 | 63 | 64 | 0.152, 0.423 | 0.218 | 1.435 |
| C2 | narrow | 104 | 114 | 111 | 107 | 0.248, 0.351 | 0.246 | 1.491 |
| C2 | osc | 75 | 80 | 89 | 77 | 0.089, 0.071 | 1.465 | 3.931 |
| NC | gauss | 45 | 48 | 38 | 45 | 0.391, 0.348 | 4.044 | 9.089 |
| NC | bump | 77 | 80 | 39 | 77 | 0.411, 0.438 | 4.598 | 10.195 |
| NC | narrow | 110 | 111 | 51 | 111 | 0.439, 0.393 | 6.177 | 13.354 |
| NC | osc | 79 | 82 | 47 | 80 | 0.348, 0.290 | 9.768 | 20.536 |

## Table B4. Scaling exponents of the common rank $r=\max_a r_a(10^{-3})$ and of the dense dimension $n=\max_a n_a(10^{-3})$

$\alpha_\varepsilon$: slope against $1/\varepsilon$ over ε ∈ {1/4, 1/8, 1/16} at t = T; $\alpha_t$: slope against t over t ∈ {1.5, 3, 4.5, 6} at ε = 1/16.

| regime | family | $\alpha_\varepsilon(r)$ | $\alpha_\varepsilon(n)$ | $\alpha_t(r)$ | $\alpha_t(n)$ | r at ε = 1/4, 1/8, 1/16 | r at t = 1.5 … 6 |
|---|---|---|---|---|---|---|---|
| R1a | gauss | 0.00 | 0.90 | 0.00 | 0.97 | 4, 4, 4 | 4, 4, 4, 4 |
| R1a | bump | -0.07 | 0.91 | 0.00 | 0.91 | 11, 10, 10 | 10, 10, 10, 10 |
| R1a | narrow | 0.00 | 0.94 | 0.00 | 0.94 | 4, 4, 4 | 4, 4, 4, 4 |
| R1a | osc | -0.10 | 0.89 | 0.00 | 1.03 | 8, 7, 7 | 7, 7, 7, 7 |
| R1r | gauss | 0.82 | 0.88 | 1.09 | 0.94 | 16, 27, 50 | 11, 24, 37, 50 |
| R1r | bump | 0.69 | 0.88 | 0.81 | 0.89 | 25, 39, 65 | 21, 36, 50, 65 |
| R1r | narrow | 0.87 | 0.93 | 1.02 | 0.92 | 31, 56, 103 | 25, 50, 76, 103 |
| R1r | osc | 0.84 | 0.89 | 1.01 | 0.96 | 24, 42, 77 | 19, 38, 57, 77 |
| C2 | gauss | 0.83 | 0.90 | 1.07 | 0.97 | 18, 31, 57 | 13, 27, 42, 57 |
| C2 | bump | 0.70 | 0.91 | 0.81 | 0.91 | 28, 43, 74 | 24, 40, 57, 74 |
| C2 | narrow | 0.88 | 0.94 | 1.04 | 0.94 | 35, 64, 119 | 28, 57, 88, 119 |
| C2 | osc | 0.84 | 0.91 | 1.03 | 0.98 | 27, 47, 87 | 21, 42, 65, 87 |
| NC | gauss | 0.80 | 0.90 | 0.83 | 0.90 | 22, 38, 67 | 21, 37, 52, 67 |
| NC | bump | 0.76 | 0.91 | 0.75 | 0.91 | 35, 56, 100 | 35, 56, 78, 100 |
| NC | narrow | 0.84 | 0.95 | 0.86 | 0.94 | 38, 67, 122 | 37, 66, 94, 122 |
| NC | osc | 0.75 | 0.90 | 0.75 | 0.89 | 31, 51, 88 | 31, 50, 69, 88 |

## Table B5. NC, t = T: width scan (τ = 1e-3)

| family | ε | N | r HOSVD (m1, m2) | dense $n$ | CR | fraction |
|---|---|---|---|---|---|---|
| gauss | 1 | 96 | 8, 8 | 16 × 14 | 1.81 | 0.571 |
| gauss | 0.5 | 144 | 13, 13 | 24 × 20 | 1.54 | 0.650 |
| gauss | 0.25 | 256 | 21, 22 | 40 × 31 | 1.47 | 0.710 |
| gauss | 0.125 | 448 | 36, 38 | 73 × 53 | 1.53 | 0.717 |
| gauss | 0.0625 | 896 | 63, 67 | 140 × 97 | 1.69 | 0.691 |
| bump | 1 | 96 | 16, 14 | 25 × 20 | 1.27 | 0.700 |
| bump | 0.5 | 144 | 23, 20 | 41 × 31 | 1.49 | 0.645 |
| bump | 0.25 | 256 | 35, 32 | 71 × 51 | 1.68 | 0.627 |
| bump | 0.125 | 448 | 56, 56 | 131 × 91 | 1.91 | 0.615 |
| bump | 0.0625 | 896 | 99, 100 | 250 × 170 | 2.09 | 0.588 |
| narrow | 1 | 160 | 14, 13 | 25 × 19 | 1.43 | 0.684 |
| narrow | 0.5 | 256 | 23, 22 | 42 × 31 | 1.42 | 0.710 |
| narrow | 0.25 | 512 | 38, 37 | 74 × 53 | 1.51 | 0.698 |
| narrow | 0.125 | 896 | 67, 66 | 142 × 97 | 1.64 | 0.680 |
| narrow | 0.0625 | 1792 | 122, 122 | 275 × 186 | 1.77 | 0.656 |
| osc | 1 | 96 | 13, 12 | 21 × 16 | 1.23 | 0.750 |
| osc | 0.5 | 144 | 20, 18 | 33 × 24 | 1.25 | 0.750 |
| osc | 0.25 | 256 | 31, 29 | 55 × 37 | 1.28 | 0.784 |
| osc | 0.125 | 448 | 51, 50 | 101 × 65 | 1.41 | 0.769 |
| osc | 0.0625 | 896 | 88, 88 | 192 × 121 | 1.59 | 0.727 |

## Table B6. Resolution check (NC, ε = 1/16, t = T; h and h/2)

| family | N | HOSVD m1 (1e-2, 1e-3, 1e-4) | HOSVD m2 | components at 1e-4 | imag. residual |
|---|---|---|---|---|---|
| gauss | 896 | 49, 63, 76 | 54, 67, 78 | 59, 61, 52, 59 | 1.0e-16 |
| gauss | 1792 | 49, 63, 76 | 54, 67, 78 | 59, 61, 52, 59 | 1.1e-16 |
| bump | 896 | 57, 99, 188 | 57, 100, 189 | 148, 154, 60, 149 | 1.9e-6 |
| bump | 1792 | 57, 98, 195 | 57, 100, 196 | 151, 158, 60, 151 | 5.4e-8 |

Tolerance max(1, 2 %): gauss: τ=0.01 pass, τ=0.001 pass, τ=0.0001 pass; bump: τ=0.01 pass, τ=0.001 pass, τ=0.0001 FAIL.

## Table B7. Characteristic-adapted scaled-polar ranks (NC gauss, t = T; HOSVD ρ/φ)

Registered diagnostic (lab frame) and the post-hoc co-moving test of Amendment 2 (P1, P2).

| ε | Cartesian m1/m2 (1e-3) | polar lab (1e-2, 1e-3, 1e-4) | polar co-moving (1e-2, 1e-3, 1e-4) |
|---|---|---|---|
| 0.25 | 21/22 | 16/14, 21/18, 26/22 | 11/12, 15/17, 19/20 |
| 0.125 | 36/38 | 24/18, 32/23, 39/27 | 12/13, 17/17, 21/21 |
| 0.0625 | 63/67 | 39/27, 51/34, 62/41 | 12/12, 17/17, 22/21 |
| 0.03125 | — | 67/46, 87/57, 104/67 | 12/12, 17/17, 22/20 |

P1 (co-moving polar ranks ε-independent within ±20 %): **confirmed** (max rank at 1e-3: 17, 17, 17, 17). P2 (Cartesian ranks identical in both frames): **confirmed**. Lab-frame polar ranks reproduce the registered run: True.

