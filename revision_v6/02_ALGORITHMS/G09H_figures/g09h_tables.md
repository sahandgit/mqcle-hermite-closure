# G09-H tables (generated from the recorded run outputs)

## T1. Exact operator algebra on V_K (fiber level)

| K | dim V_K | zz-I = a+a+ + T | (I-P)L P | ‖(I-P)A P‖ | raise(A) vs U | R W-skew | G^A W-sym | G exact G-sym | G exact W-sym defect |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 15 | 0.00e+00 | 0.00e+00 | 2.628 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 6.78e-17 | 0.064 |
| 3 | 35 | 0.00e+00 | 0.00e+00 | 1.617 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 3.45e-16 | 0.432 |
| 4 | 70 | 0.00e+00 | 0.00e+00 | 13.869 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 4.84e-16 | 0.240 |
| 5 | 126 | 0.00e+00 | 0.00e+00 | 9.238 | 0.00e+00 | 7.81e-17 | 1.12e-17 | 1.65e-16 | 0.130 |
| 6 | 210 | 0.00e+00 | 0.00e+00 | 4.096 | 0.00e+00 | 3.42e-17 | 9.76e-18 | 1.29e-16 | 0.119 |

Zeno generator on V_2 (6 random bath points x 2 conventions): P2 G^A P2 - G = vacuum->degree-2 only: True; traceless defect in u coordinates = kappa f in column 0 with kappa = 0.500000000000 (spread 1.1e-16); physical sector invariant under the Zeno generator (traceless): max leak 3.3e-16; (full): min leak 0.028.

Per-trajectory projection kernels (z ~ N(0, I), MC):

| kernel | rank | E K(z,z) (plain 2nd-moment factor) | E ‖K(z,.)‖_L1 | E ‖K‖_L1^2 (min factor) |
|---|---|---|---|---|
| V2_even | 11 | 10.950 | 1.986 | 4.788 |
| physical | 4 | 3.976 | 1.079 | 1.803 |

PBME initial weight (diabat 1): E q^2 = 4.970 (exact 5), E|q| = 1.4184 (exact 1.4261).

Duhamel identities (K = 6, 130 modes): LA ordering rel. err 5.6e-15, AL ordering 5.6e-15, observable pairing formula abs. err 1.7e-15; exact closed on V_2 (0e+00), PBME leaks (0.158).

## T2. Frozen-R validation (closed-form PBME fiber propagator and Zeno products)

| case | M(0,t) vs e^{tR_H} | Wick vs Hermite K=10 | 11-mode lift vs u-form | PBME err (sample k) | ZPC_n err, n=8/32/128/512 | ZPC orders (last 3) | uncorrected ZP_n err, n=8/32/128/512 |
|---|---|---|---|---|---|---|---|
| noncommuting | 1.67e-16 | 3.87e-11 | 3.20e-15 | 0.974 | 0.920 / 0.667 / 0.253 / 0.071 | 0.89 / 0.94 / 0.97 | 0.96 / 1.03 / 1.23 / 1.32 |
| commuting | 1.67e-16 | 5.82e-10 | 2.06e-15 | 1.002 | 1.422 / 1.057 / 0.474 / 0.143 | 0.83 / 0.91 / 0.95 | 1.03 / 1.12 / 1.51 / 1.77 |

## T3. Frozen-R momentum-resolved accuracy at T = 6 (relative L2 over the P grid; Weyl-symbol readout)

**noncommuting, eps = 0.5 (eta_max = 7.2); exact <P_1>_11 = -4.306; integrated populations identical for all methods (0.8588).**

| method | rho11 | rho22 | rho12 | <P_1>_11 | eps_phys (W) |
|---|---|---|---|---|---|
| PBME | 0.938 | 1.016 | 0.901 | -1.362 | 0.370 |
| zeno_limit | 1.195 | 1.094 | 0.739 | -5.232 | 0.000 |
| ZP_4 | 0.888 | 0.869 | 0.792 | -2.996 | 0.156 |
| ZP_16 | 0.831 | 0.800 | 0.634 | -4.747 | 0.051 |
| ZP_64 | 0.962 | 0.897 | 0.634 | -5.206 | 0.016 |
| ZP_256 | 1.112 | 1.024 | 0.699 | -5.230 | 0.004 |
| ZPC_4 | 0.901 | 0.900 | 0.818 | -3.119 | 0.427 |
| ZPC_16 | 0.693 | 0.647 | 0.538 | -4.210 | 0.124 |
| ZPC_64 | 0.368 | 0.316 | 0.245 | -4.308 | 0.026 |
| ZPC_256 | 0.130 | 0.102 | 0.079 | -4.306 | 0.006 |
| ZPphys_16 | 0.828 | 0.794 | 0.636 | -4.763 | 0.008 |

**noncommuting, eps = 0.25 (eta_max = 14.4); exact <P_1>_11 = -4.306; integrated populations identical for all methods (0.8588).**

| method | rho11 | rho22 | rho12 | <P_1>_11 | eps_phys (W) |
|---|---|---|---|---|---|
| PBME | 0.983 | 1.017 | 0.966 | -1.390 | 0.440 |
| zeno_limit | 1.553 | 1.310 | 1.126 | -5.232 | 0.000 |
| ZP_4 | 0.970 | 0.975 | 0.927 | -3.083 | 0.194 |
| ZP_16 | 0.951 | 0.932 | 0.856 | -4.894 | 0.073 |
| ZP_64 | 1.094 | 0.975 | 0.868 | -5.231 | 0.026 |
| ZP_256 | 1.348 | 1.145 | 0.996 | -5.232 | 0.008 |
| ZPC_4 | 0.977 | 0.973 | 0.935 | -3.181 | 0.584 |
| ZPC_16 | 0.895 | 0.899 | 0.814 | -4.252 | 0.331 |
| ZPC_64 | 0.684 | 0.613 | 0.561 | -4.308 | 0.065 |
| ZPC_256 | 0.361 | 0.273 | 0.258 | -4.306 | 0.013 |
| ZPphys_16 | 0.949 | 0.930 | 0.858 | -4.909 | 0.011 |

**commuting, eps = 0.5 (eta_max = 7.2); exact <P_1>_11 = -4.306; integrated populations identical for all methods (0.8588).**

| method | rho11 | rho22 | rho12 | <P_1>_11 | eps_phys (W) |
|---|---|---|---|---|---|
| PBME | 0.883 | 1.289 | 0.774 | -1.362 | 0.268 |
| zeno_limit | 1.170 | 2.015 | 0.398 | -5.232 | 0.000 |
| ZP_4 | 0.821 | 1.061 | 0.586 | -2.996 | 0.119 |
| ZP_16 | 0.790 | 1.260 | 0.421 | -4.747 | 0.041 |
| ZP_64 | 0.929 | 1.615 | 0.383 | -5.206 | 0.014 |
| ZP_256 | 1.081 | 1.870 | 0.391 | -5.230 | 0.004 |
| ZPC_4 | 0.824 | 1.059 | 0.596 | -3.119 | 0.306 |
| ZPC_16 | 0.640 | 0.355 | 0.321 | -4.210 | 0.110 |
| ZPC_64 | 0.364 | 0.179 | 0.123 | -4.308 | 0.024 |
| ZPC_256 | 0.138 | 0.072 | 0.037 | -4.306 | 0.006 |
| ZPphys_16 | 0.789 | 1.267 | 0.423 | -4.763 | 0.007 |

**commuting, eps = 0.25 (eta_max = 14.4); exact <P_1>_11 = -4.306; integrated populations identical for all methods (0.8588).**

| method | rho11 | rho22 | rho12 | <P_1>_11 | eps_phys (W) |
|---|---|---|---|---|---|
| PBME | 0.946 | 1.351 | 0.797 | -1.390 | 0.283 |
| zeno_limit | 1.448 | 2.892 | 0.461 | -5.232 | 0.000 |
| ZP_4 | 0.916 | 1.087 | 0.626 | -3.083 | 0.131 |
| ZP_16 | 0.904 | 1.305 | 0.468 | -4.894 | 0.051 |
| ZP_64 | 1.048 | 1.789 | 0.431 | -5.231 | 0.021 |
| ZP_256 | 1.269 | 2.327 | 0.445 | -5.232 | 0.007 |
| ZPC_4 | 0.919 | 1.414 | 0.637 | -3.181 | 0.372 |
| ZPC_16 | 0.824 | 0.850 | 0.376 | -4.252 | 0.239 |
| ZPC_64 | 0.632 | 0.253 | 0.178 | -4.308 | 0.058 |
| ZPC_256 | 0.356 | 0.132 | 0.071 | -4.306 | 0.012 |
| ZPphys_16 | 0.903 | 1.308 | 0.470 | -4.909 | 0.008 |

## T4. Noncommuting-force obstruction: L1 norm and negative mass of the exact momentum densities

| case | eps | N | L1 rho11 | L1 rho22 | neg rho11 | neg rho22 | PBME L1 rho11 | PBME L1 rho22 | PBME relL2 rho22 |
|---|---|---|---|---|---|---|---|---|---|
| noncommuting | 1.0 | 128 | 1.129 | 0.340 | 0.135 | 0.100 | 0.859 | 0.343 | 1.078 |
| noncommuting | 0.5 | 256 | 1.929 | 0.622 | 0.535 | 0.240 | 0.859 | 0.373 | 1.017 |
| noncommuting | 0.25 | 256 | 3.268 | 1.237 | 1.205 | 0.548 | 0.859 | 0.382 | 1.018 |
| noncommuting | 0.125 | 512 | 5.124 | 2.023 | 2.133 | 0.941 | 0.859 | 0.377 | 1.011 |
| noncommuting | 0.0625 | 1024 | 7.650 | 3.007 | 3.396 | 1.433 | 0.859 | 0.378 | 1.005 |
| commuting | 1.0 | 128 | 0.868 | 0.141 | 0.005 | 0.000 | 0.859 | 0.282 | 1.152 |
| commuting | 0.5 | 256 | 0.943 | 0.141 | 0.042 | 0.000 | 0.859 | 0.296 | 1.289 |
| commuting | 0.25 | 256 | 1.024 | 0.141 | 0.083 | 0.000 | 0.859 | 0.301 | 1.351 |
| commuting | 0.125 | 512 | 1.080 | 0.141 | 0.111 | 0.000 | 0.859 | 0.302 | 1.372 |
| commuting | 0.0625 | 1024 | 1.114 | 0.141 | 0.127 | 0.000 | 0.859 | 0.302 | 1.378 |

Fitted exponent of (L1 rho11 + L1 rho22) vs 1/eps (three smallest eps): noncommuting 0.621, commuting 0.053.

## T5. Per-trajectory Zeno projection (plain resampling): unbiasedness and variance

| kernel | segments n | projections | MC (k=0) | deterministic | max z | 2nd moment | max abs w |
|---|---|---|---|---|---|---|---|
| V2 | 1 | 0 | 0.9788 +/- 0.0071 | 0.9757 | 1.01 | 1.10e+01 | 2.75e+01 |
| V2 | 2 | 1 | 0.9869 +/- 0.0389 | 0.9757 | 0.73 | 3.03e+02 | 1.68e+03 |
| V2 | 4 | 3 | 0.8839 +/- 0.4749 | 0.9757 | 1.02 | 4.51e+04 | 6.91e+04 |
| V2 | 8 | 7 | -120.3399 +/- 55.4041 | 0.9757 | 2.19 | 6.14e+08 | 7.17e+06 |
| V2 | 12 | 11 | 6658.7328 +/- 8124.0684 | 0.9757 | 1.05 | 1.32e+13 | 1.01e+10 |
| phys | 1 | 0 | 0.9795 +/- 0.0070 | 0.9757 | 1.63 | 1.09e+01 | 2.29e+01 |
| phys | 2 | 1 | 0.9793 +/- 0.0219 | 0.9757 | 1.43 | 9.69e+01 | 5.61e+02 |
| phys | 4 | 3 | 0.8665 +/- 0.1372 | 0.9757 | 2.98 | 3.77e+03 | 2.47e+04 |
| phys | 8 | 7 | -19.4866 +/- 21.9608 | 0.9757 | 0.93 | 9.65e+07 | 1.07e+07 |
| phys | 12 | 11 | 55.1766 +/- 59.0087 | 0.9757 | 1.01 | 6.96e+08 | 3.08e+07 |

Fitted growth of the second moment per projection: V_2 kernel 12.04, physical kernel 5.69 (N = 200000 trajectories, t = 2.0, eps = 0.5).

## T6. Systematic correction expansion (Dyson orders in C around PBME), single wavevectors

| eta_k | PBME rel. err | partial sums m=1..4 | orders for 1e-1 | for 1e-2 | for 1e-3 | V_K truncation of PBME |
|---|---|---|---|---|---|---|
| 0.5 | 0.123 | 0.004 / 0.000 / 0.000 / 0.000 | 1 | 1 | 2 | 3.78e-13 |
| 1.0 | 0.267 | 0.032 / 0.002 / 0.000 / 0.000 | 1 | 2 | 3 | 3.48e-09 |
| 2.0 | 0.583 | 0.219 / 0.059 / 0.016 / 0.005 | 2 | 4 | 6 | 2.72e-05 |
| 3.0 | 0.811 | 0.531 / 0.265 / 0.146 / 0.085 | 4 | 7 | 9 | 1.81e-03 |
| 4.0 | 0.937 | 0.744 / 0.553 / 0.539 / 0.523 | 8 | 11 | 14 | 1.78e-02 |

## T7. One-dimensional avoided crossing (LVC, exact quantum = QCLE reference)

Eulerian check (Fourier x DG, strangA 400 steps) vs exact quantum: populations 1.2e-05, coherence 6.9e-05, marginals rel. L2 rho11(T) 7.3e-04, rho22(T) 9.9e-04.

| method | trajectories | max abs pop err | max SE | rho11(T/2) | rho22(T/2) | rho11(T) | rho22(T) | <P>_11(T) | noise floor rho11(T) |
|---|---|---|---|---|---|---|---|---|---|
| Zeno limit (defect only, Eulerian) | - | 0.070 | - | 0.073 | 0.229 | 0.140 | 0.328 | -0.013 | - |
| PBME | 400000 | 0.069 | 0.005 | 0.237 | 0.353 | 0.471 | 0.523 | 0.262 | 0.024 |
| ZP, 2 segments | 400000 | 0.091 | 0.019 | 0.214 | 0.333 | 0.385 | 0.447 | 0.131 | 0.115 |
| ZP, 4 segments | 400000 | 0.138 | 0.191 | 0.352 | 0.448 | 1.030 | 1.615 | 0.304 | 1.079 |
| ZP, 8 segments | 400000 | 2.985 | 2.242 | 1.861 | 1.632 | 17.889 | 19.580 | -7.946 | 13.426 |
| ZP, 16 segments | 400000 | 3599.125 | 3523.649 | 238.477 | 210.853 | 20820.706 | 4879.442 | 0.212 | 20905.450 |

Exact <P>_11(T) = -0.0503, <P>_22(T) = 0.0782; momentum marginals compared on 0.25-wide bins (trajectories) or in the DG space (Eulerian).

## T8. Runtime and memory (from the run manifests)

| run | state | wall s | peak RSS MB |
|---|---|---|---|
| algebra | DONE | 16.236 | 224.08 |
| frozen_dyson | DONE | 12.491 | 243.71 |
| frozen_mc | DONE | 12.174 | 175.15 |
| frozen_obstruct_c | DONE | 30.737 | 722.66 |
| frozen_obstruct_nc | DONE | 33.035 | 710.55 |
| frozen_valid | DONE | 3.326 | 150.0 |
| frozen_zeno_c_e0.25 | DONE | 31.459 | 287.16 |
| frozen_zeno_c_e0.5 | DONE | 31.51 | 290.12 |
| frozen_zeno_nc_e0.25 | DONE | 31.308 | 287.68 |
| frozen_zeno_nc_e0.5 | DONE | 31.547 | 289.9 |
| lvc_pbme | DONE | 27.177 | 322.43 |
| lvc_ref | DONE | 11.393 | 117.97 |
| lvc_zeno | DONE | 11.19 | 117.57 |
| lvc_zp16 | DONE | 32.729 | 355.89 |
| lvc_zp2 | DONE | 27.751 | 328.27 |
| lvc_zp4 | DONE | 29.148 | 352.76 |
| lvc_zp8 | DONE | 29.682 | 355.86 |
| tables_v2 | RUNNING | None | None |

