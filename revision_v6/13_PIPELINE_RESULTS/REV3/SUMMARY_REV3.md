# REV3: P10 PBME time step, PBME time-step checks, reference bounds, sensitivity analysis

Registration 02_ALGORITHMS/REV3_REGISTRATION.md (sha 96d1819da4978e23...); code key db587e02e6e60c06; complete: True; all units native Windows: True; missing: []; analysis errors: [].

## A. P0 = 10 PBME at dt = 0.5, 0.25, 0.125 (production size)

Reproduction of the archived dt = 0.5 production: {"max_abs_diff": {"diabatic.plain.mean": 0.0, "diabatic.plain.sem": 0.0, "diabatic.cv.mean": 0.0, "diabatic.cv.sem": 0.0, "adiabatic.plain.mean": 0.0, "adiabatic.plain.sem": 0.0, "adiabatic.cv.mean": 0.0, "adiabatic.cv.sem": 0.0, "coherence.re.mean": 0.0, "coherence.re.sem": 0.0, "coherence.im.mean": 0.0, "coherence.im.sem": 0.0, "times": 0.0, "final.plain.populations": 0.0, "final.plain.sem": 0.0, "final.cv.populations": 0.0, "final.cv.sem": 0.0, "seed_replicates": 0.0, "focused.populations": 2.4110713425784525e-12, "focused20.adiabatic": 4.39648317751562e-14, "focused20.coherence_re": 1.2823075934420558e-14, "focused20.coherence_im": 1.5890067039947553e-15}, "reproduced": true}

Order: {"0.5/0.25": 4.114563031665017, "0.25/0.125": 3.99948362927387}; resolved times 810; median p^ 2.0000; p = 2 (energy-drift ratios in [3.5, 4.5] and median p^ 2.00 >= 1.5)

C1 (REV1 criterion at production size, archived dt = 0.5): pass False; {"rho11": {"ratio_at_T": 0.1334152299844568, "abs_d_T": 9.137130782546631e-06, "se_T": 1.848063544889382e-05, "SE_prod_T": 0.000339984994724088, "pass_at_T": false, "max_ratio_all_t": 0.19360657766473305, "frac_t_pass": 0.9491666666666667}, "rho22": {"ratio_at_T": 0.13341522849153586, "abs_d_T": 9.1371302749847e-06, "se_T": 1.8480635448872452e-05, "SE_prod_T": 0.0003399849947238398, "pass_at_T": false, "max_ratio_all_t": 0.1936065763328037, "frac_t_pass": 0.9491666666666667}}

C2 (dt = 0.125 production, factor 1/3): pass True; {"rho22": {"max_ratio": 0.035333664790900686, "t_of_max": 5920.0, "frac_t_pass": 1.0, "max_B": 1.2177604630191797e-05}, "adiab_upper": {"max_ratio": 0.01429113493175962, "t_of_max": 5960.0, "frac_t_pass": 1.0, "max_B": 4.835360071078336e-06}}

C3 (focused): {"rho22": {"max_ratio": 4.458223283320907e-05, "frac_t_pass": 1.0, "max_B": 1.7565121444927393e-08, "pass": true}, "adiab_upper": {"max_ratio": 5.501608941937639e-05, "frac_t_pass": 1.0, "max_B": 2.3438816142393425e-08, "pass": true}, "re_rho12": {"max_ratio": 4.2652047012300775e-05, "frac_t_pass": 1.0, "max_B": 2.944040515503105e-08, "pass": true}, "im_rho12": {"max_ratio": 7.733509094845896e-05, "frac_t_pass": 1.0, "max_B": 7.094397981420615e-08, "pass": true}}

## B. PBME time-step checks (REV1 item 4.1 protocol)

| P0 | T | abs diff rho11, rho22 | sem | SE_prod | ratio max | pass |
|---|---|---|---|---|---|---|
| 30 | 2000 | [5.632260112117815e-08, 5.632257048249212e-08] | [7.407086200343459e-08, 7.407086195026099e-08] | [0.000843224206161062, 0.0008432242061610672] | 2.390e-04 | True |
| 40 | 1500 | [4.088035550617319e-06, 4.088035523226036e-06] | [4.8178862462873184e-08, 4.817886262032265e-08] | [0.0007053406974941006, 0.0007053406974941017] | 0.0059 | True |
| 70 | 857.5 | [8.6990379332616e-06, 8.699037946948568e-06] | [9.764819711540623e-08, 9.764819712917026e-08] | [0.0007617528910916008, 0.000761752891091605] | 0.0117 | True |
| 100 | 600 | [9.6902078920158e-06, 9.690207901813519e-06] | [1.300180760216709e-07, 1.3001807595181458e-07] | [0.0010127763571657776, 0.0010127763571657815] | 0.0098 | True |

## C-E. Reference error bounds per momentum (archived records)

| P0 | Strang boundary mass R, P | Strang failed gates | max \|Strang - GH\| rho22, p_up (n common) | u_ref | RK4 failed gates | GH failed gates |
|---|---|---|---|---|---|---|
| 10 | 1.092e-05, 1.572e-05 | ["gateL.boundary_mass_P", "gateL.boundary_mass_R"] | 1.052e-07, 3.834e-07 (41) | 2.702e-05 | ["qcle_grid.boundary_mass_P", "qcle_grid.boundary_mass_R", "qcle_grid.energy_conservation", "qcle_grid.spatial_refinement"] | [] |
| 20 | 5.827e-10, 3.245e-11 | [] | 9.581e-07, 1.316e-06 (21) | 1.317e-06 | [] | [] |
| 30 | 1.932e-11, 4.693e-12 | [] | 9.576e-07, 2.791e-06 (41) | 2.791e-06 | [] | [] |
| 40 | 2.036e-11, 8.039e-14 | [] | 6.219e-06, 6.286e-06 (11) | 6.286e-06 | [] | [] |
| 70 | 1.172e-15, 9.154e-16 | [] | 1.214e-05, 1.214e-05 (2) | 1.214e-05 | [] | [] |
| 100 | 9.047e-16, 2.735e-15 | [] | 1.614e-05, 1.531e-05 (21) | 1.614e-05 | ["qcle_grid.rk4_measured_order"] | [] |

## D. Sensitivities (G13-2D-CI)

Hypotheses: {"H1_HOX_no_heavy_tail": true, "H2_barrier_cases_heavy_tail": true, "H3_DWshift_growth_at_barrier": true, "H4_k_eff_in_2_3.5": true, "k_eff_330_880": 2.849077648650683}

- DW: t = 660 Hill 1.4684; log10 E||J||^3 8.0659; top-1% growth in |x| < 0.1 0.6405 (time 0.3520); seam 0.6405; rate of E||J||^3 on [220, 660] 0.0276
- DW_PBME: t = 660 Hill 1.2620; log10 E||J||^3 7.9340; top-1% growth in |x| < 0.1 0.5862 (time 0.3188); seam 0.5862; rate of E||J||^3 on [220, 660] 0.0271
- DWshift: t = 660 Hill 1.6380; log10 E||J||^3 7.9756; top-1% growth in |x| < 0.1 0.6093 (time 0.3343); seam 0.0651; rate of E||J||^3 on [220, 660] 0.0271
- DW0: t = 660 Hill 1.2737; log10 E||J||^3 7.5069; top-1% growth in |x| < 0.1 0.6387 (time 0.3029); seam 0.6387; rate of E||J||^3 on [220, 660] 0.0256
- HOX: t = 660 Hill 18.9335; log10 E||J||^3 1.5389; top-1% growth in |x| < 0.1 0.1343 (time 0.1390); seam 0.1343; rate of E||J||^3 on [220, 660] 0.0033

DW long dwells: [{"rank": 1, "t0": 110.0, "t1": 772.0, "dwell": 662.0, "rate": 0.013831370186589635, "rate_over_lambda_b": 0.9780255652038974, "Ex_over_Vb": 1.4021482364759172}, {"rank": 2, "t0": 138.0, "t1": 712.0, "dwell": 574.0, "rate": 0.013976308319211421, "rate_over_lambda_b": 0.9882742388468354, "Ex_over_Vb": 1.2548465248785936}, {"rank": 3, "t0": 502.0, "t1": 1020.0, "dwell": 518.0, "rate": 0.013132368275557705, "rate_over_lambda_b": 0.9285986660685941, "Ex_over_Vb": 1.6906563798027952}, {"rank": 4, "t0": 522.0, "t1": 1100.0, "dwell": 578.0, "rate": 0.013492217938380258, "rate_over_lambda_b": 0.954043879747546, "Ex_over_Vb": 1.7633136758974712}, {"rank": 5, "t0": 114.0, "t1": 674.0, "dwell": 560.0, "rate": 0.01378787053482873, "rate_over_lambda_b": 0.9749496753299585, "Ex_over_Vb": 1.3669412192193604}, {"rank": 30, "t0": 108.0, "t1": 574.0, "dwell": 466.0, "rate": 0.013605326797829165, "rate_over_lambda_b": 0.9620418839004058, "Ex_over_Vb": 1.371110197864615}, {"rank": 200, "t0": 512.0, "t1": 882.0, "dwell": 370.0, "rate": 0.012916283349733096, "rate_over_lambda_b": 0.9133191544323167, "Ex_over_Vb": 1.6485656920781597}]

SENS_A: k_eff median 330-880 2.8491, 990-1100 2.0002

## Units

| unit | wall s | peak MB | platform |
|---|---|---|---|
| PJ10_d050_c0 | 4689 | 373 | win32 |
| PJ10_d050_c1 | 4692 | 374 | win32 |
| PJ10_d050_c2 | 4716 | 374 | win32 |
| PJ10_d050_c3 | 4726 | 374 | win32 |
| PJ10_d050_c4 | 4530 | 373 | win32 |
| PJ10_d050_c5 | 4527 | 374 | win32 |
| PJ10_d025_c0 | 9249 | 494 | win32 |
| PJ10_d025_c1 | 9228 | 494 | win32 |
| PJ10_d025_c2 | 9264 | 466 | win32 |
| PJ10_d025_c3 | 9268 | 469 | win32 |
| PJ10_d025_c4 | 9164 | 494 | win32 |
| PJ10_d025_c5 | 9160 | 494 | win32 |
| PJ10_d0125_c0 | 18395 | 582 | win32 |
| PJ10_d0125_c1 | 18375 | 583 | win32 |
| PJ10_d0125_c2 | 18401 | 581 | win32 |
| PJ10_d0125_c3 | 18403 | 579 | win32 |
| PJ10_d0125_c4 | 18218 | 682 | win32 |
| PJ10_d0125_c5 | 18215 | 688 | win32 |
| FO10_d050_s0 | 992 | 634 | win32 |
| FO10_d050_s1 | 993 | 633 | win32 |
| FO10_d050_s2 | 1012 | 633 | win32 |
| FO10_d050_s3 | 1022 | 633 | win32 |
| FO10_d025_s0 | 1988 | 1158 | win32 |
| FO10_d025_s1 | 1988 | 1158 | win32 |
| FO10_d025_s2 | 1981 | 1156 | win32 |
| FO10_d025_s3 | 1982 | 1156 | win32 |
| FO10_d0125_s0 | 4112 | 2204 | win32 |
| FO10_d0125_s1 | 4114 | 2203 | win32 |
| FO10_d0125_s2 | 3988 | 2204 | win32 |
| FO10_d0125_s3 | 3983 | 2203 | win32 |
| DTC_P30 | 459 | 63 | win32 |
| DTC_P40 | 326 | 63 | win32 |
| DTC_P70 | 187 | 162 | win32 |
| DTC_P100 | 120 | 63 | win32 |
| QREF | 1 | 77 | win32 |
| SENS_A | 83 | 397 | win32 |
| SENS_B_DW | 1599 | 1095 | win32 |
| SENS_B_DW_PBME | 1664 | 623 | win32 |
| SENS_B_DWshift | 1712 | 585 | win32 |
| SENS_B_DW0 | 1703 | 581 | win32 |
| SENS_B_HOX | 986 | 584 | win32 |
