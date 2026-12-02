# REV2: final revision computations

Registration 02_ALGORITHMS/REV2_REGISTRATION.md (sha f44bbb38257f6e74...); code key 25cb61e6101d8e6b; complete: True; all units native Windows: True; missing: [].

## H. First-order horizon (lean 1-D model, k = 3, deterministic quadrature; exact QM)

| t | lambda_b t | E\|f3\| | first order E f3 | u_quad | QM - classical | ratio [lo, hi] | truncation error | \|E f3\| / E\|f3\| |
|---|---|---|---|---|---|---|---|---|
| 110 | 1.56 | 0.0475 | 0.0043 | 5.895e-12 | 0.0033 | 1.318 [1.318, 1.318] | -0.0010 | 0.0905 |
| 220 | 3.11 | 0.5048 | -0.0097 | 5.217e-09 | -0.0086 | 1.124 [1.124, 1.124] | 0.0011 | 0.0191 |
| 330 | 4.67 | 10.1939 | -0.0376 | 5.343e-05 | -0.0345 | 1.091 [1.089, 1.092] | 0.0031 | 0.0037 |
| 440 | 6.22 | 220.3588 | -0.0274 | 7.747e-06 | -0.0288 | 0.951 [0.951, 0.952] | -0.0014 | 1.241e-04 |
| 550 | 7.78 | 4932.9656 | 0.0197 | 5.964e-04 | 0.0261 | 0.756 [0.733, 0.779] | 0.0064 | 4.001e-06 |
| 660 | 9.33 | 1.107e+05 | -0.0472 | 0.0077 | 0.0597 | -0.790 [-0.919, -0.662] | 0.1070 | 4.265e-07 |

Growth rate of E|f3| on [330, 660]: 0.0282 (2 lambda_b = 0.0283); per 110 a.u.: [0.0214853819578641, 0.027321483391811462, 0.027940588226398423, 0.028258532006638595, 0.028281935531206323]

k = 1 control: max |relative difference| of eps E[f1] from the finite-eps response at the smallest eps: 0.0686

Line estimator vs the exact first-order mean:

- t = 330: pooled -0.03725 +- 0.00162 vs exact -0.0376 (u_quad 5.343e-05): z = 0.2128; replicate z [0.6716909936405673, 0.5811574595734674, -0.724083177145313]
- t = 440: pooled -0.02725 +- 0.00114 vs exact -0.0274 (u_quad 7.747e-06): z = 0.0902; replicate z [-0.168311238498924, -0.0833829636001876, 0.3942231403797064]
- t = 550: pooled +0.01876 +- 0.00202 vs exact 0.0197 (u_quad 5.964e-04): z = -0.4832; replicate z [0.40199830507080475, -2.503930342274495, 0.35868750502807273]

x-proxy: lambda_b 0.0141 (1/lambda_b 70.7); passages [77.5, 353.8, 620.0, 896.2]; near-separatrix 0.038, trapped 0.082; E||J||^3 growth rate on [330, 660] 0.0281; Hill of ||J||^3: [2.01, 2.77, 1.26, 0.69, 0.29, 0.42, 0.54]

Development outputs reproduced (max differences): {"LEX_a": {"max_rel_diff": {"Ef1": 1.2548810174597748e-15, "Ef3": 1.8795673181408877e-10, "EO": 1.0289778313587575e-15, "E_abs_f3": 8.764597000038436e-16}, "times_compared": 6}, "LEX_b": {"max_rel_diff": {"Ef1": 1.5036556883901353e-15, "Ef3": 2.0136243368475223e-11, "EO": 1.988576754231724e-15, "E_abs_f3": 6.597730955208979e-16}, "times_compared": 6}, "LEX_bh": {"max_rel_diff": {"Ef1": 2.067526588777885e-15, "Ef3": 4.0842017127783746e-11, "EO": 5.965730260623362e-16, "E_abs_f3": 5.532721602410121e-16}, "times_compared": 4}, "LEX_c": {"max_rel_diff": {"Ef1": 6.198825567730912e-16, "Ef3": 2.1633068448528285e-10, "EO": 5.824245343672565e-16, "E_abs_f3": 3.869077313400171e-16}, "times_compared": 4}, "LQM": {"max_abs_diff_O": 4.853895063661184e-13}, "LFE": {"max_abs_diff_mean": 0.0}, "LMC": {"max_rel_diff_means": 0.0}, "LLV": {"330": 3.243404852129438e-14, "440": 6.168826179743332e-11}, "CIDG": {"max_rel_diff_tails": 0.0}, "HSENS": {"passages_rounded": [77.5, 353.8, 620.0, 896.2], "dev_passages": [77.5, 353.8, 620.0, 896.2], "fractions": [0.038, 0.082], "dev_fractions": [0.038, 0.082], "n_sobol": 65536, "max_rel_diff_table_vs_printed": 0.013081792208930486}}

Adjoint vs finite differences: k = 1 3.114e-08, k = 3 0.0066

## L. Closure bound on the 2-D CI (rule D.2 of G12-G)

| observable | classes at A4-certified times | all 37 times | first uncertified closure t |
|---|---|---|---|
| p2 | {"negligible": 0, "uncertified": 0, "reduced": 29, "increased": 0, "inconclusive": 1} | {"negligible": 0, "uncertified": 7, "reduced": 29, "increased": 0, "inconclusive": 1} | 440.0000 |
| re | {"negligible": 1, "uncertified": 0, "reduced": 24, "increased": 3, "inconclusive": 2} | {"negligible": 1, "uncertified": 7, "reduced": 24, "increased": 3, "inconclusive": 2} | 440.0000 |
| im | {"negligible": 0, "uncertified": 0, "reduced": 24, "increased": 4, "inconclusive": 2} | {"negligible": 0, "uncertified": 7, "reduced": 24, "increased": 4, "inconclusive": 2} | 440.0000 |

## P. Positivity and nuclear distributions on the 2-D CI

Reproduction: {"PQX_256": {"reference": "QX_256", "max_abs_diff": 0.0, "reproduced": true}, "PQX_320": {"reference": "QX_320", "max_abs_diff": 0.0, "reproduced": true}, "PQM_base": {"reference": "QM_base", "max_abs_diff": 0.0, "reproduced": true}, "PQM_grid2": {"reference": "QM_grid2", "max_abs_diff": 0.0, "reproduced": true}}

| quantity | max | at t | u | resolved at max | first resolved t |
|---|---|---|---|---|---|
| QCLE N1_4d | 0.6322 | 880 | 0.0721 | True | 132.0000 |
| QCLE N1_xPx | 0.3600 | 880 | 0.0473 | True | 297.0000 |
| QCLE N1_yPy | 0.0045 | 374 | 1.825e-06 | True | 308.0000 |
| QCLE N1_xy | 0.0089 | 781 | 0.0018 | True | 220.0000 |
| QCLE N1_PxPy | 0.0194 | 660 | 0.0059 | True | 286.0000 |
| QCLE N1_x | 0.0061 | 781 | 2.076e-04 | True | 253.0000 |
| QCLE N1_y | 9.011e-07 | 693 | 3.489e-09 | False | - |
| QCLE N1_Px | 0.0082 | 649 | 0.0048 | False | 286.0000 |
| QCLE N1_Py | 1.287e-06 | 528 | 1.209e-09 | False | - |
| QCLE N2_4d | 0.4260 | 880 | 0.0363 | True | 22.0000 |
| QCLE N2_xPx | 0.1699 | 880 | 0.0251 | True | 308.0000 |
| QCLE N2_yPy | 0.0155 | 209 | 6.308e-11 | True | 22.0000 |
| QCLE N2_xy | 0.0063 | 869 | 0.0010 | True | 308.0000 |
| QCLE N2_PxPy | 0.0150 | 792 | 0.0012 | True | 231.0000 |
| QCLE N2_x | 0.0045 | 869 | 5.665e-04 | True | 319.0000 |
| QCLE N2_y | 1.221e-06 | 671 | 8.317e-09 | False | - |
| QCLE N2_Px | 0.0061 | 792 | 8.029e-04 | True | 396.0000 |
| QCLE N2_Py | 6.491e-07 | 473 | 1.391e-10 | False | - |
| QM N1_xPx | 0.4077 | 209 | 6.337e-05 | - | - |
| QM N1_yPy | 0.0049 | 374 | 7.318e-08 | - | - |
| QM N2_xPx | 0.3672 | 616 | 1.700e-04 | - | - |
| QM N2_yPy | 0.0152 | 209 | 4.552e-06 | - | - |

QM minima (non-negative by construction): {"min1_xy_min": 1.542150741027777e-147, "min1_PxPy_min": 0.0, "min2_xy_min": 0.0, "min2_PxPy_min": 0.0}

QCLE vs QM distribution distances (max over saves): {"D1_Px": {"max": 0.6203671389333987, "t_max": 319.0, "u_at_max": 0.005208687684679747, "defined_saves": 81, "p_min": 0.001}, "D1_x": {"max": 0.5790927450361535, "t_max": 759.0, "u_at_max": 0.00023435347156053332, "defined_saves": 81, "p_min": 0.001}, "D2_Px": {"max": 0.6429627785966237, "t_max": 627.0, "u_at_max": 0.005466617474964797, "defined_saves": 80, "p_min": 0.001}, "D2_x": {"max": 0.5375731464479092, "t_max": 682.0, "u_at_max": 0.0006333828557303356, "defined_saves": 80, "p_min": 0.001}}

## Units

| unit | wall s | peak MB | platform |
|---|---|---|---|
| PQX_256 | 27199 | 3281 | win32 |
| PQX_320 | 49814 | 5004 | win32 |
| CICB | 4 | 109 | win32 |
| CIDG | 3 | 400 | win32 |
| HSENS | 35 | 125 | win32 |
| LADJ | 36 | 63 | win32 |
| LQM | 3 | 63 | win32 |
| PQM_base | 30 | 94 | win32 |
| PQM_grid2 | 139 | 113 | win32 |
| LFE | 682 | 132 | win32 |
| LMC | 264 | 412 | win32 |
| LEX_a | 154 | 688 | win32 |
| LEX_b | 321 | 891 | win32 |
| LEX_bh | 628 | 1697 | win32 |
| LEX_c | 732 | 892 | win32 |
| LEX_d | 1252 | 893 | win32 |
| LEX_e | 2446 | 896 | win32 |
| LLC | 55 | 122 | win32 |
| LLV | 2449 | 197 | win32 |
