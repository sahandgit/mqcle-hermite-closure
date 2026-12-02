# G13-2D-CI Amendment A5.1: registered time set and the finer QCLE reference

Registration 02_ALGORITHMS/G13CI_AMENDMENT_A5_1.md (sha 531efec753af0b37...); code key 1fbb913509c49c45; A5.1 units complete: True; all A5.1 units native Windows: True.

## 1. The A5 reference R^ext

| evaluation | t_c^ext | D1 max(\|R - QM\| - u) | at | QCLE fails (D1) | QCLE vs QM A/B/U | PBME / PF-PBME / PF-CCT (A4) vs R^ext, A/B/U/X |
|---|---|---|---|---|---|---|
| A5 as run (record) | 1100.0 | 0.0459 | 37 analysis times | - | {"A": 119, "B": 28, "U": 1} | {"PBME": {"A": 11, "B": 84, "U": 9, "X": 0}, "PF-PBME": {"A": 27, "B": 66, "U": 11, "X": 0}, "PF-CCT": {"A": 40, "B": 0, "U": 17, "X": 21}} |
| A5 as run (recomputed) | 1100.0 | 0.0459 | {"obs": "right", "t": 660.0} | False | {"A": 119, "B": 28, "U": 1} | {"PBME": {"A": 11, "B": 84, "U": 9, "X": 0}, "PF-PBME": {"A": 27, "B": 66, "U": 11, "X": 0}, "PF-CCT": {"A": 40, "B": 0, "U": 17, "X": 21}} |
| registered saved grid | 1100.0 | 0.0553 | {"obs": "right", "t": 638.0} | True | {"A": 214, "B": 170, "U": 16} | {"PBME": {"A": 27, "B": 295, "U": 34, "X": 0}, "PF-PBME": {"A": 27, "B": 66, "U": 11, "X": 0}, "PF-CCT": {"A": 40, "B": 0, "U": 17, "X": 21}, "PF-CCT (A6)": {"A": 13, "B": 1, "U": 7, "X": 0}} |

Saves with D1 value >= 0.05 (saved grid, R^ext): [{"obs": "right", "t": 638.0, "value": 0.055346195381713814}, {"obs": "right", "t": 671.0, "value": 0.05140139920592035}, {"obs": "right", "t": 682.0, "value": 0.05348347116242114}]

C3a: {"u_QM_max_37": 3.1214026678938467e-06, "u_QM_max_saved": 5.434119710878704e-06, "pass": true}

## 2. A3 categories of PBME vs QM (u = u_QM)
- at the 37 analysis times (as run): {"A": 43, "B": 96, "U": 9}
- on the registered saved grid: {"A": 59, "B": 312, "U": 29}

## 3. Gate Y: max |S_y24 - S_y32| = 1.551e-04 (limit 0.001): PASS
Per observable: {"p2": 4.243828405187111e-05, "re": 1.7558391032970744e-05, "im": 2.86053311073578e-05, "up": 0.00015509081189435392, "right": 1.950821621354848e-06}

## 4. The A5.1 reference R^448 = S_448 (primary)
t_c^448 = 880.0.  First save with u_448 > 0.005: {"p2": null, "re": null, "im": 891.0, "up": 1056.0, "right": 1056.0}.
Largest u_448 in the window: {"p2": 0.0025046764650670794, "re": 0.003028667751726992, "im": 0.004571588972894267, "up": 0.002802056825524424, "right": 0.004321265660161777}
Largest terms in the window (dx, dt, dy): {"p2": {"dx": 0.0022012448834590193, "dt": 0.00022231983376619358, "dy": 1.973036494629099e-05}, "re": {"dx": 0.0027714562357213438, "dt": 0.0007389167008277076, "dy": 6.299792035618923e-06}, "im": {"dx": 0.0031047863787143914, "dt": 0.0017852775605669696, "dy": 6.74953518826904e-06}, "up": {"dx": 0.0016880876937330203, "dt": 0.0015426134015543713, "dy": 0.0002307432373452878}, "right": {"dx": 0.002811770214815934, "dt": 0.0015092645513354874, "dy": 8.375191354326184e-07}}
max |S_448 - S_320|: {"p2": 0.0010531924602296128, "re": 0.0019668155671117415, "im": 0.0029674462307696867, "up": 0.002400303398751691, "right": 0.003628958730106824}
max |S_448 - S_256|: {"p2": 0.0022012448834590193, "re": 0.0027714562357213438, "im": 0.0039866736429278946, "up": 0.005115463418198296, "right": 0.006376542292715559}
Sentinels (reported, not gated), max: {"QX_y24": {"bx": 0.030216857508791807, "by": 0.0006274163946336643, "bPx": 0.06202704658100671, "bPy": 0.002327774364705323}, "QX_448": {"bx": 0.00306703362971888, "by": 0.0002582880586383087, "bPx": 0.003304434482563411, "bPy": 0.0005855814907440721}}
Trace drift: {"QX_y24": 1.2090328738167955e-13, "QX_448": 8.804068585277491e-14}

**(a) D1**: max over saved t in (0, 880.0] of (|R^448 - QM| - u_448 - u_QM) = 0.0504 at {"obs": "right", "t": 638.0} (threshold 0.05): **QCLE fails by the D1 rule: True**.
Per observable: {"p2": 0.015569765263172775, "re": 0.026040560032084242, "im": 0.02606592485219456, "up": 0.009460656236015275, "right": 0.05039994778596013}
Max |R^448 - QM|: {"p2": 0.018001904175499073, "re": 0.027695909342085295, "im": 0.028787295604618884, "up": 0.011709951742563729, "right": 0.05472165873054957}
Saves with a value >= 0.05: [{"obs": "right", "t": 638.0, "value": 0.05039994778596013}]

**(b) QCLE vs QM categories** (saved grid, window; EPS 0.005, u = u_448 + u_QM): {"A": 190, "B": 104, "U": 26}

**(c) Methods vs R^448** at their registered times in (121, 880.0]: {"PBME": {"A": 17, "B": 216, "U": 43, "X": 0}, "PF-PBME": {"A": 28, "B": 58, "U": 10, "X": 0}, "PF-CCT": {"A": 40, "B": 0, "U": 17, "X": 15}, "PF-CCT (A6)": {"A": 13, "B": 1, "U": 7, "X": 0}}

**(e) Consistency**: |R^448 - R^ext| > u_448 + u_Q^ext at 0 of 400 comparisons; with the A3 reference on [0, 121]: {"p2": {"max_abs_diff": 4.560408972981156e-06, "n_exceed": 0}, "re": {"max_abs_diff": 1.7612606656827387e-05, "n_exceed": 0}, "im": {"max_abs_diff": 4.1322107159347254e-06, "n_exceed": 0}, "up": {"max_abs_diff": 0.00019737095896865675, "n_exceed": 0}, "right": {"max_abs_diff": 3.142847475168242e-05, "n_exceed": 0}}

## Units

| unit | wall s | peak MB | s/pt-step | platform |
|---|---|---|---|---|
| QX_y24 | 2126 | 404 | 5.37e-07 | win32 |
| QX_448 | 105496 | 5489 | 1.08e-06 | win32 |

Tables: table_qcle_vs_qm_saved_grid.csv, table_methods_vs_qcle_a51.csv, table_a3_pbme_vs_qm_saved_grid.csv.
