# REV1 summary

Registration 02_ALGORITHMS/REV1_REGISTRATION.md (sha 981f1d403ed14e30…).

## 1. G13-2D-CI Amendment A4 (PF-CCT analysis)
t_c = 121.0 (as registered: True); PF trajectories 1000000, orbits 1000.

| method | vs QM A/B/U/X | vs QCLE A/B/U/X |
|---|---|---|
| PBME | 43/96/9/0 | 35/7/2/0 |
| PF-PBME | 70/72/6/0 | 38/4/2/0 |
| PF-CCT | 55/9/26/21 | 33/0/0/0 |
| PF-CCT[orbit-only, corrected grouping] | 11/4/75/21 | 11/0/22/0 |
| PF-CCT[as run] | 3/12/75/21 | 3/0/30/0 |

As-run counts reproduce the frozen SUMMARY: {'QM': True, 'QCLE': True}.  First uncertified time (Kish n_eff < 20): {'p2': 440.0, 're': 440.0, 'im': 440.0}.
Consistency of the zeroth-order estimates, max |z|: {'p2': 2.5304166123681413, 're': 2.1497556494133687, 'im': 2.2058493844964264} (flag False).  Step refinement: {'max_certified': 2.0766530536842076e-08, 'max_all': 68.52901293337345}.
Certified-cell comparisons (Amendment A1, original rule beside): {"amended_A1": {"vs_PBME": {"vs_QM": {"better": 62, "worse": 0, "unresolved": 6, "not_assessable": 22}, "vs_QCLE": {"better": 11, "worse": 0, "unresolved": 4, "not_assessable": 18}}, "vs_PF-PBME": {"vs_QM": {"better": 48, "worse": 5, "unresolved": 20, "not_assessable": 17}, "vs_QCLE": {"better": 17, "worse": 0, "unresolved": 0, "not_assessable": 16}}}, "original_1.7": {"vs_PBME": {"vs_QM": {"better": 62, "worse": 0, "unresolved": 28, "not_assessable": 0}, "vs_QCLE": {"better": 11, "worse": 0, "unresolved": 22, "not_assessable": 0}}, "vs_PF-PBME": {"vs_QM": {"better": 57, "worse": 13, "unresolved": 20, "not_assessable": 0}, "vs_QCLE": {"better": 26, "worse": 7, "unresolved": 0, "not_assessable": 0}}}}

Named cells:
- B_vs_QM: ['re t=264: +0.0086 +/- 0.0017', 're t=275: +0.0092 +/- 0.0020', 're t=286: +0.0097 +/- 0.0024', 'im t=187: +0.0079 +/- 0.0008', 'im t=198: +0.0097 +/- 0.0009', 'im t=209: +0.0108 +/- 0.0009', 'im t=220: +0.0110 +/- 0.0010', 'im t=231: +0.0101 +/- 0.0011', 'im t=242: +0.0083 +/- 0.0012']
- B_vs_QCLE: []
- worse_than_PBME: []
- worse_than_PF-PBME: ['re t=242 (QM): CCT +0.00576, PF-PBME -0.00091', 're t=253 (QM): CCT +0.00745, PF-PBME -0.00077', 're t=264 (QM): CCT +0.00858, PF-PBME -0.00140', 're t=275 (QM): CCT +0.00924, PF-PBME -0.00256', 're t=286 (QM): CCT +0.00968, PF-PBME -0.00406']
- worse_than_PF-PBME_original_rule: ['p2 t=11 (QM): CCT -0.00002, PF-PBME -0.00001', 'p2 t=11 (QCLE): CCT -0.00002, PF-PBME -0.00001', 'p2 t=22 (QM): CCT -0.00003, PF-PBME -0.00001', 'p2 t=22 (QCLE): CCT -0.00003, PF-PBME -0.00001', 'p2 t=33 (QM): CCT -0.00005, PF-PBME +0.00003', 'p2 t=33 (QCLE): CCT -0.00005, PF-PBME +0.00003', 're t=242 (QM): CCT +0.00576, PF-PBME -0.00091', 're t=253 (QM): CCT +0.00745, PF-PBME -0.00077', 're t=264 (QM): CCT +0.00858, PF-PBME -0.00140', 're t=275 (QM): CCT +0.00924, PF-PBME -0.00256', 're t=286 (QM): CCT +0.00968, PF-PBME -0.00406', 'im t=11 (QM): CCT +0.00003, PF-PBME +0.00003', 'im t=11 (QCLE): CCT +0.00003, PF-PBME +0.00003', 'im t=22 (QM): CCT +0.00004, PF-PBME +0.00003', 'im t=22 (QCLE): CCT +0.00004, PF-PBME +0.00003', 'im t=33 (QM): CCT +0.00005, PF-PBME +0.00002', 'im t=33 (QCLE): CCT +0.00005, PF-PBME +0.00002', 'im t=44 (QM): CCT +0.00007, PF-PBME -0.00005', 'im t=44 (QCLE): CCT +0.00007, PF-PBME -0.00004', 'im t=143 (QM): CCT +0.00074, PF-PBME +0.00006']

## 2. Focused PBME vs the QCLE (24 registered Tully cells; SE bound n^-1/2)
Categories: {'rho22': {'A': 3, 'B': 8, 'U': 13}, 'adiab_upper': {'A': 6, 'B': 9, 'U': 9}, 're_rho12': {'A': 4, 'B': 2, 'U': 18}, 'im_rho12': {'A': 6, 'B': 0, 'U': 18}}
Mean |error|: {'e_focused': {'rho22': 0.015856225755502867, 'adiab_upper': 0.01655861126271687, 're_rho12': 0.004070454303797068, 'im_rho12': 0.0020456302188228514}, 'e_paper_pbme': {'rho22': 0.020571813480012774, 'adiab_upper': 0.021996406553141373, 're_rho12': 0.00579216881442269, 'im_rho12': 0.0027354019742617426}, 'e_pf_cct': {'rho22': 0.002416548069981972, 'adiab_upper': 0.0027571468385806006, 're_rho12': 0.0032429665075487985, 'im_rho12': 0.001983034465587568}, 'e_pf_pbme': {'rho22': 0.007350830664115977, 'adiab_upper': 0.009004345830248499, 're_rho12': 0.003939279560810899, 'im_rho12': 0.0020704685929085007}}

## 3. Cost table
COST/cost_raw_runs.csv, COST/cost_pipeline_units.csv

## 4. PBME time-step checks (registered criterion: |d| + 1.96 se_d <= 0.1 SE_prod)
- 2-D CI: ratio max 0.0421, pass True; per observable max |d|: p2 1.09e-05, re 5.27e-06, im 7.84e-06, up 1.59e-05
- Tully P0 = 10: |d rho(T)| [0.0002335130419849757, 0.00023351304249632858], ratio max 2.53, pass False; energy drift {'0.5': 2.1482683151829995e-07, '0.25': 5.3710983410892865e-08}
- Tully P0 = 20: |d rho(T)| [7.522026713099872e-07, 7.522025744459624e-07], ratio max 0.00191, pass True; energy drift {'0.5': 1.8942148982681317e-07, '0.25': 4.735518642495773e-08}
