# Reviewer pipeline report

Generated 2026-11-17T12:16:06Z on win32 (native Windows: yes); project root `D:\Paper_SNN_MQCLE\revision_v6`; config `configs\reviewer_suite.yaml`.

| Stage | Status |
|---|---|
| 0 environment/provenance/validation | PASS |
| 1 self-tests | PASS |
| error | Traceback (most recent call last):
  File "D:\Paper_SNN_MQCLE\revision_v6\08_CODE\reviewer_pipeline\cli.py", line 273, in main
    status[name] = st = fn()
                        ~~^^
  File "D:\Paper_SNN_MQCLE\revision_v6\08_CODE\reviewer_pipeline\cli.py", line 268, in <lambda>
    ("2a", "2a G12-A diagnostic", lambda: stage_g12a(cfg, out, L, args, t0)), ("3", "3 Tully production (G12-D)", lambda: stage_units("3", cfg, out, L, args, plan, t0)),
                                                                                                                          ~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "D:\Paper_SNN_MQCLE\revision_v6\08_CODE\reviewer_pipeline\cli.py", line 174, in stage_units
    res = production.analyze(sc, d / "units", raw, mode=sc["mode"]); production.write_outputs(res, d, production.References(raw), sc); st = res["gate"]["status"]
  File "D:\Paper_SNN_MQCLE\revision_v6\08_CODE\reviewer_pipeline\production.py", line 167, in analyze
    Q = refs.qcle(P0, o, t); e.update(qcle=Q, direct_minus_qcle=m0 + md - Q)
KeyError: 't = 343.0 is not a saved QCLE P70 frame'
 |

Execution plan: 4 worker(s) x 1 thread; RAM budget 1.053 GB (unit <= 0.454 GB); hardware {"platform": "win32", "native_windows": true, "logical_cpus": 4, "usable_cpus": 4, "physical_cores": 4, "ram_total_gb": 15.74899673461914, "ram_available_gb": 2.0534896850585938}; notes: memory budget 1.05 GB holds 2 of the largest units (model 0.45 GB) at once; units are admitted by estimated memory (refined from measured peaks), so the budget is never exceeded; free RAM or lower --reserve-ram-gb (now 1 GB) to allow more.

## Retained classifications (not relabelled)

- G12 Tully pilot gate (S20261116-02): **FAIL** (retained).
- G12-A diagnostic (S20261116-03): **G12-A SUPPORTS ADVANCEMENT**; R2 gate PASS.
- G12-C coherence audit: C0–C5 PASS, C6 UNRESOLVED, C7 no implementation defect (`14_AUDIT/G12C/G12C_AUDIT_v1.md`).
- G12-D production runs under an explicit researcher authorisation that overrides, without relabelling, the retained pilot FAIL.

## tully_pilot: gate FAIL

| P0 | t | obs | QCLE | PBME (±U) | CCT (±U) | E_PBME | E_CCT | class |
|---|---|---|---|---|---|---|---|---|
| 30 | 800 | p2 | 0.054035 | 0.053634 ± 3.2e-04 | 0.053897 ± 3.2e-04 | 4.01e-04 | 1.37e-04 | unresolved |
| 30 | 800 | re_c12 | -0.191925 | -0.191149 ± 6.8e-04 | -0.191048 ± 6.8e-04 | 7.77e-04 | 8.77e-04 | unresolved |
| 30 | 800 | im_c12 | 0.053466 | 0.052652 ± 6.4e-04 | 0.053071 ± 6.4e-04 | 8.13e-04 | 3.94e-04 | unresolved |
| 30 | 800 | meanP | 30.148193 | 29.481395 ± 1.5e+00 | 29.481220 ± 1.5e+00 | 6.67e-01 | 6.67e-01 | unresolved |
| 30 | 1000 | p2 | 0.708145 | 0.712465 ± 9.2e-04 | 0.705199 ± 1.3e-03 | 4.32e-03 | 2.95e-03 | unresolved |
| 30 | 1000 | re_c12 | -0.193033 | -0.190244 ± 6.9e-04 | -0.193759 ± 1.4e-03 | 2.79e-03 | 7.25e-04 | unresolved |
| 30 | 1000 | im_c12 | 0.032793 | 0.031330 ± 7.1e-04 | 0.032811 ± 1.5e-03 | 1.46e-03 | 1.76e-05 | unresolved |
| 30 | 1000 | meanP | 31.903829 | 30.986283 ± 1.6e+00 | 31.002885 ± 1.6e+00 | 9.18e-01 | 9.01e-01 | unresolved |
| 30 | 1200 | p2 | 0.617197 | 0.586740 ± 8.5e-04 | 0.613273 ± 5.8e-03 | 3.05e-02 | 3.92e-03 | improved |
| 30 | 1200 | re_c12 | 0.117066 | 0.115932 ± 6.7e-04 | 0.123440 ± 5.6e-03 | 1.13e-03 | 6.37e-03 | unresolved |
| 30 | 1200 | im_c12 | 0.014204 | 0.011022 ± 6.9e-04 | 0.014357 ± 5.5e-03 | 3.18e-03 | 1.53e-04 | unresolved |
| 30 | 1200 | meanP | 28.280134 | 30.390401 ± 1.4e+00 | 30.248719 ± 1.4e+00 | 2.11e+00 | 1.97e+00 | unresolved |
| 30 | 2000 | p2 | 0.641318 | 0.609140 ± 8.4e-04 | 0.634403 ± 3.9e-03 | 3.22e-02 | 6.92e-03 | improved |
| 30 | 2000 | re_c12 | -0.011230 | -0.010697 ± 7.0e-04 | -0.003652 ± 6.6e-03 | 5.32e-04 | 7.58e-03 | unresolved |
| 30 | 2000 | im_c12 | -0.011654 | -0.010237 ± 7.2e-04 | -0.020718 ± 6.5e-03 | 1.42e-03 | 9.06e-03 | worse |
| 30 | 2000 | meanP | 27.726357 | 27.911302 ± 1.4e+00 | 27.689289 ± 1.4e+00 | 1.85e-01 | 3.71e-02 | unresolved |
| 40 | 600 | p2 | 0.046479 | 0.046196 ± 2.8e-04 | 0.046303 ± 2.8e-04 | 2.84e-04 | 1.76e-04 | unresolved |
| 40 | 600 | re_c12 | -0.183924 | -0.183889 ± 6.1e-04 | -0.183789 ± 6.1e-04 | 3.57e-05 | 1.35e-04 | unresolved |
| 40 | 600 | im_c12 | 0.056866 | 0.057361 ± 6.9e-04 | 0.057506 ± 6.9e-04 | 4.95e-04 | 6.40e-04 | unresolved |
| 40 | 600 | meanP | 40.102866 | 40.050210 ± 1.9e+00 | 40.050208 ± 1.9e+00 | 5.27e-02 | 5.27e-02 | unresolved |
| 40 | 750 | p2 | 0.619194 | 0.625224 ± 9.3e-04 | 0.618907 ± 1.1e-03 | 6.03e-03 | 2.87e-04 | improved |
| 40 | 750 | re_c12 | -0.055156 | -0.055690 ± 6.6e-04 | -0.055030 ± 8.5e-04 | 5.34e-04 | 1.27e-04 | unresolved |
| 40 | 750 | im_c12 | -0.064646 | -0.060200 ± 6.7e-04 | -0.062774 ± 9.3e-04 | 4.45e-03 | 1.87e-03 | improved |
| 40 | 750 | meanP | 41.274895 | 41.559242 ± 2.0e+00 | 41.577892 ± 2.0e+00 | 2.84e-01 | 3.03e-01 | unresolved |
| 40 | 900 | p2 | 0.354198 | 0.383718 ± 7.9e-04 | 0.353768 ± 1.9e-03 | 2.95e-02 | 4.30e-04 | improved |
| 40 | 900 | re_c12 | -0.091422 | -0.086735 ± 6.7e-04 | -0.087413 ± 2.1e-03 | 4.69e-03 | 4.01e-03 | unresolved |
| 40 | 900 | im_c12 | -0.104998 | -0.099838 ± 7.1e-04 | -0.103087 ± 2.3e-03 | 5.16e-03 | 1.91e-03 | improved |
| 40 | 900 | meanP | 39.604089 | 40.459548 ± 1.9e+00 | 40.657886 ± 1.9e+00 | 8.55e-01 | 1.05e+00 | unresolved |
| 40 | 1500 | p2 | 0.299557 | 0.329827 ± 7.1e-04 | 0.296774 ± 1.6e-03 | 3.03e-02 | 2.78e-03 | improved |
| 40 | 1500 | re_c12 | -0.047648 | -0.044690 ± 7.3e-04 | -0.047095 ± 3.0e-03 | 2.96e-03 | 5.53e-04 | unresolved |
| 40 | 1500 | im_c12 | -0.012758 | -0.006551 ± 7.3e-04 | -0.010282 ± 2.9e-03 | 6.21e-03 | 2.48e-03 | improved |
| 40 | 1500 | meanP | 39.209433 | 37.790426 ± 1.9e+00 | 38.089315 ± 1.9e+00 | 1.42e+00 | 1.12e+00 | unresolved |

No value in this report was entered by hand. U (unresolved) never means equality.
