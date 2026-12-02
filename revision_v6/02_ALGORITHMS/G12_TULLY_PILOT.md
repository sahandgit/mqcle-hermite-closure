# G11/G12 — CCT reviewer pipeline and Tully pilot (session S20261116-02)

**G12 pilot (registered gate): FAIL.** Per the instruction, the pipeline therefore stops before the Tully production stage
and the anharmonic conical intersection; nothing beyond stage 2 was run. Registration:
`06_LOCAL_EXECUTION/session_records/S20261116-02_RUNBOOK.md`. Machine output: `13_PIPELINE_RESULTS/` (REPORT.md,
gate_summary.json, tully_pilot/results.json, tully_figure.png and its CSV). All runs are on the Cowork Linux VM; native Windows
execution is **not yet verified**.

## Implemented equations
- PBME characteristics (B4) in reduced variables $x=(s_0,\mathbf S,R,P)$:
  - $\dot{\mathbf S}=2\mathbf b\times\mathbf S$
  - $\dot R=P/M$
  - $\dot P=-V_b'-h_0'(s_0-1)-\mathbf b'\cdot\mathbf S$
  - Tully: traceless partition, $h_0=0$, $V_b=\tfrac12(E_0-Ae^{-BR^2})$, $\mathbf b=(Ce^{-DR^2},0,\tfrac12(Ae^{-BR^2}-E_0))$.
- CCT (B7)–(B8) is evaluated through the adjoint form of the verified G09-P variational equations. For
  $U(s,y)=O(\Phi_{t-s}y)$, writing $\sigma=t-s$:
  - $g'=Df^Tg$
  - $H'=Df^TH+HDf+\sum_mg_mD^2f_m$
  - $T'=\mathrm{sym}(Df^TT)+\mathrm{sym}(D^2f\,H)+\sum_mg_mD^3f_m$
  - integrand $\kappa_t(s)=\tfrac14\big[\tfrac14\sum Q_{ab}T_{Pab}+\tfrac12\sum\tau_aH_{Pa}\big]$, which equals Eq. (B6) on
    the composed observable;
  - Duhamel integral by composite Simpson; RK4 with $h=1$ a.u.
- Verification:
  - $f$, $Df$, $D^2f$ and $D^3f$ (fourth derivatives of $V_b$ and $\mathbf b$) match sympy to $3\times10^{-17}$ for Tully,
    the NL model and the 2-D CI model.
  - The adjoint correction matches the G09-P forward jets to $5.3\times10^{-11}$ (LVC A, B and NL).
  - Zero-time normalisation $|z|\le3.0$; traceless trace correction exactly 0.
  - Import audit: the CCT path has no grid solver and no density reconstruction.

## Pilot results ($N=600$ matched samples per point; CCT $=$ PBME$_{\rm ref}$ (1.2 M) $+\langle\Delta O\rangle$)

| $P_0$ | $t$ | QCLE $\rho^{22}$ | PBME $\rho^{22}$ | CCT $\rho^{22}$ (±U) | $E_{\rm PBME}$ | $E_{\rm CCT}$ | C12 |
|---|---|---|---|---|---|---|---|
| 30 | 800 | 0.05403 | 0.05363 | 0.05390 ± 3.2e-4 | 4.0e-4 | 1.4e-4 | unresolved |
| 30 | 1000 | 0.70814 | 0.71247 | 0.70520 ± 1.3e-3 | 4.3e-3 | 3.0e-3 | unresolved |
| 30 | 1200 | 0.61720 | 0.58674 | 0.61327 ± 5.8e-3 | 3.05e-2 | 3.9e-3 | improved |
| 30 | 2000 | 0.64132 | 0.60914 | 0.63440 ± 3.9e-3 | 3.22e-2 | 6.9e-3 | improved |
| 40 | 600 | 0.04648 | 0.04620 | 0.04630 ± 2.8e-4 | 2.8e-4 | 1.8e-4 | unresolved |
| 40 | 750 | 0.61919 | 0.62522 | 0.61891 ± 1.1e-3 | 6.0e-3 | 2.9e-4 | improved |
| 40 | 900 | 0.35420 | 0.38372 | 0.35377 ± 1.9e-3 | 2.95e-2 | 4.3e-4 | improved |
| 40 | 1500 | 0.29956 | 0.32983 | 0.29677 ± 1.6e-3 | 3.03e-2 | 2.8e-3 | improved |

### Gate items
- **Passed:** T1–T7 (zero-time normalisation, signs, small-time agreement, $\Delta_t\le4\times10^{-7}$, resolved
  corrections, seed halves, import audit), and matched-vs-reference PBME consistency ($|z|\le1.9$).
- **T8 passed for $P_0=40$:** $p_2$ improved at 2 of 3 window times and at $T$; coherences improved or unresolved.
- **T8 failed for $P_0=30$, for two reasons:**
  1. $p_2$ is improved at only 1 of 3 window times. At $t=800$ and $1000$ both methods are within about
     $4\times10^{-3}$ of QCLE, and the difference is unresolved.
  2. Im ρ₁₂ at $t=2000$ is a resolved worsening, though marginally:
     - CCT $-0.0207\pm0.0065$ vs QCLE $-0.0117$, PBME $-0.0102$;
     - the correction itself is only $-0.0105\pm0.0060$ (1.7 s.e.).

### Findings
- Where PBME's error is large, CCT removes 78–99 % of it. Examples for $p_2$:
  - $P_0=40$, $t=900$: from $2.95\times10^{-2}$ to $4.3\times10^{-4}$;
  - $P_0=30$, $t=1200$: from $3.05\times10^{-2}$ to $3.9\times10^{-3}$.
- A resolved residual remains at the final time:
  - $P_0=30$: $6.9\times10^{-3}$ (78 % reduction);
  - $P_0=40$: $2.8\times10^{-3}$ (91 % reduction).
  This residual is the expected beyond-first-order part.
- Variance stays moderate for populations: s.e.$(\langle\Delta O\rangle)$ is $4\times10^{-3}$ ($P_0=30$, $T$) and
  $1\times10^{-3}$ ($P_0=40$, $T$) at $N=600$.
- Coherences are noisier: s.e. about $6\times10^{-3}$ at $P_0=30$, $T$. That is larger than PBME's coherence errors
  there, so those comparisons are mostly unresolved.
- ⟨P⟩ and the trace are uninformative at this $N$: their PBME reference is matched-only, with s.e. 1–2 and 0.05.

### Cost
- About 0.04 s per trajectory per a.u. of output time on the VM, for one backward sweep with 5 observables.
- The 44 units used 4 800 trajectories and 2 074 s of compute.
- Peak RSS 89 MB.

## Pipeline status (G11)
**Built:**
- `run_reviewers.cmd` creates or reuses `.venv_reviewers`, installs `requirements.lock` (the workstation's recorded
  versions), sets BLAS/OpenMP threads to 2, and runs `python -m reviewer_pipeline run --config
  configs/reviewer_suite.yaml --resume`.
- Exit codes: 0 all gates passed, 2 a gate failed, 3 incomplete, 1 error.
- Units are written atomically: an npz first, then a JSON marker carrying the npz's sha256. Runs resume and never
  double-count.

**Stage status:**

| Stage | Status |
|---|---|
| 0 | Implemented; PASS on the VM: 20 reference hashes |
| 1 | Implemented; PASS on the VM |
| 2 | Implemented; FAIL on the VM: the registered gate |
| 3 | Implemented, **not run** |
| 4–5 | **Not implemented.** They require G12 acceptance; the pipeline reports NOT_IMPLEMENTED and returns 3 |

- On Windows the pipeline reuses the VM-computed pilot units (they are portable), reports the same G12 FAIL, and exits
  with code 2.

**Not verified:** the `.cmd` launcher and the dependency install on native Windows.

## Disclosures and limitations
- Development runs on the VM in /tmp (test_core, timing) are disclosed in the runbook.
- The pipeline invocations exit nonzero by design (3 = incomplete, 2 = gate), so `run_logged` lists them as FAILED.
- P20 has no QCLE time series in the 07 format; it is excluded from production and remains untested.
- Momentum-resolved observables are limited to ⟨P⟩. Adiabatic populations are not computed.
- Stopping here follows the instruction. Any criterion change (window rule, N, coherence handling) would be a
  post-registered amendment requiring the researcher's decision.
