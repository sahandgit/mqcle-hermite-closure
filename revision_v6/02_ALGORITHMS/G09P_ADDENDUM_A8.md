# G09-P addendum — Amendment 8: post-registered re-analysis of P1 and P4 (session S20261116-01)

The registered G09-P report (`G09P_CCT_VALIDATION.md`, sha256 19d325d2…) is unchanged. Its verdicts stand: P1, P4 and
P5 formal FAIL, outcome **REVISE**. This addendum documents a re-analysis approved by the researcher on 2026-11-15
(23:56 Toronto). It can show that a registered test was badly designed; it cannot make that test pass retrospectively.
The researcher decided:
- CCT stays the single active algorithm for the JCP revision;
- P1 and P4 are re-analysed under a documented, post-registered rule;
- P5 keeps its formal failure.
Rules: `session_records/S20261116-01_RUNBOOK.md`. Runs: `runs/S20261116-01_*`.

## Rule
For $t\in\{0.003125, 0.0125\}$ and every entry ($E_{\rm PBME}$, $E_{\rm CCT}$, reference-free $\langle\Delta O\rangle$; 11
observables), with $m=5$:
$$D=\Big|X_{\rm VM}(t)-\sum_{n\le5}a_nt^n\Big|\le U(t)+R_6(t),\qquad R_6(t)=|a_6|t^6+\frac{|a_7|t^7}{1-\rho t},\quad\rho=|a_7/a_6|.$$
- $a_6$ and $a_7$ are exact (word expansion to order 7). They were computed for every (model, observable) pair with
  $D>U$ in stage 1 — nine pairs.
- U is the P3/P4 uncertainty $\Delta_q+\Delta_t+\Delta_x$ (+ reference or grid error). For the original G09-O L1 data,
  $U=|E_{L1}-E_{F2}|+U_{F2}$.
- Orders (NL model): $n_0$ is the first non-zero exact coefficient. Slopes are fitted only inside the window where the
  leading term dominates, $\sum_{n>n_0}|a_n|t^{n-n_0}\le0.1|a_{n_0}|$, and must satisfy $|{\rm slope}-n_0|\le0.15$.

## Results

| Data set | Entries | Pass | Failures (D vs U + R₆) |
|---|---|---|---|
| A, original P1g data (G09-O L1) | 66 | 66 | — |
| A, F2 best estimates | 66 | 66 | — |
| B, F2 best estimates | 66 | 65 | σ_y CCT, t = 0.0125: 5.9×10⁻¹⁴ vs 2.6×10⁻¹⁴ (exact a₆ = a₇ = 0) |
| NL, F2 best estimates | 66 | 62 | σ_y PBME and CCT, t = 0.003125: 4.7×10⁻¹⁶ vs 1.6–1.9×10⁻¹⁶; ψ_I R PBME, t = 0.0125: 1.23×10⁻¹⁴ vs 1.20×10⁻¹⁴; σ_y CCT, t = 0.0125: 9.1×10⁻¹⁵ vs 3.0×10⁻¹⁵ |

- **P1-revised: FAIL** (1 of 198 entries).
- **P4-revised, Taylor part: FAIL** (4 of 66 entries).
- **P4-revised, orders: PASS.** These 11 slopes fall in their asymptotic windows:
  - PBME: σ_x 4.00 [4], σ_y 5.01 [5], σ_zR 2.00 [2], ψ_IR 4.00 [4], σ_z cos P 0.97 [1], σ_z sin P 1.01 [1],
    ψ_I cos P 2.01 [2], ψ_I sin P 1.97 [2], ψ₄P² 0.97 [1];
  - CCT: σ_z sin P 3.02 [3], ψ₄P² 2.00 [2].
  - The other entries have no resolved points inside their window.

**What the failures mean.**
- All 66 reference-free corrections ⟨ΔO⟩ pass in every data set, and they test the CCT algebra directly.
- Every failure is an absolute discrepancy of at most 6×10⁻¹⁴, almost all in σ_y. There the exact remainder is zero (CCT)
  or too small, so truncation cannot explain them.
- They are numerical errors that exceed our U estimate. At t = 0.003125 they sit at round-off level. U contains no
  floating-point floor, and the reference's own error enters only through the 80/120-state difference.
- So the failures show where our uncertainty model stops, not an algebraic defect. A further rule with a round-off
  floor in U would be another post-hoc change, and it is not applied here.

## Corrections
1. **The G09-P report's σ_y explanation is wrong.** It attributed the σ_y deviation at t = 0.0125 (P1g, P4) to order-5
   truncation.
   - The exact order-6 term has the opposite sign to that deviation: c₆ = 0.00504 in partitions A and B, 0.0103 in NL.
   - The corrections ⟨ΔO⟩ match Taylor through order 7.
   - The deviation is therefore a numerical error of about 6×10⁻¹⁴, shared by the PBME and CCT values. It is not
     truncation.
2. **Erratum to Proposition 3(c) of the G09-O study notes.** The order-8 bound for momentum-integrated CCT errors holds
   only for σ_z and σ_x.
   - For σ_y the chains $A^3CA^2C$, $A^4CAC$, $A^5CC$ survive (run P1w), so the supported bound is $O(t^7)$.
   - For the registered initial state the σ_y CCT coefficients $d_6=d_7=0$ in partition B and in the NL model.
   - Corrected notes: `CCT_study_notes_G09O_v2.pdf` (sha256 a83f6e45…) and its source `.tex` (cf69accf…). v1 is
     unchanged.

## Scope that remains
- P5's formal failure stands. Heavy-tailed sampling weights affect PBME and CCT equally, but that does not prove the
  source of the failure.
- CCT is a short-time method: the s.e. ratio at t = 2π is up to 771 (A) and 126 (B).
- **Framing for the revision (researcher):** a closure-informed, branch-free trajectory evaluation of the mapping-QCLE
  excess correction, with Hermite selection-rule accuracy guarantees.
- **Agent note on that wording:** the guarantees are short-time asymptotic error orders, not uniform-in-time bounds:
  - momentum-resolved $O(t^3)$;
  - position-resolved $\ge6$;
  - momentum-integrated $\ge8$ for σ_z and σ_x, $\ge7$ for σ_y.
