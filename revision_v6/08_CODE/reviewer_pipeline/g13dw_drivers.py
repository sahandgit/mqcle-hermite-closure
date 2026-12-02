"""G13-DW drivers (registration 02_ALGORITHMS/G13DW_REGISTRATION.md sections A, E): one function per method, plain arrays out.
Submitted solvers (../src, read-only) are called unchanged through g13dw_model.SrcDW; PF-PBME / PF-CCT use the revision pf/cct code
through g13dw_model.TrajDW.  Observables: p2 = rho22, re/im = rho12 = <1|rho|2>, up = upper adiabatic population, right = int_{R>0} Tr rho."""
import importlib.util, math
import numpy as np
from .g13dw_model import SrcDW, TrajDW, rhs_lean, register_bhat, bhat, SCRIPTS
from . import pf, mapping
from .util import choose_h
from .cct import uniform_grid
N1S = 1.5
KEYS = ("t", "p2", "re", "im", "up", "right")


def _steps(T, dt, n_out):
    n = int(round(T / dt))
    if abs(n * dt - T) > 1e-9 * T or n % n_out: raise ValueError(f"T/dt = {T / dt} must be an integer multiple of n_out = {n_out}")
    return n, n // n_out


def _out(extra=()): return {k: [] for k in KEYS + tuple(extra)}


def right_weights(R):
    """Trapezoid weights of the cut at R = 0 on a uniform grid: 1 for R > 0, 1/2 at R = 0, 0 otherwise (O(dR^2), not O(dR))."""
    R = np.asarray(R, float); w = (R > 0).astype(float); w[np.abs(R) < 1e-12 * max(1.0, float(np.max(np.abs(R))))] = 0.5; return w
def _arr(d): return {k: np.asarray(v, float) for k, v in d.items()}


def run_qm(p, box, n_R, dt, T, n_out):
    """Schroedinger, submitted split-operator propagator; rho12 = conj(<psi_1|psi_2>) as in scripts/16_paper_figures.py (l. 488)."""
    from mqcle.schrodinger import build_schrodinger_grid, gaussian_wavepacket, SplitOperatorPropagator, wavefunction_observables
    m = SrcDW(p); g = build_schrodinger_grid(box[0], box[1], n_R); n, every = _steps(T, dt, n_out); right = right_weights(g.R)
    psi = gaussian_wavepacket(g, p.R0(), 0.0, p.sigma_R(), init_state=0, nstates=2, hbar=1.0); prop = SplitOperatorPropagator(g, m, dt, hbar=1.0)
    o = _out(("norm", "bmass"))
    def rec(t, psi):
        w = wavefunction_observables(psi, g, m, 1.0)
        for k, v in (("t", t), ("p2", w["populations"][1]), ("re", w["coherence_re"]), ("im", -w["coherence_im"]), ("up", w["adiabatic_populations"][1]),
                     ("right", float(np.sum(right[:, None] * np.abs(psi) ** 2) * g.dR)), ("norm", w["norm"]), ("bmass", w["boundary_mass"])): o[k].append(v)
    rec(0.0, psi)
    for s in range(1, n + 1):
        psi = prop.step(psi)
        if s % every == 0: rec(s * dt, psi)
    return _arr(o)


def run_qs(p, Rbox, n_R, Pbox, n_P, dt, T, n_out):
    """Subsystem QCLE on the (R, P) grid, submitted StrangPropagator (the QCLE reference)."""
    from mqcle.coefficient_operator import build_grid
    from mqcle.propagation import StrangPropagator, initial_coefficient_field, grid_observables
    m = SrcDW(p); grid = build_grid(Rbox[0], Rbox[1], n_R, Pbox[0], Pbox[1], n_P); n, every = _steps(T, dt, n_out); right = right_weights(grid.R)
    rho = initial_coefficient_field(grid, p.R0(), 0.0, p.sigma_R(), 0, 2, 1.0); prop = StrangPropagator(grid, m, dt, hbar=1.0)
    o = _out(("trace", "herm", "bmass_R", "bmass_P"))
    def rec(t, rho):
        w = grid_observables(rho, grid, m)
        for k, v in (("t", t), ("p2", w["populations"][1]), ("re", w["coherence_re"]), ("im", w["coherence_im"]), ("up", w["adiabatic_populations"][1]),
                     ("right", float(np.sum(right * np.asarray(w["R_marginal"])))), ("trace", float(np.real(w["trace"]))), ("herm", w["hermiticity"]),
                     ("bmass_R", w["boundary_mass_R"]), ("bmass_P", w["boundary_mass_P"])): o[k].append(v)
    rec(0.0, rho)
    for s in range(n_out):
        rho = prop.advance(rho, every); rec((s + 1) * every * dt, rho)
    return _arr(o)


def _g07g():
    """The submitted scripts/07g module (helpers initial_rho_W and diagnostics); its main() is not called."""
    spec = importlib.util.spec_from_file_location("g13_submitted_07g", SCRIPTS / "07g_gh_coefficient_propagation.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def run_gh(p, Rbox, n_R, Pbox, n_P, T, n_out, krylov_m=12, tol=1e-10, threads=1, K=2, parity="even"):
    """Gauss-Hermite coefficient propagation: submitted HermiteGenerator, real blocked kernel, Arnoldi exponential (07g settings)."""
    G = _g07g()
    from mqcle.coefficient_operator import build_grid
    from mqcle.hermite.frame import hermite_metric, hermite_to_rho, physical_frame_matrix, physical_projector, rho_to_hermite, weighted_pseudoinverse
    from mqcle.hermite.kernel import RealHermiteKernel, generator_is_real, krylov_arnoldi_real, state_is_real
    from mqcle.hermite.propagator import HermiteGenerator
    m = SrcDW(p); grid = build_grid(Rbox[0], Rbox[1], n_R, Pbox[0], Pbox[1], n_P); right = right_weights(grid.R)
    gen = HermiteGenerator.from_model(m, grid, K=K, parity=parity); orders = [sum(x) for x in gen.modes]
    B = physical_frame_matrix(m.nstates, gen.modes); W = hermite_metric(gen.modes); Bp = weighted_pseudoinverse(B, W); Pp = physical_projector(B, W)
    C = gen.to_state(rho_to_hermite(G.initial_rho_W(grid, p.R0(), 0.0, p.sigma_R()), B))
    if not (generator_is_real(gen) and state_is_real(C)): raise RuntimeError("GH real kernel needs a real generator and a real state")
    o = _out(("resid", "trace", "max_order"))
    def rec(t, s):
        d = G.diagnostics(s, gen, grid, m, B, W, Bp, Pp, orders); rho = hermite_to_rho(gen.from_state(s), B, W, Bplus=Bp)
        dens = np.real(rho[..., 0, 0] + rho[..., 1, 1])
        for k, v in (("t", t), ("p2", d["populations"][1]), ("re", d["coherence_re"]), ("im", d["coherence_im"]), ("up", d["adiabatic_populations"][1]),
                     ("right", float(np.sum(right[:, None] * dens) * grid.dR * grid.dP)), ("resid", d["physical_frame_residual"]), ("trace", d["trace"]),
                     ("max_order", d["max_hermite_order"])): o[k].append(v)
    kern = RealHermiteKernel(gen, nthread=threads); C0 = np.ascontiguousarray(np.real(C))   # the Arnoldi callback also reports t = 0
    _, ks = krylov_arnoldi_real(kern, C0, np.linspace(T / n_out, T, n_out), m=krylov_m, tol=tol, callback=lambda i, t, s: rec(float(t), s))
    kern.close(); r = _arr(o); r["krylov_applications"] = np.array(float(ks["applications"])); return r


def run_pb(p, N, dt, T, n_out, n_blocks, rng, seed):
    """Projected-density PBME (submitted sampler and propagator, sign-optimal scheme); blocks are pooled in the analysis exactly as in
    scripts/11_pbme_projected.py (plain and t = 0 control variate)."""
    from mqcle.propagation import sample_projected_ensemble, propagate_pbme_projected_ensemble
    m = SrcDW(p); n, every = _steps(T, dt, n_out)
    ens = sample_projected_ensemble(rng, N, nstates=2, init_state=0, R0=p.R0(), P0=0.0, sigma_R=p.sigma_R(), hbar=1.0, seed=seed, scheme="sign_optimal")
    h = propagate_pbme_projected_ensemble(ens, m, dt, n, hbar=1.0, n_save=every, n_blocks=n_blocks)
    br = np.asarray(h.arrays["block_rho"]); ba = np.asarray(h.arrays["block_adiabatic"])
    return {"t": np.asarray(h.times, float), "block_rho_re": br.real, "block_rho_im": br.imag, "block_adiabatic": np.real(ba),
            "trace": np.real([r["trace"] for r in h.records]), "energy_drift": np.array(float(h.records[-1]["energy_drift"])),
            "radius_drift": np.array(float(h.records[-1]["mapping_radius_drift"])), "neg_weight_fraction": np.array(float(ens.meta["signed_weight_fraction_negative"]))}


def draw(p, g, B):
    """PF initial draw: nuclear Wigner Gaussian (R0, 0; sigma_R, sigma_P) and a uniform ring phase."""
    return p.R0() + p.sigma_R() * g.standard_normal(B), p.sigma_P() * g.standard_normal(B), g.uniform(0.0, 2 * np.pi, B)


def run_pf_forward(p, N, times, g):
    """Forward-only PF-PBME (ring n1* = 3/2, n2 = 1/4; projected read-out; trace exact); RK4 with two half steps per interval of the CCT
    grid, as G12-G F units.  Returns obs (n_t, 4, N): p2, re, im, up."""
    m = TrajDW(p); R, P, th = draw(p, g, N); x = pf.ring(N1S, R, P, th); nc = pf.norm(N1S); T = [float(t) for t in times]
    def step(y, hh):
        k1 = rhs_lean(m, y); k2 = rhs_lean(m, y + hh / 2 * k1); k3 = rhs_lean(m, y + hh / 2 * k2); k4 = rhs_lean(m, y + hh * k3)
        return y + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    grid, ks = uniform_grid(T, choose_h(T, 1.0)); idx = {int(k): j for j, k in enumerate(ks)}; out = np.empty((len(T), 4, N))
    for k in range(len(grid) - 1):
        hk = grid[k + 1] - grid[k]; x = step(step(x, hk / 2), hk / 2)
        if k + 1 in idx:
            j = idx[k + 1]; bx, bz = bhat(p, x[4])
            out[j, 0] = ((x[0] - x[3]) / 2 - 0.25) / nc; out[j, 1] = x[1] / (2 * nc); out[j, 2] = -x[2] / (2 * nc); out[j, 3] = 0.5 + (bx * x[1] + bz * x[3]) / (2 * nc)
    return {"times": np.array(T), "obs": out, "s0_drift": np.array(float(np.max(np.abs(x[0] - (N1S + 0.25)))))}


def q_observables(p, with_trace=False):
    register_bhat(p); C = pf.COEF
    obs = [mapping.Observable(k, C[k][0], C[k][1]) for k in ("p2", "re_c12", "im_c12")] + [
        mapping.Observable("ad_x", 0.0, (0.0, 0.5, 0.0, 0.0), "g13_bx", -1), mapping.Observable("ad_z", 0.0, (0.0, 0.0, 0.0, 0.5), "g13_bz", -1)]
    return obs + ([mapping.Observable("trace", C["trace"][0], C["trace"][1])] if with_trace else [])


def run_pf_orbit(p, B, times, g, h, refine=False):
    """PF-CCT on quarter-turn orbits theta0 + k pi/2 (node-major columns k*B + j): PF-PBME node values O and first-order corrections dO
    (adjoint RK4, composite Simpson), raw observables divided by s0* - 1/2.  refine: the same draws at h and h/2 with the trace."""
    m = TrajDW(p); R, P, th = draw(p, g, B); thk = (th[None, :] + 0.5 * np.pi * np.arange(4)[:, None]).ravel()
    x0 = pf.ring(N1S, np.tile(R, 4), np.tile(P, 4), thk); nc = pf.norm(N1S); T = [float(t) for t in times]
    st = lambda r, k: np.stack([r[t][k] / nc for t in T])
    if not refine:
        r = pf.run_batch_pf(m, x0, T, h, obs=q_observables(p)); return {"times": np.array(T), "th0": th, "O": st(r, 0), "dO": st(r, 1)}
    ob = q_observables(p, True); a = pf.run_batch_pf(m, x0, T, h, obs=ob); b = pf.run_batch_pf(m, x0, T, h / 2, obs=ob)
    return {"times": np.array(T), "th0": th, "O_h": st(a, 0), "dO_h": st(a, 1), "O_h2": st(b, 0), "dO_h2": st(b, 1)}
