"""G13-2D-CI trajectory drivers (registration D.4, D.5, Amendment A1): projected PBME with the submitted sampler and propagator
(nbath = 2 model Src2D; the submitted bath sampler is 1-D, so the mapping variables and signed weights come from the submitted
sign-optimal sampler and the bath point from the 2-D Wigner Gaussian, drawn from the same generator afterwards) and PF-PBME / PF-CCT
on the d = 2 trajectory model Traj2D (ring n1* = 3/2, n2 = 1/4; quarter-turn orbits; first-order correction for p2, Re/Im rho12 only)."""
import numpy as np
from .g13ci_model import Src2D, Traj2D, rhs_lean
from . import pf, mapping
from .util import choose_h
from .cct import uniform_grid
N1S = 1.5


def _steps(T, dt, n_out):
    n = int(round(T / dt))
    if abs(n * dt - T) > 1e-9 * T or n % n_out: raise ValueError(f"T/dt = {T / dt} must be an integer multiple of n_out = {n_out}")
    return n, n // n_out


def pb_ensemble(p, N, rng, seed):
    from mqcle.propagation import sample_projected_ensemble
    from mqcle.types import Ensemble
    e1 = sample_projected_ensemble(rng, N, nstates=2, init_state=0, R0=0.0, P0=0.0, sigma_R=1.0, hbar=1.0, seed=seed, scheme="sign_optimal")
    z = rng.standard_normal((4, N))
    R = np.stack([p.x0 + p.sig_x * z[0], p.y0 + p.sig_y * z[1]], 1); P = np.stack([p.Px0 + p.sig_Px * z[2], p.sig_Py * z[3]], 1)
    meta = dict(e1.meta); meta["bath"] = "2-D Wigner Gaussian (x0, y0; Px0, 0) drawn after the submitted mapping sampler (G13-2D-CI)"
    return Ensemble(R=R, P=P, x=e1.x, weights=e1.weights, meta=meta)


def run_pb(p, N, dt, T, n_out, n_blocks, rng, seed):
    """Projected-density PBME (submitted propagator, sign-optimal scheme); blocks pooled in the analysis as scripts/11_pbme_projected.py."""
    from mqcle.propagation import propagate_pbme_projected_ensemble
    m = Src2D(p); n, every = _steps(T, dt, n_out); ens = pb_ensemble(p, N, rng, seed)
    h = propagate_pbme_projected_ensemble(ens, m, dt, n, hbar=1.0, n_save=every, n_blocks=n_blocks)
    br = np.asarray(h.arrays["block_rho"]); ba = np.asarray(h.arrays["block_adiabatic"])
    return {"t": np.asarray(h.times, float), "block_rho_re": br.real, "block_rho_im": br.imag, "block_adiabatic": np.real(ba),
            "trace": np.real([r["trace"] for r in h.records]), "energy_drift": np.array(float(h.records[-1]["energy_drift"])),
            "radius_drift": np.array(float(h.records[-1]["mapping_radius_drift"])), "neg_weight_fraction": np.array(float(ens.meta["signed_weight_fraction_negative"]))}


def draw(p, g, B):
    """PF initial draw in the order x, y, Px, Py, theta: nuclear Wigner Gaussian and a uniform ring phase."""
    z = g.standard_normal((4, B))
    R = np.stack([p.x0 + p.sig_x * z[0], p.y0 + p.sig_y * z[1]]); P = np.stack([p.Px0 + p.sig_Px * z[2], p.sig_Py * z[3]])
    return R, P, g.uniform(0.0, 2 * np.pi, B)


def ring2(n1s, R, P, th):
    """x0 (8, B) = (s0, S1, S2, S3, x, y, Px, Py): pf.ring with a two-dimensional bath."""
    r = pf.ring(n1s, R[0], P[0], th); return np.concatenate([r[0:4], R, P])


def run_pf_forward(p, N, times, g):
    """Forward-only PF-PBME (projected read-out; trace exact); RK4, two half steps per interval of the CCT grid.  obs (n_t, 4, N):
    p2, Re rho12, Im rho12, p_up (p_up uses the unit vector b^(x, y), 0 at the CI)."""
    m = Traj2D(p); R, P, th = draw(p, g, N); x = ring2(N1S, R, P, th); nc = pf.norm(N1S); T = [float(t) for t in times]
    def step(y, hh):
        k1 = rhs_lean(m, y); k2 = rhs_lean(m, y + hh / 2 * k1); k3 = rhs_lean(m, y + hh / 2 * k2); k4 = rhs_lean(m, y + hh * k3)
        return y + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    grid, ks = uniform_grid(T, choose_h(T, 1.0)); idx = {int(k): j for j, k in enumerate(ks)}; out = np.empty((len(T), 4, N))
    if 0 in idx: j = idx[0]; bx, bz = p.bhat(x[4], x[5]); out[j] = _pf_obs(x, bx, bz, nc)
    for k in range(len(grid) - 1):
        hk = grid[k + 1] - grid[k]; x = step(step(x, hk / 2), hk / 2)
        if k + 1 in idx: bx, bz = p.bhat(x[4], x[5]); out[idx[k + 1]] = _pf_obs(x, bx, bz, nc)
    return {"times": np.array(T), "obs": out, "s0_drift": np.array(float(np.max(np.abs(x[0] - (N1S + 0.25)))))}


def _pf_obs(x, bx, bz, nc):
    return np.stack([((x[0] - x[3]) / 2 - 0.25) / nc, x[1] / (2 * nc), -x[2] / (2 * nc), 0.5 + (bx * x[1] + bz * x[3]) / (2 * nc)])


def q_observables(with_trace=False):
    C = pf.COEF
    return [mapping.Observable(k, C[k][0], C[k][1]) for k in ("p2", "re_c12", "im_c12") + (("trace",) if with_trace else ())]


def run_pf_orbit(p, B, times, g, h, refine=False):
    """PF-CCT on quarter-turn orbits theta0 + k pi/2 (node-major columns k*B + j): PF-PBME node values O and first-order corrections dO
    (adjoint RK4, composite Simpson), raw observables divided by s0* - 1/2.  refine: the same draws at h and h/2 with the trace."""
    m = Traj2D(p); R, P, th = draw(p, g, B); thk = (th[None, :] + 0.5 * np.pi * np.arange(4)[:, None]).ravel()
    x0 = ring2(N1S, np.tile(R, (1, 4)), np.tile(P, (1, 4)), thk); nc = pf.norm(N1S); T = [float(t) for t in times]
    st = lambda r, k: np.stack([r[t][k] / nc for t in T])
    if not refine:
        r = pf.run_batch_pf(m, x0, T, h, obs=q_observables()); return {"times": np.array(T), "th0": th, "O": st(r, 0), "dO": st(r, 1)}
    ob = q_observables(True); a = pf.run_batch_pf(m, x0, T, h, obs=ob); b = pf.run_batch_pf(m, x0, T, h / 2, obs=ob)
    return {"times": np.array(T), "th0": th, "O_h": st(a, 0), "dO_h": st(a, 1), "O_h2": st(b, 0), "dO_h2": st(b, 1)}
