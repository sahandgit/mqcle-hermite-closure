"""REV3 SENS units (registration 02_ALGORITHMS/REV3_REGISTRATION.md, sections 2 and 3.D): tangent map of the PF-PBME characteristics
of G13-2D-CI.  J~ = D^-1 (dPhi_t/dx0) D on (S1, S2, S3, x, y, Px, Py) (s0 is conserved and inert), D = diag(1, 1, 1, sig_x, sig_y,
sig_Px, sig_Py); production stepping (grid h = 1, two RK4 half steps).  Bookkeeping per interval: Delta log||J~||_F is assigned to the
barrier window |x| < XC (and to |x - xs| < XC) by the interval midpoint."""
import math
import numpy as np
from .g13ci_model import params_from, Traj2D, rhs_lean
from .g13ci_drivers import draw, ring2, N1S, pb_ensemble
from .g13ci import _seed, pf_times
from .cct import uniform_grid
from . import pf

XC, XS = 0.1, -0.35
CASES = ("DW", "DW_PBME", "DWshift", "DW0", "HOX")          # spawn_key index i = position + 1 (registration section 2)


class Sys:
    """PF-PBME characteristics with an optional seam shift (b_z = kappa (x - xs)); xs = 0 is the G13 model (== rhs_lean)."""

    def __init__(self, p, xs=0.0):
        self.p, self.xs = p, float(xs)
        self.D = np.array([1.0, 1.0, 1.0, p.sig_x, p.sig_y, p.sig_Px, p.sig_Py])

    def f(self, x):
        p = self.p; S1, S2, S3, X, Y = x[1], x[2], x[3], x[4], x[5]; o = np.zeros_like(x)
        bx, bz = p.lam * Y, p.kappa * (X - self.xs)
        o[1] = -2 * bz * S2; o[2] = 2 * (bz * S1 - bx * S3); o[3] = 2 * bx * S2; o[4] = x[6] / p.M; o[5] = x[7] / p.M
        o[6] = -p.Vx(X, 1) - p.kappa * S3; o[7] = -p.Vy(Y, 1) - p.lam * S1
        return o

    def jdot(self, x, J):
        """J~' = A~ J~, A~_rc = Df_rc D_c / D_r; J (7, 7, B), first index = output component."""
        p, D = self.p, self.D; S1, S2, S3, X, Y = x[1], x[2], x[3], x[4], x[5]; k, l = p.kappa, p.lam
        bx, bz = l * Y, k * (X - self.xs); o = np.empty_like(J)
        o[0] = (-2 * bz) * J[1] + (-2 * k * S2 * D[3]) * J[3]
        o[1] = (2 * bz) * J[0] + (-2 * bx) * J[2] + (2 * k * S1 * D[3]) * J[3] + (-2 * l * S3 * D[4]) * J[4]
        o[2] = (2 * bx) * J[1] + (2 * l * S2 * D[4]) * J[4]
        o[3] = (D[5] / (p.M * D[3])) * J[5]
        o[4] = (D[6] / (p.M * D[4])) * J[6]
        o[5] = (-p.Vx(X, 2) * D[3] / D[5]) * J[3] + (-k / D[5]) * J[2]
        o[6] = (-p.Vy(Y, 2) * D[4] / D[6]) * J[4] + (-l / D[6]) * J[0]
        return o

    def step(self, x, J, h):
        k1 = self.f(x); m1 = self.jdot(x, J)
        a = x + h / 2 * k1; A = J + h / 2 * m1; k2 = self.f(a); m2 = self.jdot(a, A)
        a = x + h / 2 * k2; A = J + h / 2 * m2; k3 = self.f(a); m3 = self.jdot(a, A)
        a = x + h * k3; A = J + h * m3; k4 = self.f(a); m4 = self.jdot(a, A)
        return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), J + h / 6 * (m1 + 2 * m2 + 2 * m3 + m4)


def logF(J): return 0.5 * np.log(np.einsum("ijb,ijb->b", J, J))


def log2norm(J):
    return np.log(np.linalg.svd(np.moveaxis(J, -1, 0), compute_uv=False)[:, 0])


def integrate(S, x0, t_out, snap_every=None, ts_every=None, h=1.0):
    grid, ks = uniform_grid(list(t_out), h); kset = {int(k): i for i, k in enumerate(ks)}; B = x0.shape[1]; nt = len(ks)
    x = x0.copy(); J = np.repeat(np.eye(7)[:, :, None], B, axis=2); lf = logF(J)
    acc = {k: np.zeros(B) for k in ("G_bt", "G_seam", "Dw_bt", "Dw_seam")}
    rec = {k: np.empty((nt, B)) for k in ("L2", "LF", "G_bt", "G_seam", "Dw_bt", "Dw_seam", "p2", "re", "im", "X")}
    snaps, ts = [], {"t": [], "X": [], "LF": []}; nc = pf.norm(N1S)
    def put(i):
        rec["L2"][i] = log2norm(J); rec["LF"][i] = lf
        for k in acc: rec[k][i] = acc[k]
        rec["p2"][i] = (-0.25 + 0.5 * x[0] - 0.5 * x[3]) / nc; rec["re"][i] = 0.5 * x[1] / nc; rec["im"][i] = -0.5 * x[2] / nc; rec["X"][i] = x[4]
    if 0 in kset: put(kset[0])
    if snap_every: snaps.append(J.copy())
    if ts_every: ts["t"].append(0.0); ts["X"].append(x[4].astype(np.float32)); ts["LF"].append(lf.astype(np.float32))
    for k in range(len(grid) - 1):
        hk = grid[k + 1] - grid[k]; xm, Jm = S.step(x, J, hk / 2); x, J = S.step(xm, Jm, hk / 2); lf1 = logF(J); d = lf1 - lf; lf = lf1
        ib = np.abs(xm[4]) < XC; isn = np.abs(xm[4] - S.xs) < XC
        acc["G_bt"] += d * ib; acc["Dw_bt"] += hk * ib; acc["G_seam"] += d * isn; acc["Dw_seam"] += hk * isn
        if k + 1 in kset: put(kset[k + 1])
        if snap_every and (k + 1) % snap_every == 0: snaps.append(J.copy())
        if ts_every and (k + 1) % ts_every == 0:
            ts["t"].append(grid[k + 1]); ts["X"].append(x[4].astype(np.float32)); ts["LF"].append(lf.astype(np.float32))
    out = {"t": np.array([grid[k] for k in ks]), **rec}
    if snap_every: out["snaps"] = np.stack(snaps)
    if ts_every: out["ts"] = {k: np.array(v) for k, v in ts.items()}
    return out


def run_sens_a(g13cfg, units_dir, log=print):
    """Production PQ draws (40 batches x 25 draws x 4 nodes, node-major columns k*B + j per batch); per-node dO from the units."""
    p = params_from(g13cfg["model"]); T = [float(t) for t in pf_times(g13cfg)]; B = int(g13cfg["pq"]["B"]); nb = int(g13cfg["pq"]["batches"])
    X0, dO, Ou, ok = [], [], [], True
    for i in range(nb):
        g, _ = _seed(g13cfg, "PQ", i); R, P, th = draw(p, g, B)
        with np.load(units_dir / f"PQ_b{i:02d}.npz") as u: ok &= bool(np.array_equal(th, u["th0"])); dO.append(u["dO"]); Ou.append(u["O"])
        thk = (th[None, :] + 0.5 * np.pi * np.arange(4)[:, None]).ravel()
        X0.append(ring2(N1S, np.tile(R, (1, 4)), np.tile(P, (1, 4)), thk))
    if not ok: raise RuntimeError("SENS_A: the regenerated PQ draws do not reproduce the units' th0")
    x0 = np.concatenate(X0, 1); dO = np.concatenate(dO, -1); Ou = np.concatenate(Ou, -1)
    r = integrate(Sys(p), x0, T, snap_every=11); log(f"SENS_A: integrated {x0.shape[1]} nodes")
    Om = np.stack([r["p2"], r["re"], r["im"]], 1); eO = float(np.max(np.abs(Om - Ou)))
    sn = np.moveaxis(r["snaps"], -1, 1)                                   # (n_snap, n_nodes, 7, 7) = J~(s, 0), s = 0, 11, ...
    M = np.empty((len(T), x0.shape[1])); I3 = np.empty_like(M)
    for it, t in enumerate(T):
        js = int(round(t / 11)); Jt = sn[js]; ls = []
        for s in range(js + 1):
            Jts = np.linalg.solve(np.swapaxes(sn[s], 1, 2), np.swapaxes(Jt, 1, 2))   # J~(t,s)^T
            ls.append(np.log(np.linalg.svd(Jts, compute_uv=False)[:, 0]))
        ls = np.array(ls); M[it] = ls.max(0); w = np.full(js + 1, 11.0); w[0] = w[-1] = 5.5
        if js == 0: w[:] = 0.0
        I3[it] = np.log(np.maximum((w[:, None] * np.exp(3 * ls)).sum(0), 1e-300))
    arrays = {"T": np.array(T), "M": M, "I3": I3, "L2": r["L2"], "LF": r["LF"], "Dw": r["Dw_bt"], "G": r["G_bt"], "dO": dO}
    meta = {"th0_regenerated": ok, "max_abs_O_minus_units": eO, "n_nodes": int(x0.shape[1]), "batches": nb, "B": B}
    return arrays, meta


def make_case(g13cfg, name, N, seed_root=20261201):
    i = CASES.index(name) + 1; g = np.random.Generator(np.random.PCG64DXSM(np.random.SeedSequence(seed_root, spawn_key=(91, i))))
    m = dict(g13cfg["model"])
    if name == "HOX": p = params_from(m, "HOX")
    elif name == "DW0": m["tau"] = 0.0; p = params_from(m)
    else: p = params_from(m)
    xs = XS if name == "DWshift" else 0.0
    if name == "DW_PBME":
        e = pb_ensemble(p, N, g, 91000 + i); q, pm = e.x[:, :2].T, e.x[:, 2:].T          # submitted layout (r1, r2, q1, q2) = (positions, momenta)
        s0 = 0.5 * (q[0] ** 2 + pm[0] ** 2 + q[1] ** 2 + pm[1] ** 2); S1 = q[0] * q[1] + pm[0] * pm[1]; S2 = q[0] * pm[1] - q[1] * pm[0]
        S3 = 0.5 * (q[0] ** 2 + pm[0] ** 2 - q[1] ** 2 - pm[1] ** 2)
        x0 = np.stack([s0, S1, S2, S3, e.R[:, 0], e.R[:, 1], e.P[:, 0], e.P[:, 1]]); w = np.asarray(e.weights, float)
    else:
        R, P, th = draw(p, g, N); x0 = ring2(N1S, R, P, th); w = np.full(N, 1.0 / N)
    return p, Sys(p, xs), x0, w


def run_sens_b(g13cfg, name, N, T=1100.0, log=print):
    p, S, x0, w = make_case(g13cfg, name, N); tout = [110.0 * k for k in range(0, int(round(T / 110)) + 1)]
    r = integrate(S, x0, tout, ts_every=2 if name == "DW" else None); log(f"SENS_B_{name}: integrated {N} trajectories")
    Ex = x0[6] ** 2 / (2 * p.M) + p.Vx(x0[4]); f4 = lambda v: np.asarray(v, np.float32)
    arrays = {"t": r["t"], "L2": f4(r["L2"]), "LF": f4(r["LF"]), "G_bt": f4(r["G_bt"]), "G_seam": f4(r["G_seam"]), "Dw_bt": f4(r["Dw_bt"]), "Dw_seam": f4(r["Dw_seam"]),
              "p2": f4(r["p2"]), "w": w, "Ex": Ex}
    if "ts" in r:
        # stored series: the 1000 largest ||J~||_F at the last time (in rank order) and 1000 others (fixed choice), plus the ensemble median
        LFt = r["ts"]["LF"]; order = np.argsort(LFt[-1])[::-1]; rest = np.sort(np.random.default_rng(91).choice(order[1000:], size=min(1000, N - 1000), replace=False))
        keep = np.concatenate([order[:1000], rest])
        arrays.update(ts_t=r["ts"]["t"], ts_X=r["ts"]["X"][:, keep], ts_LF=LFt[:, keep], ts_idx=keep, ts_n_top=np.array(1000), ts_LF_median=np.median(LFt, axis=1),
                      x0_kept=x0[:, keep])
    lam_b = math.sqrt(4 * p.beta * p.a ** 2 / p.M) if p.kind == "DW" else float("nan")
    meta = {"case": name, "N": int(N), "xs": S.xs, "kind": p.kind, "kappa": p.kappa, "lam": p.lam, "x0": p.x0, "Px0": p.Px0, "Vb": p.Vb,
            "lambda_b": lam_b, "E_over_Vb": p.E / p.Vb}
    return arrays, meta
