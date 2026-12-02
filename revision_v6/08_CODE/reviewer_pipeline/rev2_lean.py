"""REV2 H units (registration 02_ALGORITHMS/REV2_REGISTRATION.md, section 2 H): the lean 1-D model and the x-proxy sensitivity.
Ports of the development scripts, numerically unchanged:
  14_AUDIT/A6_LEAN: lean1d.py (9fa5fd62), verify_adjoint.py, qm1d.py, exact_coef.py, fin_eps.py, tails.py, line_conv.py, line_rep2.py;
  14_AUDIT/CCT_HORIZON/sensitivity.py (120109be).
Changes: the results are returned (arrays, JSON record) instead of printed; LEX evaluates its quadrature in chunks of 10^4 trajectories
(the development run used 2*10^4; only the summation order of the chunk sums changes); LLV includes t = 550.  The lean constants are the
development literals; the self-test asserts that they are the G13 x-parameters."""
import math
import numpy as np
from .sensitivities import adj_rhs
from .cct import simpson

# ------------------------------------------------------------------------------------------------------------------- lean 1-D model
M, BETA, A2 = 2000.0, 0.25, 0.4
A = np.sqrt(A2); VB = BETA * A2 ** 2; LAMB = np.sqrt(4 * BETA * A2 / M)
X0, SX, P0 = -0.6513634131645627, 0.10939462193088134, 19.959860509097386; SP = 0.5 / SX
W = 0.2                                                          # observable width: O = tanh(x / W)
T_LEX = (110.0, 220.0, 330.0, 440.0, 550.0, 660.0)


def V(x, n=0):
    x = np.asarray(x, float); return [BETA * (x * x - A2) ** 2, 4 * BETA * x * (x * x - A2), 4 * BETA * (3 * x * x - A2), 24 * BETA * x, 24 * BETA + 0 * x][n]


def O(x, n=0):
    t = np.tanh(np.asarray(x, float) / W); s2 = 1 - t * t
    return [t, s2 / W, -2 * t * s2 / W ** 2, (-2 * s2 * s2 + 4 * t * t * s2) / W ** 3][n]


def rhs(z, eps=0.0, c1=1.0):
    return np.stack([z[1] / M, -V(z[0], 1) - eps * c1 * z[0]])


def forward(z0, grid, eps=0.0, c1=1.0):
    """RK4, two half steps per grid interval (as trajectories.forward); X (K+1, 2, B), Xm (K, 2, B)."""
    def step(z, h):
        k1 = rhs(z, eps, c1); k2 = rhs(z + h / 2 * k1, eps, c1); k3 = rhs(z + h / 2 * k2, eps, c1); k4 = rhs(z + h * k3, eps, c1)
        return z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    X = np.empty((len(grid),) + z0.shape); Xm = np.empty((len(grid) - 1,) + z0.shape); X[0] = z0
    for k in range(len(grid) - 1):
        h = grid[k + 1] - grid[k]; Xm[k] = step(X[k], h / 2); X[k + 1] = step(Xm[k], h / 2)
    return X, Xm


def dfs(z):
    """Batch-first (Df, D2f, D3f) of f = (P/M, -V'(x))."""
    x = z[0]; B = x.size; Df = np.zeros((B, 2, 2)); D2 = np.zeros((B, 2, 2, 2)); D3 = np.zeros((B, 2, 2, 2, 2))
    Df[:, 0, 1] = 1 / M; Df[:, 1, 0] = -V(x, 2); D2[:, 1, 0, 0] = -V(x, 3); D3[:, 1, 0, 0, 0] = -V(x, 4); return Df, D2, D3


def corrections(z0, t_outs, h=1.0):
    """Per-trajectory first-order corrections per unit coupling: f1 (c1 = 1) and f3 (coefficient of hbar^2), and O(x_t)."""
    tm = max(t_outs); n = int(round(tm / h)); grid = np.arange(n + 1) * h; X, Xm = forward(z0, grid); B = z0.shape[1]; out = {}
    for t in t_outs:
        k = int(round(t / h)); x = X[k, 0]; g = np.zeros((1, B, 2)); H = np.zeros((1, B, 2, 2)); T = np.zeros((1, B, 2, 2, 2))
        g[0, :, 0] = O(x, 1); H[0, :, 0, 0] = O(x, 2); T[0, :, 0, 0, 0] = O(x, 3); y = (g, H, T)
        k1s = np.zeros((k + 1, B)); k3s = np.zeros((k + 1, B))
        def kap(j, y): k1s[j] = -X[j, 0] * y[0][0, :, 1]; k3s[j] = BETA * X[j, 0] * y[2][0, :, 1, 1, 1]
        kap(k, y); add = lambda y, c, dy: tuple(u + c * v for u, v in zip(y, dy))
        for j in range(k - 1, -1, -1):
            hh = grid[j + 1] - grid[j]; dA, dM, dB = dfs(X[j + 1]), dfs(Xm[j]), dfs(X[j])
            a1 = adj_rhs(dA, y); a2 = adj_rhs(dM, add(y, hh / 2, a1)); a3 = adj_rhs(dM, add(y, hh / 2, a2)); a4 = adj_rhs(dB, add(y, hh, a3))
            y = tuple(u + hh / 6 * (p + 2 * q + 2 * r + s) for u, p, q, r, s in zip(y, a1, a2, a3, a4)); kap(j, y)
        out[t] = {"O": O(x), "f1": simpson(k1s, h), "f3": simpson(k3s, h), "x": x}
    return out


def sample_rho0(rng, N):
    return np.stack([X0 + SX * rng.standard_normal(N), P0 + SP * rng.standard_normal(N)])


def rho0(z):
    return np.exp(-0.5 * ((z[0] - X0) / SX) ** 2 - 0.5 * ((z[1] - P0) / SP) ** 2) / (2 * np.pi * SX * SP)


def energy(z): return z[1] ** 2 / (2 * M) + V(z[0])


def gl(a, b, n):
    g, w = np.polynomial.legendre.leggauss(n); return 0.5 * (b - a) * g + 0.5 * (a + b), 0.5 * (b - a) * w


def hill(x, k):
    a = np.sort(np.abs(x))[::-1]; return 1.0 / np.mean(np.log(a[:k] / a[k]))


def kish(c): c2 = c * c; return c2.sum() ** 2 / (c2 * c2).sum()


# ------------------------------------------------------------------------------------------------------------------- LADJ
def run_ladj():
    """verify_adjoint.py: adjoint corrections against finite differences, trajectory by trajectory (t = 240, h = 1)."""
    rng = np.random.default_rng(1); z0 = sample_rho0(rng, 6); t = 240.0; h = 1.0
    c = corrections(z0, [t], h)[t]
    grid = np.arange(int(t / h) + 1) * h; e = 1e-7
    Op = O(forward(z0, grid, +e)[0][-1, 0]); Om = O(forward(z0, grid, -e)[0][-1, 0])
    fd1 = (Op - Om) / (2 * e)
    X, Xm = forward(z0, grid); eta = 0.05
    def U(zs, j):
        Y, _ = forward(zs, grid[j:] - grid[j]); return O(Y[-1, 0])
    d3 = np.zeros((len(grid), z0.shape[1]))
    for j in range(len(grid)):
        vals = []
        for m in (-2, -1, 1, 2):
            zs = X[j].copy(); zs[1] += m * eta; vals.append(U(zs, j))
        d3[j] = (vals[3] - 2 * vals[2] + 2 * vals[1] - vals[0]) / (2 * eta ** 3)
    fd3 = simpson(BETA * X[:, 0] * d3, h)
    r1 = float(np.max(np.abs(c["f1"] - fd1) / np.maximum(np.abs(fd1), 1e-12))); r3 = float(np.max(np.abs(c["f3"] - fd3) / np.maximum(np.abs(fd3), 1e-12)))
    arrays = {"f1_adjoint": c["f1"], "f1_fd": fd1, "f3_adjoint": c["f3"], "f3_fd": fd3, "E_over_Vb": energy(z0) / VB}
    return arrays, {"t": t, "h": h, "k1_max_rel_diff": r1, "k3_max_rel_diff": r3, "fd_step_k1": e, "fd_eta_k3": eta}


# ------------------------------------------------------------------------------------------------------------------- LQM
def run_lqm():
    """qm1d.py: exact quantum <tanh(x/W)>(t) (hbar = 1, split operator)."""
    N, xl = 2048, 3.0; x = np.linspace(-xl, xl, N, endpoint=False); dx = x[1] - x[0]; k = 2 * np.pi * np.fft.fftfreq(N, dx); dt = 0.05
    psi = (2 * np.pi * SX ** 2) ** -0.25 * np.exp(-(x - X0) ** 2 / (4 * SX ** 2) + 1j * P0 * (x - X0))
    Vh = np.exp(-0.5j * dt * V(x)); Kf = np.exp(-1j * dt * k ** 2 / (2 * M)); Ox = O(x)
    T = [0, 110, 220, 330, 440, 550, 660, 770, 880, 990, 1100]; out = {}; steps = int(round(1 / dt))
    for tt in range(0, 1101):
        if tt in T: p = np.abs(psi) ** 2; out[tt] = {"O": float(np.sum(p * Ox) * dx), "norm": float(np.sum(p) * dx), "edge": float(np.sum(p[:40] + p[-40:]) * dx)}
        for _ in range(steps): psi = Vh * np.fft.ifft(Kf * np.fft.fft(Vh * psi))
    arrays = {"t": np.array(T, float), "O": np.array([out[t]["O"] for t in T]), "norm": np.array([out[t]["norm"] for t in T]),
              "edge": np.array([out[t]["edge"] for t in T])}
    return arrays, {"N": N, "box": [-xl, xl], "dt": dt, "norm_drift": float(max(abs(v["norm"] - 1) for v in out.values())),
                    "edge_max": float(max(v["edge"] for v in out.values()))}


# ------------------------------------------------------------------------------------------------------------------- LEX
def lex_nodes(nx, nv, nf):
    """exact_coef.py node set: x0 Gauss-Legendre on X0 +- 7 SX; P0 graded geometrically toward P_s(x0) = (2M(Vb - V(x0)))^(1/2) from both
    sides (nodes in ln|P0 - P_s|, offsets 1e-9 .. 2) plus Gauss-Legendre outside, P0 in P0 +- 8 SP; weights include rho0."""
    dmin, dmax = 1e-9, 2.0; xa, xb = X0 - 7 * SX, X0 + 7 * SX; pa, pb = P0 - 8 * SP, P0 + 8 * SP
    gx, wx = np.polynomial.legendre.leggauss(nx); gv, wv = np.polynomial.legendre.leggauss(nv); gf, wf = np.polynomial.legendre.leggauss(nf)
    def glw(a, b, g, w): return 0.5 * (b - a) * g + 0.5 * (a + b), 0.5 * (b - a) * w
    xs, wxs = glw(xa, xb, gx, wx); pts = []; wts = []
    for x0, w0 in zip(xs, wxs):
        vs = VB - V(x0)
        if vs > 0:
            ps = np.sqrt(2 * M * vs); segs = []
            v, wv_ = glw(np.log(dmin), np.log(dmax), gv, wv); d = np.exp(v)
            segs += [(ps - d, wv_ * d), (ps + d, wv_ * d)]
            if ps - dmax > pa: p_, w_ = glw(pa, ps - dmax, gf, wf); segs.append((p_, w_))
            if ps + dmax < pb: p_, w_ = glw(ps + dmax, pb, gf, wf); segs.append((p_, w_))
        else:
            p_, w_ = glw(pa, pb, gf, wf); segs = [(p_, w_)]
        for p_, w_ in segs: pts.append(np.stack([np.full(p_.size, x0), p_])); wts.append(w0 * w_)
    Z = np.concatenate(pts, 1); Wt = np.concatenate(wts) * rho0(Z); return Z, Wt


def run_lex(nx, nv, nf, h, T=T_LEX, chunk=10000, log=print):
    Z, Wt = lex_nodes(nx, nv, nf); log(f"    {Z.shape[1]} quadrature trajectories; sum of weights {Wt.sum():.12f}")
    acc = {t: np.zeros(4) for t in T}
    for i in range(0, Z.shape[1], chunk):
        c = corrections(Z[:, i:i + chunk], T, h); w = Wt[i:i + chunk]
        for t in T: acc[t] += [w @ c[t]["f1"], w @ c[t]["f3"], w @ c[t]["O"], w @ np.abs(c[t]["f3"])]
    arrays = {"t": np.array(T, float), "Ef1": np.array([acc[t][0] for t in T]), "Ef3": np.array([acc[t][1] for t in T]),
              "EO": np.array([acc[t][2] for t in T]), "E_abs_f3": np.array([acc[t][3] for t in T])}
    return arrays, {"nx": nx, "nv": nv, "nf": nf, "h": h, "n_traj": int(Z.shape[1]), "sum_weights": float(Wt.sum()), "chunk": chunk}


# ------------------------------------------------------------------------------------------------------------------- LFE
def run_lfe(N=200000, T=(110, 220, 330, 440, 550, 660, 880, 1100), eps_list=(0.0025, 0.005, 0.01, 0.02), h=0.5, seed=11):
    """fin_eps.py: exact finite-perturbation response for k = 1 (dV = eps x^2/2), common random numbers."""
    T = list(T); nst = {t: int(round(t / h)) for t in T}
    def prop(z, eps):
        out = {}
        def step(z, hh):
            k1 = rhs(z, eps); k2 = rhs(z + hh / 2 * k1, eps); k3 = rhs(z + hh / 2 * k2, eps); k4 = rhs(z + hh * k3, eps)
            return z + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        for k in range(1, nst[max(T)] + 1):
            z = step(step(z, h / 2), h / 2)
            for t in T:
                if nst[t] == k: out[t] = O(z[0])
        return out
    rng = np.random.default_rng(seed); z0 = sample_rho0(rng, N); O0 = prop(z0, 0.0); mean = []; se = []
    for eps in eps_list:
        Oe = prop(z0, eps); mean.append([float((Oe[t] - O0[t]).mean()) for t in T]); se.append([float((Oe[t] - O0[t]).std(ddof=1) / np.sqrt(N)) for t in T])
    arrays = {"t": np.array(T, float), "eps": np.array(eps_list, float), "dmean": np.array(mean), "dse": np.array(se),
              "O0_mean": np.array([float(O0[t].mean()) for t in T])}
    return arrays, {"N": N, "h": h, "seed": seed}


# ------------------------------------------------------------------------------------------------------------------- LMC
def run_lmc(N=20000, T=(110., 220., 330., 440., 550., 660., 880., 1100.), seed=7, nb=4):
    """tails.py: naive Monte Carlo of the lean first-order corrections (tail index, Kish n_eff, top-1 share)."""
    T = list(T); rng = np.random.default_rng(seed); res = {t: {"f1": [], "f3": [], "O": [], "E": []} for t in T}
    for b in range(nb):
        z0 = sample_rho0(rng, N // nb); c = corrections(z0, T, 1.0)
        for t in T:
            for k in ("f1", "f3", "O"): res[t][k].append(c[t][k])
            res[t]["E"].append(energy(z0))
    arrays = {"t": np.array(T, float)}; stats = {}
    for t in T:
        r = {k: np.concatenate(v) for k, v in res[t].items()}; s = {"O_mean": float(r["O"].mean())}
        for k in ("f1", "f3"):
            x = r[k]; s2 = x * x
            s[k] = {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(N)), "neff": float(kish(x)), "hill30": float(hill(x, 30)),
                    "hill100": float(hill(x, 100)), "top1": float(s2.max() / s2.sum()), "max_abs": float(np.abs(x).max())}
        stats[str(int(t))] = s
        if t == 660.:
            top = np.argsort(np.abs(r["f3"]))[::-1][:8]; arrays["t660_top8_E_over_Vb"] = r["E"][top] / VB; arrays["t660_top8_abs_f3"] = np.abs(r["f3"][top])
    for k in ("f1", "f3"):
        for q in ("mean", "se", "neff", "hill30", "hill100", "top1", "max_abs"): arrays[f"{k}_{q}"] = np.array([stats[str(int(t))][k][q] for t in T])
    return arrays, {"N": N, "seed": seed, "batches": nb, "h": 1.0, "stats": stats}


# ------------------------------------------------------------------------------------------------------------------- LLC
def _dwell(x0, P, tmax, xr=0.1, h=0.5):
    """forward only: time spent with |x| < xr up to tmax (line_conv.py / line_rep2.py)."""
    z = np.stack([np.full(P.size, x0), P]); D = np.zeros(P.size)
    for _ in range(int(tmax / h)):
        k1 = rhs(z); k2 = rhs(z + h / 2 * k1); k3 = rhs(z + h / 2 * k2); k4 = rhs(z + h * k3); z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        D += h * (np.abs(z[0]) < xr)
    return D


def run_llc(T=(330., 440., 550.), h=0.5, levels_nv_nf=((25, 16), (50, 24), (100, 32), (200, 64), (400, 96))):
    """line_conv.py: node convergence of the line integral F(x0) (graded in ln|P - P_c|), single-peak dwell locator."""
    T = list(T); pa, pb = P0 - 8 * SP, P0 + 8 * SP
    def nodes(pc, nv, nf, dmin=1e-9, dmax=2.0):
        v, w = gl(np.log(dmin), np.log(dmax), nv); d = np.exp(v); P = [pc - d, pc + d]; Wl = [w * d, w * d]
        for a, b in ((pa, pc - dmax), (pc + dmax, pb)): p_, w_ = gl(a, b, nf); P.append(p_); Wl.append(w_)
        P = np.concatenate(P); return P, np.concatenate(Wl) * np.exp(-0.5 * ((P - P0) / SP) ** 2) / (np.sqrt(2 * np.pi) * SP)
    def locate(x0, tmax, n=256, levels=9):
        P = np.linspace(pa, pb, n); D = _dwell(x0, P, tmax); i = int(np.argmax(D)); lo, hi = P[max(i - 1, 0)], P[min(i + 1, n - 1)]
        for _ in range(levels):
            P = np.linspace(lo, hi, 33); D = _dwell(x0, P, tmax); i = int(np.argmax(D)); lo, hi = P[max(i - 1, 0)], P[min(i + 1, 32)]
        return 0.5 * (lo + hi), (hi - lo)
    rows = []; Fm = []
    for x0 in (X0, X0 - 1.3 * SX):
        ps = float(np.sqrt(2 * M * (VB - V(x0)))); pc, wbr = locate(x0, 550.); r = {"x0": float(x0), "P_s": ps, "P_c": float(pc), "bracket": float(wbr), "levels": []}
        for nv, nf in levels_nv_nf:
            P, Wl = nodes(pc, nv, nf); c = corrections(np.stack([np.full(P.size, x0), P]), T, h)
            F = [float(Wl @ c[t]["f3"]) for t in T]; r["levels"].append({"nv": nv, "nf": nf, "n_nodes": int(P.size), "F": F}); Fm.append(F)
        rows.append(r)
    return {"t": np.array(T, float), "F": np.array(Fm)}, {"rows": rows, "h": h}


# ------------------------------------------------------------------------------------------------------------------- LLV
def run_llv(T=(330., 440., 550.), R=3, NL=40, seed=2026, nv=150, nf=48, tloc=660.0, h=0.5, log=print):
    """line_rep2.py: random lines with the all-peaks dwell locator (threshold 100 a.u.), nodes graded around each located peak; t = 550 added."""
    T = list(T); pa, pb = P0 - 8 * SP, P0 + 8 * SP
    def locate_all(x0, tmax, n=512, thr=100.0, levels=8):
        P = np.linspace(pa, pb, n); D = _dwell(x0, P, tmax); out = []
        for i in [i for i in range(1, n - 1) if D[i] >= D[i - 1] and D[i] >= D[i + 1] and D[i] > thr]:
            lo, hi = P[i - 1], P[i + 1]
            for _ in range(levels):
                Q = np.linspace(lo, hi, 33); E = _dwell(x0, Q, tmax); j = int(np.argmax(E)); lo, hi = Q[max(j - 1, 0)], Q[min(j + 1, 32)]
            c = 0.5 * (lo + hi)
            if not any(abs(c - o) < 1e-6 for o in out): out.append(c)
        return sorted(out)
    def nodes(pcs, nv, nf, dmin=1e-9):
        P, Wl = [], []; left = pa
        for i, c in enumerate(pcs):
            nxt = pcs[i + 1] if i + 1 < len(pcs) else None; dl = min(2.0, (c - left) / (2 if i else 1) - 1e-12); dr = min(2.0, (nxt - c) / 2 if nxt else pb - c)
            if c - dl > left: p_, w_ = gl(left, c - dl, nf); P.append(p_); Wl.append(w_)
            for s, dd in ((-1, dl), (1, dr)): v, w = gl(np.log(dmin), np.log(dd), nv); d = np.exp(v); P.append(c + s * d); Wl.append(w * d)
            left = c + dr
        p_, w_ = gl(left, pb, nf if pcs else 4 * nf); P.append(p_); Wl.append(w_); P = np.concatenate(P)
        return P, np.concatenate(Wl) * np.exp(-0.5 * ((P - P0) / SP) ** 2) / (np.sqrt(2 * np.pi) * SP)
    rng = np.random.default_rng(seed); F = {t: [] for t in T}; info = []
    for r in range(R * NL):
        x0 = X0 + SX * rng.standard_normal(); pcs = locate_all(x0, tloc); P, Wl = nodes(pcs, nv, nf)
        c = corrections(np.stack([np.full(P.size, x0), P]), T, h); info.append((float(x0), [float(v) for v in pcs], int(P.size)))
        for t in T: F[t].append(float(Wl @ c[t]["f3"]))
        if (r + 1) % 10 == 0: log(f"    line {r + 1}/{R * NL}")
    ps = [float(np.sqrt(2 * M * (VB - V(x)))) if V(x) < VB else None for x, _, _ in info]
    miss = sum(1 for (x, pcs, n), p in zip(info, ps) if p is not None and min([abs(c - p) for c in pcs] or [9]) > 1e-3)
    arrays = {"t": np.array(T, float), "F": np.array([F[t] for t in T]), "x0": np.array([i[0] for i in info]), "n_nodes": np.array([i[2] for i in info]),
              "n_located": np.array([len(i[1]) for i in info])}
    return arrays, {"R": R, "NL": NL, "seed": seed, "nv": nv, "nf": nf, "t_locator": tloc, "h": h, "lines": [list(i) for i in info],
                    "lines_with_P_s_not_located_within_1e-3": int(miss), "mean_nodes": float(np.mean([i[2] for i in info]))}


# ------------------------------------------------------------------------------------------------------------------- HSENS
def run_hsens(p, m_sobol=16, T=(110, 220, 330, 440, 550, 660, 770), sobol_seed=11):
    """sensitivity.py: barrier-top rate, packet-centre passages of the CI seam x = 0, near-separatrix fraction and the tangent-map statistics
    of the diabat-1 x-motion (V0 + kappa x) over a scrambled Sobol sample of the initial Wigner Gaussian.  p: G13 CIParams."""
    from scipy.stats import qmc, norm
    Mm, Aa, Bb, Kk, Vb = p.M, p.a, p.beta, p.kappa, p.Vb; lam_b = math.sqrt(4 * Bb * Aa * Aa / Mm)
    V1 = lambda x: Bb * (x * x - Aa * Aa) ** 2 + Kk * x; F1 = lambda x: -(4 * Bb * x * (x * x - Aa * Aa) + Kk); d2 = lambda x: 4 * Bb * (3 * x * x - Aa * Aa)
    r = np.roots([4 * Bb, 0, -4 * Bb * Aa * Aa, Kk]); xb = float(sorted(r.real)[1]); Es = V1(xb)
    h = 0.25; x, q, t, last, pas = p.x0, p.Px0, 0.0, p.x0, []
    while t < 1100:
        k1x, k1p = q / Mm, F1(x); k2x, k2p = (q + .5 * h * k1p) / Mm, F1(x + .5 * h * k1x); k3x, k3p = (q + .5 * h * k2p) / Mm, F1(x + .5 * h * k2x); k4x, k4p = (q + h * k3p) / Mm, F1(x + h * k3x)
        x += h / 6 * (k1x + 2 * k2x + 2 * k3x + k4x); q += h / 6 * (k1p + 2 * k2p + 2 * k3p + k4p); t += h
        if (last < 0) != (x < 0): pas.append(t)
        last = x
    u = np.clip(qmc.Sobol(2, scramble=True, seed=sobol_seed).random_base2(m_sobol), 1e-12, 1 - 1e-12); z = norm.ppf(u)
    x = p.x0 + p.sig_x * z[:, 0]; q = p.Px0 + p.sig_Px * z[:, 1]; E0 = q * q / (2 * Mm) + V1(x)
    f_sep, f_trap = float(np.mean(np.abs(E0 - Es) < 0.1 * Vb)), float(np.mean(E0 < Es))
    J = np.zeros((len(x), 2, 2)); J[:, 0, 0] = J[:, 1, 1] = 1.0; h = 0.5; tt = 0.0
    def rhsj(x, q, J):
        a = np.zeros_like(J); a[:, 0, :] = J[:, 1, :] / Mm; a[:, 1, :] = -d2(x)[:, None] * J[:, 0, :]; return q / Mm, F1(x), a
    rows = []; ref = None
    for tgt in T:
        while tt < tgt - 1e-9:
            a1 = rhsj(x, q, J); a2 = rhsj(x + .5 * h * a1[0], q + .5 * h * a1[1], J + .5 * h * a1[2]); a3 = rhsj(x + .5 * h * a2[0], q + .5 * h * a2[1], J + .5 * h * a2[2])
            a4 = rhsj(x + h * a3[0], q + h * a3[1], J + h * a3[2])
            x = x + h / 6 * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0]); q = q + h / 6 * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1]); J = J + h / 6 * (a1[2] + 2 * a2[2] + 2 * a3[2] + a4[2]); tt += h
        s = np.linalg.norm(J, ord=2, axis=(1, 2)); s3 = s ** 3; ref = ref or s3.mean()
        top = np.sort(s3)[-int(0.01 * len(s3)):]; hl = 1.0 / np.mean(np.log(top / top[0]))
        rows.append([float(tgt), float(np.median(s)), float(np.quantile(s, .99)), float(np.quantile(s, .999)), float(np.mean(s > 30)), float(s3.mean() / ref),
                     float(hl), float(s3.mean())])
    R = np.array(rows)
    arrays = {"t": R[:, 0], "median_J": R[:, 1], "q99_J": R[:, 2], "q999_J": R[:, 3], "frac_J_gt_30": R[:, 4], "EJ3_rel": R[:, 5], "hill_J3_top1pct": R[:, 6],
              "EJ3": R[:, 7], "passages": np.array(pas)}
    return arrays, {"lambda_b": lam_b, "inv_lambda_b": 1 / lam_b, "x_b": xb, "E_s": float(Es), "mean_E": float(p.E), "Vb": float(Vb),
                    "passages_rounded": [round(v, 1) for v in pas], "frac_near_separatrix_0.1Vb": f_sep, "frac_trapped": f_trap,
                    "n_sobol": int(len(E0)), "sobol_seed": sobol_seed}
