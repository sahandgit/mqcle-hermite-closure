"""G13-2D-CI Amendment A6 (02_ALGORITHMS/G13CI_AMENDMENT_A6.md): conditional-line PF-CCT.  The frozen PF-CCT (pf.run_batch_pf with the
PF kernel, h = 1, q_observables, raw values / norm(n1*)) is evaluated on Gauss-Legendre nodes along P_x, graded in ln|P_x - P_c| around
every barrier crossing P_c located from the forward-only x-sensitivity (A6.2); the line integral F = int phi(P_x) c dP_x (and F0 for the
PF-PBME value) is averaged over the four quarter-turn phases of each draw of (x, y, P_y, theta)."""
import json, os, time
from pathlib import Path
import numpy as np

T_A6 = [242.0, 264.0, 286.0, 308.0, 330.0, 440.0, 550.0]
EPS_S, H_S, FAC, LEVELS, DMIN, DMAX, NF_MIN = 1e-6, 0.5, 10.0, 10, 1e-8, 2.0, 16      # A6.2 locator and nodes
OBS = ("p2", "re", "im")


def seed(master, kind, b):
    ss = np.random.SeedSequence(int(master), spawn_key=(4, int(kind), int(b)))
    return np.random.Generator(np.random.PCG64DXSM(ss)), int(ss.generate_state(1)[0])


class Line:
    """Model context for lines: p (CIParams), m (Traj2D), nc, P_x window and its Gaussian density."""
    def __init__(self, p):
        from .g13ci_model import Traj2D
        from . import pf
        from .g13ci_drivers import N1S
        self.p, self.m, self.nc, self.n1s = p, Traj2D(p), pf.norm(N1S), N1S
        self.pa, self.pb = p.Px0 - 7 * p.sig_Px, p.Px0 + 7 * p.sig_Px

    def phi(self, P): return np.exp(-0.5 * ((P - self.p.Px0) / self.p.sig_Px) ** 2) / (np.sqrt(2 * np.pi) * self.p.sig_Px)

    def states(self, Y, Px):
        from .g13ci_drivers import ring2
        x, y, Py, th = Y; n = Px.size
        return ring2(self.n1s, np.stack([np.full(n, x), np.full(n, y)]), np.stack([Px, np.full(n, Py)]), np.full(n, th))

    def sens(self, Y, Px, T=T_A6, eps=EPS_S, h=H_S, chunk=2048):
        """S(P_x) = max over t in T of |x_t(P_x + eps) - x_t(P_x - eps)| / (2 eps): forward-only PF (rhs_lean, RK4 step h)."""
        from .g13ci_model import rhs_lean
        out = np.empty(Px.size); ks = {int(round(t / h)) for t in T}; K = int(round(max(T) / h))
        for i in range(0, Px.size, chunk):
            p = Px[i:i + chunk]; n = p.size; z = self.states(Y, np.concatenate([p + eps, p - eps])); S = np.zeros(n)
            for k in range(1, K + 1):
                k1 = rhs_lean(self.m, z); k2 = rhs_lean(self.m, z + h / 2 * k1); k3 = rhs_lean(self.m, z + h / 2 * k2); k4 = rhs_lean(self.m, z + h * k3)
                z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                if k in ks: S = np.maximum(S, np.abs(z[4, :n] - z[4, n:]) / (2 * eps))
            out[i:i + chunk] = S
        return out

    def zoom(self, Y, lo, hi, T=T_A6, levels=LEVELS):
        for _ in range(levels):
            Q = np.linspace(lo, hi, 21); E = self.sens(Y, Q, T); j = int(np.argmax(E)); lo, hi = Q[max(j - 1, 0)], Q[min(j + 1, 20)]
        return 0.5 * (lo + hi)

    def locate(self, Y, T=T_A6, n_scan=1024):
        """Local maxima of S on n_scan points above FAC x median(S), each zoomed; returns (crossings, threshold)."""
        P = np.linspace(self.pa, self.pb, n_scan); S = self.sens(Y, P, T); thr = FAC * float(np.median(S)); pcs = []
        for i in [i for i in range(1, n_scan - 1) if S[i] >= S[i - 1] and S[i] >= S[i + 1] and S[i] > thr]:
            c = self.zoom(Y, P[i - 1], P[i + 1], T)
            if not any(abs(c - o) < 1e-6 for o in pcs): pcs.append(c)
        return sorted(pcs), thr

    def nodes(self, pcs, nv, rho):
        """(P, W, graded intervals): W includes phi; nv nodes per side graded in ln|P - P_c| out to min(2, half the gap); max(16, ceil(rho length)) GL nodes per gap."""
        gl = lambda a, b, n: (lambda g, w: (0.5 * (b - a) * g + 0.5 * (a + b), 0.5 * (b - a) * w))(*np.polynomial.legendre.leggauss(n))
        pcs = sorted(pcs); P, W, ivals = [], [], []; left = self.pa
        def seg(a, b, n=None):
            if b - a > 1e-9: p_, w_ = gl(a, b, max(NF_MIN, int(np.ceil(rho * (b - a))))); P.append(p_); W.append(w_)
        for i, c in enumerate(pcs):
            dl = min(DMAX, c - left); dr = min(DMAX, (pcs[i + 1] - c) / 2 if i + 1 < len(pcs) else self.pb - c)
            seg(left, c - dl)
            for s, dd in ((-1, dl), (1, dr)):
                if dd > DMIN:
                    v, w = gl(np.log(DMIN), np.log(dd), nv); d = np.exp(v); P.append(c + s * d); W.append(w * d)
            ivals.append((c - dl, c + dr)); left = c + dr
        seg(left, self.pb); P = np.concatenate(P); W = np.concatenate(W)
        o = np.argsort(P); return P[o], (W * self.phi(P))[o], ivals

    def build(self, Y, nv, rho, T=T_A6, n_scan=1024, max_add=3):
        """Locate, then completeness: a local maximum of S along the sorted nodes above the threshold and farther than 0.01 from every
        located crossing adds a crossing (zoomed), at most max_add times."""
        pcs, thr = self.locate(Y, T, n_scan); added = 0; flagged = 0
        while True:
            P, W, iv = self.nodes(pcs, nv, rho); S = self.sens(Y, P, T)
            cand = [k for k in range(1, P.size - 1) if S[k] >= S[k - 1] and S[k] >= S[k + 1] and S[k] > thr and min([abs(P[k] - c) for c in pcs] or [9.0]) > 0.01]
            flagged = len(cand)
            if not cand or added >= max_add: break
            k = cand[int(np.argmax(S[cand]))]; c = self.zoom(Y, P[k - 1], P[k + 1], T)
            if any(abs(c - o) < 1e-6 for o in pcs): break
            pcs = sorted(pcs + [c]); added += 1
        return pcs, P, W, added, flagged, thr

    def evaluate(self, Y, P, W, T=T_A6, h=1.0, chunk=200):
        """F, F0 (len(T), 3): weighted sums of the PF-CCT correction and the PF-PBME value (raw / nc) over the nodes."""
        from . import pf
        from .g13ci_drivers import q_observables
        F = np.zeros((len(T), 3)); F0 = np.zeros((len(T), 3)); mx = 0.0
        for i in range(0, P.size, chunk):
            out = pf.run_batch_pf(self.m, self.states(Y, P[i:i + chunk]), [float(t) for t in T], h, obs=q_observables()); w = W[i:i + chunk]
            for j, t in enumerate(T):
                F[j] += (out[float(t)][1] / self.nc) @ w; F0[j] += (out[float(t)][0] / self.nc) @ w; mx = max(mx, float(np.max(np.abs(out[float(t)][1]))) / self.nc)
        return F, F0, mx


def run_line(L, Y, nv, rho, T=T_A6, n_scan=1024):
    t0 = time.time(); pcs, P, W, added, flagged, thr = L.build(Y, nv, rho, T, n_scan); F, F0, mx = L.evaluate(Y, P, W, T)
    return {"Y": [float(v) for v in Y], "nv": nv, "rho": rho, "n_scan": n_scan, "pcs": pcs, "s_threshold": thr, "n_nodes": int(P.size), "added": added,
            "flagged_after_loop": flagged, "weight_sum": float(W.sum()), "F": F.tolist(), "F0": F0.tolist(), "max_abs_dO": mx, "s": time.time() - t0}


def line_with_outlier_rule(L, Y, nv, rho, T=T_A6):
    r = run_line(L, Y, nv, rho, T)
    if np.max(np.abs(r["F"])) > 1.0:
        r2 = run_line(L, Y, 2 * nv, 2 * rho, T, n_scan=2048); r2["outlier_first_pass"] = r; return r2
    return r


def draw_Y(p, master, kind, b, n):
    """n draws (x, y, P_y, theta) from g13ci_drivers.draw with the A6 generator (its P_x is discarded)."""
    from .g13ci_drivers import draw
    g, s = seed(master, kind, b); R, P, th = draw(p, g, n)
    return [(float(R[0, i]), float(R[1, i]), float(P[1, i]), float(th[i])) for i in range(n)], s


def _atomic_json(path, obj):
    path = Path(path); tmp = path.with_name(path.name + f".tmp{os.getpid()}"); tmp.write_text(json.dumps(obj), encoding="utf-8"); os.replace(tmp, path)


def unit_lines(L, Ys, nodes_k, nv, rho, line_dir, key, T=T_A6, log=print):
    """Lines of a unit with per-line checkpoints (a finished line with the same key is never repeated)."""
    line_dir = Path(line_dir); line_dir.mkdir(parents=True, exist_ok=True); res = {}
    for i, Y in enumerate(Ys):
        for k in nodes_k:
            f = line_dir / f"d{i:02d}_k{k}_nv{nv}.json"
            if f.exists():
                d = json.loads(f.read_text())
                if d.get("key") == key: res[(i, k)] = d; continue
            Yk = (Y[0], Y[1], Y[2], Y[3] + 0.5 * np.pi * k); d = line_with_outlier_rule(L, Yk, nv, rho, T); d["key"] = key; _atomic_json(f, d); res[(i, k)] = d
            log(f"    line d{i:02d} k{k}: {d['n_nodes']} nodes, {len(d['pcs'])} crossings (+{d['added']}), {d['s']:.0f} s"
                + (" [outlier rule applied]" if "outlier_first_pass" in d else ""))
    return res


# ------------------------------------------------------------------------------------------------------------------- estimators
def crossfit_cv(G, G0, mu0, se_mu0, folds):
    """Cross-fitted control variate.  G, G0 (L,) draw values; folds (L,) in {0, 1}; b fitted on one fold, applied to the other."""
    G, G0, folds = np.asarray(G, float), np.asarray(G0, float), np.asarray(folds); r = np.empty_like(G); bs = []
    for f in (0, 1):
        a, o = folds != f, folds == f
        if a.sum() < 3 or o.sum() < 1: raise ValueError("each fold needs draws")
        x = G0[a] - G0[a].mean(); b = float((x @ (G[a] - G[a].mean())) / (x @ x)) if x @ x > 0 else 0.0; bs.append(b); r[o] = G[o] - b * (G0[o] - mu0)
    b = float(np.mean(bs)); n = G.size
    return float(r.mean()), float(np.sqrt(r.var(ddof=1) / n + b * b * se_mu0 ** 2)), bs


def plain(G):
    G = np.asarray(G, float); return float(G.mean()), float(G.std(ddof=1) / np.sqrt(G.size))
