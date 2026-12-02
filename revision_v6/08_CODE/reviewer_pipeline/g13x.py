"""G13-2D-CI Amendment A5 (02_ALGORITHMS/G13CI_AMENDMENT_A5.md).  (1) StrangSlab: the registered 4-D Strang splitting of
g13ci_qcle.Strang4D computed slab by slab in place (no full-grid temporaries; the closed-form 2x2 exponentials evaluated per slab at every
step; identical phases, Nyquist zeroing, merged half advections and operation order).  (2) observables_slab: g13ci_qcle.observables
accumulated over x slabs (same definitions, sentinels included).  (3) Checkpoints with a streaming sha256 (same protocol as g13ci._ck_save /
_ck_load; the state of the 320 grid is 5 GB and must not be read into memory twice).  (4) Unit bodies QX (extended QCLE grids) and PFD
(dense PF-PBME: the registered PF draws re-propagated by the registered forward integrator, checked against the PF units at the 37
analysis times).  (5) The A5 analysis."""
import hashlib, json, os, time
from pathlib import Path
import numpy as np
import scipy.fft as sf
from .g13ci_qcle import _nyq0, _expi
from .g13ci_qm import right_spectral
from .util import atomic_json

EOBS = ("p2", "re", "im", "up"); QOBS = ("p2", "re", "im"); EPS, Z, NEFF_MIN = 0.005, 1.959963984540054, 20.0
SCALARS = ("trace", "p1", "p2", "re", "im", "up", "right", "x", "y", "y1", "y2", "Ey", "herm", "bx", "by", "bPx", "bPy")


# ------------------------------------------------------------------------------------------------------------------- 1. solver
def expi_pair(dt, f0, cxa, cza, cxb, czb):
    """(_expi(-dt, -f0/2, cxa, cza), _expi(+dt, +f0/2, cxb, czb)) of g13ci_qcle, the same expressions in the same order, with the common
    phase exp(i dt f0/2) evaluated once and the shared products formed once; the arguments of the two phases differ at most by the sign
    of a zero real part, so the entries are bitwise those of _expi (asserted by the self-test)."""
    ph = np.exp(1j * (-dt) * (-0.5 * f0)); out = []
    for s, cx, cz in ((-dt, cxa, cza), (dt, cxb, czb)):
        n = np.hypot(cx, cz); sn = s * n; co = np.cos(sn); pos = n > 0; si = np.where(pos, np.sin(sn) / np.where(pos, n, 1.0), s); del sn, n, pos
        q = 1j * si * cz; out.append((ph * (co + q), ph * (1j * si * cx), ph * (co - q))); del q, co, si
    return out


class StrangSlab:
    """Strang4D on the same field layout (4, nx, ny, nPx, nPy), advanced in place over small blocks: the advection FFTs over (x, y) act
    column by column in (Px, Py) and the electronic step point by point in (x, y), so any partition gives the same numbers."""
    def __init__(self, p, g, dt, workers=1, chunk_bytes=2 ** 23):
        self.p, self.g, self.dt, self.w = p, g, float(dt), int(workers); nx, ny, nPx, nPy = g.shape
        kx, ky, kPx, kPy = (_nyq0(k) for k in (g.kx, g.ky, g.kPx, g.kPy))
        self._axh = np.exp(-1j * kx[:, None] * g.Px[None, :] * 0.5 * self.dt / p.M)[:, None, :, None]      # (kx, 1, Px, 1), as Strang4D
        self._ayh = np.exp(-1j * ky[:, None] * g.Py[None, :] * 0.5 * self.dt / p.M)[None, :, None, :]      # (1, ky, 1, Py)
        self._axh2, self._ayh2 = self._axh ** 2, self._ayh ** 2
        self.X, self.Y = g.bcast(0, g.x), g.bcast(1, g.y); self.KX, self.KY = g.bcast(2, kPx), g.bcast(3, kPy)
        self.adv_blocks = self._blocks(nPx, nPy, max(1, int(chunk_bytes // (64 * nx * ny))))       # 4 components x 16 B per (Px, Py) column
        self.el_blocks = self._blocks(nx, ny, max(1, int(chunk_bytes // (160 * nPx * nPy))))       # field + exponentials + products per (x, y)

    @staticmethod
    def _blocks(n0, n1, m):
        """Index blocks ((a0, a1), (b0, b1)) covering n0 x n1 with about m pairs each: whole rows when m >= n1, else pieces of one row."""
        if m >= n1: k = m // n1; return [((a, min(a + k, n0)), (0, n1)) for a in range(0, n0, k)]
        return [((a, a + 1), (b, min(b + m, n1))) for a in range(n0) for b in range(0, n1, m)]

    def _advect(self, rho, power):
        ax, ay = (self._axh, self._ayh) if power == 1 else (self._axh2, self._ayh2)
        for (j0, j1), (l0, l1) in self.adv_blocks:
            f = sf.fftn(rho[:, :, :, j0:j1, l0:l1], axes=(1, 2), workers=self.w); f *= ax[:, :, j0:j1, :]; f *= ay[:, :, :, l0:l1]
            rho[:, :, :, j0:j1, l0:l1] = sf.ifftn(f, axes=(1, 2), workers=self.w, overwrite_x=True); del f

    def _electronic(self, rho):
        p = self.p
        for (i0, i1), (k0, k1) in self.el_blocks:
            X, Y = self.X[i0:i1], self.Y[:, k0:k1]; bx, bz = p.bvec(X, Y); f0 = self.KX * p.Vx(X, 1) + self.KY * p.Vy(Y, 1)
            (a11, a12, a22), (b11, b12, b22) = expi_pair(self.dt, f0, bx - 0.5 * self.KY * p.lam, bz - 0.5 * self.KX * p.kappa,
                                                         bx + 0.5 * self.KY * p.lam, bz + 0.5 * self.KX * p.kappa); del f0
            r = sf.fftn(rho[:, i0:i1, k0:k1], axes=(3, 4), workers=self.w)
            t00 = a11 * r[0] + a12 * r[2]; t01 = a11 * r[1] + a12 * r[3]; t10 = a12 * r[0] + a22 * r[2]; t11 = a12 * r[1] + a22 * r[3]
            r[0] = t00 * b11 + t01 * b12; r[1] = t00 * b12 + t01 * b22; r[2] = t10 * b11 + t11 * b12; r[3] = t10 * b12 + t11 * b22
            del t00, t01, t10, t11, a11, a12, a22, b11, b12, b22
            rho[:, i0:i1, k0:k1] = sf.ifftn(r, axes=(3, 4), workers=self.w, overwrite_x=True); del r

    def advance(self, rho, n_steps):
        """A_adv(dt/2) [A_el(dt) A_adv(dt)]^(n-1) A_el(dt) A_adv(dt/2), as Strang4D.advance; rho is overwritten and returned."""
        if n_steps <= 0: return rho
        self._advect(rho, 1)
        for i in range(n_steps):
            self._electronic(rho); self._advect(rho, 1 if i == n_steps - 1 else 2)
        return rho


def observables_slab(p, g, rho, chunk=None):
    """g13ci_qcle.observables accumulated over x slabs (same definitions; the summation order differs only in round-off)."""
    nx = g.shape[0]; chunk = chunk or max(1, (1 << 21) // int(np.prod(g.shape[1:]))); dV = g.dV; Y, PY = g.bcast(1, g.y), g.bcast(3, g.Py); Ew = PY ** 2 / (2 * p.M) + 0.5 * p.M * p.wy ** 2 * Y ** 2
    acc = dict.fromkeys(("tr", "r0", "r3", "r1", "x", "y", "y1", "y2", "Ey", "up2"), 0j); herm = 0.0; marg = np.zeros(nx)
    sent = {"bx": 0.0, "by": 0.0, "bPx": 0.0, "bPy": 0.0}
    for i0 in range(0, nx, chunk):
        i1 = min(i0 + chunk, nx); r = rho[:, i0:i1]; X = g.bcast(0, g.x)[i0:i1]; tr = r[0] + r[3]; bxh, bzh = p.bhat(X, Y)
        acc["tr"] += np.sum(tr); acc["r0"] += np.sum(r[0]); acc["r3"] += np.sum(r[3]); acc["r1"] += np.sum(r[1])
        acc["x"] += np.sum(X * tr); acc["y"] += np.sum(Y * tr); acc["y1"] += np.sum(Y * r[0]); acc["y2"] += np.sum(Y * r[3])
        acc["Ey"] += np.sum(Ew * tr); acc["up2"] += np.sum(bxh * (r[1] + r[2]) + bzh * (r[0] - r[3]))
        herm = max(herm, float(np.max(np.abs(r[1] - np.conj(r[2]))))); marg[i0:i1] = np.real(np.sum(tr, axis=(1, 2, 3)))
        a = np.abs(tr)
        if i0 == 0: sent["bx"] += float(np.sum(a[0]))
        if i1 == nx: sent["bx"] += float(np.sum(a[-1]))
        for k, ax in (("by", 1), ("bPx", 2), ("bPy", 3)): sent[k] += float(np.sum(np.take(a, 0, axis=ax)) + np.sum(np.take(a, -1, axis=ax)))
    s = lambda v: complex(v) * dV
    o = {"trace": s(acc["tr"]).real, "p1": s(acc["r0"]).real, "p2": s(acc["r3"]).real, "re": s(acc["r1"]).real, "im": s(acc["r1"]).imag,
         "up": (0.5 * s(acc["tr"]) + 0.5 * s(acc["up2"])).real, "right": right_spectral(marg * g.dy * g.dPx * g.dPy, g.x, g.dx),
         "x": s(acc["x"]).real, "y": s(acc["y"]).real, "y1": s(acc["y1"]).real, "y2": s(acc["y2"]).real, "Ey": s(acc["Ey"]).real, "herm": herm}
    o.update({k: v * dV for k, v in sent.items()}); return o


# ------------------------------------------------------------------------------------------------------------------- 2. checkpoints
def sha_stream(path, bs=2 ** 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""): h.update(b)
    return h.hexdigest()


IO_SLAB = 2 ** 28


def _slabs(a, nbytes):
    v = a.reshape(-1); k = max(1, int(nbytes) // a.itemsize)
    for i in range(0, v.size, k): yield memoryview(v[i:i + k]).cast("B")


def save_npy(path, a, nbytes=IO_SLAB):
    """Standard .npy (format 1.0) written in slabs of at most nbytes (no reliance on single multi-GB fwrite/fread calls)."""
    from numpy.lib import format as F
    if not a.flags.c_contiguous: raise ValueError("C-contiguous state expected")
    with open(path, "wb") as f:
        F.write_array_header_1_0(f, F.header_data_from_array_1_0(a))
        for m in _slabs(a, nbytes): f.write(m)
        f.flush(); os.fsync(f.fileno())


def load_npy(path, nbytes=IO_SLAB):
    from numpy.lib import format as F
    with open(path, "rb") as f:
        if F.read_magic(f) != (1, 0): raise ValueError("npy format 1.0 expected")
        shape, fortran, dtype = F.read_array_header_1_0(f)
        if fortran: raise ValueError("C order expected")
        a = np.empty(shape, dtype)
        for m in _slabs(a, nbytes):
            got = 0
            while got < len(m):
                n = f.readinto(m[got:])
                if not n: raise EOFError(f"{path}: truncated")
                got += n
        if f.read(1): raise ValueError(f"{path}: trailing data")
    return a


def _ck_dir(out): d = Path(out) / "ckpt"; d.mkdir(parents=True, exist_ok=True); return d


def _retire(f):
    try: f.unlink()
    except OSError:
        try: os.replace(f, f.with_name(f.name + ".superseded"))
        except OSError: pass


def ck_save(out, uid, state, step, rec, key):
    """As g13ci._ck_save: the state file first (step in its name), then the sidecar naming it with its streamed hash; the superseded
    state file is removed last, so an interruption leaves a sidecar whose file and hash agree or one that fails verification."""
    d = _ck_dir(out); a = d / f"{uid}.s{int(step):05d}.npy"; tmp = d / (a.name + ".tmp.npy"); save_npy(tmp, state)
    os.replace(tmp, a); j = d / f"{uid}.ckpt.json"; old = json.loads(j.read_text()).get("file") if j.exists() else None
    atomic_json(j, {"uid": uid, "step": int(step), "rec": rec, "file": a.name, "state_sha256": sha_stream(a), "shape": list(state.shape),
                    "dtype": np.dtype(state.dtype).str, "code_key": key, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    if old and old != a.name and (d / old).exists(): _retire(d / old)


def ck_load(out, uid, key, shape, dtype):
    d = _ck_dir(out); j = d / f"{uid}.ckpt.json"
    if not j.exists(): return None
    m = json.loads(j.read_text()); a = d / str(m.get("file"))
    ok = (a.exists() and m.get("code_key") == key and m.get("shape") == list(shape) and m.get("dtype") == np.dtype(dtype).str
          and m.get("state_sha256") == sha_stream(a))
    if not ok:                                         # kept for the audit trail; the unit restarts from t = 0
        stamp = time.strftime("%Y%m%dT%H%M%S"); os.replace(j, j.with_name(j.name + f".bad{stamp}"))
        if a.exists(): os.replace(a, a.with_name(a.name + f".bad{stamp}"))
        return None
    return m["step"], m["rec"], load_npy(a)


def finish_ckpt(out, uid, keep=False):
    """After the unit output is saved and verified: the sidecar is kept (.done); its state file is removed unless keep."""
    d = _ck_dir(out); js = d / f"{uid}.ckpt.json"
    if js.exists():
        f = d / str(json.loads(js.read_text()).get("file"))
        if f.exists():
            if keep: os.replace(f, f.with_name(f.name + ".done"))
            else: _retire(f)
        os.replace(js, js.with_name(js.name + ".done"))


# ------------------------------------------------------------------------------------------------------------------- 3. unit bodies
def _rec(out_rec, o, t):
    o = dict(o); o["t"] = t
    for k, v in o.items(): out_rec.setdefault(k, []).append(float(v))


def run_qx(g13cfg, u, out, key, workers, chunk_bytes, ck_minutes, log=print):
    from .g13ci_qcle import Grid4D, initial_field
    from .g13ci_model import params_from
    p = params_from(g13cfg["model"]); T = float(g13cfg["T"]); n_out = int(g13cfg["n_out"]); b = g13cfg["box"]
    g = Grid4D((-b["x"], b["x"]), u["grid"][0], (-b["y"], b["y"]), u["grid"][1], (-b["Px"], b["Px"]), u["grid"][2], (-b["Py"], b["Py"]), u["grid"][3])
    n = int(round(T / u["dt"]))
    if abs(n * u["dt"] - T) > 1e-9 * T or n % n_out: raise ValueError(f"T/dt = {T / u['dt']} must be an integer multiple of n_out = {n_out}")
    every = n // n_out; prop = StrangSlab(p, g, u["dt"], workers, chunk_bytes); shape = (4,) + g.shape; rk = key + f"|QX|{u['uid']}"
    got = ck_load(out, u["uid"], rk, shape, np.complex128)
    if got: s0, rec, state = got; log(f"    resume {u['uid']} at save {s0}/{n_out}")
    else: s0, rec, state = 0, {}, initial_field(g, p); _rec(rec, observables_slab(p, g, state), 0.0)
    last = time.time(); t_steps = 0.0; ck_s = 60.0 * float(ck_minutes)
    for s in range(s0, n_out):
        t1 = time.time(); prop.advance(state, every); t_steps += time.time() - t1; _rec(rec, observables_slab(p, g, state), (s + 1) * every * (T / n))
        if s + 1 < n_out and time.time() - last >= ck_s: ck_save(out, u["uid"], state, s + 1, rec, rk); last = time.time()
    npts = int(np.prod(g.shape))
    return {k: np.asarray(v) for k, v in rec.items()}, {"resumed_from_save": s0, "n_points": npts, "steps": n, "dt": float(u["dt"]),
            "chunk_bytes": int(chunk_bytes), "n_adv_blocks": len(prop.adv_blocks), "n_el_blocks": len(prop.el_blocks),
            "s_per_pt_step_this_process": t_steps / max(1, npts * every * (n_out - s0))}


def run_pfd(g13cfg, u, g13_units, n_dense, every):
    """Dense PF-PBME for batch b: the PF unit's generator (spawn key (4, 4, b)), the registered integrator, output at t = every * j."""
    from .g13ci import _seed, pf_times
    from .g13ci_drivers import run_pf_forward
    from .g13ci_model import params_from
    from .util import sha
    p = params_from(g13cfg["model"]); b = int(u["batch"]); g, seed = _seed(g13cfg, "PF", b); N = int(g13cfg["pf"]["N"])
    times = [round(every * j, 9) for j in range(1, n_dense + 1)]; t37 = pf_times(g13cfg)
    if not set(t37) <= set(times): raise ValueError("the dense times must contain the 37 analysis times")
    ref_meta = json.loads((Path(g13_units) / f"PF_b{b:02d}.json").read_text())
    if int(ref_meta["seed"]) != seed: raise RuntimeError(f"PF_b{b:02d}: recorded seed {ref_meta['seed']} != spawned {seed}")
    r = run_pf_forward(p, N, times, g); x = r["obs"]; m = x.mean(-1); M2 = ((x - m[..., None]) ** 2).sum(-1)
    with np.load(Path(g13_units) / f"PF_b{b:02d}.npz") as z: ref = z["obs"]
    ii = [times.index(t) for t in t37]; d_obs = float(np.max(np.abs(x[ii] - ref))); d_mean = float(np.max(np.abs(m[ii] - ref.mean(-1))))
    meta = {"seed": seed, "batch": b, "N": N, "max_abs_diff_obs_37": d_obs, "max_abs_diff_mean_37": d_mean, "accept_le_1e-12": bool(d_mean <= 1e-12),
            "pf_unit_npz_sha256": sha(Path(g13_units) / f"PF_b{b:02d}.npz")}
    if d_mean > 1e-12: raise RuntimeError(f"PFD_b{b:02d}: batch means differ from PF_b{b:02d} by {d_mean:.3e} > 1e-12 at the analysis times")
    return {"times": np.array(times), "mean": m, "M2": M2, "n": np.array(N), "s0_drift": r["s0_drift"]}, meta


# ------------------------------------------------------------------------------------------------------------------- 4. analysis
def cat(e, se, u):
    if abs(e) + Z * se + u <= EPS: return "A"
    return "B" if abs(e) - Z * se - u > EPS else "U"


def window(ts, uq, obs=EOBS):
    """Largest saved t with max_obs u(s) <= EPS at every saved s <= t (0 if the first save fails; the last save if none fails)."""
    ok = np.max([uq[o] for o in obs], 0) <= EPS; bad = np.where(~ok)[0]
    return float(ts[bad[0] - 1]) if len(bad) and bad[0] > 0 else (float(ts[-1]) if not len(bad) else 0.0)


def pool(batches):
    """Pooled mean and s.e. from per-batch (mean, M2, n) over the last axis (Chan et al.)."""
    n = sum(int(b["n"]) for b in batches); m = sum(b["mean"] * int(b["n"]) for b in batches) / n
    M2 = sum(b["M2"] + int(b["n"]) * (b["mean"] - m) ** 2 for b in batches); return m, np.sqrt(M2 / (n - 1) / n), n


def analysis(G, X, pfd, p, tc_a3=121.0):
    """G: the G13 unit arrays (dict uid -> dict); X: the A5 QX unit arrays; pfd: the PFD batch arrays (list).  Returns (res, rows, series)."""
    from . import rev1
    OBS = EOBS + ("right",); tk = rev1.g13_times(); qm = G["QM_base"]; ts = qm["t"]
    for nm, a in [("QS_base", G["QS_base"])] + list(X.items()):
        if len(a["t"]) != len(ts) or not np.allclose(a["t"], ts, atol=1e-9): raise ValueError(f"{nm}: saved times differ from QM_base")
    qv = [G[u] for u in ("QM_grid2", "QM_dt2", "QM_box15")]
    uQM = {o: np.max([np.abs(v[o] - qm[o]) for v in qv], 0) for o in OBS}
    S256, S256h, S320, Sy, Sb, Sb2 = X["QX_256"], X["QX_256h"], X["QX_320"], X["QX_y32"], G["QS_base"], G["QS_dt2"]
    R = {o: (4 * S256h[o] - S256[o]) / 3 for o in OBS}
    terms = {o: (np.abs(S320[o] - S256[o]), np.abs(R[o] - S256h[o]), np.abs(Sy[o] - Sb[o])) for o in OBS}; uQ = {o: sum(terms[o]) for o in OBS}
    tc = window(ts, uQ); w_s = ts <= tc + 1e-9; ik = rev1._idx(ts, tk); win = tk <= tc + 1e-9
    res = {"t_analysis": tk.tolist(), "t_c_ext": tc, "t_c_A3": tc_a3,
           "uQ_ext_max_in_window": {o: float(uQ[o][w_s].max()) for o in OBS},
           "uQ_ext_terms_max_in_window": {o: dict(zip(("x-Px grid 256->320", "Richardson dt", "y-Py 40->32 on 96x64"), [float(x[w_s].max()) for x in terms[o]])) for o in OBS},
           "uQ_ext_first_exceed": {o: (float(ts[np.argmax(uQ[o] > EPS)]) if (uQ[o] > EPS).any() else None) for o in OBS},
           "sentinels_max_in_window": {u: {k: float(np.max(a[k][w_s])) for k in ("bx", "by", "bPx", "bPy")} for u, a in X.items()},
           "sentinels_max_all": {u: {k: float(np.max(a[k])) for k in ("bx", "by", "bPx", "bPy")} for u, a in X.items()},
           "trace_drift_max": {u: float(np.max(np.abs(a["trace"] - a["trace"][0]))) for u, a in X.items()},
           "herm_max": {u: float(np.max(a["herm"])) for u, a in X.items()}}
    c3a = float(max(np.max(uQM[o][ik]) for o in EOBS)); res["C3a"] = {"u_QM_max": c3a, "pass": bool(c3a <= 1e-4)}
    # (a) D1-ext: the registered D1 rule (g13ci_analysis: observables p2, Re, Im, p_up, right at the analysis times in the window)
    if win.any():
        gap = {o: (np.abs(R[o][ik] - qm[o][ik]) - uQ[o][ik] - uQM[o][ik])[win] for o in OBS}; mx = max(float(v.max()) for v in gap.values())
        res["D1_ext"] = {"window": [0.0, tc], "max_gap_minus_u": mx, "per_obs": {o: float(v.max()) for o, v in gap.items()},
                         "max_abs_gap": {o: float(np.abs(R[o][ik] - qm[o][ik])[win].max()) for o in OBS},
                         "qcle_fails": bool(mx >= 0.05 and res["C3a"]["pass"])}
    else: res["D1_ext"] = {"window": [0.0, tc], "max_gap_minus_u": None, "qcle_fails": False, "note": "empty window"}
    # (b) categories of the QCLE vs QM (u = u_Q^ext + u_QM; no statistical term)
    c = dict.fromkeys("ABU", 0); named = []; qrows = []
    for o in EOBS:
        for k, t in enumerate(tk):
            e = float(R[o][ik[k]] - qm[o][ik[k]]); u = float(uQ[o][ik[k]] + uQM[o][ik[k]]); cc = cat(e, 0.0, u) if win[k] else None
            if cc: c[cc] += 1
            if cc == "B": named.append(f"{o} t={t:g}: QCLE - QM {e:+.4f} (u {u:.4f})")
            qrows.append({"obs": o, "t": float(t), "qcle_ext": float(R[o][ik[k]]), "u_qcle_ext": float(uQ[o][ik[k]]), "qm": float(qm[o][ik[k]]),
                          "u_qm": float(uQM[o][ik[k]]), "qcle_minus_qm": e, "in_window_ext": bool(win[k]), "cat": cc})
    res["QCLE_vs_QM_categories"] = c; res["QCLE_vs_QM_B_cells"] = named
    # consistency with the A3 reference on [0, 121]
    gv = [G[u] for u in ("QS_gc", "QS_rx", "QS_ry")]; Ra3 = {o: (4 * Sb2[o] - Sb[o]) / 3 for o in OBS}
    uA3 = {o: np.max([np.abs(v[o] - Sb[o]) for v in gv], 0) + np.abs(Ra3[o] - Sb2[o]) for o in OBS}; w3 = ts <= tc_a3 + 1e-9
    res["consistency_with_A3_on_0_121"] = {o: {"max_abs_diff": float(np.max(np.abs(R[o] - Ra3[o])[w3])), "max_u_sum": float(np.max((uQ[o] + uA3[o])[w3])),
                                               "n_exceed": int(np.sum((np.abs(R[o] - Ra3[o]) > uQ[o] + uA3[o])[w3]))} for o in OBS}
    # methods vs the extended reference at the analysis times in (121, t_c^ext] (registered categories; PF-CCT: A4 estimator, X if n_eff < 20)
    PB = rev1.pb_stats([G[f"PB_b{i:02d}"] for i in range(6)], rev1.p_up0(p), tk); mom = rev1.Moments()
    for i in range(10): mom.add(G[f"PF_b{i:02d}"]["obs"])
    PF = {o: (mom.m[:, j], mom.se()[:, j], None) for j, o in enumerate(EOBS)}
    cg = np.concatenate([rev1.orbit_means(G[f"PQ_b{i:02d}"]["dO"]) for i in range(40)], -1); nB = cg.shape[-1]; CCT = {}
    for j, o in enumerate(QOBS):
        sc = cg[:, j].std(-1, ddof=1) / np.sqrt(nB); CCT[o] = (PF[o][0] + cg[:, j].mean(-1), np.sqrt(PF[o][1] ** 2 + sc ** 2), rev1.kish(cg[:, j]))
    ext = (tk > tc_a3 + 1e-9) & win; rows = []; counts = {}
    for name, V in (("PBME", {o: v + (None,) for o, v in PB.items()}), ("PF-PBME", PF), ("PF-CCT", CCT)):
        cc_ = dict.fromkeys("ABUX", 0)
        for o in V:
            for k, t in enumerate(tk):
                m, s, ne = V[o][0][k], V[o][1][k], (None if V[o][2] is None else V[o][2][k]); x = ne is not None and ne < NEFF_MIN
                e = float(m - R[o][ik[k]]); cq = ("X" if x else cat(e, s, uQ[o][ik[k]])) if ext[k] else None
                if cq: cc_[cq] += 1
                rows.append({"method": name, "obs": o, "t": float(t), "value": float(m), "se": float(s), "neff": None if ne is None else float(ne),
                             "qcle_ext": float(R[o][ik[k]]), "u_qcle_ext": float(uQ[o][ik[k]]), "e_qcle_ext": e, "in_extended_part": bool(ext[k]),
                             "cat_qcle_ext": cq, "qm": float(qm[o][ik[k]]), "e_qm": float(m - qm[o][ik[k]])})
        counts[name] = cc_
    res["methods_vs_QCLE_ext_counts_in_extended_part"] = counts; res["extended_part_times"] = tk[ext].tolist()
    # attribution at every saved time: e_QM = (method - QCLE) + (QCLE - QM), PBME (all saves) and dense PF-PBME
    pbm = rev1.pb_stats([G[f"PB_b{i:02d}"] for i in range(6)], rev1.p_up0(p), ts); m, se, n = pool(pfd); tsd = np.asarray(pfd[0]["times"])
    series = []
    for k, t in enumerate(ts):
        r_ = {"t": float(t), "in_window_ext": bool(w_s[k])}; j = np.where(np.abs(tsd - t) < 1e-9)[0]
        for jj, o in enumerate(EOBS):
            r_.update({f"qm_{o}": float(qm[o][k]), f"u_qm_{o}": float(uQM[o][k]), f"qcle_{o}": float(R[o][k]), f"u_qcle_{o}": float(uQ[o][k]),
                       f"pbme_{o}": float(pbm[o][0][k]), f"pbme_se_{o}": float(pbm[o][1][k]),
                       f"pfpbme_{o}": float(m[j[0], jj]) if len(j) else None, f"pfpbme_se_{o}": float(se[j[0], jj]) if len(j) else None})
        series.append(r_)
    res["n_pf_dense"] = int(n); res["pfd_s0_drift_max"] = float(max(float(b["s0_drift"]) for b in pfd))
    return res, qrows, rows, series
