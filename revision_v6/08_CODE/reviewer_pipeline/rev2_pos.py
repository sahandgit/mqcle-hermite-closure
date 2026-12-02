"""REV2 P units (registration 02_ALGORITHMS/REV2_REGISTRATION.md, section 2 P): positivity and nuclear distributions on the 2-D CI.
PQX: the A5 solver run exactly as g13x.run_qx (same grid, StrangSlab, initial_field, one advance(every) per save, observables_slab), with
     read-only diagnostics of the state after every save.  Components of the state: rho_00, rho_01, rho_10, rho_11 (diabats 1, 2).
PQM: the G13 QM solver run exactly as g13ci_qm.run_qm (Grid2D, QM2D, gaussian2d, one step per dt, observables at every save), with
     read-only diagnostics of psi after every save.
Units: hbar = 1; densities are integrated with the grid weights (rectangle rule on the periodic grids, as the solvers' observables)."""
import json, time
from pathlib import Path
import numpy as np
from .g13x import StrangSlab, observables_slab, ck_save, ck_load, _ck_dir, _retire, sha_stream
from .g13ci_qcle import Grid4D, initial_field
from .g13ci_qm import Grid2D, QM2D, gaussian2d
from .g13ci_model import params_from
from .util import atomic_bytes

SNAP_T = (121.0, 242.0, 330.0, 440.0, 550.0, 638.0, 770.0, 880.0)
NEG = ("4d", "xPx", "yPy", "xy", "PxPy", "x", "y", "Px", "Py")
QX_SCALARS = ("trace", "p1", "p2", "re", "im", "up", "right", "x", "y", "y1", "y2", "Ey", "herm", "bx", "by", "bPx", "bPy")
QM_SCALARS = ("norm", "p1", "p2", "re", "im", "up", "right", "x", "y", "y1", "y2", "Ey", "bmass", "out_x", "out_Px", "out_y", "out_Py")


def _neg(f, w): return float(np.sum(np.maximum(-f, 0.0)) * w)


def _rmin(f):
    mx = float(np.max(f)); return float(np.min(f)) / mx if mx > 0 else float("nan")


def qcle_grid(g13cfg, grid):
    b = g13cfg["box"]
    return Grid4D((-b["x"], b["x"]), grid[0], (-b["y"], b["y"]), grid[1], (-b["Px"], b["Px"]), grid[2], (-b["Py"], b["Py"]), grid[3])


# ------------------------------------------------------------------------------------------------------------------- QCLE diagnostics
def qcle_diag(g, rho, want_snap):
    """Read-only diagnostics of the QCLE state rho (4, nx, ny, nPx, nPy).  Returns (scalars, per-save arrays, snapshot arrays)."""
    nx, ny, nPx, nPy = g.shape; ch = max(1, (1 << 21) // int(np.prod(g.shape[1:]))); dx, dy, dPx, dPy = g.dx, g.dy, g.dPx, g.dPy
    sc, ar, sn = {}, {}, {}
    for a, c in ((1, 0), (2, 3)):
        Wx = np.zeros((nx, nPx)); Wy = np.zeros((ny, nPy)); rxy = np.zeros((nx, ny)); nP = np.zeros((nPx, nPy)); n4 = 0.0; im = 0.0; lo = np.inf; hi = -np.inf
        for i0 in range(0, nx, ch):
            i1 = min(i0 + ch, nx); blk = rho[c, i0:i1]; D = blk.real
            n4 += float(np.sum(np.maximum(-D, 0.0))); im = max(im, float(np.max(np.abs(blk.imag)))); lo = min(lo, float(D.min())); hi = max(hi, float(D.max()))
            Wx[i0:i1] = D.sum(axis=(1, 3)) * (dy * dPy); Wy += D.sum(axis=(0, 2)) * (dx * dPx)
            rxy[i0:i1] = D.sum(axis=(2, 3)) * (dPx * dPy); nP += D.sum(axis=(0, 1)) * (dx * dy)
        rx = rxy.sum(1) * dy; ry = rxy.sum(0) * dx; nPx_ = nP.sum(1) * dPy; nPy_ = nP.sum(0) * dPx; dV = dx * dy * dPx * dPy
        vals = {"4d": (n4 * dV, lo / hi if hi > 0 else float("nan")), "xPx": (_neg(Wx, dx * dPx), _rmin(Wx)), "yPy": (_neg(Wy, dy * dPy), _rmin(Wy)),
                "xy": (_neg(rxy, dx * dy), _rmin(rxy)), "PxPy": (_neg(nP, dPx * dPy), _rmin(nP)), "x": (_neg(rx, dx), _rmin(rx)), "y": (_neg(ry, dy), _rmin(ry)),
                "Px": (_neg(nPx_, dPx), _rmin(nPx_)), "Py": (_neg(nPy_, dPy), _rmin(nPy_))}
        for k, (nv, mn) in vals.items(): sc[f"N{a}_{k}"] = nv; sc[f"rmin{a}_{k}"] = mn
        sc[f"imax{a}"] = im; sc[f"pop{a}_Px"] = float(nPx_.sum() * dPx); sc[f"pop{a}_x"] = float(rx.sum() * dx)
        ar[f"rho{a}_x"] = rx; ar[f"n{a}_Px"] = nPx_
        if want_snap: sn[f"W{a}_xPx"] = Wx; sn[f"rho{a}_xy"] = rxy; sn[f"n{a}_PxPy"] = nP
    if want_snap:
        W12 = np.zeros((nx, nPx), complex)
        for i0 in range(0, nx, ch):
            i1 = min(i0 + ch, nx); W12[i0:i1] = rho[1, i0:i1].sum(axis=(1, 3)) * (dy * dPy)
        sn["W12_xPx"] = W12
    return sc, ar, sn


def _append(rec, d, t=None):
    for k, v in d.items(): rec.setdefault(k, []).append(float(v))
    if t is not None: rec.setdefault("t", []).append(float(t))


def _aux_save(out, uid, step, aux):
    """Per-save and snapshot arrays of a PQX unit at a checkpoint: npz written atomically; returns its name and sha256."""
    import io
    d = _ck_dir(out); f = d / f"{uid}.aux.s{int(step):05d}.npz"; buf = io.BytesIO(); np.savez(buf, **aux); atomic_bytes(f, buf.getvalue())
    return {"file": f.name, "sha256": sha_stream(f)}


def run_pqx(g13cfg, u, out, key, workers, chunk_bytes, ck_minutes, ref=None, log=print):
    """u: {"uid", "grid", "dt", "t_end"}.  ref: the A5 unit arrays (17 scalars at the 101 saves) or None (VM test).
    Returns (arrays, meta).  The propagation is g13x.run_qx's: same grid, propagator, initial field and one advance(every) per save."""
    p = params_from(g13cfg["model"]); T = float(g13cfg["T"]); n_out = int(g13cfg["n_out"]); g = qcle_grid(g13cfg, u["grid"])
    n = int(round(T / u["dt"]))
    if abs(n * u["dt"] - T) > 1e-9 * T or n % n_out: raise ValueError(f"T/dt = {T / u['dt']} must be an integer multiple of n_out = {n_out}")
    every = n // n_out; dts = every * (T / n); s_end = int(round(float(u["t_end"]) / dts))
    if abs(s_end * dts - float(u["t_end"])) > 1e-9 or not 0 < s_end <= n_out: raise ValueError("t_end must be a save time in (0, T]")
    snap_s = sorted({int(round(t / dts)) for t in SNAP_T if t <= float(u["t_end"]) + 1e-9})
    prop = StrangSlab(p, g, u["dt"], workers, chunk_bytes); shape = (4,) + g.shape; rk = key + f"|PQX|{u['uid']}"
    def check(s, o):
        if ref is None: return None
        return float(max(abs(float(o[k]) - float(ref[k][s])) for k in QX_SCALARS))
    got = ck_load(out, u["uid"], rk, shape, np.complex128); aux = None
    if got:
        s0, rec, state = got; info = rec.pop("_aux", None); f = _ck_dir(out) / str((info or {}).get("file"))
        if info and f.exists() and sha_stream(f) == info.get("sha256"):
            with np.load(f) as z: aux = {k: z[k] for k in z.files}
            log(f"    resume {u['uid']} at save {s0}/{s_end}")
        else: log(f"    {u['uid']}: checkpoint arrays missing or failing their hash: restart from t = 0"); got = None
    if not got:
        s0, rec, state = 0, {}, initial_field(g, p); o = observables_slab(p, g, state); sc, ar, sn = qcle_diag(g, state, False)
        _append(rec, dict(o, **sc, repro_maxdiff=check(0, o) if ref is not None else float("nan")), 0.0)
        aux = {k: v[None] for k, v in ar.items()}
    last = time.time(); t_steps = 0.0; t_diag = 0.0; ck_s = 60.0 * float(ck_minutes)
    for s in range(s0, s_end):
        t1 = time.time(); prop.advance(state, every); t_steps += time.time() - t1; t = (s + 1) * dts
        t2 = time.time(); o = observables_slab(p, g, state); sc, ar, sn = qcle_diag(g, state, (s + 1) in snap_s); t_diag += time.time() - t2
        d = check(s + 1, o); _append(rec, dict(o, **sc, repro_maxdiff=d if d is not None else float("nan")), t)
        for k, v in ar.items(): aux[k] = np.concatenate([aux[k], v[None]])
        for k, v in sn.items(): aux[f"snap_{int(round(t))}_{k}"] = v
        log(f"    {u['uid']} t = {t:g}: steps {t_steps:.0f} s, diagnostics {t_diag:.0f} s"
            + (f", reproduction max |diff| {d:.2e}" if d is not None else "") + f", N2_Px {sc['N2_Px']:.3e}, N2_4d {sc['N2_4d']:.3e}")
        if s + 1 < s_end and time.time() - last >= ck_s:
            info = _aux_save(out, u["uid"], s + 1, aux); old = None
            j = _ck_dir(out) / f"{u['uid']}.ckpt.json"
            if j.exists():
                try: old = json.loads(j.read_text())["rec"].get("_aux", {}).get("file")
                except Exception: old = None
            ck_save(out, u["uid"], state, s + 1, dict(rec, _aux=info), rk); last = time.time()
            if old and old != info["file"] and (_ck_dir(out) / old).exists(): _retire(_ck_dir(out) / old)
    arrays = {k: np.asarray(v, float) for k, v in rec.items()}; arrays.update(aux)
    arrays.update({"grid_x": g.x, "grid_y": g.y, "grid_Px": g.Px, "grid_Py": g.Py, "snap_t": np.array([s * dts for s in snap_s], float)})
    npts = int(np.prod(g.shape)); rd = [v for v in rec["repro_maxdiff"] if np.isfinite(v)]
    meta = {"resumed_from_save": s0, "n_points": npts, "steps": int(every * s_end), "dt": float(u["dt"]), "t_end": float(u["t_end"]), "saves": s_end,
            "chunk_bytes": int(chunk_bytes), "s_per_pt_step_this_process": t_steps / max(1, npts * every * (s_end - s0)), "diag_s": t_diag,
            "reproduction_max_abs_diff": (max(rd) if rd else None), "reproduction_reference": None if ref is None else u.get("ref")}
    return arrays, meta


def finish_aux(out, uid):
    """After the unit is saved: retire the checkpoint array files of this unit (renamed where deletion is not permitted)."""
    for f in _ck_dir(out).glob(f"{uid}.aux.s*.npz"): _retire(f)


# ------------------------------------------------------------------------------------------------------------------- QM diagnostics
def wigner_reduced(ps, d, d_other, axis):
    """Discrete Wigner function W(q_i, p_m) of the reduced density rho(q, q') = sum_other ps(q, .) ps*(q', .) d_other (axis 0: q = x,
    axis 1: q = y): W(q_i, p) = (d/pi) sum_k rho(q_{i+k}, q_{i-k}) exp(-2 i p k d), zero outside the box; p_m = pi m / (N d) in fftfreq
    order.  sum_m W(q_i, p_m) dp = rho(q_i, q_i) with dp = pi / (N d)."""
    A = ps if axis == 0 else ps.T; N = A.shape[0]
    R = (A @ A.conj().T) * d_other
    k = np.rint(np.fft.fftfreq(N) * N).astype(int); i = np.arange(N)[:, None]; ip, im = i + k[None, :], i - k[None, :]
    ok = (ip >= 0) & (ip < N) & (im >= 0) & (im < N)
    C = np.where(ok, R[np.clip(ip, 0, N - 1), np.clip(im, 0, N - 1)], 0.0)
    return np.fft.fft(C, axis=1).real * (d / np.pi), np.pi * np.fft.fftfreq(N, d), np.pi / (N * d)


def qm_diag(g, psi, qx, qP, want_snap):
    """Read-only diagnostics of psi (2, nx, ny).  qx, qP: {grid name: x nodes}, {grid name: Px nodes} of the QCLE grids."""
    sc, ar, sn = {}, {}, {}; dx, dy, nx = g.dx, g.dy, g.nx
    for a in (1, 2):
        ps = psi[a - 1]; dens = np.abs(ps) ** 2; F = np.fft.fft2(ps); nP = np.abs(F) ** 2 * (dx * dy) ** 2 / (2 * np.pi) ** 2
        sc[f"min{a}_xy"] = float(dens.min()); sc[f"min{a}_PxPy"] = float(nP.min())
        Wx, px, dpx = wigner_reduced(ps, dx, dy, 0); Wy, py, dpy = wigner_reduced(ps, dy, dx, 1)
        sc[f"N{a}_xPx"] = _neg(Wx, dx * dpx); sc[f"rmin{a}_xPx"] = _rmin(Wx); sc[f"N{a}_yPy"] = _neg(Wy, dy * dpy); sc[f"rmin{a}_yPy"] = _rmin(Wy)
        sc[f"pop{a}_Wx"] = float(Wx.sum() * dx * dpx); sc[f"pop{a}_Wy"] = float(Wy.sum() * dy * dpy)
        for name, Pn in qP.items():
            Psi = (np.exp(-1j * np.outer(Pn, g.x)) * dx) @ ps; ar[f"n{a}_Px_at_qcle{name}"] = np.sum(np.abs(Psi) ** 2, axis=1) * dy / (2 * np.pi)
        c = np.fft.fft(ps, axis=0) / nx
        if nx % 2 == 0: c[nx // 2] = 0.0                                                  # Nyquist mode dropped (as right_spectral)
        for name, xn in qx.items():
            ar[f"rho{a}_x_at_qcle{name}"] = np.sum(np.abs(np.exp(1j * np.outer(np.asarray(xn) - g.x[0], g.kx)) @ c) ** 2, axis=1) * dy
        if want_snap:
            sn[f"W{a}_xPx"] = np.fft.fftshift(Wx, axes=1); sn[f"rho{a}_xy"] = dens; sn[f"n{a}_PxPy"] = np.fft.fftshift(nP)
    if want_snap: sn["axis_px_wigner"] = np.fft.fftshift(px); sn["axis_Px"] = np.fft.fftshift(g.kx); sn["axis_Py"] = np.fft.fftshift(g.ky)
    return sc, ar, sn


def run_pqm(g13cfg, u, qx, qP, ref=None, snapshots=True, log=print):
    """u: {"uid", "variant"}; the G13 QM unit of that variant re-run exactly as g13ci.run_unit / g13ci_qm.run_qm, with diagnostics."""
    from .g13ci import _boxes
    p = params_from(g13cfg["model"]); T = float(g13cfg["T"]); n_out = int(g13cfg["n_out"]); w = int(g13cfg["resources"]["fft_workers"])
    v = dict(g13cfg["qm"]["variants"][u["variant"]]); bx, by = v.get("box_x", g13cfg["qm"]["box_x"]), v.get("box_y", g13cfg["qm"]["box_y"])
    if "nx" in u: v.update(nx=u["nx"], ny=u["ny"])                                         # VM test configuration only
    B = _boxes(g13cfg); boxes = (B[0], B[2][1], B[1][1], B[3][1]); dt = float(v["dt"]); n = int(round(T / dt))
    if abs(n * dt - T) > 1e-9 * T or n % n_out: raise ValueError(f"T/dt = {T / dt} must be an integer multiple of n_out = {n_out}")
    g = Grid2D((-bx, bx), v["nx"], (-by, by), v["ny"]); q = QM2D(p, g, dt, w); psi = gaussian2d(g, p); every = n // n_out
    rec, aux = {}, {}; snaps = {int(round(t / (every * dt))) for t in SNAP_T}; t_diag = [0.0]
    def record(s, psi):
        o = q.observables(psi, boxes); t1 = time.time(); sc, ar, sn = qm_diag(g, psi, qx, qP, snapshots and s in snaps); t_diag[0] += time.time() - t1
        d = None if ref is None else float(max(abs(float(o[k]) - float(ref[k][s])) for k in QM_SCALARS))
        _append(rec, dict(o, **sc, repro_maxdiff=d if d is not None else float("nan")), s * every * dt)
        for k, val in ar.items(): aux.setdefault(k, []).append(val)
        for k, val in sn.items():
            if k.startswith("axis_"): aux[k] = val
            else: aux[f"snap_{int(round(s * every * dt))}_{k}"] = val
    record(0, psi)
    for s in range(1, n + 1):
        psi = q.step(psi)
        if s % every == 0: record(s // every, psi)
    arrays = {k: np.asarray(v_, float) for k, v_ in rec.items()}
    for k, val in aux.items(): arrays[k] = np.asarray(val) if not isinstance(val, list) else np.stack(val)
    arrays.update({"grid_x": g.x, "grid_y": g.y})
    rd = [x for x in rec["repro_maxdiff"] if np.isfinite(x)]
    return arrays, {"nx": int(v["nx"]), "ny": int(v["ny"]), "dt": dt, "box": [float(bx), float(by)], "saves": n_out, "diag_s": t_diag[0],
                    "reproduction_max_abs_diff": (max(rd) if rd else None), "reproduction_reference": None if ref is None else f"QM_{u['variant']}"}
