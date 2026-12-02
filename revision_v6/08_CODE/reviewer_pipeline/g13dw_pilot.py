"""G13-DW pilot (registration section D with Amendments A1-A2; development, disclosed, not evidence).
  python -B -m reviewer_pipeline.g13dw_pilot OUT.json [--sets i,j,...]   (each set: QM to T_max, QCLE coarse to t* + window)"""
import itertools, json, sys, time
import numpy as np
from .g13dw_model import Params
from . import g13dw_drivers as D
SETS = list(itertools.product((0.8, 1.0, 1.2), (0.25, 0.5), (0.1, 0.25, 0.5)))      # (beta, tau, delta), registration D order
W, TMAX, SAVE, WIN = 0.02, 12600.0, 30.0, 10


def running_mean(x, win=WIN):
    x = np.asarray(x, float); h = win // 2; out = np.full(x.size, np.nan)
    for i in range(h, x.size - h): out[i] = x[i - h:i + h].mean()
    return out


def t_star(t, m):
    for i in range(1, len(m) - 1):
        if np.isfinite(m[i - 1]) and np.isfinite(m[i + 1]) and m[i] >= 0.5 and m[i] >= m[i - 1] and m[i] >= m[i + 1]: return i
    return None


def one(beta, tau, delta):
    p = Params("DW", w=W, beta=beta, tau=tau, delta=delta); L = 2.5 * p.a; t0 = time.time()
    q = D.run_qm(p, (-L, L), 256, 0.5, TMAX, int(TMAX / SAVE)); mq = running_mean(q["p2"]); i = t_star(q["t"], mq)
    rec = {"beta": beta, "tau": tau, "delta": delta, "params": p.as_dict(), "qm_seconds": round(time.time() - t0, 1), "qm_max_p2": float(np.max(q["p2"])),
           "qm_max_running_mean": float(np.nanmax(mq)), "qm_right_max": float(np.max(q["right"]))}
    if i is None: rec.update(S1=False); return rec
    ts = float(q["t"][i]); Tq = ts + SAVE * (WIN // 2 + 1); Tq = SAVE * np.ceil(Tq / SAVE); t1 = time.time()
    s = D.run_qs(p, (-L, L), 256, (-40.0, 40.0), 256, 0.5, Tq, int(round(Tq / SAVE))); ms = running_mean(s["p2"])
    j = int(np.argmin(np.abs(s["t"] - ts))); gap = float(mq[i] - ms[j])
    rec.update(S1=True, t_star=ts, m_qm=float(mq[i]), m_qcle=float(ms[j]), gap=gap, S2=gap >= 0.3, qcle_seconds=round(time.time() - t1, 1),
               right_qm=float(q["right"][i]), right_qcle=float(s["right"][j]), qcle_bmass_P_max=float(np.max(s["bmass_P"])), qcle_trace_drift=float(np.ptp(s["trace"])))
    return rec


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv); out = a[0]; idx = range(len(SETS))
    if "--sets" in a: idx = [int(x) for x in a[a.index("--sets") + 1].split(",")]
    res = []
    for k in idx:
        r = one(*SETS[k]); r["set"] = k; res.append(r); print(json.dumps({x: r.get(x) for x in ("set", "beta", "tau", "delta", "S1", "t_star", "m_qm", "m_qcle", "gap", "S2")}), flush=True)
        with open(out, "w") as f: json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__": sys.exit(main())
