"""G12-A sensitivity of the registered bootstrap (P30, t=2000, Im rho12, N=2400): Monte-Carlo error of the percentile
bounds of D = e_P - e_C (registered: 10,000 resamples, seed 17+k).  Same estimator and inputs; only the resample count
and seed vary.  Also the normal approximation D ~ N(D_hat, 4 sem^2 + se^2) (valid while ref > QCLE > CCT)."""
import json, numpy as np
from .g12a_analysis import d_arrays, boot_point, provenance, step_error
from .util import TullyReference
from .tully import NAMES
def run(units="13_PIPELINE_RESULTS/g12a/units", raw="../results/raw"):
    w, O, dO = d_arrays(units, 20); k = NAMES.index("im_c12"); wd = w * dO[k]; N = wd.size; ref = TullyReference(raw, 30); r, s = ref.pbme("im_c12", 2000.0)
    Q = ref.qcle("im_c12", 2000.0); uQ = provenance(raw)["P30|2000"]["im_c12"]["u_Q"]; dt = step_error("13_PIPELINE_RESULTS/tully_pilot/units", 30, 2000.0)[k]
    def ucb(nb, seed, lev):
        g = np.random.default_rng(seed); ds = np.empty(nb)
        for c in range(0, nb, 500):
            idx = g.integers(0, N, (min(500, nb - c), N)); ds[c:c + idx.shape[0]] = wd[idx].mean(1)
        b = boot_point(g, r, s, Q, uQ, ds, dt); return [float(np.quantile(b["D"], 1 - (1 - l) / 2)) for l in lev]
    seeds = [ucb(10000, 1000 + i, (0.95, 0.975)) for i in range(20)]; big = ucb(200000, 7, (0.95, 0.975))
    md, se = wd.mean(), wd.std(ddof=1) / np.sqrt(N); Dh = abs(r - Q) - abs(r + md - Q); sd = float(np.sqrt(4 * s * s + se * se))
    out = {"registered_seed_ucb975": None, "seeds_ucb95": [x[0] for x in seeds], "seeds_ucb975": [x[1] for x in seeds],
           "frac_ucb975_negative": float(np.mean([x[1] < 0 for x in seeds])), "frac_ucb95_negative": float(np.mean([x[0] < 0 for x in seeds])),
           "B200k_ucb95": big[0], "B200k_ucb975": big[1], "normal_D_hat": float(Dh), "normal_sd": sd,
           "normal_ucb95": float(Dh + 1.959964 * sd), "normal_ucb975": float(Dh + 2.241403 * sd), "sem_ref": s, "se_dO": float(se)}
    return out
if __name__ == "__main__":
    o = run(); r = json.load(open("13_PIPELINE_RESULTS/g12a/results.json")); o["registered_seed_ucb975"] = r["D"]["2400"]["im_c12"]["D_ci975"][1]
    json.dump(o, open("13_PIPELINE_RESULTS/g12a/D_bootstrap_sensitivity.json", "w"), indent=1)
    print({k: (np.round(v, 6).tolist() if isinstance(v, list) else round(v, 6) if isinstance(v, float) else v) for k, v in o.items() if not k.startswith("seeds")})
    print("ucb975 over seeds: min %.2e max %.2e" % (min(o["seeds_ucb975"]), max(o["seeds_ucb975"])), "ucb95 over seeds: min %.2e max %.2e" % (min(o["seeds_ucb95"]), max(o["seeds_ucb95"])))
