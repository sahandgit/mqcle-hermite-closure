"""CCT estimator on one batch of matched initial samples: PBME value O(Phi_t x0) and the first-order excess-coupling
correction  Delta O = int_0^t kappa_t(s; x0) ds  (adjoint sensitivities; no grid solver, no density reconstruction)."""
import numpy as np
from .trajectories import forward
from .sensitivities import backward
def simpson(f, h):
    """Composite Simpson on a uniform grid along axis 0 (3/8 rule for the last three intervals when the count is odd)."""
    m = f.shape[0] - 1
    if m == 0: return 0 * f[0]
    if m == 1: return h / 2 * (f[0] + f[1])
    if m % 2 == 0: return h / 3 * (f[0] + f[-1] + 4 * f[1:-1:2].sum(0) + 2 * f[2:-1:2].sum(0))
    return simpson(f[:m - 2], h) + 3 * h / 8 * (f[m - 3] + 3 * f[m - 2] + 3 * f[m - 1] + f[m])
def uniform_grid(t_outs, h):
    tm = max(t_outs); ks = [round(t / h) for t in t_outs]
    if any(abs(k * h - t) > 1e-9 * max(1, t) for k, t in zip(ks, t_outs)): raise ValueError("output times must be multiples of h")
    return np.arange(int(round(tm / h)) + 1) * h, ks
def run_batch(model, obs, x0, t_outs, h, nodes=None):
    """Returns {t: (O_pbme (K,B), dO (K,B))}.  nodes: optional (s_nodes, w_nodes) for validation against G09-P GL panels."""
    if nodes is None: grid, ks = uniform_grid(t_outs, h)
    else:
        grid = np.unique(np.round(np.concatenate([np.arange(0, max(t_outs), h), nodes[0], t_outs, [0.0]]), 13)); grid = grid[grid <= max(t_outs) + 1e-13]
        ks = [int(np.argmin(abs(grid - t))) for t in t_outs]
    X, Xm = forward(model, x0, grid); d = model.d; out = {}
    for t, k in zip(t_outs, ks):
        O = np.stack([o.value(X[k], d) for o in obs]); D = [o.derivs(X[k], d) for o in obs]
        y = tuple(np.stack([Di[q] for Di in D]) for q in range(3)); kap = backward(model, X, Xm, grid, k, y)
        if nodes is None: dO = simpson(kap, h)
        else:
            sel = [(int(np.argmin(abs(grid - s))), w) for s, w in zip(*nodes) if s < t - 1e-12]
            dO = sum(w * kap[i] for i, w in sel) if sel else 0 * O
        out[t] = (O, dO)
    return out
