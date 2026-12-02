"""Initial sampling of the physical mapping density rho_0 = phi p_{|1><1|} W_0 and linear mapping observables
O = (c0 + c.(s0, S1, S2, S3)) * phi(P_j) with their first three derivatives."""
import numpy as np
Z_OPT = 4 * np.exp(-0.5) - 1
def sample(N, rng, sampler, R0, P0, sR, sP):
    """Initial diabatic state 1.  'signopt': phi|Pi_11|/Z with weights Z sgn(Pi_11) (manuscript, G09-O); 'standard':
    phi with weights 4 n1 - 1.  Returns x0 (n, N) and weights w (no 1/N)."""
    n2 = rng.exponential(0.5, N)
    if sampler == "standard":
        n1 = rng.exponential(0.5, N); w = 4 * n1 - 1
    else:
        p1 = (2 * np.exp(-0.5) - 1) / Z_OPT; low = rng.random(N) < p1; nl = int(low.sum()); acc = np.empty(0); X = np.empty(N)
        while acc.size < nl:
            c = rng.random(2 * nl + 16); acc = np.concatenate([acc, c[rng.random(c.size) < (1 - c) * np.exp(-c / 2)]])
        X[low] = acc[:nl]; X[~low] = 1.0 + rng.gamma(2.0, 2.0, N - nl); n1 = X / 4.0; w = Z_OPT * np.sign(X - 1.0)
    th = rng.uniform(0, 2 * np.pi, N); a = 2 * np.sqrt(n1 * n2)
    R0, P0, sR, sP = (np.atleast_1d(np.asarray(v, float)) for v in (R0, P0, sR, sP)); d = R0.size
    R = R0[:, None] + sR[:, None] * rng.standard_normal((d, N)); P = P0[:, None] + sP[:, None] * rng.standard_normal((d, N))
    return np.concatenate([np.stack([n1 + n2, a * np.cos(th), a * np.sin(th), n1 - n2]), R, P]), w
PHI = {"1": lambda P, k: [np.ones_like(P), 0 * P, 0 * P, 0 * P][k], "P": lambda P, k: [P, np.ones_like(P), 0 * P, 0 * P][k],
       "cosP": lambda P, k: [np.cos(P), -np.sin(P), -np.cos(P), np.sin(P)][k], "sinP": lambda P, k: [np.sin(P), np.cos(P), -np.sin(P), -np.cos(P)][k]}
class Observable:
    def __init__(self, name, c0, c, phi="1", j=0):
        self.name, self.c0, self.c, self.phi, self.j = name, float(c0), np.asarray(c, float), phi, j
    def value(self, x, d):
        return (self.c0 + self.c @ x[0:4]) * PHI[self.phi](x[4 + d + self.j], 0)
    def derivs(self, x, d):
        """(g, H, T) at x (n, B): batch-first arrays (B, n), (B, n, n), (B, n, n, n)."""
        n, B = x.shape; p = 4 + d + self.j; P = x[p]; f = [PHI[self.phi](P, k) for k in range(4)]; psi = self.c0 + self.c @ x[0:4]
        g = np.zeros((B, n)); H = np.zeros((B, n, n)); T = np.zeros((B, n, n, n)); c = self.c[None, :]
        g[:, 0:4] = c * f[0][:, None]; g[:, p] = psi * f[1]
        H[:, 0:4, p] = c * f[1][:, None]; H[:, p, 0:4] = H[:, 0:4, p]; H[:, p, p] = psi * f[2]
        T[:, 0:4, p, p] = c * f[2][:, None]; T[:, p, 0:4, p] = T[:, 0:4, p, p]; T[:, p, p, 0:4] = T[:, 0:4, p, p]; T[:, p, p, p] = psi * f[3]
        return g, H, T
def tully_observables(phi="1"):
    """p1 = n1 - 1/2, p2 = n2 - 1/2 (Hermitian projectors), Re rho12 = S1/2, Im rho12 = -S2/2 (rho12 = tr rho |2><1|), trace = s0 - 1."""
    return [Observable("p1", -0.5, [0.5, 0, 0, 0.5], phi), Observable("p2", -0.5, [0.5, 0, 0, -0.5], phi),
            Observable("re_c12", 0.0, [0, 0.5, 0, 0], phi), Observable("im_c12", 0.0, [0, 0, -0.5, 0], phi), Observable("trace", -1.0, [1, 0, 0, 0], phi)]
