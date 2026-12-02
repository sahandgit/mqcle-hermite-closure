"""PBME characteristics in reduced mapping variables x = (s0, S1, S2, S3, R_1..R_d, P_1..P_d) and their first, second
and third derivative tensors (the G09-P variational equations, incl. D^3 f).  Df[m,i] = df_m/dx_i (batch last)."""
import numpy as np
LEVI = np.zeros((3, 3, 3)); LEVI[0, 1, 2] = LEVI[1, 2, 0] = LEVI[2, 0, 1] = 1; LEVI[0, 2, 1] = LEVI[2, 1, 0] = LEVI[1, 0, 2] = -1
def rhs(model, x):
    d = model.d; S, R, P = x[1:4], x[4:4 + d], x[4 + d:]; D = model.derivs(R); f = np.zeros_like(x)
    f[1:4] = 2 * np.cross(D["b"][0], S, axis=0); f[4:4 + d] = P / model.M[:, None]
    f[4 + d:] = -D["V"][0] - D["h0"][0] * (x[0] - 1) - np.einsum("aj...,a...->j...", D["b"][1], S)
    return f
def derivatives(model, x):
    d = model.d; n = 4 + 2 * d; B = x.shape[1]; s0, S = x[0], x[1:4]; D = model.derivs(x[4:4 + d])
    b, V, h = D["b"], D["V"], D["h0"]; iS, iR, iP = slice(1, 4), slice(4, 4 + d), slice(4 + d, n)
    Df = np.zeros((n, n, B)); D2 = np.zeros((n, n, n, B)); D3 = np.zeros((n, n, n, n, B))
    Df[iS, iS] = 2 * np.einsum("mqa,q...->ma...", LEVI, b[0])
    Df[iS, iR] = 2 * np.einsum("mqr,ql...,r...->ml...", LEVI, b[1], S)
    for j in range(d): Df[4 + j, 4 + d + j] = 1.0 / model.M[j]     # == (eye(d)/M[:,None])[:,:,None]; np.eye leaks ~2.7 KB/call in numpy 2.4.0 (S20261116-05 D10)
    Df[iP, 0] = -h[0]; Df[iP, iS] = -np.moveaxis(b[1], 0, 1)
    Df[iP, iR] = -V[1] - h[1] * (s0 - 1) - np.einsum("ajk...,a...->jk...", b[2], S)
    A = 2 * np.einsum("mqa,ql...->mal...", LEVI, b[1]); D2[iS, iS, iR] = A; D2[iS, iR, iS] = np.swapaxes(A, 1, 2)
    D2[iS, iR, iR] = 2 * np.einsum("mqr,qlk...,r...->mlk...", LEVI, b[2], S)
    D2[iP, 0, iR] = -h[1]; D2[iP, iR, 0] = -h[1]
    Bm = -np.moveaxis(b[2], 0, 1); D2[iP, iS, iR] = Bm; D2[iP, iR, iS] = np.swapaxes(Bm, 1, 2)
    D2[iP, iR, iR] = -V[2] - h[2] * (s0 - 1) - np.einsum("ajkl...,a...->jkl...", b[3], S)
    E = 2 * np.einsum("mqa,qlk...->malk...", LEVI, b[2])
    D3[iS, iS, iR, iR] = E; D3[iS, iR, iS, iR] = E.transpose(0, 2, 1, 3, 4); D3[iS, iR, iR, iS] = E.transpose(0, 2, 3, 1, 4)
    D3[iS, iR, iR, iR] = 2 * np.einsum("mqr,qlkp...,r...->mlkp...", LEVI, b[3], S)
    D3[iP, 0, iR, iR] = -h[2]; D3[iP, iR, 0, iR] = -h[2]; D3[iP, iR, iR, 0] = -h[2]
    F = -np.moveaxis(b[3], 0, 1); D3[iP, iS, iR, iR] = F; D3[iP, iR, iS, iR] = F.transpose(0, 2, 1, 3, 4); D3[iP, iR, iR, iS] = F.transpose(0, 2, 3, 1, 4)
    D3[iP, iR, iR, iR] = -V[3] - h[3] * (s0 - 1) - np.einsum("ajklp...,a...->jklp...", b[4], S)
    return Df, D2, D3
def forward(model, x0, grid):
    """RK4 on `grid` (two half steps per interval); returns states at grid points X (K+1, n, B) and midpoints Xm (K, n, B)."""
    def step(x, h):
        k1 = rhs(model, x); k2 = rhs(model, x + h / 2 * k1); k3 = rhs(model, x + h / 2 * k2); k4 = rhs(model, x + h * k3)
        return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    X = np.empty((len(grid),) + x0.shape); Xm = np.empty((len(grid) - 1,) + x0.shape); X[0] = x0
    for k in range(len(grid) - 1):
        h = grid[k + 1] - grid[k]; Xm[k] = step(X[k], h / 2); X[k + 1] = step(Xm[k], h / 2)
    return X, Xm
