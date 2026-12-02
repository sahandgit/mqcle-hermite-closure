r"""G09-O references for the linear vibronic model: full quantum dynamics (harmonic-oscillator basis, exact
eigendecomposition; equals the QCLE for this model) and an independent four-field QCLE grid solver (Strang, Fourier in
R and P, generator from the verified u_form)."""
from __future__ import annotations

import math

import numpy as np

from hgcp.g09g_sector import u_form
from hgcp.g09o_cct import LVC

NAMES = ["Sz*1", "Sx*1", "Sy*1", "psi0*1", "Sz*R", "psi0*R", "Sz*cosP", "Sz*sinP", "psi0*cosP", "psi0*sinP", "psi4*P2"]


def quantum(times, Nb=100, p=LVC):
    a = np.diag(np.sqrt(np.arange(1, Nb)), 1)
    R = (a + a.T) / np.sqrt(2)
    P = 1j * (a.T - a) / np.sqrt(2)
    I, I2 = np.eye(Nb), np.eye(2)
    sx, sy, sz = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])
    H = (np.kron(np.diag(np.arange(Nb) + 0.5) * p["w"] + p["c1"] * R, I2) + np.kron(p["g"] * R + p["eps"] * I, sz)
         + p["Delta"] * np.kron(I, sx))
    al = (p["R0"] + 1j * p["P0"]) / np.sqrt(2)
    n = np.arange(Nb)
    coh = np.exp(-abs(al) ** 2 / 2 + n * np.log(al + 0j) - 0.5 * np.array([math.lgamma(k + 1) for k in n]))
    psi0 = np.kron(coh, [1.0, 0.0])
    E, U = np.linalg.eigh(H)
    c0 = U.conj().T @ psi0
    pv, PV = np.linalg.eigh(P)
    cosP, sinP = (PV * np.cos(pv)) @ PV.conj().T, (PV * np.sin(pv)) @ PV.conj().T
    ops = {"Sz*1": np.kron(I, sz), "Sx*1": np.kron(I, sx), "Sy*1": np.kron(I, sy), "psi0*1": np.eye(2 * Nb),
           "Sz*R": np.kron(R, sz), "psi0*R": np.kron(R, I2), "Sz*cosP": np.kron(cosP, sz), "Sz*sinP": np.kron(sinP, sz),
           "psi0*cosP": np.kron(cosP, I2), "psi0*sinP": np.kron(sinP, I2)}
    out = {k: np.empty(len(times)) for k in NAMES}
    for i, t in enumerate(times):
        psi = U @ (np.exp(-1j * E * t) * c0)
        for k, O in ops.items():
            out[k][i] = np.real(psi.conj() @ (O @ psi))
        out["psi4*P2"][i] = 0.0                       # grade-4 readout: exact density has grades <= 2 (closure)
    return out


class QCLEGrid:
    def __init__(self, L=8.0, n=128, p=LVC):
        self.p = p
        self.R = -L + 2 * L * np.arange(n) / n
        self.P = self.R.copy()
        self.d = 2 * L / n
        self.kR = 2 * np.pi * np.fft.fftfreq(n, self.d)
        self.kP = self.kR.copy()
        self.Om, self.G = [], []
        for R in self.R:
            Om, G = u_form(np.array([p["Delta"], 0.0, p["g"] * R + p["eps"]]), [np.array([0.0, 0.0, p["g"]])],
                           [p["w"] ** 2 * p["M"] * R], [p["c1"]])
            self.Om.append(Om)
            self.G.append(G[0])
        self.Om, self.G = np.array(self.Om), np.array(self.G)
        self.gev, self.gW = np.linalg.eigh(self.G)

    def initial(self):
        q = self.p
        W = np.exp(-(self.R[:, None] - q["R0"]) ** 2 - (self.P[None, :] - q["P0"]) ** 2) / np.pi
        return np.stack([W, 0 * W, 0 * W, W])

    def run(self, times, dt):
        q = self.p
        from scipy.linalg import expm
        rot = np.array([expm(0.5 * dt * Om) for Om in self.Om])               # (nR, 4, 4)
        ph = np.exp(-1j * self.kR[:, None] * self.P[None, :] / q["M"] * 0.5 * dt)
        fph = np.exp(1j * dt * self.kP[None, :, None] * self.gev[:, None, :])   # (nR, nP, 4)
        u = self.initial()
        out = {k: [] for k in NAMES}
        steps = [int(round(t / dt)) for t in times]
        n = 0
        for target in steps:
            while n < target:
                u = np.real(np.fft.ifft(np.fft.fft(u, axis=1) * ph[None], axis=1))
                u = np.einsum("rij,jrp->irp", rot, u)
                uh = np.fft.fft(u, axis=2)
                c = np.einsum("rji,jrp->irp", self.gW, uh)
                uh = np.einsum("rij,jrp->irp", self.gW, c * fph.transpose(2, 0, 1))
                u = np.real(np.fft.ifft(uh, axis=2))
                u = np.einsum("rij,jrp->irp", rot, u)
                u = np.real(np.fft.ifft(np.fft.fft(u, axis=1) * ph[None], axis=1))
                n += 1
            dA = self.d ** 2
            Rg, Pg = self.R[:, None], self.P[None, :]
            vals = {"Sz*1": u[3].sum(), "Sx*1": u[1].sum(), "Sy*1": u[2].sum(), "psi0*1": u[0].sum(),
                    "Sz*R": (Rg * u[3]).sum(), "psi0*R": (Rg * u[0]).sum(), "Sz*cosP": (np.cos(Pg) * u[3]).sum(),
                    "Sz*sinP": (np.sin(Pg) * u[3]).sum(), "psi0*cosP": (np.cos(Pg) * u[0]).sum(),
                    "psi0*sinP": (np.sin(Pg) * u[0]).sum(), "psi4*P2": 0.0}
            for k in NAMES:
                out[k].append(float(vals[k]) * dA)
        return {k: np.array(v) for k, v in out.items()}
