"""G09-P subsystem-QCLE grid reference for the general two-level models (A, B, NL): the G09-O four-field Strang/Fourier
solver with the force and rotation generators built from the model functions."""
import numpy as np
from hgcp.g09g_sector import u_form
from hgcp.g09o_ref import QCLEGrid, NAMES, quantum
from hgcp.g09p_cct import GModel
class QCLEGridGeneral(QCLEGrid):
    def __init__(self, kind, L=8.0, n=128):
        m = GModel(kind); self.p = m.p; self.R = -L + 2 * L * np.arange(n) / n; self.P = self.R.copy(); self.d = 2 * L / n
        self.kR = 2 * np.pi * np.fft.fftfreq(n, self.d); self.kP = self.kR.copy(); Om, G = [], []
        for R in self.R:
            o, g = u_form(m.b(np.array(R)), [m.b1(np.array(R))], [float(m.V1(R))], [m.h0p]); Om.append(o); G.append(g[0])
        self.Om, self.G = np.array(Om), np.array(G); self.gev, self.gW = np.linalg.eigh(self.G)
