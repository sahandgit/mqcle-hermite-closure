#!/usr/bin/env python3
"""G09-P figures from the registered tables run.  Usage: g09p_figs.py RUN_DIR TABLES_RUN D3PROBE_RUN"""
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
NM = ['Sz*1', 'Sx*1', 'Sy*1', 'psi0*1', 'Sz*R', 'psi0*R', 'Sz*cosP', 'Sz*sinP', 'psi0*cosP', 'psi0*sinP', 'psi4*P2']; PH = [0, 1, 2, 4, 5, 6, 7, 8, 9]
LAB = {'Sz*1': r'$\sigma_z$', 'Sx*1': r'$\sigma_x$', 'Sz*R': r'$\sigma_z R$', 'Sz*cosP': r'$\sigma_z\cos P$', 'psi0*cosP': r'$\psi_I\cos P$', 'psi4*P2': r'$\psi_4P^2$ (probe)'}
T8 = [0.003125, 0.0125, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]; T4 = [0.003125, 0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2, 0.4]
CA, CB = "#0072B2", "#D55E00"
def series(ax, t, E, U, color, ls, mk, label):
    E, U = np.abs(np.array(E)), np.array(U); ok = E >= 10 * U
    ax.plot(t, np.maximum(E, 1e-18), ls=ls, color=color, lw=1.5, label=label)
    ax.scatter(np.array(t)[ok], E[ok], marker=mk, color=color, s=22, zorder=3)
    ax.scatter(np.array(t)[~ok], np.maximum(E[~ok], 1e-18), marker=mk, facecolors="none", edgecolors=color, s=22, zorder=3)
def main():
    rd, tab = Path(sys.argv[1]), json.loads(next(Path(sys.argv[2]).glob("g09p_tables.json")).read_text())
    d3 = json.loads(next(Path(sys.argv[3]).glob("g09p_d3probe.json")).read_text()); E, U = tab["E_table"], tab["U_table"]
    fig, axs = plt.subplots(2, 2, figsize=(9, 7), sharex=True)
    for ax, k in zip(axs.flat, ("Sz*cosP", "psi0*cosP", "Sz*R", "Sx*1")):
        i = NM.index(k)
        for m, c, mk in (("A", CA, "o"), ("B", CB, "s")):
            for meth, ls in (("PBME", "--"), ("CCT", "-")):
                series(ax, T8, [E[f"{m}|{meth}|{t}"][i] for t in T8], [U[f"{m}|{meth}|{t}"][i] for t in T8], c, ls, mk, f"{meth} {m}")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(LAB[k]); ax.grid(alpha=0.25, lw=0.5)
    for ax in axs[1]: ax.set_xlabel("t")
    for ax in axs[:, 0]: ax.set_ylabel("|E| = |reference − method|")
    axs[0, 0].legend(fontsize=8, frameon=False); fig.suptitle("Partitions A (h0 = c1R) and B (traceless h): filled = resolved, open = unresolved", fontsize=10)
    fig.tight_layout(); fig.savefig(rd / "g09p_fig_partition.png", dpi=150); plt.close(fig)
    P4 = tab["P4"]; fig, axs = plt.subplots(2, 2, figsize=(9, 7), sharex=True)
    for ax, k in zip(axs.flat, ("Sz*cosP", "psi0*cosP", "Sz*R", "psi4*P2")):
        i = NM.index(k)
        for meth, ls, c in (("PBME", "--", CA), ("CCT", "-", CB)):
            series(ax, T4, [P4["E"][f"{meth}|{t}"][i] for t in T4], [P4["U"][f"{meth}|{t}"][i] for t in T4], c, ls, "o", meth)
        ax.plot(T4, [max(d3["d3_effect_x16"][str(t)][i], 1e-18) for t in T4], ":", color="0.3", lw=1.2, label="D³f effect (diagnostic)")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(LAB[k] + " — NL model"); ax.grid(alpha=0.25, lw=0.5)
    for ax in axs[1]: ax.set_xlabel("t")
    axs[0, 0].legend(fontsize=8, frameon=False); fig.tight_layout(); fig.savefig(rd / "g09p_fig_nonlinear.png", dpi=150); plt.close(fig)
    p5 = tab["P5"]; fig, ax = plt.subplots(figsize=(6, 4))
    for m, c, mk in (("A", CA, "o"), ("B", CB, "s")):
        ks = sorted([k for k in p5["P5e_ratio"] if k.startswith(m + "|")], key=lambda k: float(k.split("|")[1])); ts = [float(k.split("|")[1]) for k in ks]
        r = np.array([np.array(p5["P5e_ratio"][k])[PH] for k in ks])
        ax.plot(ts, np.median(r, 1), "-", color=c, marker=mk, label=f"{m}: median"); ax.plot(ts, r.max(1), ":", color=c, marker=mk, mfc="none", label=f"{m}: max")
    ax.axhline(2, color="0.4", lw=0.8); ax.set_yscale("log"); ax.set_xlabel("t"); ax.set_ylabel("s.e.(CCT) / s.e.(PBME)"); ax.legend(fontsize=8, frameon=False)
    ax.set_title("Monte Carlo standard-error ratio (standard sampler, N = 2400)", fontsize=10); fig.tight_layout(); fig.savefig(rd / "g09p_fig_variance.png", dpi=150)
    print("figures ok")
if __name__ == "__main__": main()
