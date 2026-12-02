"""HG-CP-ABRT building blocks (V6 gate G06 onward).

Modules
-------
legendre      orthonormal Legendre basis, Gauss rules, two-scale (multiwavelet) matrices
mesh          adaptive quadtree momentum mesh with exact face/mortar segments
dg            central-flux DG force operator  L_h = sum_j G_j (x) M^{-1} S_j
chebyshev     certified Chebyshev-Bessel action of exp(tau L_h) in real arithmetic
locality      cell coupling graph, m-hop halos, restricted (patch) operators
hermite_lift  read-only bridge to the submitted code's B, D, G_H (physical sector)
reference     exact continuum frozen-force evolution and its projection onto a DG space

Status: G06 verification code.  Not an adaptive QCLE solver: no drift, no
electronic rotation, no mode switching, no time-dependent refinement.
"""
