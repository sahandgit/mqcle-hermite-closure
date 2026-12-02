r"""Cell coupling graph, m-hop halos and the graph-locality certificate.

Theorem (dossier Thm 4.1, restated for DG).  Let S be the set of leaves on which
the input is supported and N_m(S) its m-hop neighbourhood in the face-coupling
graph.  For a degree-m polynomial in L_h, the result is supported in N_m(S) and
equals the same polynomial evaluated with the principal submatrix of L_h on
N_m(S).  Proof: c_l = q_l(L) v is supported in N_l(S); rows of L for leaves in
N_l(S) only read columns in N_{l+1}(S) ... and every column read while
computing c_{l+1} lies in N_l(S) subset of N_m(S), so the restricted product is
exact.  The exact exponential generally has unbounded support; the lost part is
inside the certified Chebyshev tail.
"""
from __future__ import annotations

from collections import deque

import numpy as np

__all__ = ["halo", "support_cells", "graph_distance"]


def graph_distance(adjacency, seeds) -> np.ndarray:
    """Breadth-first hop distance from a set of seed leaves (inf if unreachable)."""
    n = len(adjacency)
    dist = np.full(n, np.inf)
    q = deque()
    for s in seeds:
        dist[int(s)] = 0
        q.append(int(s))
    while q:
        k = q.popleft()
        for nb in adjacency[k]:
            if dist[nb] == np.inf:
                dist[nb] = dist[k] + 1
                q.append(nb)
    return dist


def halo(adjacency, seeds, m: int) -> np.ndarray:
    d = graph_distance(adjacency, seeds)
    return np.nonzero(d <= m)[0]


def support_cells(space, U: np.ndarray, tol: float = 0.0) -> np.ndarray:
    """Leaves carrying any coefficient with |value| > tol in any component."""
    A = np.abs(np.atleast_2d(U)).max(axis=0)
    cells = []
    for k in range(space.ncell):
        if A[space.offsets[k]:space.offsets[k + 1]].max() > tol:
            cells.append(k)
    return np.array(cells, dtype=int)
