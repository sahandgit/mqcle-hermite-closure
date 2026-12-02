r"""Adaptive quadtree mesh of a rectangular nuclear-momentum box.

Leaves are axis-aligned rectangles (level, i, j) of a base grid of root cells;
a level-l leaf of root size (Hx, Hy) has size (Hx/2^l, Hy/2^l).  Each leaf has
its own polynomial degree p (h- and p-nonconforming meshes are allowed; no
2:1 balance is assumed).

Geometry is kept in exact integers at a fixed finest resolution, so face
detection never depends on floating-point comparisons.  ``faces()`` returns
every *mortar segment*: the positive-length intersection of the edges of two
neighbouring leaves (or a boundary edge).  On a coarse-fine interface a coarse
edge is therefore split into the segments of its fine neighbours, and every
segment carries traces that are polynomials of the two adjacent leaves, so
face integrals over segments are exact with Gauss quadrature.

Boundary options per axis: ``periodic`` or closed with a zero exterior state
(central flux against zero; energy neutral, see dg.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

__all__ = ["Leaf", "Face", "QuadMesh"]


@dataclass(frozen=True)
class Leaf:
    level: int
    i: int
    j: int
    p: int


@dataclass(frozen=True)
class Face:
    """A mortar segment.

    axis   0: face normal along P_x (vertical segment); 1: normal along P_y.
    minus  leaf index on the low side (or the only leaf, for a boundary face).
    plus   leaf index on the high side, or -1 for a boundary face.
    normal outward normal of ``minus`` along ``axis`` (+1 or -1); +1 for interior.
    lo,hi  physical extent of the segment in the tangential coordinate.
    periodic  True if the segment joins two leaves across a periodic boundary.
    """
    axis: int
    minus: int
    plus: int
    normal: int
    lo: float
    hi: float
    periodic: bool = False
    ilo: int | None = None        # exact integer segment bounds (finest-resolution units)
    ihi: int | None = None


@dataclass
class QuadMesh:
    box: tuple[float, float, float, float]          # (x0, x1, y0, y1)
    base: tuple[int, int] = (1, 1)
    leaves: list[Leaf] = field(default_factory=list)
    periodic: tuple[bool, bool] = (False, False)
    max_level: int = 20

    # ------------------------------------------------------------------ build
    @classmethod
    def uniform(cls, box, base=(1, 1), level=0, p=1, periodic=(False, False)):
        nx, ny = base
        leaves = [Leaf(level, i, j, p)
                  for i in range(nx * 2 ** level) for j in range(ny * 2 ** level)]
        return cls(tuple(map(float, box)), tuple(base), leaves, tuple(periodic))

    def refine(self, predicate: Callable[[Leaf, tuple], bool], p_child=None) -> "QuadMesh":
        """New mesh in which every leaf with predicate(leaf, bounds) True is split in four."""
        out = []
        for lf in self.leaves:
            if predicate(lf, self.bounds_of(lf)):
                if lf.level + 1 > self.max_level:
                    raise ValueError("refine: max_level exceeded")
                pc = lf.p if p_child is None else p_child
                for di in (0, 1):
                    for dj in (0, 1):
                        out.append(Leaf(lf.level + 1, 2 * lf.i + di, 2 * lf.j + dj, pc))
            else:
                out.append(lf)
        return QuadMesh(self.box, self.base, out, self.periodic, self.max_level)

    def with_degrees(self, func: Callable[[Leaf, tuple], int]) -> "QuadMesh":
        out = [Leaf(lf.level, lf.i, lf.j, int(func(lf, self.bounds_of(lf)))) for lf in self.leaves]
        return QuadMesh(self.box, self.base, out, self.periodic, self.max_level)

    is_patch: bool = False

    def subset(self, indices: Iterable[int]) -> "QuadMesh":
        """Patch made of a subset of leaves; every uncovered edge part is a zero-exterior boundary."""
        idx = sorted(set(int(k) for k in indices))
        return QuadMesh(self.box, self.base, [self.leaves[k] for k in idx],
                        self.periodic, self.max_level, True)

    # --------------------------------------------------------------- geometry
    @property
    def root_size(self) -> tuple[float, float]:
        x0, x1, y0, y1 = self.box
        return (x1 - x0) / self.base[0], (y1 - y0) / self.base[1]

    def int_bounds(self, lf: Leaf) -> tuple[int, int, int, int]:
        s = 1 << (self.max_level - lf.level)
        return lf.i * s, (lf.i + 1) * s, lf.j * s, (lf.j + 1) * s

    def int_extent(self) -> tuple[int, int]:
        return self.base[0] << self.max_level, self.base[1] << self.max_level

    def to_phys(self, X: int, axis: int) -> float:
        x0, x1, y0, y1 = self.box
        if axis == 0:
            return x0 + (x1 - x0) * X / self.int_extent()[0]
        return y0 + (y1 - y0) * X / self.int_extent()[1]

    def bounds_of(self, lf: Leaf) -> tuple[float, float, float, float]:
        a, b, c, d = self.int_bounds(lf)
        return self.to_phys(a, 0), self.to_phys(b, 0), self.to_phys(c, 1), self.to_phys(d, 1)

    def geometry(self) -> dict[str, np.ndarray]:
        b = np.array([self.bounds_of(lf) for lf in self.leaves], dtype=float)
        return {"xlo": b[:, 0], "xhi": b[:, 1], "ylo": b[:, 2], "yhi": b[:, 3],
                "xc": 0.5 * (b[:, 0] + b[:, 1]), "yc": 0.5 * (b[:, 2] + b[:, 3]),
                "hx": b[:, 1] - b[:, 0], "hy": b[:, 3] - b[:, 2],
                "p": np.array([lf.p for lf in self.leaves], dtype=int),
                "level": np.array([lf.level for lf in self.leaves], dtype=int)}

    def check_partition(self) -> None:
        """Leaves must tile the box exactly (no overlaps, no gaps) -- integer test.

        Patches (``is_patch``) need not tile the box but must not overlap.
        """
        Xt, Yt = self.int_extent()
        area = sum((b - a) * (d - c) for a, b, c, d in map(self.int_bounds, self.leaves))
        if not self.is_patch and area != Xt * Yt:
            raise ValueError(f"leaves do not tile the box: area {area} != {Xt * Yt}")
        if self.is_patch and area > Xt * Yt:
            raise ValueError("patch leaves overlap")
        self.faces()          # raises if an interior edge is over- or under-covered

    # ------------------------------------------------------------------ faces
    @staticmethod
    def _uncovered(t_lo: int, t_hi: int, pieces: list[tuple[int, int]]) -> list[tuple[int, int]]:
        pieces = sorted(pieces)
        out, cur = [], t_lo
        for lo, hi in pieces:
            if lo < cur:
                raise ValueError("overlapping neighbour segments")
            if lo > cur:
                out.append((cur, lo))
            cur = max(cur, hi)
        if cur < t_hi:
            out.append((cur, t_hi))
        return out

    def faces(self) -> list[Face]:
        cached = getattr(self, "_faces", None)
        if cached is not None:
            return cached
        out: list[Face] = []
        ib = [self.int_bounds(lf) for lf in self.leaves]
        Xt, Yt = self.int_extent()
        tp = lambda X, axis: self.to_phys(X, 1 - axis)
        for axis in (0, 1):
            ext = (Xt, Yt)[axis]
            per = self.periodic[axis]
            lo_map: dict[int, list[int]] = {}
            hi_map: dict[int, list[int]] = {}
            for k, b in enumerate(ib):
                lo_map.setdefault(b[0] if axis == 0 else b[2], []).append(k)
                hi_map.setdefault(b[1] if axis == 0 else b[3], []).append(k)
            for k, b in enumerate(ib):
                n_lo, n_hi = (b[0], b[1]) if axis == 0 else (b[2], b[3])
                t_lo, t_hi = (b[2], b[3]) if axis == 0 else (b[0], b[1])
                for side in (+1, -1):
                    if side > 0:
                        at_bdry = n_hi == ext
                        cands = lo_map.get(0 if at_bdry else n_hi, []) if (per or not at_bdry) else []
                    else:
                        at_bdry = n_lo == 0
                        cands = hi_map.get(ext if at_bdry else n_lo, []) if (per or not at_bdry) else []
                    pieces = []
                    for c in cands:
                        cb = ib[c]
                        c_lo, c_hi = (cb[2], cb[3]) if axis == 0 else (cb[0], cb[1])
                        lo, hi = max(t_lo, c_lo), min(t_hi, c_hi)
                        if hi > lo:
                            pieces.append((lo, hi))
                            if side > 0:        # interior segments are emitted once, from the low leaf
                                out.append(Face(axis, k, c, +1, tp(lo, axis), tp(hi, axis), per and at_bdry,
                                                lo, hi))
                    gaps = self._uncovered(t_lo, t_hi, pieces)
                    if gaps and not (self.is_patch or (at_bdry and not per)):
                        raise ValueError(f"edge of leaf {k} (axis {axis}, side {side}) not covered: {gaps}")
                    for lo, hi in gaps:     # zero exterior state
                        out.append(Face(axis, k, -1, side, tp(lo, axis), tp(hi, axis), False, lo, hi))
        self._faces = out
        return out

    def key_index(self) -> dict[tuple[int, int, int], int]:
        """(level, i, j) -> leaf index."""
        ki = getattr(self, "_key_index", None)
        if ki is None:
            ki = {(lf.level, lf.i, lf.j): k for k, lf in enumerate(self.leaves)}
            self._key_index = ki
        return ki

    def adjacency(self) -> list[set[int]]:
        """Face-neighbour graph of leaves (the DG coupling graph)."""
        cached = getattr(self, "_adjacency", None)
        if cached is not None:
            return cached
        nbr = [set() for _ in self.leaves]
        for f in self.faces():
            if f.plus >= 0 and f.plus != f.minus:
                nbr[f.minus].add(f.plus)
                nbr[f.plus].add(f.minus)
        self._adjacency = nbr
        return nbr
