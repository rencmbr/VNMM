#!/usr/bin/env python3
"""
node_cloud_generators_2d.py
===========================
Modular 2D spatial node-cloud generators for the Vector Nodal Meshless Method
(VNMM) using numpy and scipy only (cKDTree, scipy.stats.qmc).

All generators follow the repository convention from ``cavity_mesh_2d.py`` and
return ``(coords, vectors, is_boundary)``:
- ``coords``: float ndarray of shape ``(N, 2)`` with node positions ``(x, y)``.
- ``vectors``: float ndarray of shape ``(N, 2)`` with unit directors ``(tx, ty)``.
- ``is_boundary``: bool ndarray of shape ``(N,)``, True on PEC boundaries.

Implemented spatial generators:
1. Cartesian regular lattice (``generate_cartesian_cloud``)
2. Hexagonal / triangular close-packed lattice (``generate_hexagonal_cloud``)
3. Quasi-Monte Carlo Halton / Sobol sequences (``generate_qmc_cloud``)
4. Slak--Kosec variable-density Poisson-Disk Sampling
   (``generate_slak_kosec_pds_cloud``)
5. PDS + purely meshless local repulsive relaxation
   (``generate_pds_repulsion_cloud``)
6. Discrete Centroidal Voronoi Tessellation / Lloyd iteration
   (``generate_cvt_lloyd_cloud``)
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc


SpacingFunc = Callable[[np.ndarray], float]


# ---------------------------------------------------------------------------
# Domain abstractions
# ---------------------------------------------------------------------------


class Domain2D(ABC):
    """Abstract 2D domain defined by signed distance (negative inside)."""

    @property
    @abstractmethod
    def area(self) -> float:
        """Domain area."""

    @property
    @abstractmethod
    def bbox(self) -> Tuple[float, float, float, float]:
        """Bounding box ``(xmin, xmax, ymin, ymax)``."""

    @abstractmethod
    def signed_distance(self, pts: np.ndarray) -> np.ndarray:
        """Signed distance function: < 0 inside, 0 on boundary, > 0 outside."""

    def contains(self, pts: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Return boolean mask for points satisfying ``sdf(p) < -margin``."""
        return self.signed_distance(pts) < -margin

    @abstractmethod
    def boundary_nodes(
        self, h: float, h_func: Optional[SpacingFunc] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Discretize the PEC boundary with target spacing ``h`` (or variable
        spacing function ``h_func(p)`` when supported).

        Returns ``(b_coords, b_tangents)`` with unit tangent vectors.
        """

    def sample_eval_grid(self, n_per_axis: int = 180) -> np.ndarray:
        """Dense interior evaluation points for fill distance and discrete CVT."""
        xmin, xmax, ymin, ymax = self.bbox
        xs = np.linspace(xmin, xmax, n_per_axis)
        ys = np.linspace(ymin, ymax, n_per_axis)
        # Shift slightly off outer frame so boundary edges don't dominate ties
        dx = xs[1] - xs[0]
        dy = ys[1] - ys[0]
        xs = xs + 0.5 * dx
        ys = ys + 0.5 * dy
        xs = xs[xs < xmax]
        ys = ys[ys < ymax]
        xx, yy = np.meshgrid(xs, ys)
        pts = np.column_stack([xx.ravel(), yy.ravel()])
        return pts[self.signed_distance(pts) < 0.0]


class RectDomain2D(Domain2D):
    """Axis-aligned rectangular domain ``[0, lx] x [0, ly]``."""

    def __init__(self, lx: float = np.pi, ly: float = np.pi):
        if lx <= 0.0 or ly <= 0.0:
            raise ValueError("lx and ly must be positive.")
        self.lx = float(lx)
        self.ly = float(ly)

    @property
    def area(self) -> float:
        return self.lx * self.ly

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        return (0.0, self.lx, 0.0, self.ly)

    def signed_distance(self, pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=float))
        x, y = p[:, 0], p[:, 1]
        dx = np.maximum(-x, x - self.lx)
        dy = np.maximum(-y, y - self.ly)
        sdf = np.maximum(dx, dy)
        return sdf if np.ndim(pts) == 2 else sdf[0]

    def boundary_nodes(
        self, h: float, h_func: Optional[SpacingFunc] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Staggered PEC boundary nodes centered on subintervals (no corner nodes),
        matching ``2D/src/cavity_mesh_2d.py``.
        """
        if h_func is not None:
            edges = [
                (np.array([0.0, 0.0]), np.array([self.lx, 0.0])),
                (np.array([self.lx, 0.0]), np.array([self.lx, self.ly])),
                (np.array([self.lx, self.ly]), np.array([0.0, self.ly])),
                (np.array([0.0, self.ly]), np.array([0.0, 0.0])),
            ]
            pts_all, vecs_all = [], []
            for p0, p1 in edges:
                pc, vc = _discretize_segment_nonuniform(p0, p1, h, h_func=h_func)
                pts_all.append(pc)
                vecs_all.append(vc)
            return np.vstack(pts_all), np.vstack(vecs_all)

        nx_div = max(2, int(round(self.lx / h)))
        ny_div = max(2, int(round(self.ly / h)))
        dx = self.lx / nx_div
        dy = self.ly / ny_div

        b_coords = []
        b_tangents = []

        # Bottom (y = 0) and top (y = ly): tangent [1, 0]
        for i in range(nx_div):
            x = (i + 0.5) * dx
            b_coords.append([x, 0.0])
            b_tangents.append([1.0, 0.0])
            b_coords.append([x, self.ly])
            b_tangents.append([1.0, 0.0])

        # Left (x = 0) and right (x = lx): tangent [0, 1]
        for j in range(ny_div):
            y = (j + 0.5) * dy
            b_coords.append([0.0, y])
            b_tangents.append([0.0, 1.0])
            b_coords.append([self.lx, y])
            b_tangents.append([0.0, 1.0])

        return np.asarray(b_coords, dtype=float), np.asarray(b_tangents, dtype=float)


class DiskDomain2D(Domain2D):
    """Circular disk domain centered at ``center`` with radius ``radius``."""

    def __init__(self, radius: float = 1.0, center: Tuple[float, float] = (0.0, 0.0)):
        if radius <= 0.0:
            raise ValueError("radius must be positive.")
        self.radius = float(radius)
        self.center = (float(center[0]), float(center[1]))

    @property
    def area(self) -> float:
        return math.pi * self.radius * self.radius

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        cx, cy = self.center
        r = self.radius
        return (cx - r, cx + r, cy - r, cy + r)

    def signed_distance(self, pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=float))
        dx = p[:, 0] - self.center[0]
        dy = p[:, 1] - self.center[1]
        sdf = np.hypot(dx, dy) - self.radius
        return sdf if np.ndim(pts) == 2 else sdf[0]

    def boundary_nodes(
        self, h: float, h_func: Optional[SpacingFunc] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Equally spaced nodes on the circle with exact unit tangents."""
        n_b = max(12, int(round(2.0 * math.pi * self.radius / h)))
        thetas = np.linspace(0.0, 2.0 * math.pi, n_b, endpoint=False)
        cx, cy = self.center
        bx = cx + self.radius * np.cos(thetas)
        by = cy + self.radius * np.sin(thetas)
        tx = -np.sin(thetas)
        ty = np.cos(thetas)
        return np.column_stack([bx, by]), np.column_stack([tx, ty])


def _discretize_segment_nonuniform(
    p0: np.ndarray,
    p1: np.ndarray,
    h: float,
    h_func: Optional[SpacingFunc] = None,
    n_quad: int = 2000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Place staggered boundary nodes strictly inside segment ``[p0, p1]``
    (never on endpoints/vertices) with unit tangent ``(p1 - p0) / ||p1 - p0||``.

    When ``h_func`` is supplied, nodes are placed at midpoint quantiles of the
    cumulative inverse-spacing density ``int_0^s (1 / h(p(u))) du``.
    """
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    diff = p1 - p0
    length = float(np.linalg.norm(diff))
    tangent = diff / length

    if h_func is None:
        n_seg = max(2, int(round(length / h)))
        s_nodes = ((np.arange(n_seg) + 0.5) / n_seg) * length
    else:
        s_grid = np.linspace(0.0, length, n_quad)
        t_grid = s_grid / length
        pts_grid = p0[None, :] + t_grid[:, None] * diff[None, :]
        inv_h = np.array([1.0 / max(float(h_func(p)), 1e-6 * h) for p in pts_grid], dtype=float)
        # Trapezoidal cumulative integral C(s)
        ds = np.diff(s_grid)
        cdf = np.empty(n_quad, dtype=float)
        cdf[0] = 0.0
        cdf[1:] = np.cumsum(0.5 * (inv_h[:-1] + inv_h[1:]) * ds)
        total = float(cdf[-1])
        n_seg = max(2, int(round(total)))
        targets = ((np.arange(n_seg) + 0.5) / n_seg) * total
        s_nodes = np.interp(targets, cdf, s_grid)

    frac = s_nodes / length
    coords = p0[None, :] + frac[:, None] * diff[None, :]
    tangents = np.tile(tangent, (len(s_nodes), 1))
    return coords, tangents


def make_corner_spacing_func(
    corner: Tuple[float, float] = (0.0, 0.0),
    h_min: float = 0.045,
    h_max: float = 0.145,
    r_grad: float = 1.0,
    power: float = 1.0,
) -> SpacingFunc:
    """
    Create a smooth radially graded spacing function refined near ``corner``:
        h(p) = h_min + (h_max - h_min) * min(1, ||p - corner|| / r_grad)^power
    """
    cx, cy = float(corner[0]), float(corner[1])
    h_min = float(h_min)
    h_max = float(h_max)
    r_grad = max(float(r_grad), 1e-12)
    power = float(power)

    def _spacing(p: np.ndarray) -> float:
        r = math.hypot(float(p[0]) - cx, float(p[1]) - cy)
        t = min(1.0, r / r_grad)
        return h_min + (h_max - h_min) * (t ** power)

    return _spacing


class LShapeDomain2D(Domain2D):
    """
    Non-convex canonical L-shaped domain ``[-L, L]^2 \\ [0, L]^2`` with the
    re-entrant corner located at the origin ``(0, 0)``.
    """

    def __init__(self, half_size: float = 1.0):
        if half_size <= 0.0:
            raise ValueError("half_size must be positive.")
        self.half_size = float(half_size)
        L = self.half_size
        self.vertices = np.array(
            [
                [-L, -L],
                [L, -L],
                [L, 0.0],
                [0.0, 0.0],
                [0.0, L],
                [-L, L],
            ],
            dtype=float,
        )
        self.edges = [(self.vertices[i], self.vertices[(i + 1) % 6]) for i in range(6)]
        self.reentrant_corner = np.array([0.0, 0.0], dtype=float)

    @property
    def area(self) -> float:
        return 3.0 * self.half_size * self.half_size

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        L = self.half_size
        return (-L, L, -L, L)

    def signed_distance(self, pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=float))
        x, y = p[:, 0], p[:, 1]
        L = self.half_size

        # Exact unsigned Euclidean distance to the 6 boundary segments
        min_d2 = np.full(len(p), np.inf, dtype=float)
        for a, b in self.edges:
            ab = b - a
            ab2 = float(np.dot(ab, ab))
            ap = p - a[None, :]
            t = np.clip((ap @ ab) / ab2, 0.0, 1.0)
            proj = a[None, :] + t[:, None] * ab[None, :]
            diff = p - proj
            d2 = diff[:, 0] ** 2 + diff[:, 1] ** 2
            min_d2 = np.minimum(min_d2, d2)

        dist = np.sqrt(min_d2)
        inside_box = (x > -L) & (x < L) & (y > -L) & (y < L)
        in_cutout = (x >= 0.0) & (y >= 0.0)
        inside = inside_box & (~in_cutout)
        sdf = np.where(inside, -dist, dist)
        # Snap exact boundary points cleanly to 0
        sdf = np.where(dist <= 1e-14, 0.0, sdf)
        return sdf if np.ndim(pts) == 2 else sdf[0]

    def boundary_nodes(
        self, h: float, h_func: Optional[SpacingFunc] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Discretize all 6 edges without placing any node on vertices (including
        the re-entrant corner at ``(0, 0)``). Supports non-uniform concentration
        via ``h_func``.
        """
        pts_all, vecs_all = [], []
        for p0, p1 in self.edges:
            pc, vc = _discretize_segment_nonuniform(p0, p1, h, h_func=h_func)
            pts_all.append(pc)
            vecs_all.append(vc)
        return np.vstack(pts_all), np.vstack(vecs_all)


class StarfishDomain2D(Domain2D):
    """
    Smooth concave--convex starfish domain bounded in polar coordinates by:
        r_b(theta) = r0 * (1 + amplitude * cos(n_lobes * theta))
    """

    def __init__(
        self,
        r0: float = 1.0,
        amplitude: float = 0.25,
        n_lobes: int = 5,
        n_sdf_samples: int = 4096,
    ):
        if r0 <= 0.0:
            raise ValueError("r0 must be positive.")
        if not (0.0 <= amplitude < 1.0):
            raise ValueError("amplitude must lie in [0, 1).")
        if n_lobes < 1:
            raise ValueError("n_lobes must be >= 1.")
        self.r0 = float(r0)
        self.amplitude = float(amplitude)
        self.n_lobes = int(n_lobes)
        self.n_sdf_samples = int(n_sdf_samples)

        theta = np.linspace(0.0, 2.0 * math.pi, self.n_sdf_samples, endpoint=False)
        rb = self.boundary_radius(theta)
        self._bpoly = np.column_stack([rb * np.cos(theta), rb * np.sin(theta)])
        self._btree = cKDTree(self._bpoly)

    def boundary_radius(self, theta: np.ndarray) -> np.ndarray:
        return self.r0 * (1.0 + self.amplitude * np.cos(self.n_lobes * theta))

    def boundary_dr(self, theta: np.ndarray) -> np.ndarray:
        return -self.r0 * self.amplitude * self.n_lobes * np.sin(self.n_lobes * theta)

    @property
    def area(self) -> float:
        return math.pi * (self.r0 ** 2) * (1.0 + 0.5 * self.amplitude ** 2)

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        r_max = self.r0 * (1.0 + self.amplitude)
        return (-r_max, r_max, -r_max, r_max)

    def signed_distance(self, pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=float))
        dist, _ = self._btree.query(p)
        r = np.hypot(p[:, 0], p[:, 1])
        theta = np.arctan2(p[:, 1], p[:, 0])
        rb = self.boundary_radius(theta)
        sdf = np.where(r <= rb, -dist, dist)
        sdf = np.where(dist <= 1e-14, 0.0, sdf)
        return sdf if np.ndim(pts) == 2 else sdf[0]

    def boundary_nodes(
        self, h: float, h_func: Optional[SpacingFunc] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Discretize the starfish curve using cumulative inverse-spacing
        arc-length integration and exact analytical unit tangents.
        """
        n_fine = max(self.n_sdf_samples, 2048)
        th_fine = np.linspace(0.0, 2.0 * math.pi, n_fine + 1, endpoint=True)
        rb = self.boundary_radius(th_fine)
        dr = self.boundary_dr(th_fine)
        speed = np.hypot(rb, dr)
        dth = 2.0 * math.pi / n_fine
        ds = 0.5 * (speed[:-1] + speed[1:]) * dth

        if h_func is None:
            weights = ds / max(float(h), 1e-12)
        else:
            th_mid = 0.5 * (th_fine[:-1] + th_fine[1:])
            rm = self.boundary_radius(th_mid)
            xm = rm * np.cos(th_mid)
            ym = rm * np.sin(th_mid)
            hs = np.array([max(float(h_func(np.array([x, y]))), 1e-12) for x, y in zip(xm, ym)])
            weights = ds / hs

        cdf = np.concatenate([[0.0], np.cumsum(weights)])
        total_w = float(cdf[-1])
        n_nodes = max(12, int(round(total_w)))
        targets = (np.arange(n_nodes, dtype=float) + 0.5) * (total_w / n_nodes)
        thetas = np.interp(targets, cdf, th_fine)

        r_n = self.boundary_radius(thetas)
        dr_n = self.boundary_dr(thetas)
        cos_t = np.cos(thetas)
        sin_t = np.sin(thetas)
        coords = np.column_stack([r_n * cos_t, r_n * sin_t])

        tx = dr_n * cos_t - r_n * sin_t
        ty = dr_n * sin_t + r_n * cos_t
        norms = np.hypot(tx, ty)
        tangents = np.column_stack([tx / norms, ty / norms])
        return coords, tangents


def _discretize_circle_nonuniform(
    center: Tuple[float, float],
    radius: float,
    h: float,
    ccw: bool = True,
    h_func: Optional[SpacingFunc] = None,
    n_fine: int = 2048,
) -> Tuple[np.ndarray, np.ndarray]:
    """Discretize a circle with optional variable spacing ``h_func``."""
    cx, cy = float(center[0]), float(center[1])
    R = float(radius)
    th_fine = np.linspace(0.0, 2.0 * math.pi, n_fine + 1, endpoint=True)
    dth = 2.0 * math.pi / n_fine
    ds = R * dth

    if h_func is None:
        n_nodes = max(12, int(round(2.0 * math.pi * R / max(float(h), 1e-12))))
        thetas = np.linspace(0.0, 2.0 * math.pi, n_nodes, endpoint=False)
    else:
        th_mid = 0.5 * (th_fine[:-1] + th_fine[1:])
        xm = cx + R * np.cos(th_mid)
        ym = cy + R * np.sin(th_mid)
        hs = np.array([max(float(h_func(np.array([x, y]))), 1e-12) for x, y in zip(xm, ym)])
        weights = ds / hs
        cdf = np.concatenate([[0.0], np.cumsum(weights)])
        total_w = float(cdf[-1])
        n_nodes = max(12, int(round(total_w)))
        targets = (np.arange(n_nodes, dtype=float) + 0.5) * (total_w / n_nodes)
        thetas = np.interp(targets, cdf, th_fine)

    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    coords = np.column_stack([cx + R * cos_t, cy + R * sin_t])
    if ccw:
        tangents = np.column_stack([-sin_t, cos_t])
    else:
        tangents = np.column_stack([sin_t, -cos_t])
    return coords, tangents


class EccentricCoaxDomain2D(Domain2D):
    """
    Multiply connected eccentric coaxial cable cross-section:
        outer circle centered at (0, 0) with radius ``r_outer``,
        minus inner circular conductor centered at (offset, 0) with radius ``r_inner``.
    """

    def __init__(
        self,
        r_outer: float = 1.0,
        r_inner: float = 0.35,
        offset: float = 0.40,
    ):
        if r_outer <= 0.0 or r_inner <= 0.0:
            raise ValueError("r_outer and r_inner must be positive.")
        if offset < 0.0:
            raise ValueError("offset must be non-negative.")
        if r_inner + offset >= r_outer:
            raise ValueError("Inner conductor must lie strictly inside outer conductor (r_inner + offset < r_outer).")
        self.r_outer = float(r_outer)
        self.r_inner = float(r_inner)
        self.offset = float(offset)

    @property
    def area(self) -> float:
        return math.pi * (self.r_outer ** 2 - self.r_inner ** 2)

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        R = self.r_outer
        return (-R, R, -R, R)

    def signed_distance(self, pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=float))
        d_out = np.hypot(p[:, 0], p[:, 1]) - self.r_outer
        d_in = self.r_inner - np.hypot(p[:, 0] - self.offset, p[:, 1])
        sdf = np.maximum(d_out, d_in)
        sdf = np.where(np.abs(sdf) <= 1e-14, 0.0, sdf)
        return sdf if np.ndim(pts) == 2 else sdf[0]

    def boundary_nodes(
        self, h: float, h_func: Optional[SpacingFunc] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Discretize outer circle (CCW) and inner conductor circle (CW)."""
        out_c, out_t = _discretize_circle_nonuniform(
            center=(0.0, 0.0), radius=self.r_outer, h=h, ccw=True, h_func=h_func
        )
        in_c, in_t = _discretize_circle_nonuniform(
            center=(self.offset, 0.0), radius=self.r_inner, h=h, ccw=False, h_func=h_func
        )
        return np.vstack([out_c, in_c]), np.vstack([out_t, in_t])


# ---------------------------------------------------------------------------
# Director assignment & packaging helpers
# ---------------------------------------------------------------------------


def assign_interior_directors(
    interior_coords: np.ndarray,
    mode: str = "random",
    seed: int = 42,
) -> np.ndarray:
    """
    Assign unit direction vectors ``(tx, ty)`` to interior nodes.

    Supported modes: ``"random"``, ``"alternating"``, ``"crossed"``.
    """
    n_int = len(interior_coords)
    if n_int == 0:
        return np.empty((0, 2), dtype=float)

    mode_l = mode.lower()
    if mode_l in ("random", "aleatorio"):
        rng = np.random.default_rng(seed)
        theta = rng.uniform(0.0, 2.0 * math.pi, size=n_int)
        return np.column_stack([np.cos(theta), np.sin(theta)])

    if mode_l in ("alternating", "alternado"):
        inv_s2 = 1.0 / math.sqrt(2.0)
        vecs = np.empty((n_int, 2), dtype=float)
        # Use spatial hash order if irregular, index parity otherwise
        parity = np.arange(n_int) % 2
        vecs[parity == 0] = [inv_s2, inv_s2]
        vecs[parity == 1] = [-inv_s2, inv_s2]
        return vecs

    if mode_l in ("crossed", "cruzado"):
        inv_s2 = 1.0 / math.sqrt(2.0)
        cycle = np.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [inv_s2, inv_s2],
                [-inv_s2, inv_s2],
            ],
            dtype=float,
        )
        return cycle[np.arange(n_int) % 4]

    raise ValueError(f"Unknown director mode: '{mode}'")


def _package_cloud(
    interior_coords: np.ndarray,
    b_coords: np.ndarray,
    b_tangents: np.ndarray,
    director_mode: str = "random",
    seed: int = 42,
    interior_vectors: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate interior and boundary arrays into ``(coords, vectors, is_boundary)``."""
    interior_coords = np.asarray(interior_coords, dtype=float).reshape(-1, 2)
    b_coords = np.asarray(b_coords, dtype=float).reshape(-1, 2)
    b_tangents = np.asarray(b_tangents, dtype=float).reshape(-1, 2)

    if interior_vectors is None:
        int_vecs = assign_interior_directors(interior_coords, mode=director_mode, seed=seed)
    else:
        int_vecs = np.asarray(interior_vectors, dtype=float).reshape(-1, 2)

    # Normalize directors strictly to unit length
    int_norms = np.linalg.norm(int_vecs, axis=1, keepdims=True)
    int_vecs = int_vecs / np.where(int_norms > 0.0, int_norms, 1.0)
    b_norms = np.linalg.norm(b_tangents, axis=1, keepdims=True)
    b_vecs = b_tangents / np.where(b_norms > 0.0, b_norms, 1.0)

    coords = np.vstack([interior_coords, b_coords])
    vectors = np.vstack([int_vecs, b_vecs])
    is_boundary = np.zeros(len(coords), dtype=bool)
    is_boundary[len(interior_coords) :] = True
    return coords, vectors, is_boundary


def _estimate_h_min(domain: Domain2D, h: float, h_func: Optional[SpacingFunc]) -> float:
    """Estimate minimum spacing over domain for spatial hashing cell size."""
    if h_func is None:
        return float(h)
    samples = domain.sample_eval_grid(n_per_axis=60)
    vals = np.array([float(h_func(p)) for p in samples], dtype=float)
    return max(float(np.min(vals)), 1e-6 * h)


def _eval_spacing(p: np.ndarray, h: float, h_func: Optional[SpacingFunc]) -> float:
    if h_func is None:
        return float(h)
    val = float(h_func(p))
    return max(val, 1e-6 * h)


# ---------------------------------------------------------------------------
# Spatial node-cloud generators
# ---------------------------------------------------------------------------


def generate_cartesian_cloud(
    domain: Domain2D,
    h: float,
    director_mode: str = "random",
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a regular Cartesian point cloud with staggered PEC boundary nodes."""
    b_coords, b_tangents = domain.boundary_nodes(h)

    if isinstance(domain, RectDomain2D):
        nx_div = max(2, int(round(domain.lx / h)))
        ny_div = max(2, int(round(domain.ly / h)))
        dx = domain.lx / nx_div
        dy = domain.ly / ny_div
        xs = np.arange(1, nx_div) * dx
        ys = np.arange(1, ny_div) * dy
        xx, yy = np.meshgrid(xs, ys)
        interior = np.column_stack([xx.ravel(), yy.ravel()])

        # Match alternating/crossed parity of cavity_mesh_2d when requested
        if director_mode.lower() in ("alternating", "alternado", "crossed", "cruzado"):
            ii, jj = np.meshgrid(np.arange(1, nx_div), np.arange(1, ny_div))
            par = (ii + jj).ravel()
            inv_s2 = 1.0 / math.sqrt(2.0)
            if director_mode.lower() in ("alternating", "alternado"):
                int_vecs = np.where(
                    (par % 2)[:, None] == 0,
                    np.array([[inv_s2, inv_s2]]),
                    np.array([[-inv_s2, inv_s2]]),
                )
            else:
                cycle = np.array(
                    [[1.0, 0.0], [0.0, 1.0], [inv_s2, inv_s2], [-inv_s2, inv_s2]],
                    dtype=float,
                )
                int_vecs = cycle[par % 4]
            return _package_cloud(
                interior, b_coords, b_tangents, interior_vectors=int_vecs
            )
        return _package_cloud(interior, b_coords, b_tangents, director_mode=director_mode, seed=seed)

    # General domain: filter Cartesian lattice by interior clearance buffer
    xmin, xmax, ymin, ymax = domain.bbox
    xs = np.arange(xmin, xmax + 0.5 * h, h)
    ys = np.arange(ymin, ymax + 0.5 * h, h)
    xx, yy = np.meshgrid(xs, ys)
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    interior = pts[domain.signed_distance(pts) <= -0.45 * h]
    return _package_cloud(interior, b_coords, b_tangents, director_mode=director_mode, seed=seed)


def generate_hexagonal_cloud(
    domain: Domain2D,
    h: float,
    director_mode: str = "random",
    seed: int = 42,
    h_interior: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a hexagonal/triangular close-packed interior cloud with PEC boundary."""
    b_coords, b_tangents = domain.boundary_nodes(h)
    xmin, xmax, ymin, ymax = domain.bbox

    h_int = float(h) if h_interior is None else float(h_interior)
    dx = h_int
    dy = h_int * math.sqrt(3.0) / 2.0
    margin = 0.45 * min(float(h), h_int)

    pts_list = []
    row = 0
    y = ymin + 0.5 * dy
    while y < ymax:
        x_offset = 0.5 * dx if (row % 2 == 1) else 0.0
        x = xmin + 0.5 * dx + x_offset
        while x < xmax:
            pts_list.append((x, y))
            x += dx
        y += dy
        row += 1

    pts = np.asarray(pts_list, dtype=float)
    if len(pts) > 0:
        interior = pts[domain.signed_distance(pts) <= -margin]
    else:
        interior = np.empty((0, 2), dtype=float)
    return _package_cloud(interior, b_coords, b_tangents, director_mode=director_mode, seed=seed)


def generate_qmc_cloud(
    domain: Domain2D,
    h: float,
    sequence: str = "halton",
    director_mode: str = "random",
    seed: int = 42,
    bnd_margin_factor: float = 0.35,
    n_interior_target: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a Quasi-Monte Carlo (Halton or Sobol) interior cloud with PEC boundary.

    Uses ``random_base2`` for Sobol to avoid scipy's power-of-2 balance warning.
    """
    b_coords, b_tangents = domain.boundary_nodes(h)
    xmin, xmax, ymin, ymax = domain.bbox
    bbox_area = (xmax - xmin) * (ymax - ymin)
    fill_ratio = max(domain.area / max(bbox_area, 1e-12), 0.1)

    if n_interior_target is not None:
        n_target = max(1, int(n_interior_target))
    else:
        n_target = max(16, int(round(domain.area / (h * h))) - len(b_coords))
    margin = bnd_margin_factor * h

    # Draw oversampled QMC sequence until enough interior points are collected
    seq_l = sequence.lower()
    if seq_l == "halton":
        sampler = qmc.Halton(d=2, scramble=True, seed=seed)
    elif seq_l == "sobol":
        sampler = qmc.Sobol(d=2, scramble=True, seed=seed)
    else:
        raise ValueError(f"Unknown QMC sequence: '{sequence}' (expected 'halton' or 'sobol')")

    n_needed_box = int(math.ceil(n_target / fill_ratio * 2.2)) + 64
    if seq_l == "sobol":
        m = max(1, int(math.ceil(math.log2(n_needed_box))))
        raw = sampler.random_base2(m)
    else:
        raw = sampler.random(n_needed_box)

    pts = np.column_stack(
        [xmin + raw[:, 0] * (xmax - xmin), ymin + raw[:, 1] * (ymax - ymin)]
    )
    valid = pts[domain.signed_distance(pts) <= -margin]

    # Top up once if domain has very tight margin or low fill ratio
    if len(valid) < n_target:
        extra_n = max(4 * n_target, 512)
        if seq_l == "sobol":
            m_extra = max(1, int(math.ceil(math.log2(extra_n))))
            raw2 = sampler.random_base2(m_extra)
        else:
            raw2 = sampler.random(extra_n)
        pts2 = np.column_stack(
            [xmin + raw2[:, 0] * (xmax - xmin), ymin + raw2[:, 1] * (ymax - ymin)]
        )
        valid = np.vstack([valid, pts2[domain.signed_distance(pts2) <= -margin]])

    interior = valid[:n_target]
    return _package_cloud(interior, b_coords, b_tangents, director_mode=director_mode, seed=seed)


def generate_slak_kosec_pds_cloud(
    domain: Domain2D,
    h: float,
    h_func: Optional[SpacingFunc] = None,
    k_candidates: int = 25,
    sep_factor: float = 0.92,
    bnd_margin_factor: float = 0.45,
    director_mode: str = "random",
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Dimension-independent variable-density Poisson-Disk Sampling (Slak & Kosec, 2019).

    Boundary nodes seed the active queue first so interior nodes automatically
    respect the local minimum-distance criterion to the PEC boundary.
    """
    rng = np.random.default_rng(seed)
    b_coords, b_tangents = domain.boundary_nodes(h, h_func=h_func)
    n_bnd = len(b_coords)

    h_min = _estimate_h_min(domain, h, h_func)
    cell_size = 0.5 * h_min
    xmin, xmax, ymin, ymax = domain.bbox

    pts = [p.copy() for p in b_coords]
    radii = [_eval_spacing(p, h, h_func) for p in b_coords]

    # Spatial hash grid mapping (ix, iy) -> list of node indices
    grid: Dict[Tuple[int, int], list] = defaultdict(list)

    def _cell_key(x: float, y: float) -> Tuple[int, int]:
        return (int(math.floor((x - xmin) / cell_size)), int(math.floor((y - ymin) / cell_size)))

    for idx, p in enumerate(pts):
        grid[_cell_key(p[0], p[1])].append(idx)

    # Active queue seeded with boundary nodes in shuffled order
    queue = list(range(n_bnd))
    rng.shuffle(queue)
    angles_base = np.linspace(0.0, 2.0 * math.pi, k_candidates, endpoint=False)

    q_head = 0
    while q_head < len(queue):
        cur_idx = queue[q_head]
        q_head += 1

        px, py = pts[cur_idx]
        r_cur = radii[cur_idx]

        phi0 = rng.uniform(0.0, 2.0 * math.pi)
        ang = angles_base + phi0
        cand_x = px + r_cur * np.cos(ang)
        cand_y = py + r_cur * np.sin(ang)

        for cx, cy in zip(cand_x, cand_y):
            if cx <= xmin or cx >= xmax or cy <= ymin or cy >= ymax:
                continue
            c = np.array([cx, cy], dtype=float)
            r_c = _eval_spacing(c, h, h_func)
            if float(domain.signed_distance(c)) > -bnd_margin_factor * r_c:
                continue

            # Search neighborhood in spatial hash grid
            search_r = max(r_c, r_cur) * sep_factor
            span = max(1, int(math.ceil(search_r / cell_size)))
            ix, iy = _cell_key(cx, cy)

            ok = True
            for gx in range(ix - span, ix + span + 1):
                for gy in range(iy - span, iy + span + 1):
                    bucket = grid.get((gx, gy))
                    if not bucket:
                        continue
                    for j in bucket:
                        qx, qy = pts[j]
                        min_d = sep_factor * min(r_c, radii[j])
                        dx = cx - qx
                        dy = cy - qy
                        if dx * dx + dy * dy < min_d * min_d:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break

            if ok:
                new_idx = len(pts)
                pts.append(c)
                radii.append(r_c)
                grid[(ix, iy)].append(new_idx)
                queue.append(new_idx)

    interior = np.asarray(pts[n_bnd:], dtype=float).reshape(-1, 2)
    return _package_cloud(interior, b_coords, b_tangents, director_mode=director_mode, seed=seed)


def generate_pds_repulsion_cloud(
    domain: Domain2D,
    h: float,
    h_func: Optional[SpacingFunc] = None,
    k_candidates: int = 25,
    sep_factor: float = 0.92,
    n_relax: int = 12,
    step: float = 0.18,
    k_neighbors: int = 6,
    bnd_margin_factor: float = 0.40,
    director_mode: str = "random",
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Two-stage purely meshless generator: Slak--Kosec PDS followed by local
    ``cKDTree`` repulsive smoothing on interior nodes (boundaries fixed).
    """
    coords, vectors, is_boundary = generate_slak_kosec_pds_cloud(
        domain=domain,
        h=h,
        h_func=h_func,
        k_candidates=k_candidates,
        sep_factor=sep_factor,
        director_mode=director_mode,
        seed=seed,
    )
    int_mask = ~is_boundary
    int_indices = np.where(int_mask)[0]
    n_all = len(coords)
    k_q = min(k_neighbors + 1, n_all)

    for _ in range(n_relax):
        tree = cKDTree(coords)
        dists, nbrs = tree.query(coords[int_indices], k=k_q)
        new_int = coords[int_indices].copy()

        for local_i, global_i in enumerate(int_indices):
            p_i = coords[global_i]
            h_loc = _eval_spacing(p_i, h, h_func)
            r_target = 1.05 * h_loc
            disp = np.zeros(2, dtype=float)

            for d, j in zip(dists[local_i], nbrs[local_i]):
                if j == global_i or d <= 1e-12:
                    continue
                if d < r_target:
                    vec = p_i - coords[j]
                    disp += step * (r_target - d) * (vec / d)

            # Clamp step norm to prevent overshoot
            dnorm = float(np.linalg.norm(disp))
            max_step = 0.25 * h_loc
            if dnorm > max_step:
                disp *= max_step / dnorm

            cand = p_i + disp
            if float(domain.signed_distance(cand)) <= -bnd_margin_factor * h_loc:
                new_int[local_i] = cand

        coords[int_indices] = new_int

    return coords, vectors, is_boundary


def generate_cvt_lloyd_cloud(
    domain: Domain2D,
    h: float,
    h_func: Optional[SpacingFunc] = None,
    n_iter: int = 25,
    eval_grid_n: int = 180,
    bnd_margin_factor: float = 0.35,
    director_mode: str = "random",
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Discrete Centroidal Voronoi Tessellation (CVT) via Lloyd relaxation.

    Initialized from Slak--Kosec PDS for rapid convergence and matched node count,
    keeping PEC boundary nodes fixed at every iteration. When ``h_func`` is given,
    applies density weighting ``w(p) = h(p)^(-2)``.
    """
    coords, vectors, is_boundary = generate_slak_kosec_pds_cloud(
        domain=domain,
        h=h,
        h_func=h_func,
        director_mode=director_mode,
        seed=seed,
    )
    eval_pts = domain.sample_eval_grid(n_per_axis=eval_grid_n)
    if h_func is None:
        weights = np.ones(len(eval_pts), dtype=float)
    else:
        h_eval = np.array([_eval_spacing(p, h, h_func) for p in eval_pts], dtype=float)
        weights = 1.0 / (h_eval * h_eval)

    int_indices = np.where(~is_boundary)[0]
    n_nodes = len(coords)

    for _ in range(n_iter):
        tree = cKDTree(coords)
        _, owner = tree.query(eval_pts, k=1)

        w_sum = np.bincount(owner, weights=weights, minlength=n_nodes)
        sum_x = np.bincount(owner, weights=weights * eval_pts[:, 0], minlength=n_nodes)
        sum_y = np.bincount(owner, weights=weights * eval_pts[:, 1], minlength=n_nodes)

        has_pts = w_sum[int_indices] > 0.0
        active_int = int_indices[has_pts]
        centroids = np.column_stack(
            [sum_x[active_int] / w_sum[active_int], sum_y[active_int] / w_sum[active_int]]
        )
        if h_func is None:
            margins = bnd_margin_factor * h
        else:
            margins = np.array(
                [bnd_margin_factor * _eval_spacing(p, h, h_func) for p in centroids],
                dtype=float,
            )
        inside_ok = domain.signed_distance(centroids) <= -margins
        coords[active_int[inside_ok]] = centroids[inside_ok]

    return coords, vectors, is_boundary


# ---------------------------------------------------------------------------
# Geometric quality metrics
# ---------------------------------------------------------------------------


def compute_geometric_metrics(
    coords: np.ndarray,
    is_boundary: np.ndarray,
    domain: Domain2D,
    h_target: float,
    h_func: Optional[SpacingFunc] = None,
    eval_grid_n: int = 180,
) -> Dict[str, float]:
    """
    Compute standard scattered-data geometric quality metrics for a point cloud:
    fill distance ``h_X``, separation distance ``q_X``, mesh ratio ``rho_X``,
    nearest-neighbor CV, normalized minimum interior-to-boundary clearance, and
    (when ``h_func`` is supplied) spacing-normalized local mesh ratio ``rho_local``.
    """
    coords = np.asarray(coords, dtype=float)
    is_boundary = np.asarray(is_boundary, dtype=bool)
    int_coords = coords[~is_boundary]

    tree = cKDTree(coords)
    eval_pts = domain.sample_eval_grid(n_per_axis=eval_grid_n)
    d_fill, _ = tree.query(eval_pts, k=1)
    h_fill = float(np.max(d_fill))

    dists_nn, nbr_nn = tree.query(coords, k=2)
    nn_dists = dists_nn[:, 1]
    q_sep = 0.5 * float(np.min(nn_dists))
    rho_mesh = h_fill / q_sep if q_sep > 0.0 else float("inf")

    nn_mean = float(np.mean(nn_dists))
    nn_std = float(np.std(nn_dists))
    nn_cv = nn_std / nn_mean if nn_mean > 0.0 else float("inf")

    if len(int_coords) > 0:
        sdf_int = np.abs(domain.signed_distance(int_coords))
        if h_func is not None:
            h_int_vals = np.array([_eval_spacing(p, h_target, h_func) for p in int_coords], dtype=float)
            min_int_to_bnd = float(np.min(sdf_int / h_int_vals))
        else:
            min_int_to_bnd = float(np.min(sdf_int)) / float(h_target)
    else:
        min_int_to_bnd = 0.0

    out = {
        "n_total": int(len(coords)),
        "n_interior": int(np.sum(~is_boundary)),
        "n_boundary": int(np.sum(is_boundary)),
        "h_fill": h_fill,
        "q_sep": q_sep,
        "rho_mesh": rho_mesh,
        "nn_mean": nn_mean,
        "nn_std": nn_std,
        "nn_cv": nn_cv,
        "min_int_to_bnd_over_h": min_int_to_bnd,
    }

    if h_func is not None:
        h_eval = np.array([_eval_spacing(p, h_target, h_func) for p in eval_pts], dtype=float)
        h_fill_norm = float(np.max(d_fill / h_eval))
        h_nodes = np.array([_eval_spacing(p, h_target, h_func) for p in coords], dtype=float)
        h_pair = np.minimum(h_nodes, h_nodes[nbr_nn[:, 1]])
        q_sep_norm = 0.5 * float(np.min(nn_dists / h_pair))
        out["rho_local"] = h_fill_norm / q_sep_norm if q_sep_norm > 0.0 else float("inf")

    return out


__all__ = [
    "Domain2D",
    "RectDomain2D",
    "DiskDomain2D",
    "LShapeDomain2D",
    "StarfishDomain2D",
    "EccentricCoaxDomain2D",
    "make_corner_spacing_func",
    "assign_interior_directors",
    "generate_cartesian_cloud",
    "generate_hexagonal_cloud",
    "generate_qmc_cloud",
    "generate_slak_kosec_pds_cloud",
    "generate_pds_repulsion_cloud",
    "generate_cvt_lloyd_cloud",
    "compute_geometric_metrics",
]
