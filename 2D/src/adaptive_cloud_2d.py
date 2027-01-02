#!/usr/bin/env python3
"""
Adaptive node-cloud spacing field, quadtree quadrature, and iterative
refinement loop for 2D Vector Nodal Meshless Method (VNMM P1).

Integrates directly with:
- ``2D/src/node_cloud_generators_2d.py`` (via ``SpacingFunc`` callable)
- ``2D/src/director_generators_2d.py`` (``assign_directors``)
- ``2D/src/error_estimators_2d.py`` (``Residual_Jump`` and ``ZZ_grad``)
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from src.director_generators_2d import assign_directors, assign_directors_incremental
from src.error_estimators_2d import (
    doerfler_marking,
    estimate_residual_jump_error,
    estimate_zz_recovery_error,
    project_gauss_indicator_to_nodes,
    reconstruct_p1_stencil_fields,
)
from src.gauss_quadrature_2d import get_gauss_points_weights_1d
from src.node_cloud_generators_2d import (
    Domain2D,
    generate_pds_repulsion_cloud,
    generate_slak_kosec_pds_cloud,
)


def enforce_lipschitz_gradation(
    h_grid: np.ndarray,
    dx: float,
    dy: float,
    grad_limit: float = 0.28,
    n_sweeps: int = 3,
) -> np.ndarray:
    """
    Enforce ``|h(x) - h(y)| <= grad_limit * ||x - y||`` on a 2D regular grid
    without ever increasing any spacing value (propagates refinement outward).
    """
    h = np.array(h_grid, dtype=float, copy=True)
    nx, ny = h.shape
    gx = float(grad_limit * dx)
    gy = float(grad_limit * dy)
    gd = float(grad_limit * math.hypot(dx, dy))

    for _ in range(max(1, int(n_sweeps))):
        # Forward/backward x sweeps
        for i in range(1, nx):
            np.minimum(h[i, :], h[i - 1, :] + gx, out=h[i, :])
        for i in range(nx - 2, -1, -1):
            np.minimum(h[i, :], h[i + 1, :] + gx, out=h[i, :])

        # Forward/backward y sweeps
        for j in range(1, ny):
            np.minimum(h[:, j], h[:, j - 1] + gy, out=h[:, j])
        for j in range(ny - 2, -1, -1):
            np.minimum(h[:, j], h[:, j + 1] + gy, out=h[:, j])

        # 4-direction diagonal sweeps
        for i in range(1, nx):
            np.minimum(h[i, 1:], h[i - 1, :-1] + gd, out=h[i, 1:])
            np.minimum(h[i, :-1], h[i - 1, 1:] + gd, out=h[i, :-1])
        for i in range(nx - 2, -1, -1):
            np.minimum(h[i, 1:], h[i + 1, :-1] + gd, out=h[i, 1:])
            np.minimum(h[i, :-1], h[i + 1, 1:] + gd, out=h[i, :-1])

    return h


class AdaptiveSpacingField2D:
    """
    Fast O(1) bilinearly interpolated spacing field matching the scalar
    ``SpacingFunc`` interface expected by ``node_cloud_generators_2d.py``.
    """

    def __init__(
        self,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        h_grid: np.ndarray,
        h_min: float,
        h_max: float,
    ) -> None:
        self.xmin = float(xmin)
        self.xmax = float(xmax)
        self.ymin = float(ymin)
        self.ymax = float(ymax)
        self.h_grid = np.asarray(h_grid, dtype=float)
        self.nx, self.ny = self.h_grid.shape
        self.dx = (self.xmax - self.xmin) / max(self.nx - 1, 1)
        self.dy = (self.ymax - self.ymin) / max(self.ny - 1, 1)
        self.inv_dx = 1.0 / self.dx if self.dx > 0.0 else 0.0
        self.inv_dy = 1.0 / self.dy if self.dy > 0.0 else 0.0
        self.h_min = float(h_min)
        self.h_max = float(h_max)

    def __call__(self, p: np.ndarray) -> float:
        x = float(p[0])
        y = float(p[1])
        if x < self.xmin:
            x = self.xmin
        elif x > self.xmax:
            x = self.xmax
        if y < self.ymin:
            y = self.ymin
        elif y > self.ymax:
            y = self.ymax

        fx = (x - self.xmin) * self.inv_dx
        fy = (y - self.ymin) * self.inv_dy

        i0 = int(fx)
        j0 = int(fy)
        if i0 >= self.nx - 1:
            i0 = self.nx - 2
            tx = 1.0
        else:
            tx = fx - i0
        if j0 >= self.ny - 1:
            j0 = self.ny - 2
            ty = 1.0
        else:
            ty = fy - j0

        g = self.h_grid
        v00 = g[i0, j0]
        v10 = g[i0 + 1, j0]
        v01 = g[i0, j0 + 1]
        v11 = g[i0 + 1, j0 + 1]

        val = (
            (1.0 - tx) * (1.0 - ty) * v00
            + tx * (1.0 - ty) * v10
            + (1.0 - tx) * ty * v01
            + tx * ty * v11
        )
        if val < self.h_min:
            return self.h_min
        if val > self.h_max:
            return self.h_max
        return float(val)

    def eval_batch(self, pts: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        xs = np.clip(pts[:, 0], self.xmin, self.xmax)
        ys = np.clip(pts[:, 1], self.ymin, self.ymax)

        fx = (xs - self.xmin) * self.inv_dx
        fy = (ys - self.ymin) * self.inv_dy

        i0 = np.clip(np.floor(fx).astype(np.int64), 0, self.nx - 2)
        j0 = np.clip(np.floor(fy).astype(np.int64), 0, self.ny - 2)
        tx = np.clip(fx - i0, 0.0, 1.0)
        ty = np.clip(fy - j0, 0.0, 1.0)

        g = self.h_grid
        vals = (
            (1.0 - tx) * (1.0 - ty) * g[i0, j0]
            + tx * (1.0 - ty) * g[i0 + 1, j0]
            + (1.0 - tx) * ty * g[i0, j0 + 1]
            + tx * ty * g[i0 + 1, j0 + 1]
        )
        return np.clip(vals, self.h_min, self.h_max)

    @staticmethod
    def _padded_bbox(domain: Domain2D, pad_frac: float = 0.02) -> Tuple[float, float, float, float]:
        xmin, xmax, ymin, ymax = domain.bbox
        px = pad_frac * (xmax - xmin)
        py = pad_frac * (ymax - ymin)
        return xmin - px, xmax + px, ymin - py, ymax + py

    @classmethod
    def from_uniform(
        cls,
        domain: Domain2D,
        h: float,
        grid_n: int = 72,
    ) -> "AdaptiveSpacingField2D":
        xmin, xmax, ymin, ymax = cls._padded_bbox(domain)
        h = float(h)
        h_grid = np.full((grid_n, grid_n), h, dtype=float)
        return cls(xmin, xmax, ymin, ymax, h_grid, h_min=h, h_max=h)

    @classmethod
    def from_nodal_values(
        cls,
        domain: Domain2D,
        coords: np.ndarray,
        h_nodes: np.ndarray,
        h_min_floor: float,
        h_max_cap: float,
        grad_limit: float = 0.28,
        grid_n: int = 72,
        k_idw: int = 4,
    ) -> "AdaptiveSpacingField2D":
        coords = np.asarray(coords, dtype=float)
        h_nodes = np.clip(np.asarray(h_nodes, dtype=float), h_min_floor, h_max_cap)

        xmin, xmax, ymin, ymax = cls._padded_bbox(domain)
        xs = np.linspace(xmin, xmax, grid_n)
        ys = np.linspace(ymin, ymax, grid_n)
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        grid_pts = np.column_stack([xx.ravel(), yy.ravel()])

        k_use = min(int(k_idw), len(coords))
        tree = cKDTree(coords)
        dists, idx = tree.query(grid_pts, k=k_use)
        if k_use == 1:
            dists = dists[:, None]
            idx = idx[:, None]

        exact_hit = dists[:, 0] < 1e-12
        inv_d2 = 1.0 / np.maximum(dists, 1e-12) ** 2
        w_sum = np.sum(inv_d2, axis=1)
        h_flat = np.sum(inv_d2 * h_nodes[idx], axis=1) / w_sum
        if np.any(exact_hit):
            h_flat[exact_hit] = h_nodes[idx[exact_hit, 0]]

        h_grid = np.clip(h_flat.reshape((grid_n, grid_n)), h_min_floor, h_max_cap)
        dx = (xmax - xmin) / max(grid_n - 1, 1)
        dy = (ymax - ymin) / max(grid_n - 1, 1)
        h_grid = enforce_lipschitz_gradation(h_grid, dx, dy, grad_limit=grad_limit, n_sweeps=3)
        h_grid = np.clip(h_grid, h_min_floor, h_max_cap)

        return cls(
            xmin,
            xmax,
            ymin,
            ymax,
            h_grid,
            h_min=float(np.min(h_grid)),
            h_max=float(np.max(h_grid)),
        )


def update_spacing_field(
    domain: Domain2D,
    coords: np.ndarray,
    gauss_pts: np.ndarray,
    eta_gauss: np.ndarray,
    current_h_func: Optional[Callable[[np.ndarray], float]] = None,
    theta: float = 0.50,
    refine_factor: float = 0.74,
    r_min: float = 0.55,
    order_p: float = 1.0,
    grad_limit: float = 0.28,
    h_min_floor: float = 0.025,
    h_max_cap: Optional[float] = None,
    grid_n: int = 72,
) -> Tuple[AdaptiveSpacingField2D, Dict]:
    """
    Update the spatial target spacing field from a posteriori Gauss-point error
    indicators using conservative Voronoi nodal projection, Dörfler marking,
    and Lipschitz gradation smoothing.
    """
    coords = np.asarray(coords, dtype=float)
    if current_h_func is not None:
        if isinstance(current_h_func, AdaptiveSpacingField2D):
            h_old = current_h_func.eval_batch(coords)
        else:
            h_old = np.array([float(current_h_func(p)) for p in coords], dtype=float)
    else:
        tree = cKDTree(coords)
        k_nn = min(5, len(coords))
        dists, _ = tree.query(coords, k=k_nn)
        if k_nn > 1:
            h_old = np.mean(dists[:, 1:], axis=1)
        else:
            h_old = np.full(len(coords), h_min_floor, dtype=float)

    if h_max_cap is None:
        h_max_cap = float(np.max(h_old))
    h_max_cap = max(float(h_max_cap), float(h_min_floor))

    eta_nodes = project_gauss_indicator_to_nodes(gauss_pts, eta_gauss, coords)
    marked = doerfler_marking(eta_nodes, theta=theta)

    h_new = h_old.copy()
    if np.any(marked):
        eta_cut = max(float(np.min(eta_nodes[marked])), 1e-30)
        eta_m = np.maximum(eta_nodes[marked], 1e-30)
        exponent = 1.0 / (float(order_p) + 1.0)
        ratio = np.clip(
            float(refine_factor) * (eta_cut / eta_m) ** exponent,
            float(r_min),
            float(refine_factor),
        )
        h_new[marked] = h_old[marked] * ratio

    h_new = np.clip(h_new, h_min_floor, h_max_cap)

    field = AdaptiveSpacingField2D.from_nodal_values(
        domain=domain,
        coords=coords,
        h_nodes=h_new,
        h_min_floor=h_min_floor,
        h_max_cap=h_max_cap,
        grad_limit=grad_limit,
        grid_n=grid_n,
    )

    info = {
        "n_marked": int(np.sum(marked)),
        "frac_marked": float(np.mean(marked)),
        "h_min_target": float(field.h_min),
        "h_max_target": float(field.h_max),
        "marked": marked,
    }
    return field, info


# ---------------------------------------------------------------------------
# Adaptive quadtree Gauss-Legendre quadrature on box unions
# ---------------------------------------------------------------------------


def generate_adaptive_box_quadrature(
    boxes: Sequence[Tuple[float, float, float, float]],
    h_func: Optional[Callable[[np.ndarray], float]],
    min_sub: int = 6,
    max_depth: int = 4,
    cell_h_ratio: float = 1.25,
    points_per_dir: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate an exact-area composite quadtree Gauss-Legendre rule on a union of
    disjoint axis-aligned boxes ``[(x0, x1, y0, y1), ...]``.
    """
    xi_1d, w_1d = get_gauss_points_weights_1d(points_per_dir)
    leaves: List[Tuple[float, float, float, float]] = []

    def _subdivide(xa: float, xb: float, ya: float, yb: float, depth: int) -> None:
        if h_func is None or depth >= max_depth:
            leaves.append((xa, xb, ya, yb))
            return
        xm = 0.5 * (xa + xb)
        ym = 0.5 * (ya + yb)
        sample_pts = (
            (xa, ya),
            (xb, ya),
            (xa, yb),
            (xb, yb),
            (xm, ym),
        )
        h_cell_min = min(float(h_func(p)) for p in sample_pts)
        if max(xb - xa, yb - ya) > cell_h_ratio * max(h_cell_min, 1e-12):
            _subdivide(xa, xm, ya, ym, depth + 1)
            _subdivide(xm, xb, ya, ym, depth + 1)
            _subdivide(xa, xm, ym, yb, depth + 1)
            _subdivide(xm, xb, ym, yb, depth + 1)
        else:
            leaves.append((xa, xb, ya, yb))

    for x0, x1, y0, y1 in boxes:
        xe = np.linspace(float(x0), float(x1), min_sub + 1)
        ye = np.linspace(float(y0), float(y1), min_sub + 1)
        for j in range(min_sub):
            ya, yb = float(ye[j]), float(ye[j + 1])
            for i in range(min_sub):
                xa, xb = float(xe[i]), float(xe[i + 1])
                _subdivide(xa, xb, ya, yb, 0)

    n_leaf = len(leaves)
    ppd2 = points_per_dir * points_per_dir
    pts = np.empty((n_leaf * ppd2, 2), dtype=float)
    wts = np.empty(n_leaf * ppd2, dtype=float)

    k = 0
    for xa, xb, ya, yb in leaves:
        dx = xb - xa
        dy = yb - ya
        xc = 0.5 * (xa + xb)
        yc = 0.5 * (ya + yb)
        det_j = 0.25 * dx * dy
        for wi, xi in zip(w_1d, xi_1d):
            xg = xc + 0.5 * dx * xi
            for wj, eta in zip(w_1d, xi_1d):
                pts[k, 0] = xg
                pts[k, 1] = yc + 0.5 * dy * eta
                wts[k] = wi * wj * det_j
                k += 1

    return pts, wts


def generate_adaptive_lshape_quadrature(
    h_func: Optional[Callable[[np.ndarray], float]],
    half_size: float = 1.0,
    min_sub: int = 6,
    max_depth: int = 4,
    cell_h_ratio: float = 1.25,
    points_per_dir: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Adaptive quadtree Gauss-Legendre rule over the 3 quadrants of ``LShapeDomain2D``."""
    L = float(half_size)
    boxes = [(-L, 0.0, -L, 0.0), (0.0, L, -L, 0.0), (-L, 0.0, 0.0, L)]
    return generate_adaptive_box_quadrature(
        boxes=boxes,
        h_func=h_func,
        min_sub=min_sub,
        max_depth=max_depth,
        cell_h_ratio=cell_h_ratio,
        points_per_dir=points_per_dir,
    )


def generate_adaptive_rect_quadrature(
    h_func: Optional[Callable[[np.ndarray], float]],
    lx: float = 1.0,
    ly: float = 1.0,
    min_sub: int = 6,
    max_depth: int = 4,
    cell_h_ratio: float = 1.25,
    points_per_dir: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Adaptive quadtree Gauss-Legendre rule over ``[0, lx] x [0, ly]``."""
    boxes = [(0.0, float(lx), 0.0, float(ly))]
    return generate_adaptive_box_quadrature(
        boxes=boxes,
        h_func=h_func,
        min_sub=min_sub,
        max_depth=max_depth,
        cell_h_ratio=cell_h_ratio,
        points_per_dir=points_per_dir,
    )


# ---------------------------------------------------------------------------
# Local incremental refinement (boundary + advancing-front PDS + local color)
# ---------------------------------------------------------------------------


def _eval_h_scalar(p: np.ndarray, h_ref: float, h_func: Callable[[np.ndarray], float]) -> float:
    return max(float(h_func(p)), 1e-6 * float(h_ref))


def _refine_boundary_incremental(
    domain: Domain2D,
    old_b_coords: np.ndarray,
    old_b_tangents: np.ndarray,
    h_ref: float,
    h_func: Callable[[np.ndarray], float],
    bnd_sep_factor: float = 0.72,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Insert new exact on-boundary nodes without moving or removing old ones."""
    cand_c, cand_t = domain.boundary_nodes(h_ref, h_func=h_func)
    if len(cand_c) == 0:
        return np.zeros((0, 2), dtype=float), np.zeros((0, 2), dtype=float)

    acc_pts: List[np.ndarray] = [p for p in old_b_coords]
    acc_r: List[float] = [_eval_h_scalar(p, h_ref, h_func) for p in old_b_coords]

    rng = np.random.default_rng(seed)
    order = np.arange(len(cand_c))
    rng.shuffle(order)

    new_c: List[np.ndarray] = []
    new_t: List[np.ndarray] = []

    for idx in order:
        p = cand_c[idx]
        t = cand_t[idx]
        r_p = _eval_h_scalar(p, h_ref, h_func)
        ok = True
        for q, r_q in zip(acc_pts, acc_r):
            min_d = bnd_sep_factor * min(r_p, r_q)
            dx = float(p[0] - q[0])
            dy = float(p[1] - q[1])
            if dx * dx + dy * dy < min_d * min_d:
                ok = False
                break
        if ok:
            acc_pts.append(p)
            acc_r.append(r_p)
            new_c.append(p)
            new_t.append(t)

    if not new_c:
        return np.zeros((0, 2), dtype=float), np.zeros((0, 2), dtype=float)
    return np.asarray(new_c, dtype=float), np.asarray(new_t, dtype=float)


def refine_cloud_incremental(
    domain: Domain2D,
    coords_old: np.ndarray,
    vectors_old: np.ndarray,
    is_boundary_old: np.ndarray,
    h_func: Callable[[np.ndarray], float],
    h_ref: float,
    marked_nodes: Optional[np.ndarray] = None,
    k_candidates: int = 25,
    sep_factor: float = 0.90,
    bnd_sep_factor: float = 0.72,
    bnd_margin_factor: float = 0.45,
    n_relax: int = 8,
    relax_step: float = 0.16,
    k_relax: int = 6,
    director_strategy: str = "crossed_4color",
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    Locally refine an existing VNMM node cloud while strictly preserving all
    old node coordinates and old unit director vectors.

    Returns ``(coords, vectors, is_boundary, info)`` with cloud ordering
    ``[old_int, new_int, old_bnd, new_bnd]``.
    """
    coords_old = np.asarray(coords_old, dtype=float)
    vectors_old = np.asarray(vectors_old, dtype=float)
    is_boundary_old = np.asarray(is_boundary_old, dtype=bool)
    n_old = len(coords_old)

    old_int_idx = np.where(~is_boundary_old)[0]
    old_bnd_idx = np.where(is_boundary_old)[0]
    old_int_c = coords_old[old_int_idx]
    old_int_v = vectors_old[old_int_idx]
    old_bnd_c = coords_old[old_bnd_idx]
    old_bnd_v = vectors_old[old_bnd_idx]

    # 1. Incremental boundary refinement (exact tangents from domain)
    new_bnd_c, new_bnd_v = _refine_boundary_incremental(
        domain=domain,
        old_b_coords=old_bnd_c,
        old_b_tangents=old_bnd_v,
        h_ref=h_ref,
        h_func=h_func,
        bnd_sep_factor=bnd_sep_factor,
        seed=seed,
    )
    n_old_int = len(old_int_c)
    n_old_bnd = len(old_bnd_c)
    n_new_bnd = len(new_bnd_c)

    # 2. Build spatial hash grid seeded with all preserved old nodes + new boundary nodes
    if isinstance(h_func, AdaptiveSpacingField2D):
        h_min_est = max(float(h_func.h_min), 1e-6 * float(h_ref))
    else:
        samples = domain.sample_eval_grid(n_per_axis=60)
        h_min_est = max(float(np.min([float(h_func(p)) for p in samples])), 1e-6 * float(h_ref))

    cell_size = 0.5 * h_min_est
    xmin, xmax, ymin, ymax = domain.bbox
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)

    def _cell_key(x: float, y: float) -> Tuple[int, int]:
        return (int(math.floor((x - xmin) / cell_size)), int(math.floor((y - ymin) / cell_size)))

    pts: List[np.ndarray] = []
    radii: List[float] = []

    for p in coords_old:
        idx = len(pts)
        pts.append(p.copy())
        radii.append(_eval_h_scalar(p, h_ref, h_func))
        grid[_cell_key(float(p[0]), float(p[1]))].append(idx)

    new_bnd_seed_ids: List[int] = []
    for p in new_bnd_c:
        idx = len(pts)
        pts.append(p.copy())
        radii.append(_eval_h_scalar(p, h_ref, h_func))
        grid[_cell_key(float(p[0]), float(p[1]))].append(idx)
        new_bnd_seed_ids.append(idx)

    # 3. Determine active queue seeds: new boundary, marked old, or under-dense transition nodes
    old_tree = cKDTree(coords_old)
    k_nn = min(2, n_old)
    dists_nn, _ = old_tree.query(coords_old, k=k_nn)
    d_nn_old = dists_nn[:, 1] if k_nn > 1 else np.full(n_old, float(h_ref), dtype=float)

    seed_set = set(new_bnd_seed_ids)
    for i in range(n_old):
        if marked_nodes is not None and bool(marked_nodes[i]):
            seed_set.add(i)
        elif d_nn_old[i] > 1.25 * radii[i]:
            seed_set.add(i)

    rng = np.random.default_rng(seed + 17)
    queue: List[int] = list(seed_set)
    rng.shuffle(queue)

    angles_base = np.linspace(0.0, 2.0 * math.pi, k_candidates, endpoint=False)
    n_seed_total = len(pts)
    q_head = 0

    while q_head < len(queue):
        cur_idx = queue[q_head]
        q_head += 1

        px, py = float(pts[cur_idx][0]), float(pts[cur_idx][1])
        r_cur = radii[cur_idx]

        phi0 = rng.uniform(0.0, 2.0 * math.pi)
        ang = angles_base + phi0
        cand_x = px + r_cur * np.cos(ang)
        cand_y = py + r_cur * np.sin(ang)

        for cx, cy in zip(cand_x, cand_y):
            if cx <= xmin or cx >= xmax or cy <= ymin or cy >= ymax:
                continue
            c = np.array([cx, cy], dtype=float)
            r_c = _eval_h_scalar(c, h_ref, h_func)
            if float(domain.signed_distance(c)) > -bnd_margin_factor * r_c:
                continue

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
                        qx, qy = float(pts[j][0]), float(pts[j][1])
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

    n_new_int = len(pts) - n_seed_total
    if n_new_int > 0:
        new_int_c = np.asarray(pts[n_seed_total:], dtype=float).reshape(-1, 2)
    else:
        new_int_c = np.zeros((0, 2), dtype=float)

    # 4. Package cloud as [old_int, new_int, old_bnd, new_bnd]
    n_total = n_old_int + n_new_int + n_old_bnd + n_new_bnd
    coords = np.empty((n_total, 2), dtype=float)
    vectors = np.zeros((n_total, 2), dtype=float)
    is_boundary = np.zeros(n_total, dtype=bool)
    is_new_interior = np.zeros(n_total, dtype=bool)
    is_new_node = np.zeros(n_total, dtype=bool)

    s0 = 0
    s1 = s0 + n_old_int
    s2 = s1 + n_new_int
    s3 = s2 + n_old_bnd
    s4 = s3 + n_new_bnd

    if n_old_int > 0:
        coords[s0:s1] = old_int_c
        vectors[s0:s1] = old_int_v
    if n_new_int > 0:
        coords[s1:s2] = new_int_c
        is_new_interior[s1:s2] = True
        is_new_node[s1:s2] = True
    if n_old_bnd > 0:
        coords[s2:s3] = old_bnd_c
        vectors[s2:s3] = old_bnd_v
        is_boundary[s2:s3] = True
    if n_new_bnd > 0:
        coords[s3:s4] = new_bnd_c
        vectors[s3:s4] = new_bnd_v
        is_boundary[s3:s4] = True
        is_new_node[s3:s4] = True

    old_to_new_indices = np.empty(n_old, dtype=np.int64)
    if n_old_int > 0:
        old_to_new_indices[old_int_idx] = np.arange(s0, s1, dtype=np.int64)
    if n_old_bnd > 0:
        old_to_new_indices[old_bnd_idx] = np.arange(s2, s3, dtype=np.int64)

    # 5. Lightweight local repulsion strictly on newly inserted interior nodes
    if n_new_int > 0 and n_relax > 0:
        new_int_ids = np.arange(s1, s2, dtype=np.int64)
        k_q = min(k_relax + 1, n_total)
        for _ in range(n_relax):
            tree = cKDTree(coords)
            dists, nbrs = tree.query(coords[new_int_ids], k=k_q)
            if k_q == 1:
                dists = dists[:, None]
                nbrs = nbrs[:, None]
            updated = coords[new_int_ids].copy()

            for local_i, global_i in enumerate(new_int_ids):
                p_i = coords[global_i]
                h_loc = _eval_h_scalar(p_i, h_ref, h_func)
                r_target = 1.05 * h_loc
                disp = np.zeros(2, dtype=float)

                for d, j in zip(dists[local_i], nbrs[local_i]):
                    if j == global_i or d <= 1e-12:
                        continue
                    if d < r_target:
                        vec = p_i - coords[j]
                        disp += relax_step * (r_target - d) * (vec / d)

                dnorm = float(np.linalg.norm(disp))
                max_step = 0.25 * h_loc
                if dnorm > max_step:
                    disp *= max_step / dnorm

                cand = p_i + disp
                if float(domain.signed_distance(cand)) <= -bnd_margin_factor * h_loc:
                    updated[local_i] = cand

            coords[new_int_ids] = updated

    # 6. Incremental director assignment (preserves all old interior & boundary directors)
    if n_new_int > 0:
        vectors = assign_directors_incremental(
            coords=coords,
            vectors=vectors,
            is_boundary=is_boundary,
            is_new_interior=is_new_interior,
            strategy=director_strategy,
            domain=domain,
            k_nn=6,
            seed=seed,
        )

    info = {
        "n_old": int(n_old),
        "n_new_interior": int(n_new_int),
        "n_new_boundary": int(n_new_bnd),
        "preserved_frac": float(n_old / max(n_total, 1)),
        "is_new_node": is_new_node,
        "is_new_interior": is_new_interior,
        "old_to_new_indices": old_to_new_indices,
    }
    return coords, vectors, is_boundary, info


# ---------------------------------------------------------------------------
# Iterative adaptive refinement loop
# ---------------------------------------------------------------------------


def run_adaptive_loop(
    domain: Domain2D,
    solve_and_eval_fn: Callable,
    estimator: str = "Residual_Jump",
    h_init: float = 0.18,
    n_iters: int = 6,
    n_max_nodes: int = 950,
    theta: float = 0.50,
    refine_factor: float = 0.74,
    r_min: float = 0.55,
    grad_limit: float = 0.28,
    h_min_floor: float = 0.025,
    generator: str = "pds_rep",
    refinement_mode: str = "global_regen",
    director_strategy: str = "crossed_4color",
    n_relax: int = 12,
    seed: int = 42,
) -> Dict:
    """
    Execute an iterative adaptive node-cloud loop:
      generate/refine cloud -> assign directors -> solve -> estimate error -> update h_func.

    ``refinement_mode`` selects between:
    - ``'global_regen'`` (default): regenerate full cloud from ``h_func`` every step.
    - ``'incremental'``: preserve all previous nodes and directors, inserting new
      boundary/interior nodes locally via ``refine_cloud_incremental``.
    """
    if estimator not in ("Residual_Jump", "ZZ_grad"):
        raise ValueError(f"Unsupported estimator '{estimator}'. Use 'Residual_Jump' or 'ZZ_grad'.")
    if generator not in ("pds_rep", "pds"):
        raise ValueError(f"Unsupported generator '{generator}'. Use 'pds_rep' or 'pds'.")
    if refinement_mode not in ("global_regen", "incremental"):
        raise ValueError(
            f"Unsupported refinement_mode '{refinement_mode}'. Use 'global_regen' or 'incremental'."
        )

    h_func = AdaptiveSpacingField2D.from_uniform(domain, h_init)
    history: List[Dict] = []
    final_cloud = None
    prev_coords = None
    prev_vecs = None
    prev_is_b = None
    last_marked = None
    node_birth_iter = None

    for it in range(n_iters):
        t0 = time.perf_counter()
        t_gen0 = time.perf_counter()

        if refinement_mode == "incremental" and it > 0:
            coords, vecs, is_b, ref_info = refine_cloud_incremental(
                domain=domain,
                coords_old=prev_coords,
                vectors_old=prev_vecs,
                is_boundary_old=prev_is_b,
                h_func=h_func,
                h_ref=h_init,
                marked_nodes=last_marked,
                n_relax=min(n_relax, 8),
                director_strategy=director_strategy,
                seed=seed + it,
            )
            new_birth = np.full(len(coords), int(it), dtype=np.int64)
            new_birth[ref_info["old_to_new_indices"]] = node_birth_iter
            node_birth_iter = new_birth
            n_new_int = ref_info["n_new_interior"]
            n_new_bnd = ref_info["n_new_boundary"]
            preserved_frac = ref_info["preserved_frac"]
        else:
            if generator == "pds_rep":
                coords, v_ref, is_b = generate_pds_repulsion_cloud(
                    domain,
                    h=h_init,
                    h_func=h_func,
                    n_relax=n_relax,
                    director_mode="random",
                    seed=seed + it,
                )
            else:
                coords, v_ref, is_b = generate_slak_kosec_pds_cloud(
                    domain,
                    h=h_init,
                    h_func=h_func,
                    director_mode="random",
                    seed=seed + it,
                )

            vecs = assign_directors(
                coords,
                is_b,
                v_ref,
                strategy=director_strategy,
                domain=domain,
                seed=seed + it,
            )
            node_birth_iter = np.full(len(coords), int(it), dtype=np.int64)
            n_new_int = int(np.sum(~is_b))
            n_new_bnd = int(np.sum(is_b))
            preserved_frac = 0.0

        t_cloud_gen = time.perf_counter() - t_gen0

        sol = solve_and_eval_fn(coords, vecs, is_b, h_func, it)
        gp = np.asarray(sol["gp"], dtype=float)
        gw = np.asarray(sol["gw"], dtype=float)
        e_full = np.asarray(sol["e_full"], dtype=float)
        gd = sol["gd"]
        s_div = float(sol.get("s_div", 1.0))
        lam = float(sol.get("lam", 0.0))
        rhs_fn = sol.get("rhs_fn", None)

        fd = reconstruct_p1_stencil_fields(coords, vecs, e_full, gd)
        if estimator == "Residual_Jump":
            est_out = estimate_residual_jump_error(
                gp, gw, fd, domain=domain, lam=lam, rhs_fn=rhs_fn, s_div=s_div
            )
        else:
            est_out = estimate_zz_recovery_error(gp, gw, fd, domain=domain, s_div=s_div)

        eta = est_out["eta_energy"]
        total_eta = float(np.sqrt(np.sum(eta ** 2)))
        dt = time.perf_counter() - t0

        stats = sol.get("stats", {})
        n_gauss = len(gp)
        fb_pct = 100.0 * float(stats.get("n_fallback", 0)) / max(int(stats.get("n_gauss", n_gauss)), 1)

        rec = {
            "iter": int(it),
            "n_nodes": int(len(coords)),
            "n_gauss": int(n_gauss),
            "n_new_interior": int(n_new_int),
            "n_new_boundary": int(n_new_bnd),
            "preserved_frac": float(preserved_frac),
            "h_min": float(h_func.h_min),
            "h_max": float(h_func.h_max),
            "total_eta": total_eta,
            "cond_median": float(np.median(fd["cond_hat"])),
            "fallback_pct": fb_pct,
            "t_cloud_gen_s": float(t_cloud_gen),
            "time_s": float(dt),
        }
        rec.update(sol.get("eval_metrics", {}))
        history.append(rec)
        final_cloud = (coords, vecs, is_b)
        prev_coords, prev_vecs, prev_is_b = coords, vecs, is_b

        if it == n_iters - 1 or len(coords) >= n_max_nodes:
            break

        h_func, upd_info = update_spacing_field(
            domain=domain,
            coords=coords,
            gauss_pts=gp,
            eta_gauss=eta,
            current_h_func=h_func,
            theta=theta,
            refine_factor=refine_factor,
            r_min=r_min,
            grad_limit=grad_limit,
            h_min_floor=h_min_floor,
            h_max_cap=h_init,
        )
        last_marked = upd_info.pop("marked", None)
        rec["update_info"] = upd_info

    return {
        "estimator": estimator,
        "refinement_mode": refinement_mode,
        "history": history,
        "final_cloud": final_cloud,
        "final_h_func": h_func,
        "final_birth_iter": node_birth_iter,
    }
