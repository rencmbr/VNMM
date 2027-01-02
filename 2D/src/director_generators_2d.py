#!/usr/bin/env python3
"""
director_generators_2d.py
=========================
Interior unit vector-director assignment strategies for the 2D Vector Nodal
Meshless Method (VNMM, complete linear basis P1).

All strategies strictly preserve the pre-assigned PEC boundary/interface
tangential directors on nodes with ``is_boundary == True``, and assign unit
direction vectors ``(tx, ty)`` to interior nodes.

Implemented strategies:
1. ``random``           : uniform random angle in [0, pi)
2. ``binary_2color``    : greedy spatial 2-coloring in {45, 135} deg
3. ``crossed_4color``   : greedy spatial 4-coloring in {0, 45, 90, 135} deg
4. ``golden_angle``     : BFS spatial traversal with golden-angle increments
5. ``sdf_alternating``  : boundary-aligned normal/tangent greedy alternation
6. ``nematic_relax``    : closed-form antiferromagnetic nematic relaxation
7. ``det_greedy``       : vectorized local |det(A_hat)|-maximizing ascent
"""

from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional

import numpy as np
from scipy.spatial import cKDTree


DIRECTOR_STRATEGIES = (
    "random",
    "binary_2color",
    "crossed_4color",
    "golden_angle",
    "sdf_alternating",
    "nematic_relax",
    "det_greedy",
    "crossed4_nematic",
    "crossed4_det_greedy",
)


def _normalize_rows(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms > 0.0, norms, 1.0)


def _boundary_4rosy_angle(
    vectors: np.ndarray,
    is_boundary: np.ndarray,
    min_coherence: float = 0.25,
) -> float:
    """Compute dominant 4-RoSy (cross-field) boundary orientation in [0, pi/2).

    Evaluates z_4 = sum_{j in V_bnd} exp(i * 4 * theta_j). Orthogonal rectilinear
    walls at theta_0 and theta_0 + pi/2 add constructively, recovering
    theta_ref = (1/4) atan2(Im z_4, Re z_4) (mod pi/2). For isotropic curved
    boundaries with |z_4| / |V_bnd| < min_coherence, returns 0.0.
    """
    bnd_vecs = vectors[is_boundary]
    if len(bnd_vecs) == 0:
        return 0.0
    thetas = np.arctan2(bnd_vecs[:, 1], bnd_vecs[:, 0])
    z4_re = float(np.sum(np.cos(4.0 * thetas)))
    z4_im = float(np.sum(np.sin(4.0 * thetas)))
    coherence = math.hypot(z4_re, z4_im) / float(len(bnd_vecs))
    if coherence < min_coherence:
        return 0.0
    theta_ref = (0.25 * math.atan2(z4_im, z4_re)) % (0.5 * math.pi)
    if abs(theta_ref - 0.5 * math.pi) < 1e-12 or abs(theta_ref) < 1e-12:
        theta_ref = 0.0
    return theta_ref


def _bfs_interior_order(coords: np.ndarray, is_boundary: np.ndarray, k_nn: int = 6, seed: int = 42) -> List[int]:
    """Return a connected spatial traversal order over interior node indices."""
    int_idx = np.where(~is_boundary)[0]
    if len(int_idx) == 0:
        return []

    tree = cKDTree(coords)
    k_q = min(k_nn + 1, len(coords))
    _, nbrs = tree.query(coords, k=k_q)

    # Start from the interior node closest to the interior centroid
    centroid = np.mean(coords[int_idx], axis=0)
    rng = np.random.default_rng(seed)
    dists_c = np.linalg.norm(coords[int_idx] - centroid[None, :], axis=1)
    start_node = int(int_idx[int(np.argmin(dists_c))])

    visited = np.zeros(len(coords), dtype=bool)
    order: List[int] = []
    q = deque([start_node])
    visited[start_node] = True

    while q:
        u = q.popleft()
        if not is_boundary[u]:
            order.append(u)
        neigh = list(nbrs[u, 1:])
        for v in neigh:
            vi = int(v)
            if not visited[vi] and not is_boundary[vi]:
                visited[vi] = True
                q.append(vi)

    # Catch any disconnected interior components
    if len(order) < len(int_idx):
        rem = [int(i) for i in int_idx if not visited[i]]
        rng.shuffle(rem)
        order.extend(rem)

    return order


def _greedy_palette_coloring(
    coords: np.ndarray,
    vectors: np.ndarray,
    is_boundary: np.ndarray,
    palette_angles_rad: np.ndarray,
    k_nn: int = 6,
    seed: int = 42,
) -> np.ndarray:
    """Assign directors from a discrete angle palette to minimize weighted (t_i . t_j)^2."""
    n = len(coords)
    assigned = is_boundary.copy()
    palette_vecs = np.column_stack([np.cos(palette_angles_rad), np.sin(palette_angles_rad)])

    tree = cKDTree(coords)
    k_q = min(k_nn + 1, n)
    dists, nbrs = tree.query(coords, k=k_q)
    order = _bfs_interior_order(coords, is_boundary, k_nn=k_nn, seed=seed)

    for i in order:
        neigh_idx = nbrs[i, 1:]
        neigh_d = dists[i, 1:]
        mask = assigned[neigh_idx]
        if not np.any(mask):
            vectors[i] = palette_vecs[0]
            assigned[i] = True
            continue
        act_j = neigh_idx[mask]
        w = 1.0 / np.maximum(neigh_d[mask] ** 2, 1e-12)
        t_j = vectors[act_j]  # (m, 2)
        dots = palette_vecs @ t_j.T  # (p, m)
        energies = (dots * dots) @ w  # (p,)
        best = int(np.argmin(energies))
        vectors[i] = palette_vecs[best]
        assigned[i] = True

    return vectors


def _estimate_boundary_normals(
    coords: np.ndarray,
    is_boundary: np.ndarray,
    domain=None,
) -> np.ndarray:
    """Estimate unit outward boundary normals for interior nodes via SDF gradient."""
    int_idx = np.where(~is_boundary)[0]
    normals = np.zeros((len(coords), 2), dtype=float)
    if len(int_idx) == 0:
        return normals

    pts = coords[int_idx]
    eps = 1e-4

    if domain is not None and hasattr(domain, "signed_distance"):
        gx = (
            domain.signed_distance(pts + np.array([eps, 0.0]))
            - domain.signed_distance(pts - np.array([eps, 0.0]))
        ) / (2.0 * eps)
        gy = (
            domain.signed_distance(pts + np.array([0.0, eps]))
            - domain.signed_distance(pts - np.array([0.0, eps]))
        ) / (2.0 * eps)
        grad = np.column_stack([gx, gy])
        gnorm = np.linalg.norm(grad, axis=1)
        valid = gnorm > 1e-8
        normals[int_idx[valid]] = grad[valid] / gnorm[valid, None]
        fallback_mask = ~valid
    else:
        fallback_mask = np.ones(len(int_idx), dtype=bool)

    if np.any(fallback_mask):
        bnd_idx = np.where(is_boundary)[0]
        if len(bnd_idx) > 0:
            btree = cKDTree(coords[bnd_idx])
            fb_pts = pts[fallback_mask]
            _, nearest = btree.query(fb_pts, k=1)
            diff = coords[bnd_idx[nearest]] - fb_pts
            dn = np.linalg.norm(diff, axis=1)
            ok = dn > 1e-12
            res = np.tile(np.array([[1.0, 0.0]]), (len(fb_pts), 1))
            res[ok] = diff[ok] / dn[ok, None]
            normals[int_idx[fallback_mask]] = res
        else:
            normals[int_idx[fallback_mask]] = np.array([1.0, 0.0])

    return normals


def _assign_sdf_alternating(
    coords: np.ndarray,
    vectors: np.ndarray,
    is_boundary: np.ndarray,
    domain=None,
    k_nn: int = 6,
    seed: int = 42,
) -> np.ndarray:
    """Greedily pick local boundary normal or tangent to minimize neighbor overlap."""
    normals = _estimate_boundary_normals(coords, is_boundary, domain=domain)
    tangents = np.column_stack([-normals[:, 1], normals[:, 0]])
    assigned = is_boundary.copy()

    tree = cKDTree(coords)
    k_q = min(k_nn + 1, len(coords))
    dists, nbrs = tree.query(coords, k=k_q)
    order = _bfs_interior_order(coords, is_boundary, k_nn=k_nn, seed=seed)

    for i in order:
        cands = np.vstack([normals[i], tangents[i]])
        neigh_idx = nbrs[i, 1:]
        neigh_d = dists[i, 1:]
        mask = assigned[neigh_idx]
        if not np.any(mask):
            vectors[i] = cands[0]
            assigned[i] = True
            continue
        act_j = neigh_idx[mask]
        w = 1.0 / np.maximum(neigh_d[mask] ** 2, 1e-12)
        dots = cands @ vectors[act_j].T
        energies = (dots * dots) @ w
        vectors[i] = cands[int(np.argmin(energies))]
        assigned[i] = True

    return vectors


def _assign_nematic_relax(
    coords: np.ndarray,
    vectors: np.ndarray,
    is_boundary: np.ndarray,
    k_nn: int = 6,
    n_iter: int = 15,
    seed: int = 42,
    init_vectors: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Antiferromagnetic nematic relaxation via exact closed-form 2x2 eigendecomposition.

    Each Gauss--Seidel step sets interior director t_i to the unit eigenvector of
    the SMALLEST eigenvalue of S_i = sum_{j in N_k(i)} w_ij t_j t_j^T, monotonically
    decreasing the local overlap energy E = sum w_ij (t_i . t_j)^2 while keeping
    boundary directors strictly fixed.
    """
    rng = np.random.default_rng(seed)
    int_idx = np.where(~is_boundary)[0]
    if len(int_idx) == 0:
        return vectors

    # Warm-start or random initialization for interior nodes
    if init_vectors is not None:
        vectors[int_idx] = _normalize_rows(init_vectors[int_idx])
    else:
        theta0 = rng.uniform(0.0, math.pi, size=len(int_idx))
        vectors[int_idx] = np.column_stack([np.cos(theta0), np.sin(theta0)])

    tree = cKDTree(coords)
    k_q = min(k_nn + 1, len(coords))
    dists, nbrs = tree.query(coords, k=k_q)
    nbr_idx = nbrs[:, 1:]
    weights = 1.0 / np.maximum(dists[:, 1:] ** 2, 1e-12)

    order = int_idx.copy()
    for _ in range(n_iter):
        rng.shuffle(order)
        for i in order:
            j_arr = nbr_idx[i]
            w_arr = weights[i]
            tj = vectors[j_arr]
            s00 = float(np.sum(w_arr * tj[:, 0] * tj[:, 0]))
            s11 = float(np.sum(w_arr * tj[:, 1] * tj[:, 1]))
            s01 = float(np.sum(w_arr * tj[:, 0] * tj[:, 1]))
            # Angle of largest eigenvector of 2x2 symmetric S, shifted by pi/2 -> smallest
            theta_max = 0.5 * math.atan2(2.0 * s01, s00 - s11)
            theta_min = theta_max + 0.5 * math.pi
            vectors[i, 0] = math.cos(theta_min)
            vectors[i, 1] = math.sin(theta_min)

    return vectors


def _assign_det_greedy(
    coords: np.ndarray,
    vectors: np.ndarray,
    is_boundary: np.ndarray,
    n_sweeps: int = 4,
    n_angles: int = 18,
    seed: int = 42,
    init_vectors: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Vectorized local |det(A_hat)|-maximizing coordinate ascent over interior directors.

    Precomputes each node's 6-NN dimensionless placement coordinates and updates
    each interior director in Gauss--Seidel order over ``n_angles`` candidates in
    [0, pi) to maximize sum_{s containing i} log(max(|det(A_hat_s)|, 1e-12)).
    """
    n = len(coords)
    int_idx = np.where(~is_boundary)[0]
    if len(int_idx) == 0 or n < 6:
        return vectors

    rng = np.random.default_rng(seed)
    if init_vectors is not None:
        vectors[int_idx] = _normalize_rows(init_vectors[int_idx])
    else:
        theta0 = rng.uniform(0.0, math.pi, size=len(int_idx))
        vectors[int_idx] = np.column_stack([np.cos(theta0), np.sin(theta0)])

    cand_angles = np.linspace(0.0, math.pi, n_angles, endpoint=False)
    cand_tx = np.cos(cand_angles)
    cand_ty = np.sin(cand_angles)

    # Local 6-node stencils centered on every node
    tree = cKDTree(coords)
    dists, stencils = tree.query(coords, k=6)  # (N, 6)
    h_eff = np.mean(dists, axis=1)
    h_eff = np.where(h_eff > 1e-14, h_eff, 1.0)
    local_xy = coords[stencils] - coords[:, None, :]  # (N, 6, 2)
    dx_all = local_xy[:, :, 0] / h_eff[:, None]       # (N, 6)
    dy_all = local_xy[:, :, 1] / h_eff[:, None]       # (N, 6)

    # Reverse adjacency: interior node i -> list of (stencil_idx, local_slot)
    rev_stencils: List[List[int]] = [[] for _ in range(n)]
    rev_slots: List[List[int]] = [[] for _ in range(n)]
    for s_idx in range(n):
        for slot in range(6):
            node_g = int(stencils[s_idx, slot])
            if not is_boundary[node_g]:
                rev_stencils[node_g].append(s_idx)
                rev_slots[node_g].append(slot)

    order = int_idx.copy()
    for _ in range(n_sweeps):
        rng.shuffle(order)
        for i in order:
            s_list = rev_stencils[i]
            if not s_list:
                continue
            slot_list = rev_slots[i]
            m_s = len(s_list)

            # Build base (m_s, 6, 6) dimensionless matrices for stencils touching node i
            st_nodes = stencils[s_list]            # (m_s, 6)
            dx_s = dx_all[s_list]                  # (m_s, 6)
            dy_s = dy_all[s_list]                  # (m_s, 6)
            tx_s = vectors[st_nodes, 0]            # (m_s, 6)
            ty_s = vectors[st_nodes, 1]            # (m_s, 6)

            A_base = np.empty((m_s, 6, 6), dtype=float)
            A_base[:, :, 0] = tx_s
            A_base[:, :, 1] = ty_s
            A_base[:, :, 2] = dx_s * tx_s
            A_base[:, :, 3] = dy_s * tx_s
            A_base[:, :, 4] = dx_s * ty_s
            A_base[:, :, 5] = dy_s * ty_s

            # Broadcast to (n_angles, m_s, 6, 6) and overwrite node i's row
            A_batch = np.broadcast_to(A_base, (n_angles, m_s, 6, 6)).copy()
            s_range = np.arange(m_s)
            slots_arr = np.asarray(slot_list, dtype=int)
            dx_i = dx_s[s_range, slots_arr][None, :]  # (1, m_s)
            dy_i = dy_s[s_range, slots_arr][None, :]  # (1, m_s)
            ctx = cand_tx[:, None]                    # (n_angles, 1)
            cty = cand_ty[:, None]                    # (n_angles, 1)

            A_batch[:, s_range, slots_arr, 0] = ctx
            A_batch[:, s_range, slots_arr, 1] = cty
            A_batch[:, s_range, slots_arr, 2] = dx_i * ctx
            A_batch[:, s_range, slots_arr, 3] = dy_i * ctx
            A_batch[:, s_range, slots_arr, 4] = dx_i * cty
            A_batch[:, s_range, slots_arr, 5] = dy_i * cty

            abs_dets = np.abs(np.linalg.det(A_batch))  # (n_angles, m_s)
            scores = np.sum(np.log(np.maximum(abs_dets, 1e-12)), axis=1)
            best_a = int(np.argmax(scores))
            vectors[i, 0] = cand_tx[best_a]
            vectors[i, 1] = cand_ty[best_a]

    return vectors


def assign_directors(
    coords: np.ndarray,
    is_boundary: np.ndarray,
    boundary_vectors: np.ndarray,
    strategy: str = "nematic_relax",
    domain=None,
    seed: int = 42,
    k_nn: int = 6,
    n_iter: Optional[int] = None,
    align_boundary_frame: bool = False,
) -> np.ndarray:
    """
    Assign unit vector directors to interior nodes while strictly preserving
    ``boundary_vectors`` on all nodes where ``is_boundary`` is True.

    Parameters
    ----------
    coords : (N, 2) float ndarray
    is_boundary : (N,) bool ndarray
    boundary_vectors : (N_bnd, 2) or (N, 2) float ndarray
        Exact unit tangent vectors on boundary nodes.
    strategy : str
        One of ``DIRECTOR_STRATEGIES``.
    domain : Domain2D, optional
        Used by ``sdf_alternating`` for SDF gradient normals.
    seed : int
        Random seed for stochastic initialization/tie-breaking.
    align_boundary_frame : bool, optional
        If True, rotate discrete palettes (``binary_2color``, ``crossed_4color``,
        and warm-started hybrids) by the dominant 4-RoSy boundary-tangent angle
        theta_ref to guarantee rotational equivariance on rotated rectilinear
        geometries (default False).
    """
    coords = np.asarray(coords, dtype=float)
    is_boundary = np.asarray(is_boundary, dtype=bool)
    n = len(coords)
    vectors = np.zeros((n, 2), dtype=float)

    b_vecs = np.asarray(boundary_vectors, dtype=float)
    if len(b_vecs) == n:
        vectors[is_boundary] = _normalize_rows(b_vecs[is_boundary])
    elif len(b_vecs) == int(np.sum(is_boundary)):
        vectors[is_boundary] = _normalize_rows(b_vecs)
    else:
        raise ValueError("boundary_vectors must have length N or sum(is_boundary).")

    st = strategy.lower()
    if st == "random":
        rng = np.random.default_rng(seed)
        int_idx = np.where(~is_boundary)[0]
        theta = rng.uniform(0.0, math.pi, size=len(int_idx))
        vectors[int_idx] = np.column_stack([np.cos(theta), np.sin(theta)])
        return _normalize_rows(vectors)

    theta_ref = _boundary_4rosy_angle(vectors, is_boundary) if align_boundary_frame else 0.0

    if st == "binary_2color":
        pal = np.deg2rad([45.0, 135.0]) + theta_ref
        return _normalize_rows(_greedy_palette_coloring(coords, vectors, is_boundary, pal, k_nn=k_nn, seed=seed))

    if st == "crossed_4color":
        pal = np.deg2rad([0.0, 45.0, 90.0, 135.0]) + theta_ref
        return _normalize_rows(_greedy_palette_coloring(coords, vectors, is_boundary, pal, k_nn=k_nn, seed=seed))

    if st == "palette_6color":
        pal = np.linspace(0.0, math.pi, 6, endpoint=False) + theta_ref
        return _normalize_rows(_greedy_palette_coloring(coords, vectors, is_boundary, pal, k_nn=k_nn, seed=seed))

    if st == "palette_8color":
        pal = np.linspace(0.0, math.pi, 8, endpoint=False) + theta_ref
        return _normalize_rows(_greedy_palette_coloring(coords, vectors, is_boundary, pal, k_nn=k_nn, seed=seed))

    if st == "golden_angle":
        order = _bfs_interior_order(coords, is_boundary, k_nn=k_nn, seed=seed)
        phi = 0.5 * (1.0 + math.sqrt(5.0))
        d_theta = math.pi / phi
        rng = np.random.default_rng(seed)
        theta0 = float(rng.uniform(0.0, math.pi))
        for k, idx in enumerate(order):
            ang = (theta0 + k * d_theta) % math.pi
            vectors[idx, 0] = math.cos(ang)
            vectors[idx, 1] = math.sin(ang)
        return _normalize_rows(vectors)

    if st == "sdf_alternating":
        return _normalize_rows(_assign_sdf_alternating(coords, vectors, is_boundary, domain=domain, k_nn=k_nn, seed=seed))

    if st == "nematic_relax":
        iters = 15 if n_iter is None else int(n_iter)
        return _normalize_rows(_assign_nematic_relax(coords, vectors, is_boundary, k_nn=k_nn, n_iter=iters, seed=seed))

    if st == "det_greedy":
        sweeps = 4 if n_iter is None else int(n_iter)
        return _normalize_rows(_assign_det_greedy(coords, vectors, is_boundary, n_sweeps=sweeps, seed=seed))

    if st == "crossed4_nematic":
        pal = np.deg2rad([0.0, 45.0, 90.0, 135.0]) + theta_ref
        v0 = _greedy_palette_coloring(coords, vectors.copy(), is_boundary, pal, k_nn=k_nn, seed=seed)
        iters = 8 if n_iter is None else int(n_iter)
        return _normalize_rows(_assign_nematic_relax(coords, vectors, is_boundary, k_nn=k_nn, n_iter=iters, seed=seed, init_vectors=v0))

    if st == "crossed4_det_greedy":
        pal = np.deg2rad([0.0, 45.0, 90.0, 135.0]) + theta_ref
        v0 = _greedy_palette_coloring(coords, vectors.copy(), is_boundary, pal, k_nn=k_nn, seed=seed)
        sweeps = 3 if n_iter is None else int(n_iter)
        return _normalize_rows(_assign_det_greedy(coords, vectors, is_boundary, n_sweeps=sweeps, seed=seed, init_vectors=v0))

    raise ValueError(f"Unknown director strategy '{strategy}'. Expected one of {DIRECTOR_STRATEGIES}.")


def compute_director_metrics(
    coords: np.ndarray,
    vectors: np.ndarray,
    is_boundary: np.ndarray,
    k_neighbors: int = 6,
) -> Dict[str, float]:
    """
    Compute angular-diversity metrics for interior node directors:
    - ``mean_nn_overlap`` : mean |t_i . t_j| over k nearest neighbors (lower is better)
    - ``p95_nn_overlap``  : 95th percentile |t_i . t_j|
    - ``local_isotropy``  : mean lambda_min(S_i) / lambda_max(S_i) in [0, 1] (higher is better)
    """
    coords = np.asarray(coords, dtype=float)
    vectors = _normalize_rows(np.asarray(vectors, dtype=float))
    is_boundary = np.asarray(is_boundary, dtype=bool)
    int_idx = np.where(~is_boundary)[0]
    if len(int_idx) == 0:
        return {"mean_nn_overlap": 0.0, "p95_nn_overlap": 0.0, "local_isotropy": 1.0}

    tree = cKDTree(coords)
    k_q = min(k_neighbors + 1, len(coords))
    _, nbrs = tree.query(coords[int_idx], k=k_q)
    nbr_only = nbrs[:, 1:]

    ti = vectors[int_idx][:, None, :]  # (M, 1, 2)
    tj = vectors[nbr_only]             # (M, k, 2)
    overlaps = np.abs(np.sum(ti * tj, axis=2)).ravel()

    # Local structure tensor S_i over node i and its k neighbors
    t_loc = vectors[nbrs]              # (M, k+1, 2)
    s00 = np.sum(t_loc[:, :, 0] ** 2, axis=1)
    s11 = np.sum(t_loc[:, :, 1] ** 2, axis=1)
    s01 = np.sum(t_loc[:, :, 0] * t_loc[:, :, 1], axis=1)
    tr = s00 + s11
    disc = np.sqrt(np.maximum((s00 - s11) ** 2 + 4.0 * s01 * s01, 0.0))
    lmin = 0.5 * (tr - disc)
    lmax = 0.5 * (tr + disc)
    iso = np.where(lmax > 1e-12, lmin / np.maximum(lmax, 1e-12), 0.0)

    return {
        "mean_nn_overlap": float(np.mean(overlaps)),
        "p95_nn_overlap": float(np.percentile(overlaps, 95)),
        "local_isotropy": float(np.mean(iso)),
    }


def assign_directors_incremental(
    coords: np.ndarray,
    vectors: np.ndarray,
    is_boundary: np.ndarray,
    is_new_interior: np.ndarray,
    strategy: str = "crossed_4color",
    domain=None,
    k_nn: int = 6,
    seed: int = 42,
) -> np.ndarray:
    """Assign directors only to newly inserted interior nodes while keeping all
    existing interior and boundary node directors strictly unchanged.

    Uses the same 4-RoSy boundary-aligned palette as ``crossed_4color`` (or
    ``binary_2color``) and propagates greedily via BFS seeded at the new nodes
    closest to already-assigned nodes to minimize weighted nematic overlap
    ``(t_i . t_j)^2 / d_ij^2``.
    """
    coords = np.asarray(coords, dtype=float)
    vectors_out = _normalize_rows(np.asarray(vectors, dtype=float).copy())
    is_boundary = np.asarray(is_boundary, dtype=bool)
    is_new_interior = np.asarray(is_new_interior, dtype=bool) & (~is_boundary)

    new_idx = np.where(is_new_interior)[0]
    if len(new_idx) == 0:
        return vectors_out

    st = strategy.lower()
    if st not in ("crossed_4color", "binary_2color", "crossed4_nematic", "nematic_relax"):
        raise ValueError(
            f"Unsupported incremental director strategy '{strategy}'. "
            "Use 'crossed_4color', 'binary_2color', 'crossed4_nematic', or 'nematic_relax'."
        )

    theta_ref = _boundary_4rosy_angle(vectors_out, is_boundary)
    if st == "binary_2color":
        pal = np.deg2rad([0.0, 90.0]) + theta_ref
    else:
        pal = np.deg2rad([0.0, 45.0, 90.0, 135.0]) + theta_ref
    palette_vecs = np.column_stack([np.cos(pal), np.sin(pal)])

    n = len(coords)
    assigned = ~is_new_interior
    tree = cKDTree(coords)
    k_q = min(k_nn + 1, n)
    dists, nbrs = tree.query(coords, k=k_q)
    if k_q == 1:
        dists = dists[:, None]
        nbrs = nbrs[:, None]

    # Seed BFS from the new interior node(s) closest to already-assigned nodes
    assigned_idx = np.where(assigned)[0]
    if len(assigned_idx) > 0:
        a_tree = cKDTree(coords[assigned_idx])
        d_to_old, _ = a_tree.query(coords[new_idx], k=1)
        start_order = new_idx[np.argsort(d_to_old)]
    else:
        rng = np.random.default_rng(seed)
        start_order = new_idx.copy()
        rng.shuffle(start_order)

    # Connected BFS traversal over new interior nodes only
    visited = assigned.copy()
    order: List[int] = []
    q: deque = deque()
    for root in start_order:
        ri = int(root)
        if visited[ri]:
            continue
        visited[ri] = True
        q.append(ri)
        while q:
            u = q.popleft()
            order.append(u)
            for v in nbrs[u, 1:]:
                vi = int(v)
                if not visited[vi]:
                    visited[vi] = True
                    q.append(vi)

    for i in order:
        neigh_idx = nbrs[i, 1:]
        neigh_d = dists[i, 1:]
        mask = assigned[neigh_idx]
        if not np.any(mask):
            vectors_out[i] = palette_vecs[0]
            assigned[i] = True
            continue
        act_j = neigh_idx[mask]
        w = 1.0 / np.maximum(neigh_d[mask] ** 2, 1e-12)
        t_j = vectors_out[act_j]
        dots = palette_vecs @ t_j.T
        energies = (dots * dots) @ w
        best = int(np.argmin(energies))
        vectors_out[i] = palette_vecs[best]
        assigned[i] = True

    return _normalize_rows(vectors_out)


__all__ = [
    "DIRECTOR_STRATEGIES",
    "assign_directors",
    "assign_directors_incremental",
    "compute_director_metrics",
]
