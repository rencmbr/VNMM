#!/usr/bin/env python3
"""
A posteriori local error estimators for 2D Vector Nodal Meshless Method (VNMM P1).

Compatible with the ``gauss_data`` dictionary returned by
``assemble_vnmm_dimensionless_fast(..., return_gauss_data=True)`` in
``2D/scripts/eabe_revision/common_vnmm_eabe.py``.

Implemented estimators:
1. Zienkiewicz-Zhu / MLS gradient & curl-div recovery (``estimate_zz_recovery_error``).
2. Explicit strong PDE residual + divergence + stencil-switching jumps
   (``estimate_residual_jump_error``).
3. Purely meshless local P2-P1 hierarchical enrichment & Hessian magnitude
   (``estimate_p2_hierarchy_error``).
4. Hybrid physical + stencil conditioning indicator (``estimate_hybrid_error``).

Adaptivity & validation utilities:
- ``reconstruct_p1_stencil_fields``
- ``doerfler_marking``
- ``project_gauss_indicator_to_nodes``
- ``compute_estimator_metrics``
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr


def _filter_neighbors_by_domain_midpoint(
    center: np.ndarray,
    cand_pts: np.ndarray,
    cand_idx: np.ndarray,
    cand_dists: np.ndarray,
    domain,
    target_k: int,
    min_k: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep nearest candidates whose midpoint with ``center`` lies inside ``domain``."""
    if domain is None:
        return (
            cand_pts[:target_k],
            cand_idx[:target_k],
            cand_dists[:target_k],
        )

    mids = 0.5 * (center[None, :] + cand_pts)
    valid = np.asarray(domain.contains(mids), dtype=bool)
    if int(np.sum(valid)) >= min_k:
        idx_v = cand_idx[valid][:target_k]
        pts_v = cand_pts[valid][:target_k]
        dst_v = cand_dists[valid][:target_k]
        return pts_v, idx_v, dst_v

    return (
        cand_pts[:target_k],
        cand_idx[:target_k],
        cand_dists[:target_k],
    )


def reconstruct_p1_stencil_fields(
    coords: np.ndarray,
    vectors: np.ndarray,
    e_full: np.ndarray,
    gauss_data: Dict,
) -> Dict[str, np.ndarray]:
    """
    Reconstruct local P1 field, full Jacobian/gradient, curl, divergence,
    local nodal scale ``h_node``, and stencil conditioning metrics at every
    Gauss quadrature point from its 6-node VNMM P1 stencil.

    Parameters
    ----------
    coords : ndarray, shape (N, 2)
        Global nodal coordinates.
    vectors : ndarray, shape (N, 2)
        Unit nodal director vectors.
    e_full : ndarray, shape (N,)
        Global scalar nodal DOFs (``e_i = E_h(x_i) . t_i``).
    gauss_data : dict
        Dictionary with keys ``pts`` (M,2), ``weights`` (M,), ``nodes`` (M,6).

    Returns
    -------
    dict with arrays of length M:
        - ``E_h``: (M, 2) reconstructed vector field ``[Ex, Ey]``
        - ``grad_E``: (M, 4) ``[dEx/dx, dEx/dy, dEy/dx, dEy/dy]``
        - ``curl_h``: (M,) ``dEy/dx - dEx/dy``
        - ``div_h``: (M,) ``dEx/dx + dEy/dy``
        - ``h_node``: (M,) mean distance to 6 nearest cloud nodes
        - ``cond_hat``: (M,) condition number of dimensionless ``A_hat``
        - ``det_hat``: (M,) ``|det(A_hat)|``
    """
    coords = np.asarray(coords, dtype=float)
    vectors = np.asarray(vectors, dtype=float)
    e_full = np.asarray(e_full, dtype=float)
    gauss_pts = np.asarray(gauss_data["pts"], dtype=float)
    nodes = np.asarray(gauss_data["nodes"], dtype=np.int64)

    if nodes.shape[1] != 6:
        raise ValueError(
            f"reconstruct_p1_stencil_fields requires 6-node P1 stencils, got {nodes.shape[1]}."
        )

    n_gauss = len(gauss_pts)
    tree = cKDTree(coords)
    d6, _ = tree.query(gauss_pts, k=6)
    h_mean = np.mean(d6, axis=1)
    h_node = np.where(h_mean > 1e-14, h_mean, 1.0)

    local_xy = coords[nodes] - gauss_pts[:, None, :]
    dx = local_xy[:, :, 0] / h_node[:, None]
    dy = local_xy[:, :, 1] / h_node[:, None]
    vecs = vectors[nodes]
    tx = vecs[:, :, 0]
    ty = vecs[:, :, 1]

    A_hat = np.empty((n_gauss, 6, 6), dtype=float)
    A_hat[:, :, 0] = tx
    A_hat[:, :, 1] = ty
    A_hat[:, :, 2] = dx * tx
    A_hat[:, :, 3] = dy * tx
    A_hat[:, :, 4] = dx * ty
    A_hat[:, :, 5] = dy * ty

    rhs = e_full[nodes]  # (M, 6)
    coeffs = np.linalg.solve(A_hat, rhs[..., None])[..., 0]  # (M, 6)

    E_h = coeffs[:, 0:2]
    grad_E = coeffs[:, 2:6] / h_node[:, None]
    curl_h = grad_E[:, 2] - grad_E[:, 1]
    div_h = grad_E[:, 0] + grad_E[:, 3]
    cond_hat = np.linalg.cond(A_hat)
    det_hat = np.abs(np.linalg.det(A_hat))

    return {
        "E_h": E_h,
        "grad_E": grad_E,
        "curl_h": curl_h,
        "div_h": div_h,
        "h_node": h_node,
        "cond_hat": cond_hat,
        "det_hat": det_hat,
    }


def estimate_zz_recovery_error(
    gauss_pts: np.ndarray,
    gauss_weights: np.ndarray,
    field_data: Dict[str, np.ndarray],
    domain=None,
    s_div: float = 1.0,
    radius_factor: float = 1.5,
    k_neighbors: int = 12,
    max_patch_pts: int = 80,
    weight_scale: float = 0.75,
) -> Dict[str, np.ndarray]:
    """
    Zienkiewicz-Zhu / MLS recovery estimator over piecewise-constant P1 stencil
    gradients, curl, and divergence.

    Local linear polynomial ``{1, dx/R_g, dy/R_g}`` is fitted over Gauss points
    within a physical patch radius ``R_g = radius_factor * h_node[g]`` (filtering
    segments crossing outside ``domain`` when provided) so recovery always spans
    multiple 6-node stencils even on dense quadrature grids.
    """
    gauss_pts = np.asarray(gauss_pts, dtype=float)
    gauss_weights = np.asarray(gauss_weights, dtype=float)
    grad_E = np.asarray(field_data["grad_E"], dtype=float)
    curl_h = np.asarray(field_data["curl_h"], dtype=float)
    div_h = np.asarray(field_data["div_h"], dtype=float)
    h_node = np.asarray(field_data["h_node"], dtype=float)

    n_gauss = len(gauss_pts)
    min_ball = max(k_neighbors, 8)
    k_fallback = min(n_gauss, min_ball + (6 if domain is not None else 0))
    tree = cKDTree(gauss_pts)
    ball_lists = tree.query_ball_point(gauss_pts, r=np.maximum(radius_factor * h_node, 1e-14))

    grad_recovered = np.empty_like(grad_E)
    inv_2s2 = 0.5 / (weight_scale ** 2)

    for g in range(n_gauss):
        pg = gauss_pts[g]
        R_g = max(float(radius_factor * h_node[g]), 1e-14)
        idx_ball = ball_lists[g]

        if len(idx_ball) < min_ball:
            c_dst, c_idx = tree.query(pg, k=k_fallback)
            if k_fallback == 1:
                c_dst = np.array([c_dst], dtype=float)
                c_idx = np.array([c_idx], dtype=np.int64)
            else:
                c_dst = np.asarray(c_dst, dtype=float)
                c_idx = np.asarray(c_idx, dtype=np.int64)
            c_pts = gauss_pts[c_idx]
        else:
            c_idx = np.asarray(idx_ball, dtype=np.int64)
            c_pts = gauss_pts[c_idx]
            c_dst = np.linalg.norm(c_pts - pg[None, :], axis=1)
            order = np.argsort(c_dst)
            c_idx = c_idx[order]
            c_pts = c_pts[order]
            c_dst = c_dst[order]

        if domain is not None:
            mids = 0.5 * (pg[None, :] + c_pts)
            valid = np.asarray(domain.contains(mids), dtype=bool)
            if int(np.sum(valid)) >= 6:
                c_idx = c_idx[valid]
                c_pts = c_pts[valid]
                c_dst = c_dst[valid]

        if len(c_idx) > max_patch_pts:
            # Evenly strided across sorted distances preserves full radius R_g
            sel = np.linspace(0, len(c_idx) - 1, max_patch_pts, dtype=int)
            nb_idx = c_idx[sel]
            nb_pts = c_pts[sel]
            nb_dst = c_dst[sel]
        else:
            nb_idx = c_idx
            nb_pts = c_pts
            nb_dst = c_dst

        scale_g = max(R_g, float(np.max(nb_dst)), 1e-14)
        dx = (nb_pts[:, 0] - pg[0]) / scale_g
        dy = (nb_pts[:, 1] - pg[1]) / scale_g

        w_spatial = np.exp(-(nb_dst / scale_g) ** 2 * inv_2s2)
        w = np.maximum(gauss_weights[nb_idx], 0.0) * w_spatial
        if np.sum(w) <= 1e-30:
            w = w_spatial
        sw = np.sqrt(w)

        P = np.column_stack([np.ones(len(nb_idx), dtype=float), dx, dy])
        Pw = P * sw[:, None]

        # Shift by grad_E[g] so constant affine fields return exact zero delta
        y = (grad_E[nb_idx] - grad_E[g]) * sw[:, None]

        # Solve 3x3 weighted least squares cleanly (fallback to lstsq if ill-conditioned)
        M = Pw.T @ Pw
        rhs = Pw.T @ y
        try:
            if np.linalg.cond(M) < 1e10:
                delta_c = np.linalg.solve(M, rhs)[0]
            else:
                delta_c = np.linalg.lstsq(Pw, y, rcond=1e-10)[0][0]
        except np.linalg.LinAlgError:
            delta_c = np.linalg.lstsq(Pw, y, rcond=1e-10)[0][0]

        grad_recovered[g] = grad_E[g] + delta_c

    curl_rec = grad_recovered[:, 2] - grad_recovered[:, 1]
    div_rec = grad_recovered[:, 0] + grad_recovered[:, 3]

    diff_grad = grad_recovered - grad_E
    sqrt_w = np.sqrt(np.maximum(gauss_weights, 0.0))

    eta_energy = sqrt_w * np.linalg.norm(diff_grad, axis=1)
    eta_curldiv = sqrt_w * np.sqrt(
        (curl_rec - curl_h) ** 2 + s_div * (div_rec - div_h) ** 2
    )
    eta_L2 = h_node * eta_energy

    return {
        "eta_energy": eta_energy,
        "eta_curldiv": eta_curldiv,
        "eta_L2": eta_L2,
        "grad_recovered": grad_recovered,
    }


def estimate_residual_jump_error(
    gauss_pts: np.ndarray,
    gauss_weights: np.ndarray,
    field_data: Dict[str, np.ndarray],
    domain=None,
    lam: float = 0.0,
    rhs_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    s_div: float = 1.0,
    k_neighbors: int = 6,
    c_res: float = 1.0,
    c_div: float = 1.0,
    c_curl_jump: float = 1.0,
    c_grad_jump: float = 0.5,
    c_nc_jump: float = 1.0,
) -> Dict:
    """
    Explicit strong PDE residual + divergence + inter-stencil jump estimator
    in energy norm ``[E] / L`` (integrated by ``sqrt(gauss_weights)``).

    For any exact global affine field ``E in P1``, the non-conforming field jump
    ``E_h^(g)(x_g) - E_h^(g')(x_g)``, curl jump, and gradient jump vanish identically.
    """
    gauss_pts = np.asarray(gauss_pts, dtype=float)
    gauss_weights = np.asarray(gauss_weights, dtype=float)
    E_h = np.asarray(field_data["E_h"], dtype=float)
    grad_E = np.asarray(field_data["grad_E"], dtype=float)
    curl_h = np.asarray(field_data["curl_h"], dtype=float)
    div_h = np.asarray(field_data["div_h"], dtype=float)
    h_node = np.asarray(field_data["h_node"], dtype=float)

    n_gauss = len(gauss_pts)

    # Strong residual inside each P1 stencil: curl(curl(E_h)) == 0
    R_g = lam * E_h
    if rhs_fn is not None:
        R_g = R_g + np.asarray(rhs_fn(gauss_pts), dtype=float)
    res_sq = c_res * (h_node ** 2) * np.sum(R_g ** 2, axis=1)

    # Divergence residual
    div_sq = c_div * s_div * (div_h ** 2)

    # Neighboring Gauss points (exclude self)
    k_extra = 4 if domain is not None else 0
    k_query = min(n_gauss, k_neighbors + 1 + k_extra)
    tree = cKDTree(gauss_pts)
    dists_all, idx_all = tree.query(gauss_pts, k=k_query)
    if k_query == 1:
        dists_all = dists_all[:, None]
        idx_all = idx_all[:, None]

    curl_jump_sq = np.zeros(n_gauss, dtype=float)
    grad_jump_sq = np.zeros(n_gauss, dtype=float)
    nc_jump_sq = np.zeros(n_gauss, dtype=float)

    for g in range(n_gauss):
        pg = gauss_pts[g]
        c_idx = idx_all[g]
        c_dst = dists_all[g]

        # Exclude self
        not_self = c_idx != g
        c_idx = c_idx[not_self]
        c_dst = c_dst[not_self]
        c_pts = gauss_pts[c_idx]

        nb_pts, nb_idx, _ = _filter_neighbors_by_domain_midpoint(
            center=pg,
            cand_pts=c_pts,
            cand_idx=c_idx,
            cand_dists=c_dst,
            domain=domain,
            target_k=min(k_neighbors, len(c_idx)),
            min_k=3,
        )

        if len(nb_idx) == 0:
            continue

        # Curl jump
        dc = curl_h[g] - curl_h[nb_idx]
        curl_jump_sq[g] = c_curl_jump * float(np.mean(dc ** 2))

        # Full gradient jump
        dg = grad_E[g][None, :] - grad_E[nb_idx]
        grad_jump_sq[g] = c_grad_jump * float(np.mean(np.sum(dg ** 2, axis=1)))

        # Non-conforming field jump: evaluate neighbor's linear polynomial at x_g
        dx_nb = pg[0] - nb_pts[:, 0]
        dy_nb = pg[1] - nb_pts[:, 1]
        gn = grad_E[nb_idx]
        Ex_extrap = E_h[nb_idx, 0] + gn[:, 0] * dx_nb + gn[:, 1] * dy_nb
        Ey_extrap = E_h[nb_idx, 1] + gn[:, 2] * dx_nb + gn[:, 3] * dy_nb
        dEx = E_h[g, 0] - Ex_extrap
        dEy = E_h[g, 1] - Ey_extrap
        h2 = max(h_node[g] ** 2, 1e-28)
        nc_jump_sq[g] = c_nc_jump * float(np.mean((dEx ** 2 + dEy ** 2) / h2))

    sqrt_w = np.sqrt(np.maximum(gauss_weights, 0.0))
    total_sq = res_sq + div_sq + curl_jump_sq + grad_jump_sq + nc_jump_sq
    eta_energy = sqrt_w * np.sqrt(total_sq)
    eta_L2 = h_node * eta_energy

    return {
        "eta_energy": eta_energy,
        "eta_L2": eta_L2,
        "components": {
            "res": sqrt_w * np.sqrt(res_sq),
            "div": sqrt_w * np.sqrt(div_sq),
            "curl_jump": sqrt_w * np.sqrt(curl_jump_sq),
            "grad_jump": sqrt_w * np.sqrt(grad_jump_sq),
            "nc_jump": sqrt_w * np.sqrt(nc_jump_sq),
        },
    }


def estimate_p2_hierarchy_error(
    coords: np.ndarray,
    vectors: np.ndarray,
    e_full: np.ndarray,
    gauss_pts: np.ndarray,
    gauss_weights: np.ndarray,
    field_data: Dict[str, np.ndarray],
    domain=None,
    k_neighbors: int = 20,
    weight_scale: float = 1.5,
    rcond: float = 1e-6,
) -> Dict[str, np.ndarray]:
    """
    Purely meshless local P2-P1 hierarchical enrichment estimator (12 parameters
    in 2D: ``{1, x, y, x^2, xy, y^2}`` for ``Ex`` and ``Ey``) fitted directly to
    scalar nodal DOFs ``e_full`` via distance-weighted least squares (WLS).
    """
    coords = np.asarray(coords, dtype=float)
    vectors = np.asarray(vectors, dtype=float)
    e_full = np.asarray(e_full, dtype=float)
    gauss_pts = np.asarray(gauss_pts, dtype=float)
    gauss_weights = np.asarray(gauss_weights, dtype=float)

    E_h = np.asarray(field_data["E_h"], dtype=float)
    grad_E = np.asarray(field_data["grad_E"], dtype=float)
    h_node = np.asarray(field_data["h_node"], dtype=float)

    n_gauss = len(gauss_pts)
    n_nodes = len(coords)
    k_query = min(n_nodes, k_neighbors + (8 if domain is not None else 0))
    tree = cKDTree(coords)
    dists_all, idx_all = tree.query(gauss_pts, k=k_query)
    if k_query == 1:
        dists_all = dists_all[:, None]
        idx_all = idx_all[:, None]

    E_p2 = np.empty((n_gauss, 2), dtype=float)
    grad_p2 = np.empty((n_gauss, 4), dtype=float)
    hess_norm = np.empty(n_gauss, dtype=float)

    inv_2s2 = 0.5 / (weight_scale ** 2)

    for g in range(n_gauss):
        pg = gauss_pts[g]
        hg = max(h_node[g], 1e-14)
        c_idx = idx_all[g]
        c_dst = dists_all[g]
        c_pts = coords[c_idx]

        nb_pts, nb_idx, _ = _filter_neighbors_by_domain_midpoint(
            center=pg,
            cand_pts=c_pts,
            cand_idx=c_idx,
            cand_dists=c_dst,
            domain=domain,
            target_k=min(k_neighbors, n_nodes),
            min_k=15,
        )

        xh = (nb_pts[:, 0] - pg[0]) / hg
        yh = (nb_pts[:, 1] - pg[1]) / hg
        r2 = xh ** 2 + yh ** 2
        sw = np.sqrt(np.exp(-r2 * inv_2s2))

        vecs = vectors[nb_idx]
        tx = vecs[:, 0]
        ty = vecs[:, 1]

        ones = np.ones(len(nb_idx), dtype=float)
        p2 = np.column_stack([ones, xh, yh, xh * xh, xh * yh, yh * yh])

        B = np.empty((len(nb_idx), 12), dtype=float)
        B[:, 0:6] = tx[:, None] * p2
        B[:, 6:12] = ty[:, None] * p2

        B_w = B * sw[:, None]
        rhs_w = e_full[nb_idx] * sw

        coeffs, _, _, _ = np.linalg.lstsq(B_w, rhs_w, rcond=rcond)

        c0, c1, c2, c3, c4, c5 = coeffs[0:6]
        d0, d1, d2, d3, d4, d5 = coeffs[6:12]

        E_p2[g, 0] = c0
        E_p2[g, 1] = d0
        grad_p2[g, 0] = c1 / hg
        grad_p2[g, 1] = c2 / hg
        grad_p2[g, 2] = d1 / hg
        grad_p2[g, 3] = d2 / hg

        # Frobenius norm of scaled Hessian h * ||D^2 E||_F (energy-norm units [E]/L)
        hess_sq = (
            (2.0 * c3) ** 2 + 2.0 * (c4 ** 2) + (2.0 * c5) ** 2
            + (2.0 * d3) ** 2 + 2.0 * (d4 ** 2) + (2.0 * d5) ** 2
        )
        hess_norm[g] = np.sqrt(hess_sq) / hg

    sqrt_w = np.sqrt(np.maximum(gauss_weights, 0.0))
    eta_L2 = sqrt_w * np.linalg.norm(E_p2 - E_h, axis=1)
    eta_energy = sqrt_w * np.linalg.norm(grad_p2 - grad_E, axis=1)
    eta_hessian_energy = sqrt_w * hess_norm
    eta_hessian_L2 = h_node * eta_hessian_energy

    return {
        "eta_L2": eta_L2,
        "eta_energy": eta_energy,
        "eta_hessian_energy": eta_hessian_energy,
        "eta_hessian_L2": eta_hessian_L2,
        "E_p2": E_p2,
        "grad_p2": grad_p2,
    }


def estimate_hybrid_error(
    eta_phys: np.ndarray,
    cond_hat: np.ndarray,
    gamma_cond: float = 0.10,
    cond_ref: Optional[float] = None,
    cond_warn: float = 50.0,
) -> Dict:
    """
    Combine a physical error indicator ``eta_phys`` with a local stencil
    conditioning amplification factor based on ``cond_hat = cond(A_hat)``.
    """
    eta_phys = np.asarray(eta_phys, dtype=float)
    cond_hat = np.asarray(cond_hat, dtype=float)

    if cond_ref is None:
        cond_ref = float(np.median(cond_hat))
    denom = max(float(cond_ref), 1.0)
    factor = np.sqrt(1.0 + gamma_cond * np.maximum(0.0, cond_hat / denom - 1.0))
    eta_hybrid = eta_phys * factor
    high_cond_mask = cond_hat > cond_warn

    if np.std(cond_hat) > 0.0 and np.std(eta_phys) > 0.0:
        rho_cp = float(spearmanr(cond_hat, eta_phys).statistic)
    else:
        rho_cp = 0.0

    return {
        "eta_hybrid": eta_hybrid,
        "factor": factor,
        "high_cond_mask": high_cond_mask,
        "cond_ref": float(cond_ref),
        "frac_high_cond": float(np.mean(high_cond_mask)),
        "cond_median": float(np.median(cond_hat)),
        "cond_p95": float(np.percentile(cond_hat, 95)),
        "cond_max": float(np.max(cond_hat)),
        "spearman_cond_vs_phys": rho_cp,
    }


def doerfler_marking(eta_vals: np.ndarray, theta: float = 0.5) -> np.ndarray:
    """
    Minimal Dörfler (bulk) marking: select the largest entries by ``eta^2``
    whose cumulative sum reaches at least ``theta * sum(eta^2)``.
    """
    eta_vals = np.asarray(eta_vals, dtype=float)
    n = len(eta_vals)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if theta <= 0.0:
        return np.zeros(n, dtype=bool)
    if theta >= 1.0:
        return np.ones(n, dtype=bool)

    sq = eta_vals ** 2
    total = float(np.sum(sq))
    if total <= 0.0:
        return np.zeros(n, dtype=bool)

    order = np.argsort(sq)[::-1]
    csum = np.cumsum(sq[order])
    target = theta * total
    cutoff = int(np.searchsorted(csum, target, side="left"))
    cutoff = min(cutoff, n - 1)

    mask = np.zeros(n, dtype=bool)
    mask[order[: cutoff + 1]] = True
    return mask


def project_gauss_indicator_to_nodes(
    gauss_pts: np.ndarray,
    eta_gauss: np.ndarray,
    coords: np.ndarray,
) -> np.ndarray:
    """
    Aggregate integrated Gauss-point indicators onto cloud nodes via Voronoi
    binning (nearest node), conserving ``sum(eta_node^2) == sum(eta_gauss^2)``
    identically.
    """
    gauss_pts = np.asarray(gauss_pts, dtype=float)
    eta_gauss = np.asarray(eta_gauss, dtype=float)
    coords = np.asarray(coords, dtype=float)

    tree = cKDTree(coords)
    _, nearest = tree.query(gauss_pts, k=1)
    node_sq = np.zeros(len(coords), dtype=float)
    np.add.at(node_sq, nearest, eta_gauss ** 2)
    return np.sqrt(node_sq)


def compute_estimator_metrics(
    eta_gauss: np.ndarray,
    true_err_gauss: np.ndarray,
    gauss_weights: np.ndarray,
    thetas: Sequence[float] = (0.5, 0.7),
) -> Dict:
    """
    Compute global effectivity, pointwise density correlations, Dörfler
    marking efficiency, and error-capture curve against exact integrated error.
    """
    eta_gauss = np.asarray(eta_gauss, dtype=float)
    true_err_gauss = np.asarray(true_err_gauss, dtype=float)
    gauss_weights = np.asarray(gauss_weights, dtype=float)

    total_eta = float(np.sqrt(np.sum(eta_gauss ** 2)))
    total_true = float(np.sqrt(np.sum(true_err_gauss ** 2)))
    effectivity_index = total_eta / max(total_true, 1e-30)

    sqrt_w = np.sqrt(np.maximum(gauss_weights, 1e-30))
    eta_dens = eta_gauss / sqrt_w
    err_dens = true_err_gauss / sqrt_w

    if np.std(eta_dens) > 0.0 and np.std(err_dens) > 0.0:
        rho_s = float(spearmanr(eta_dens, err_dens).statistic)
        log_eta = np.log10(np.maximum(eta_dens, 1e-15))
        log_err = np.log10(np.maximum(err_dens, 1e-15))
        pearson_log_r = float(np.corrcoef(log_eta, log_err)[0, 1])
    else:
        rho_s = 0.0
        pearson_log_r = 0.0

    total_w = max(float(np.sum(gauss_weights)), 1e-30)
    total_e2 = max(float(np.sum(true_err_gauss ** 2)), 1e-30)

    doerfler_stats = {}
    for th in thetas:
        m_eta = doerfler_marking(eta_gauss, theta=float(th))
        m_true = doerfler_marking(true_err_gauss, theta=float(th))
        inter = int(np.sum(m_eta & m_true))
        union = int(np.sum(m_eta | m_true))
        iou = float(inter / union) if union > 0 else 0.0
        doerfler_stats[f"{th:.2f}"] = {
            "area_fraction": float(np.sum(gauss_weights[m_eta]) / total_w),
            "true_err_sq_captured": float(np.sum(true_err_gauss[m_eta] ** 2) / total_e2),
            "optimal_area_fraction": float(np.sum(gauss_weights[m_true]) / total_w),
            "doerfler_iou": iou,
        }

    # Efficiency / Lorenz capture curve sorted by descending estimated error density^2
    order = np.argsort(eta_dens ** 2)[::-1]
    area_curve = np.concatenate([[0.0], np.cumsum(gauss_weights[order]) / total_w])
    capture_curve = np.concatenate([[0.0], np.cumsum(true_err_gauss[order] ** 2) / total_e2])

    return {
        "total_eta": total_eta,
        "total_true": total_true,
        "effectivity_index": effectivity_index,
        "spearman_rho": rho_s,
        "pearson_log_r": pearson_log_r,
        "doerfler": doerfler_stats,
        "curve_area": area_curve,
        "curve_capture": capture_curve,
    }
