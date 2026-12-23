#!/usr/bin/env python3
"""
common_vnmm_eabe.py
===================
Shared assembly, analytical modal bases, classification (R_div + MAC),
regression utilities, and unit equivalence tests for the EABE-D-26-01553
major revision numerical campaigns.
"""

import os
import sys
import json
import time
import numpy as np
from scipy.spatial import KDTree
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.special import jv, jn_zeros, jnp_zeros
from scipy.stats import t as student_t
import scipy.linalg as la

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.dirname(THIS_DIR)
DIR_2D = os.path.dirname(SCRIPTS_DIR)
ROOT_DIR = os.path.dirname(DIR_2D)
RESULTS_DIR = os.path.join(THIS_DIR, "results")

for p in [DIR_2D, ROOT_DIR, SCRIPTS_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.cavity_mesh_2d import generate_cavity_mesh
from src.gauss_quadrature_2d import get_gauss_points_weights_1d
from src.eigen_solver_cavity_2d import apply_pec_boundary_conditions
from scripts.dimensionless_vnmm_6_p1_2d import (
    support_nodes_vnmm_2d_6_p1_dimensionless,
    shape_functions_vnmm_2d_6_p1_dimensionless,
)
from scripts.support_nodes_vnmm_2d_6_p1 import support_nodes_vnmm_2d_6_p1
from scripts.support_nodes_vnmm_2d_3_l1 import support_nodes_vnmm_2d_3_l1


def ensure_results_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return RESULTS_DIR


def save_json(filename, payload):
    ensure_results_dir()
    path = os.path.join(RESULTS_DIR, filename)

    def _default(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_default)
    return path


def generate_rect_gauss_points(lx=np.pi, ly=np.pi, ncx=20, ncy=20, points_per_dir=3):
    """Generate tensor-product Gauss quadrature points and weights on [0, lx] x [0, ly]."""
    x_edges = np.linspace(0.0, lx, ncx + 1)
    y_edges = np.linspace(0.0, ly, ncy + 1)
    xi_1d, w_1d = get_gauss_points_weights_1d(points_per_dir)

    pts = []
    wts = []
    for j in range(ncy):
        y0, y1 = y_edges[j], y_edges[j + 1]
        dy = y1 - y0
        yc = 0.5 * (y0 + y1)
        for i in range(ncx):
            x0, x1 = x_edges[i], x_edges[i + 1]
            dx = x1 - x0
            xc = 0.5 * (x0 + x1)
            det_j = 0.25 * dx * dy
            for wi, xi in zip(w_1d, xi_1d):
                xg = xc + 0.5 * dx * xi
                for wj, eta in zip(w_1d, xi_1d):
                    yg = yc + 0.5 * dy * eta
                    pts.append((xg, yg))
                    wts.append(wi * wj * det_j)
    return np.asarray(pts, dtype=float), np.asarray(wts, dtype=float)


def assemble_vnmm_dimensionless_fast(
    coords,
    vectors,
    basis="P1",
    tol_hat=0.80,
    s_div=6.0,
    mu_r=1.0,
    epsilon_r=1.0,
    ncx=None,
    ncy=None,
    lx=np.pi,
    ly=np.pi,
    points_per_dir=3,
    h_local=None,
    num_neighbors=12,
    step_k=4,
    max_k=None,
    legacy_det_tolerance=None,
    gauss_pts=None,
    gauss_weights=None,
    return_gauss_data=False,
    return_stencils_only=False,
):
    """
    Assemble separated K_curl, K_div, and M CSR matrices for 2D VNMM using
    the dimensionless placement criterion |det(A_hat)| >= tol_hat (or optional
    legacy dimensional det tolerance for diagnostic comparisons).

    Note:
    - K = K_curl + s_div * K_div is returned alongside K_curl, K_div, M so that
      callers can sweep s_div without reassembling.
    - Matches assemble_dimensionless_vnmm_matrices in 2D/scripts/dimensionless_cavity_test_2d.py.
    """
    t_start = time.perf_counter()
    total_nodes = len(coords)
    t_kd0 = time.perf_counter()
    tree = KDTree(coords)
    t_kd = time.perf_counter() - t_kd0

    basis_u = basis.upper()
    is_P1 = basis_u in ["P1", "6_P1", "6NOS"]
    if not (is_P1 or basis_u in ["L1", "3_L1", "3NOS"]):
        raise ValueError(f"Unsupported basis '{basis}'.")

    if gauss_pts is None or gauss_weights is None:
        side_nodes = int(np.round(np.sqrt(total_nodes)))
        if ncx is None:
            ncx = max(4, side_nodes - 1)
        if ncy is None:
            ncy = max(4, side_nodes - 1)
        gauss_pts, gauss_weights = generate_rect_gauss_points(
            lx=lx, ly=ly, ncx=ncx, ncy=ncy, points_per_dir=points_per_dir
        )
    else:
        gauss_pts = np.asarray(gauss_pts, dtype=float)
        gauss_weights = np.asarray(gauss_weights, dtype=float)

    n_gauss = len(gauss_pts)
    n_supp = 6 if is_P1 else 3
    block_sz = n_supp * n_supp

    rows_buf = np.empty(n_gauss * block_sz, dtype=np.int32)
    cols_buf = np.empty(n_gauss * block_sz, dtype=np.int32)
    data_kc = np.empty(n_gauss * block_sz, dtype=float)
    data_kd = np.empty(n_gauss * block_sz, dtype=float)
    data_m = np.empty(n_gauss * block_sz, dtype=float)

    eff_ks = np.empty(n_gauss, dtype=float)
    det_hats = np.empty(n_gauss, dtype=float)
    conds_hat = np.empty(n_gauss, dtype=float)
    n_fallback = 0
    inv_mu = 1.0 / mu_r
    eps = epsilon_r

    if return_gauss_data or return_stencils_only:
        nodes_arr = np.empty((n_gauss, n_supp), dtype=np.int32)
        phi_arr = np.empty((n_gauss, 2, n_supp), dtype=float)
        rot_arr = np.empty((n_gauss, n_supp), dtype=float)
        div_arr = np.empty((n_gauss, n_supp), dtype=float)

    t_supp_total = 0.0
    for idx in range(n_gauss):
        pg = gauss_pts[idx]
        wg = gauss_weights[idx]

        ts0 = time.perf_counter()
        if is_P1:
            if legacy_det_tolerance is None:
                nodes, det_val, a_mat, h_eff, k_ef = support_nodes_vnmm_2d_6_p1_dimensionless(
                    point=pg,
                    node_coords=coords,
                    node_vectors=vectors,
                    search_tree=tree,
                    h_local=h_local,
                    num_neighbors=num_neighbors,
                    tol_hat=tol_hat,
                    adaptive=True,
                    step_k=step_k,
                    max_k=max_k,
                )
                if det_val < tol_hat:
                    n_fallback += 1
                phi_g, rot_phi, div_phi, _ = shape_functions_vnmm_2d_6_p1_dimensionless(
                    point=pg,
                    node_coords=coords,
                    node_vectors=vectors,
                    selected_nodes=nodes,
                    h_local=h_eff,
                    matrix_a_hat=a_mat,
                )
            else:
                nodes, det_val, a_mat, k_ef = support_nodes_vnmm_2d_6_p1(
                    P=pg,
                    nodes_coords=coords,
                    nodes_vectors=vectors,
                    search_tree=tree,
                    K=num_neighbors,
                    Tol_det=legacy_det_tolerance,
                    adaptive=True,
                    step_K=step_k,
                )
                if det_val < legacy_det_tolerance:
                    n_fallback += 1
                beta = np.linalg.inv(a_mat)
                phi_g = beta[0:2, :]
                rot_phi = beta[4, :] - beta[3, :]
                div_phi = beta[2, :] + beta[5, :]
        else:
            tol_l1 = 1e-4 if legacy_det_tolerance is None else legacy_det_tolerance
            nodes, det_val, a_mat, k_ef = support_nodes_vnmm_2d_3_l1(
                P=pg,
                nodes_coords=coords,
                nodes_vectors=vectors,
                search_tree=tree,
                K=max(8, num_neighbors),
                Tol_det=tol_l1,
                adaptive=True,
                step_K=max(2, step_k // 2),
            )
            if det_val < tol_l1:
                n_fallback += 1
            beta = np.linalg.inv(a_mat)
            phi_g = beta[0:2, :]
            rot_phi = -2.0 * beta[2, :]
            div_phi = np.zeros(3, dtype=float)
        t_supp_total += time.perf_counter() - ts0

        eff_ks[idx] = k_ef
        det_hats[idx] = det_val
        conds_hat[idx] = float(np.linalg.cond(a_mat))

        nodes_idx = np.asarray(nodes, dtype=np.int32)
        if return_gauss_data or return_stencils_only:
            nodes_arr[idx] = nodes_idx
            phi_arr[idx] = phi_g
            rot_arr[idx] = rot_phi
            div_arr[idx] = div_phi

        if not return_stencils_only:
            s0 = idx * block_sz
            s1 = s0 + block_sz
            rr = np.repeat(nodes_idx, n_supp)
            cc = np.tile(nodes_idx, n_supp)
            rows_buf[s0:s1] = rr
            cols_buf[s0:s1] = cc
            data_kc[s0:s1] = (np.outer(rot_phi, rot_phi) * (inv_mu * wg)).ravel()
            data_kd[s0:s1] = (np.outer(div_phi, div_phi) * (inv_mu * wg)).ravel()
            data_m[s0:s1] = ((phi_g.T @ phi_g) * (eps * wg)).ravel()

    if return_stencils_only:
        return {
            "pts": gauss_pts,
            "weights": gauss_weights,
            "nodes": nodes_arr,
            "phi": phi_arr,
            "rot": rot_arr,
            "div": div_arr,
            "eff_ks": eff_ks,
            "det_hats": det_hats,
            "conds_hat": conds_hat,
            "n_fallback": n_fallback,
        }

    K_curl = coo_matrix((data_kc, (rows_buf, cols_buf)), shape=(total_nodes, total_nodes)).tocsr()
    K_div = coo_matrix((data_kd, (rows_buf, cols_buf)), shape=(total_nodes, total_nodes)).tocsr()
    M = coo_matrix((data_m, (rows_buf, cols_buf)), shape=(total_nodes, total_nodes)).tocsr()

    K_curl = 0.5 * (K_curl + K_curl.T)
    K_div = 0.5 * (K_div + K_div.T)
    M = 0.5 * (M + M.T)
    K_curl.eliminate_zeros()
    K_div.eliminate_zeros()
    M.eliminate_zeros()

    K_total = (K_curl + s_div * K_div).tocsr()
    t_total = time.perf_counter() - t_start

    stats = {
        "n_gauss": int(n_gauss),
        "k_mean": float(np.mean(eff_ks)),
        "k_max": int(np.max(eff_ks)),
        "det_hat_mean": float(np.mean(det_hats)),
        "det_hat_min": float(np.min(det_hats)),
        "cond_hat_mean": float(np.mean(conds_hat)),
        "cond_hat_max": float(np.max(conds_hat)),
        "n_fallback": int(n_fallback),
        "time_kdtree": float(t_kd),
        "time_support_eval": float(t_supp_total),
        "time_total_asm": float(t_total),
    }

    if return_gauss_data:
        gauss_data = {
            "pts": gauss_pts,
            "weights": gauss_weights,
            "nodes": nodes_arr,
            "phi": phi_arr,
            "rot": rot_arr,
            "div": div_arr,
        }
        return K_total, K_curl, K_div, M, stats, gauss_data

    return K_total, K_curl, K_div, M, stats


def analytical_rect_modes(lx=np.pi, ly=np.pi, n_modes=12):
    """
    Analytical TE_mn eigenmodes on rectangular PEC cavity [0, lx] x [0, ly].
    H_z(x,y) = cos(m*pi*x/lx) * cos(n*pi*y/ly)
    E_x = +dH_z/dy = -(n*pi/ly)*cos(m*pi*x/lx)*sin(n*pi*y/ly)
    E_y = -dH_z/dx = +(m*pi/lx)*sin(m*pi*x/lx)*cos(n*pi*y/ly)
    """
    modes = []
    max_idx = 12
    for m in range(max_idx):
        for n in range(max_idx):
            if m == 0 and n == 0:
                continue
            lam = (m * np.pi / lx) ** 2 + (n * np.pi / ly) ** 2
            modes.append({
                "m": int(m),
                "n": int(n),
                "label": f"TE_{{{m}{n}}}",
                "lambda": float(lam),
                "kc": float(np.sqrt(lam)),
            })
    modes.sort(key=lambda d: (d["lambda"], -d["m"]))
    return modes[:n_modes]


def eval_rect_mode_field(m, n, lx, ly, pts):
    """Evaluate exact analytical TE_mn vector field E(pts) and (curl E)_z(pts)."""
    x = pts[:, 0]
    y = pts[:, 1]
    kx = m * np.pi / lx
    ky = n * np.pi / ly
    ex = -ky * np.cos(kx * x) * np.sin(ky * y)
    ey = kx * np.sin(kx * x) * np.cos(ky * y)
    curl_z = (kx ** 2 + ky ** 2) * np.cos(kx * x) * np.cos(ky * y)
    E_xy = np.column_stack([ex, ey])
    return E_xy, curl_z


def group_degenerate_modes(modes, tol=1e-9):
    """Group sorted analytical modes into eigenspaces (1D non-degenerate or 2D+ degenerate)."""
    groups = []
    for mode in modes:
        if groups and abs(mode["lambda"] - groups[-1]["lambda"]) < tol:
            groups[-1]["modes"].append(mode)
        else:
            groups.append({"lambda": mode["lambda"], "kc": mode["kc"], "modes": [mode]})
    return groups


def evaluate_discrete_field_at_gauss(e_full, gauss_data):
    """Reconstruct E_h, (curl E_h)_z, and div E_h at all Gauss quadrature points."""
    nodes = gauss_data["nodes"]
    phi = gauss_data["phi"]      # (M, 2, n_supp)
    rot = gauss_data["rot"]      # (M, n_supp)
    div = gauss_data["div"]      # (M, n_supp)
    e_loc = e_full[nodes]        # (M, n_supp)
    E_h = np.einsum("mci,mi->mc", phi, e_loc)
    curl_h = np.einsum("mi,mi->m", rot, e_loc)
    div_h = np.einsum("mi,mi->m", div, e_loc)
    return E_h, curl_h, div_h


def build_rect_analytical_basis(modes, lx, ly, gauss_pts, gauss_weights):
    """
    Build L^2(Omega)-orthonormalized analytical basis vectors at Gauss points
    for each degenerate eigenspace group.
    """
    groups = group_degenerate_modes(modes)
    sqrt_w = np.sqrt(gauss_weights)
    for grp in groups:
        cols = []
        for md in grp["modes"]:
            E_xy, _ = eval_rect_mode_field(md["m"], md["n"], lx, ly, gauss_pts)
            vec_w = np.concatenate([E_xy[:, 0] * sqrt_w, E_xy[:, 1] * sqrt_w])
            cols.append(vec_w)
        Q, _ = np.linalg.qr(np.column_stack(cols))
        grp["Q"] = Q  # (2*M, dim_eigenspace)
    return groups


def compute_mac_subspace_matrix(eigvecs_full, analytical_groups, gauss_data):
    """
    Compute MAC similarity score (0 to 1) of each numerical eigenvector against
    each analytical degenerate eigenspace group via L^2 orthogonal projection.
    """
    pts = gauss_data["pts"]
    wts = gauss_data["weights"]
    sqrt_w = np.sqrt(wts)
    n_num = eigvecs_full.shape[1]
    n_grp = len(analytical_groups)
    mac = np.zeros((n_num, n_grp), dtype=float)

    for j in range(n_num):
        E_h, _, _ = evaluate_discrete_field_at_gauss(eigvecs_full[:, j], gauss_data)
        vh_w = np.concatenate([E_h[:, 0] * sqrt_w, E_h[:, 1] * sqrt_w])
        norm_v = np.linalg.norm(vh_w)
        if norm_v < 1e-15:
            continue
        vh_unit = vh_w / norm_v
        for g_idx, grp in enumerate(analytical_groups):
            proj = grp["Q"].T @ vh_unit
            mac[j, g_idx] = float(np.sum(proj ** 2))
    return mac


def analytical_circular_modes(R=1.0, n_modes=12):
    """
    Analytical TE_mp eigenmodes in circular PEC cavity of radius R.
    Roots of J_m'(x'_{m,p}) = 0.
    For m=0: 1 mode per root (purely azimuthal E_theta = J_1(kc*r)).
    For m>=1: 2 degenerate modes per root (cos and sin azimuthal parities).
    Also returns Dirichlet Laplacian fundamental eigenvalue mu_1 = (j_{0,1}/R)^2.
    """
    raw = []
    for m in range(0, 10):
        roots = jnp_zeros(m, 6)
        for p_idx, x_mp in enumerate(roots, start=1):
            kc = float(x_mp / R)
            lam = float(kc ** 2)
            if m == 0:
                raw.append({"m": m, "p": p_idx, "parity": "sym", "kc": kc, "lambda": lam,
                            "label": f"TE_{{{m}{p_idx}}}"})
            else:
                raw.append({"m": m, "p": p_idx, "parity": "cos", "kc": kc, "lambda": lam,
                            "label": f"TE_{{{m}{p_idx},c}}"})
                raw.append({"m": m, "p": p_idx, "parity": "sin", "kc": kc, "lambda": lam,
                            "label": f"TE_{{{m}{p_idx},s}}"})
    raw.sort(key=lambda d: (d["lambda"], d["m"], d["parity"]))
    j01 = float(jn_zeros(0, 1)[0])
    mu_1 = float((j01 / R) ** 2)
    return raw[:n_modes], mu_1


def eval_circular_mode_field(m, p, parity, R, pts):
    """Evaluate analytical circular TE_mp vector field E(pts) using Bessel identities free of r=0 singularity."""
    x_mp = float(jnp_zeros(m, p)[-1])
    kc = x_mp / R
    x = pts[:, 0]
    y = pts[:, 1]
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    kr = kc * r

    if m == 0:
        E_r = np.zeros_like(r)
        E_th = kc * jv(1, kr)
        curl_z = (kc ** 2) * jv(0, kr)
    else:
        Jm_m1 = jv(m - 1, kr)
        Jm_p1 = jv(m + 1, kr)
        # m * J_m(kr) / r = 0.5 * kc * (J_{m-1}(kr) + J_{m+1}(kr))
        rad_factor = 0.5 * kc * (Jm_m1 + Jm_p1)
        # d/dr J_m(kr) = 0.5 * kc * (J_{m-1}(kr) - J_{m+1}(kr))
        dJ_dr = 0.5 * kc * (Jm_m1 - Jm_p1)
        if parity == "cos":
            E_r = -rad_factor * np.sin(m * theta)
            E_th = -dJ_dr * np.cos(m * theta)
            curl_z = (kc ** 2) * jv(m, kr) * np.cos(m * theta)
        else:
            E_r = rad_factor * np.cos(m * theta)
            E_th = -dJ_dr * np.sin(m * theta)
            curl_z = (kc ** 2) * jv(m, kr) * np.sin(m * theta)

    cos_t = np.where(r > 1e-15, x / np.maximum(r, 1e-15), 1.0)
    sin_t = np.where(r > 1e-15, y / np.maximum(r, 1e-15), 0.0)
    ex = E_r * cos_t - E_th * sin_t
    ey = E_r * sin_t + E_th * cos_t
    return np.column_stack([ex, ey]), curl_z


def build_circular_analytical_basis(modes, R, gauss_pts, gauss_weights):
    groups = group_degenerate_modes(modes)
    sqrt_w = np.sqrt(gauss_weights)
    for grp in groups:
        cols = []
        for md in grp["modes"]:
            E_xy, _ = eval_circular_mode_field(md["m"], md["p"], md["parity"], R, gauss_pts)
            vec_w = np.concatenate([E_xy[:, 0] * sqrt_w, E_xy[:, 1] * sqrt_w])
            cols.append(vec_w)
        Q, _ = np.linalg.qr(np.column_stack(cols))
        grp["Q"] = Q
    return groups


def classify_cavity_modes(
    K_curl_red,
    K_div_red,
    M_red,
    interior_idx,
    total_nodes,
    s_div,
    analytical_modes,
    gauss_data,
    analytical_groups=None,
    lx=np.pi,
    ly=np.pi,
    R=None,
    r_div_thresh_pct=50.0,
    n_compute=30,
    eig_tol=1e-4,
):
    """
    Solve reduced generalized eigenproblem and classify physical vs spurious modes
    using BOTH R_div energy ratio and MAC subspace projection.
    """
    K_red = (K_curl_red + s_div * K_div_red).tocsr()
    n_int = K_red.shape[0]
    if n_int <= 350:
        vals, vecs = la.eigh(K_red.toarray(), M_red.toarray())
    else:
        k_req = min(n_compute + 6, n_int - 2)
        vals, vecs = eigsh(K_red, M=M_red, k=k_req, sigma=-1e-3, which="LM")
        vals = np.real(vals)
        vecs = np.real(vecs)

    mask = vals > eig_tol
    vals = vals[mask]
    vecs = vecs[:, mask]
    order = np.argsort(vals)
    vals = vals[order][:n_compute]
    vecs = vecs[:, order][:, :n_compute]

    if analytical_groups is None:
        if R is not None:
            analytical_groups = build_circular_analytical_basis(
                analytical_modes, R, gauss_data["pts"], gauss_data["weights"]
            )
        else:
            analytical_groups = build_rect_analytical_basis(
                analytical_modes, lx, ly, gauss_data["pts"], gauss_data["weights"]
            )

    n_modes = len(vals)
    vecs_full = np.zeros((total_nodes, n_modes), dtype=float)
    vecs_full[interior_idx, :] = vecs

    r_divs_pct = np.empty(n_modes, dtype=float)
    is_spurious = np.empty(n_modes, dtype=bool)
    for j in range(n_modes):
        v = vecs[:, j]
        ec = float(v @ (K_curl_red @ v))
        ed = float(v @ (K_div_red @ v))
        r_pct = (ed / ec) * 100.0 if ec > 1e-14 else 1e9
        r_divs_pct[j] = r_pct
        is_spurious[j] = r_pct > r_div_thresh_pct

    mac_mat = compute_mac_subspace_matrix(vecs_full, analytical_groups, gauss_data)
    best_grp = np.argmax(mac_mat, axis=1)
    best_mac = np.max(mac_mat, axis=1)

    return {
        "eigenvalues": vals,
        "eigenvectors_red": vecs,
        "eigenvectors_full": vecs_full,
        "r_div_pct": r_divs_pct,
        "is_spurious": is_spurious,
        "mac_matrix": mac_mat,
        "best_group": best_grp,
        "best_mac": best_mac,
        "analytical_groups": analytical_groups,
    }


def fit_ols_log_rate(h_vals, err_vals):
    """Fit log(err) = a + p * log(h) via OLS; return slope p, R^2, SE, 95% CI."""
    h_arr = np.asarray(h_vals, dtype=float)
    e_arr = np.asarray(err_vals, dtype=float)
    x = np.log(h_arr)
    y = np.log(e_arr)
    n = len(x)
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    sxx = np.sum((x - x_mean) ** 2)
    sxy = np.sum((x - x_mean) * (y - y_mean))
    p = float(sxy / sxx)
    a = float(y_mean - p * x_mean)
    y_hat = a + p * x
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y_mean) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    if n > 2:
        s2 = ss_res / (n - 2)
        se = float(np.sqrt(s2 / sxx))
        tcrit = float(student_t.ppf(0.975, df=n - 2))
        ci95 = (p - tcrit * se, p + tcrit * se)
    else:
        se = 0.0
        ci95 = (p, p)
    return {"p": p, "r2": float(r2), "se": se, "ci95": [float(ci95[0]), float(ci95[1])]}


def run_equivalence_check():
    """Verify fast vectorized dimensionless assembly matches legacy script to machine precision."""
    from scripts.dimensionless_cavity_test_2d import assemble_dimensionless_vnmm_matrices

    coords, vectors, is_bnd = generate_cavity_mesh(Nx=11, Ny=11, Lx=np.pi, Ly=np.pi, interior_type="alternating")
    h_nom = np.pi / 10.0
    K_ref, M_ref, k_ref = assemble_dimensionless_vnmm_matrices(
        coords, vectors, basis="P1", tol_hat=0.80, s_div=6.0, ncx=10, ncy=10, points_per_dir=3
    )
    K_ref_sym = 0.5 * (K_ref + K_ref.T)
    M_ref_sym = 0.5 * (M_ref + M_ref.T)

    K_fast, _, _, M_fast, stats = assemble_vnmm_dimensionless_fast(
        coords, vectors, basis="P1", tol_hat=0.80, s_div=6.0, ncx=10, ncy=10, points_per_dir=3, h_local=h_nom
    )

    rel_K = float(np.linalg.norm((K_fast - K_ref_sym).toarray()) / np.linalg.norm(K_ref_sym.toarray()))
    rel_M = float(np.linalg.norm((M_fast - M_ref_sym).toarray()) / np.linalg.norm(M_ref_sym.toarray()))
    print(f"[Equivalence Check] rel_diff(K) = {rel_K:.3e}, rel_diff(M) = {rel_M:.3e}, K_mean diff = {abs(stats['k_mean'] - k_ref):.3e}")
    assert rel_K < 1e-13 and rel_M < 1e-13, "Fast assembler diverged from dimensionless reference!"
    return rel_K, rel_M


if __name__ == "__main__":
    run_equivalence_check()
