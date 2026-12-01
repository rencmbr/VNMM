#!/usr/bin/env python3
"""
exp3_tangential_jumps_and_pec_trace.py (R1-M2, R1-M6, PEC Trace + Jump Stabilization)
======================================================================================
1. Defines and numerically evaluates:
   - Stencil-transition interface fraction and skeleton length |E_h|
   - Raw L2 tangential jump norm ||[[n x E_h]]||_{L2(E_h)} / ||E_h||_{L2(Omega)}
   - DG-scaled tangential jump semi-norm (h^{-1} sum_e int_e |[[n x E_h]]|^2)^{1/2} / ||curl_h E_h||_{L2}
   - Normal jump norm ||[[n . E_h]]||_{L2(E_h)} / ||E_h||_{L2(Omega)}
   - Continuous PEC boundary trace error between boundary nodes:
     ||n x E_h||_{L2(Gamma_PEC)} / ||E_h||_{L2(Omega)}
   evaluated across N in {9, 13, 17, 21, 25, 29} (regular and 25% jitter)
   for cavity eigenmodes (TE10, TE11, TE22) and the MMS field (P1 vs L1).
2. Evaluates explicit tangential-jump stabilization (IPDG-style penalty matrix
   gamma_J * K_jump) on stencil-transition interfaces:
   - Pure jump penalty (s_div=0) vs combined (s_div=6.0, gamma_J > 0)
   - Measures spectral accuracy, spurious count, jump decay, cond(K_red), and overhead.
"""

import os
import sys
import time
import numpy as np
from scipy.spatial import KDTree
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve, eigsh
import scipy.linalg as la

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common_vnmm_eabe import (
    generate_cavity_mesh,
    get_gauss_points_weights_1d,
    apply_pec_boundary_conditions,
    assemble_vnmm_dimensionless_fast,
    analytical_rect_modes,
    build_rect_analytical_basis,
    classify_cavity_modes,
    evaluate_discrete_field_at_gauss,
    fit_ols_log_rate,
    save_json,
)
from scripts.dimensionless_vnmm_6_p1_2d import (
    support_nodes_vnmm_2d_6_p1_dimensionless,
    shape_functions_vnmm_2d_6_p1_dimensionless,
)
from scripts.support_nodes_vnmm_2d_3_l1 import support_nodes_vnmm_2d_3_l1


def eval_shape_for_fixed_nodes(pt, coords, vectors, nodes, h_local, basis="P1"):
    """Evaluate local shape functions (2 x K) at point pt for an already-selected stencil."""
    if basis.upper() == "P1":
        phi, _, _, _ = shape_functions_vnmm_2d_6_p1_dimensionless(
            point=pt,
            node_coords=coords,
            node_vectors=vectors,
            selected_nodes=nodes,
            h_local=h_local,
        )
        return phi
    else:
        a_mat = np.zeros((3, 3), dtype=float)
        for k, nid in enumerate(nodes):
            vx, vy = vectors[nid]
            dxn = coords[nid, 0] - pt[0]
            dyn = coords[nid, 1] - pt[1]
            a_mat[k, 0] = vx
            a_mat[k, 1] = vy
            a_mat[k, 2] = vy * dxn - vx * dyn
        beta = np.linalg.inv(a_mat)
        return beta[0:2, :]


def eval_local_shape_at_point(pt, coords, vectors, tree, h_local, basis="P1", tol_hat=0.80, h_nom_ref=None):
    """Evaluate selected stencil and shape functions at point pt."""
    if basis.upper() == "P1":
        nodes, _, a_hat, h_eff, _ = support_nodes_vnmm_2d_6_p1_dimensionless(
            point=pt,
            node_coords=coords,
            node_vectors=vectors,
            search_tree=tree,
            h_local=h_local,
            num_neighbors=12,
            tol_hat=tol_hat,
            adaptive=True,
            step_k=4,
            max_k=24,
        )
        phi, _, _, _ = shape_functions_vnmm_2d_6_p1_dimensionless(
            point=pt,
            node_coords=coords,
            node_vectors=vectors,
            selected_nodes=nodes,
            h_local=h_eff,
            matrix_a_hat=a_hat,
        )
        return np.asarray(nodes, dtype=np.int32), phi
    else:
        tol_l1 = 1e-4 * (h_local / (np.pi / 20.0)) if h_nom_ref is None else 1e-4 * (h_local / h_nom_ref)
        nodes, _, a_mat, _ = support_nodes_vnmm_2d_3_l1(
            P=pt,
            nodes_coords=coords,
            nodes_vectors=vectors,
            search_tree=tree,
            K=12,
            Tol_det=tol_l1,
            adaptive=True,
            step_K=4,
        )
        beta = np.linalg.inv(a_mat)
        return np.asarray(nodes, dtype=np.int32), beta[0:2, :]


def build_internal_skeleton_and_boundary_quad(lx=np.pi, ly=np.pi, n_sub=40):
    """
    Build internal probe edges of an n_sub x n_sub Cartesian grid (2 Gauss pts/edge)
    and boundary segments with 4 Gauss pts/segment along Gamma_PEC.
    """
    xi2, w2 = get_gauss_points_weights_1d(2)
    dx = lx / n_sub
    dy = ly / n_sub

    edge_pts = []
    edge_wts = []
    edge_normals = []

    # Internal vertical edges x = i*dx, i = 1..n_sub-1
    for i in range(1, n_sub):
        x = i * dx
        for j in range(n_sub):
            yc = (j + 0.5) * dy
            for w, xi in zip(w2, xi2):
                edge_pts.append((x, yc + 0.5 * dy * xi))
                edge_wts.append(w * 0.5 * dy)
                edge_normals.append((1.0, 0.0))

    # Internal horizontal edges y = j*dy, j = 1..n_sub-1
    for j in range(1, n_sub):
        y = j * dy
        for i in range(n_sub):
            xc = (i + 0.5) * dx
            for w, xi in zip(w2, xi2):
                edge_pts.append((xc + 0.5 * dx * xi, y))
                edge_wts.append(w * 0.5 * dx)
                edge_normals.append((0.0, 1.0))

    # Physical PEC boundary segments (offset Gauss points away from boundary node midpoints by splitting each h-subinterval)
    xi4, w4 = get_gauss_points_weights_1d(4)
    bnd_pts = []
    bnd_wts = []
    bnd_normals = []
    # Bottom (y=0, n=(0,-1)) and Top (y=ly, n=(0,1))
    for i in range(n_sub):
        xc = (i + 0.5) * dx
        for w, xi in zip(w4, xi4):
            xq = xc + 0.5 * dx * xi
            bnd_pts.append((xq, 0.0))
            bnd_wts.append(w * 0.5 * dx)
            bnd_normals.append((0.0, -1.0))
            bnd_pts.append((xq, ly))
            bnd_wts.append(w * 0.5 * dx)
            bnd_normals.append((0.0, 1.0))
    # Left (x=0, n=(-1,0)) and Right (x=lx, n=(1,0))
    for j in range(n_sub):
        yc = (j + 0.5) * dy
        for w, xi in zip(w4, xi4):
            yq = yc + 0.5 * dy * xi
            bnd_pts.append((0.0, yq))
            bnd_wts.append(w * 0.5 * dy)
            bnd_normals.append((-1.0, 0.0))
            bnd_pts.append((lx, yq))
            bnd_wts.append(w * 0.5 * dy)
            bnd_normals.append((1.0, 0.0))

    return (
        np.asarray(edge_pts, dtype=float),
        np.asarray(edge_wts, dtype=float),
        np.asarray(edge_normals, dtype=float),
        np.asarray(bnd_pts, dtype=float),
        np.asarray(bnd_wts, dtype=float),
        np.asarray(bnd_normals, dtype=float),
    )


def compute_jump_pairs_and_matrix(coords, vectors, h_nom, n_sub, basis="P1", tol_hat=0.80, build_jump_matrix=False):
    """
    Partition [0, pi]^2 into an n_sub x n_sub Cartesian subcell grid, evaluate the active
    stencil at each subcell center, and whenever two adjacent subcells carry distinct stencils,
    evaluate both side stencils at the same shared face midpoint (without smooth-gradient bias).
    Optionally assemble the sparse symmetric jump-penalty matrix:
        K_jump_ij = sum_{e in E_h} (1 / h_nom) int_e [[n x N_i]] [[n x N_j]] ds
    alongside 4-point Gauss quadrature on Gamma_PEC for continuous trace checks.
    """
    tree = KDTree(coords)
    _, _, _, bnd_pts, bnd_wts, bnd_norms = build_internal_skeleton_and_boundary_quad(
        lx=np.pi, ly=np.pi, n_sub=n_sub
    )
    dx = np.pi / n_sub
    dy = np.pi / n_sub
    xs = (np.arange(n_sub) + 0.5) * dx
    ys = (np.arange(n_sub) + 0.5) * dy

    stencils = [[None] * n_sub for _ in range(n_sub)]
    keys = [[None] * n_sub for _ in range(n_sub)]
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            nodes, _ = eval_local_shape_at_point((x, y), coords, vectors, tree, h_nom, basis=basis, tol_hat=tol_hat)
            stencils[i][j] = nodes
            keys[i][j] = tuple(sorted(nodes.tolist()))

    transition_records = []
    total_edge_len = float(2 * n_sub * (n_sub - 1) * dx)
    transition_len = 0.0
    rows_j, cols_j, data_j = [], [], []

    def process_transition_face(pt, wq, nvec, nodes_m, nodes_p):
        nonlocal transition_len
        transition_len += wq
        phi_m = eval_shape_for_fixed_nodes(pt, coords, vectors, nodes_m, h_nom, basis=basis)
        phi_p = eval_shape_for_fixed_nodes(pt, coords, vectors, nodes_p, h_nom, basis=basis)

        dmap_t = {}
        dmap_n = {}
        for a_i, nid in enumerate(nodes_p):
            tval = nvec[0] * phi_p[1, a_i] - nvec[1] * phi_p[0, a_i]
            nval = nvec[0] * phi_p[0, a_i] + nvec[1] * phi_p[1, a_i]
            dmap_t[int(nid)] = dmap_t.get(int(nid), 0.0) + tval
            dmap_n[int(nid)] = dmap_n.get(int(nid), 0.0) + nval
        for a_i, nid in enumerate(nodes_m):
            tval = nvec[0] * phi_m[1, a_i] - nvec[1] * phi_m[0, a_i]
            nval = nvec[0] * phi_m[0, a_i] + nvec[1] * phi_m[1, a_i]
            dmap_t[int(nid)] = dmap_t.get(int(nid), 0.0) - tval
            dmap_n[int(nid)] = dmap_n.get(int(nid), 0.0) - nval

        u_nodes = np.array(list(dmap_t.keys()), dtype=np.int32)
        t_coeffs = np.array([dmap_t[int(nid)] for nid in u_nodes], dtype=float)
        n_coeffs = np.array([dmap_n[int(nid)] for nid in u_nodes], dtype=float)
        transition_records.append((u_nodes, t_coeffs, n_coeffs, wq))

        if build_jump_matrix:
            scale = wq / h_nom
            k_loc = np.outer(t_coeffs, t_coeffs) * scale
            nu = len(u_nodes)
            rows_j.extend(np.repeat(u_nodes, nu).tolist())
            cols_j.extend(np.tile(u_nodes, nu).tolist())
            data_j.extend(k_loc.ravel().tolist())

    # Internal vertical faces: x = (i+1)*dx, y = (j+0.5)*dy, normal (1,0), length dy
    for i in range(n_sub - 1):
        xf = (i + 1) * dx
        for j in range(n_sub):
            if keys[i][j] != keys[i + 1][j]:
                process_transition_face((xf, ys[j]), dy, (1.0, 0.0), stencils[i][j], stencils[i + 1][j])

    # Internal horizontal faces: x = (i+0.5)*dx, y = (j+1)*dy, normal (0,1), length dx
    for i in range(n_sub):
        for j in range(n_sub - 1):
            yf = (j + 1) * dy
            if keys[i][j] != keys[i][j + 1]:
                process_transition_face((xs[i], yf), dx, (0.0, 1.0), stencils[i][j], stencils[i][j + 1])

    eps_shift = 1e-6 * h_nom
    bnd_records = []
    for q in range(len(bnd_pts)):
        pq = bnd_pts[q]
        wq = bnd_wts[q]
        nvec = bnd_norms[q]
        # Shift infinitesimally inward so boundary orientation is deterministic
        p_eval = pq - eps_shift * nvec
        nodes_b, phi_b = eval_local_shape_at_point(p_eval, coords, vectors, tree, h_nom, basis=basis, tol_hat=tol_hat)
        t_b = nvec[0] * phi_b[1, :] - nvec[1] * phi_b[0, :]
        bnd_records.append((pq, nvec, nodes_b, t_b, wq))

    K_jump = None
    if build_jump_matrix:
        N = len(coords)
        if len(rows_j) > 0:
            K_jump = coo_matrix((data_j, (rows_j, cols_j)), shape=(N, N)).tocsr()
            K_jump = 0.5 * (K_jump + K_jump.T)
            K_jump.eliminate_zeros()
        else:
            K_jump = csr_matrix((N, N), dtype=float)

    return {
        "transition_records": transition_records,
        "bnd_records": bnd_records,
        "transition_fraction": float(transition_len / total_edge_len) if total_edge_len > 0 else 0.0,
        "transition_length": float(transition_len),
        "total_skeleton_length": float(total_edge_len),
        "K_jump": K_jump,
    }


def eval_field_jump_and_pec_metrics(e_full, jump_info, gauss_data, exact_bnd_fn=None):
    """Evaluate relative tangential jump, DG jump semi-norm, normal jump, and continuous Dirichlet trace error."""
    wts = gauss_data["weights"]
    E_h, curl_h, _ = evaluate_discrete_field_at_gauss(e_full, gauss_data)
    norm_E = float(np.sqrt(np.sum(np.sum(E_h ** 2, axis=1) * wts)))
    norm_curl = float(np.sqrt(np.sum((curl_h ** 2) * wts)))

    jump_t_sq = 0.0
    jump_n_sq = 0.0
    for u_nodes, t_c, n_c, wq in jump_info["transition_records"]:
        ev = e_full[u_nodes]
        jt = float(np.dot(t_c, ev))
        jn = float(np.dot(n_c, ev))
        jump_t_sq += (jt ** 2) * wq
        jump_n_sq += (jn ** 2) * wq

    pec_sq = 0.0
    pec_max = 0.0
    for pq, nvec, nodes_b, t_b, wq in jump_info["bnd_records"]:
        val_h = float(np.dot(t_b, e_full[nodes_b]))
        val_ex = 0.0
        if exact_bnd_fn is not None:
            E_ex_pt = exact_bnd_fn(pq)
            val_ex = float(nvec[0] * E_ex_pt[1] - nvec[1] * E_ex_pt[0])
        err_val = abs(val_h - val_ex)
        pec_sq += (err_val ** 2) * wq
        if err_val > pec_max:
            pec_max = err_val

    return {
        "norm_E_L2": norm_E,
        "norm_curl_L2": norm_curl,
        "jump_tan_L2_rel": float(np.sqrt(jump_t_sq) / max(norm_E, 1e-14)),
        "jump_norm_L2_rel": float(np.sqrt(jump_n_sq) / max(norm_E, 1e-14)),
        "jump_tan_L2_raw": float(np.sqrt(jump_t_sq)),
        "pec_trace_L2_rel": float(np.sqrt(pec_sq) / max(norm_E, 1e-14)),
        "pec_trace_Linf": float(pec_max),
    }


def solve_mms_field(coords, vecs, is_bnd, K, M, gauss_data, kappa=1.0):
    A = (K + kappa * M).tocsr()
    pts = gauss_data["pts"]
    wts = gauss_data["weights"]
    E_ex_g = np.column_stack([np.sin(pts[:, 0]) * np.cos(pts[:, 1]), -np.cos(pts[:, 0]) * np.sin(pts[:, 1])])
    f_g = (2.0 + kappa) * E_ex_g
    local_F = np.einsum("gci,gc,g->gi", gauss_data["phi"], f_g, wts)
    F = np.zeros(len(coords), dtype=float)
    np.add.at(F, gauss_data["nodes"], local_F)

    E_nodes = np.column_stack([np.sin(coords[:, 0]) * np.cos(coords[:, 1]), -np.cos(coords[:, 0]) * np.sin(coords[:, 1])])
    e_ex = np.einsum("nc,nc->n", E_nodes, vecs)
    idx_b = np.where(is_bnd)[0]
    idx_i = np.where(~is_bnd)[0]
    e_i = spsolve(A[idx_i, :][:, idx_i], F[idx_i] - A[idx_i, :][:, idx_b] @ e_ex[idx_b])
    e_full = np.zeros(len(coords), dtype=float)
    e_full[idx_b] = e_ex[idx_b]
    e_full[idx_i] = e_i
    return e_full


def run_part_a_jumps():
    print("\n--- Part A: Tangential Jumps & Continuous PEC Trace Under Refinement ---")
    levels = [9, 13, 17, 21, 25, 29]
    ana_modes = analytical_rect_modes(np.pi, np.pi, n_modes=12)

    results = {"regular_p1": [], "regular_l1": [], "jitter25_p1": []}

    for cfg_name, jitter, itype, basis in [
        ("regular_p1", 0.0, "alternating", "P1"),
        ("regular_l1", 0.0, "alternating", "L1"),
        ("jitter25_p1", 0.25, "random", "P1"),
    ]:
        for N in levels:
            h_nom = np.pi / (N - 1)
            coords, vecs, is_bnd = generate_cavity_mesh(
                Nx=N, Ny=N, Lx=np.pi, Ly=np.pi, interior_type=itype, jitter_frac=jitter, seed=42
            )
            K, Kc, Kd, M, stats, gauss_data = assemble_vnmm_dimensionless_fast(
                coords, vecs, basis=basis, tol_hat=0.80, s_div=6.0,
                ncx=N - 1, ncy=N - 1, points_per_dir=3, h_local=h_nom, return_gauss_data=True
            )
            # Probe subcell-partition skeleton at n_sub = 4*(N-1)
            n_sub = 4 * (N - 1)
            jump_info = compute_jump_pairs_and_matrix(
                coords, vecs, h_nom, n_sub=n_sub, basis=basis, tol_hat=0.80, build_jump_matrix=False
            )

            # MMS field jumps + continuous Dirichlet boundary trace error vs exact E*
            e_mms = solve_mms_field(coords, vecs, is_bnd, K, M, gauss_data)
            mms_ex_fn = lambda p: np.array([np.sin(p[0]) * np.cos(p[1]), -np.cos(p[0]) * np.sin(p[1])])
            m_mms = eval_field_jump_and_pec_metrics(e_mms, jump_info, gauss_data, exact_bnd_fn=mms_ex_fn)
            m_mms["dg_jump_curl_ratio"] = float((m_mms["jump_tan_L2_raw"] / np.sqrt(h_nom)) / max(m_mms["norm_curl_L2"], 1e-14))

            # Cavity eigenmodes TE10, TE11 (P1 only, since L1 is unregularized and spurious)
            cav_metrics = {}
            if basis == "P1":
                int_idx = np.where(~is_bnd)[0]
                eig_res = classify_cavity_modes(
                    Kc[int_idx, :][:, int_idx], Kd[int_idx, :][:, int_idx], M[int_idx, :][:, int_idx],
                    int_idx, len(coords), s_div=6.0, analytical_modes=ana_modes, gauss_data=gauss_data, n_compute=20
                )
                phys_idx = np.where(~eig_res["is_spurious"])[0]
                for mode_pos, label in [(0, "TE10"), (2, "TE11"), (7, "TE22")]:
                    if mode_pos < len(phys_idx):
                        ev_full = eig_res["eigenvectors_full"][:, phys_idx[mode_pos]]
                        cm = eval_field_jump_and_pec_metrics(ev_full, jump_info, gauss_data)
                        cm["dg_jump_curl_ratio"] = float((cm["jump_tan_L2_raw"] / np.sqrt(h_nom)) / max(cm["norm_curl_L2"], 1e-14))
                        cav_metrics[label] = cm

            row = {
                "nx": int(N),
                "h_nom": float(h_nom),
                "n_sub_edges_per_dim": int(n_sub),
                "transition_fraction": jump_info["transition_fraction"],
                "transition_length": jump_info["transition_length"],
                "mms": m_mms,
                "cavity": cav_metrics,
            }
            results[cfg_name].append(row)
            te11_j = cav_metrics.get("TE11", {}).get("jump_tan_L2_rel", np.nan)
            te11_pec = cav_metrics.get("TE11", {}).get("pec_trace_L2_rel", np.nan)
            print(f"[{cfg_name:11s}] N={N:2d} | trans={jump_info['transition_fraction']*100:4.1f}% | "
                  f"MMS: Jt={m_mms['jump_tan_L2_rel']*100:5.2f}% DG/curl={m_mms['dg_jump_curl_ratio']:.3f} PEC={m_mms['pec_trace_L2_rel']*100:5.2f}% | "
                  f"TE11: Jt={te11_j*100:5.2f}% PEC={te11_pec*100:5.2f}%")

    # Compute convergence slopes for jump & PEC trace metrics
    slopes = {}
    for cfg_name in ["regular_p1", "regular_l1", "jitter25_p1"]:
        rows = results[cfg_name]
        h = [r["h_nom"] for r in rows]
        slopes[cfg_name] = {
            "mms_jump_tan_L2_rel": fit_ols_log_rate(h, [r["mms"]["jump_tan_L2_rel"] for r in rows]),
            "mms_dg_jump_curl_ratio": fit_ols_log_rate(h, [r["mms"]["dg_jump_curl_ratio"] for r in rows]),
            "mms_pec_trace_L2_rel": fit_ols_log_rate(h, [r["mms"]["pec_trace_L2_rel"] for r in rows]),
        }
        if cfg_name != "regular_l1":
            for lbl in ["TE10", "TE11", "TE22"]:
                slopes[cfg_name][f"{lbl}_jump_tan_L2_rel"] = fit_ols_log_rate(h, [r["cavity"][lbl]["jump_tan_L2_rel"] for r in rows])
                slopes[cfg_name][f"{lbl}_pec_trace_L2_rel"] = fit_ols_log_rate(h, [r["cavity"][lbl]["pec_trace_L2_rel"] for r in rows])
                slopes[cfg_name][f"{lbl}_dg_jump_curl_ratio"] = fit_ols_log_rate(h, [r["cavity"][lbl]["dg_jump_curl_ratio"] for r in rows])

    return {"curves": results, "slopes": slopes}


def run_part_b_jump_stabilization():
    print("\n--- Part B: Comparative Explicit Tangential-Jump Penalty (IPDG-like) ---")
    ana_modes = analytical_rect_modes(np.pi, np.pi, n_modes=12)
    ana_kc = np.array([m["kc"] for m in ana_modes[:10]])

    # 1. Sweep on 21x21 (regular and 25% jitter): pure jump vs div-curl + jump
    sweep_21 = {"regular": [], "jitter25": []}
    for cname, jit, itype in [("regular", 0.0, "alternating"), ("jitter25", 0.25, "random")]:
        N = 21
        h_nom = np.pi / (N - 1)
        coords, vecs, is_bnd = generate_cavity_mesh(
            Nx=N, Ny=N, Lx=np.pi, Ly=np.pi, interior_type=itype, jitter_frac=jit, seed=42
        )
        t_a0 = time.perf_counter()
        _, Kc, Kd, M, stats, gauss_data = assemble_vnmm_dimensionless_fast(
            coords, vecs, basis="P1", tol_hat=0.80, s_div=0.0, ncx=N - 1, ncy=N - 1, points_per_dir=3, h_local=h_nom, return_gauss_data=True
        )
        t_vnmm_asm = time.perf_counter() - t_a0

        t_j0 = time.perf_counter()
        jump_info = compute_jump_pairs_and_matrix(
            coords, vecs, h_nom, n_sub=4 * (N - 1), basis="P1", tol_hat=0.80, build_jump_matrix=True
        )
        t_jump_asm = time.perf_counter() - t_j0
        Kj = jump_info["K_jump"]

        int_idx = np.where(~is_bnd)[0]
        Kc_r = Kc[int_idx, :][:, int_idx].toarray()
        Kd_r = Kd[int_idx, :][:, int_idx].toarray()
        Kj_r = Kj[int_idx, :][:, int_idx].toarray()
        M_r = M[int_idx, :][:, int_idx].toarray()

        configs = [
            (0.0, 0.0), (0.0, 1.0), (0.0, 5.0), (0.0, 20.0),
            (6.0, 0.0), (6.0, 0.1), (6.0, 0.5), (6.0, 1.0), (6.0, 5.0),
        ]
        for s_div, g_j in configs:
            K_eff = Kc_r + s_div * Kd_r + g_j * Kj_r
            vals, vecs_r = la.eigh(K_eff, M_r)
            pos = vals > 1e-3
            vals = vals[pos]
            vecs_r = vecs_r[:, pos]
            # Classify via R_div <= 50%
            r_divs = []
            spur_in_10 = 0
            phys_vals = []
            phys_vecs = []
            for m_i in range(min(30, len(vals))):
                v = vecs_r[:, m_i]
                ec = float(v @ (Kc_r @ v))
                ed = float(v @ (Kd_r @ v))
                r_p = (ed / ec) * 100.0 if ec > 1e-14 else 1e9
                r_divs.append(r_p)
                if r_p > 50.0 and m_i < 10:
                    spur_in_10 += 1
                elif r_p <= 50.0 and len(phys_vals) < 10:
                    phys_vals.append(vals[m_i])
                    phys_vecs.append(v)

            if len(phys_vals) == 10:
                kc_err = np.abs(np.sqrt(np.array(phys_vals)) - ana_kc) / ana_kc * 100.0
                mean_kc_err = float(np.mean(kc_err))
            else:
                mean_kc_err = 999.0

            # Measure TE10 or lowest mode tangential jump if available
            te10_jt = np.nan
            if len(phys_vecs) > 0:
                ef = np.zeros(len(coords))
                ef[int_idx] = phys_vecs[0]
                jm = eval_field_jump_and_pec_metrics(ef, jump_info, gauss_data)
                te10_jt = jm["jump_tan_L2_rel"]

            cond_K = float(np.linalg.cond(K_eff))
            sweep_21[cname].append({
                "s_div": s_div,
                "gamma_J": g_j,
                "spur_in_10": spur_in_10,
                "mean_kc_err_pct": mean_kc_err,
                "te10_jump_tan_L2_rel": float(te10_jt),
                "cond_K": cond_K,
                "t_vnmm_asm_s": float(t_vnmm_asm),
                "t_jump_asm_s": float(t_jump_asm),
            })
            print(f"[IPDG {cname:8s} 21x21] s_div={s_div:3.1f} gamma_J={g_j:4.1f} | spur10={spur_in_10:2d} | "
                  f"err_kc={mean_kc_err:6.2f}% | TE10_Jt={te10_jt*100:5.2f}% | cond={cond_K:.2e} (t_j={t_jump_asm:.2f}s)")

    # 2. Refinement comparison s_div=6.0, gamma_J=0.0 vs gamma_J=1.0 across N in [15, 22, 29, 36]
    conv_cmp = {"regular": [], "jitter25": []}
    for cname, jit, itype in [("regular", 0.0, "alternating"), ("jitter25", 0.25, "random")]:
        for N in [15, 22, 29, 36]:
            h_nom = np.pi / (N - 1)
            coords, vecs, is_bnd = generate_cavity_mesh(
                Nx=N, Ny=N, Lx=np.pi, Ly=np.pi, interior_type=itype, jitter_frac=jit, seed=42
            )
            t0 = time.perf_counter()
            _, Kc, Kd, M, _, gauss_data = assemble_vnmm_dimensionless_fast(
                coords, vecs, basis="P1", tol_hat=0.80, s_div=0.0, ncx=N - 1, ncy=N - 1, points_per_dir=3, h_local=h_nom, return_gauss_data=True
            )
            t_asm_base = time.perf_counter() - t0
            tj0 = time.perf_counter()
            jump_info = compute_jump_pairs_and_matrix(
                coords, vecs, h_nom, n_sub=4 * (N - 1), basis="P1", tol_hat=0.80, build_jump_matrix=True
            )
            t_asm_jump = time.perf_counter() - tj0
            int_idx = np.where(~is_bnd)[0]
            row_n = {"nx": N, "h_nom": h_nom, "t_asm_base_s": t_asm_base, "t_asm_jump_s": t_asm_jump}
            for g_j, tag in [(0.0, "no_jump"), (1.0, "gammaJ_1")]:
                K_tot = (Kc + 6.0 * Kd + g_j * jump_info["K_jump"])[int_idx, :][:, int_idx]
                Kd_r = Kd[int_idx, :][:, int_idx]
                Kc_r = Kc[int_idx, :][:, int_idx]
                M_r = M[int_idx, :][:, int_idx]
                k_req = 16
                vals, vecs_r = eigsh(K_tot, M=M_r, k=k_req, sigma=-1e-3, which="LM")
                order = np.argsort(np.real(vals))
                vals = np.real(vals[order])
                vecs_r = np.real(vecs_r[:, order])
                mask = vals > 1e-3
                vals = vals[mask][:10]
                vecs_r = vecs_r[:, mask][:, :10]
                spur10 = sum(
                    1 for m_i in range(10)
                    if (vecs_r[:, m_i] @ (Kd_r @ vecs_r[:, m_i])) / max(vecs_r[:, m_i] @ (Kc_r @ vecs_r[:, m_i]), 1e-14) > 0.5
                )
                err_kc = float(np.mean(np.abs(np.sqrt(vals) - ana_kc) / ana_kc * 100.0))
                row_n[tag] = {"mean_kc_err_pct": err_kc, "spur_in_10": spur10}
            conv_cmp[cname].append(row_n)
            print(f"[IPDG Conv {cname:8s}] N={N:2d} | no_jump={row_n['no_jump']['mean_kc_err_pct']:5.2f}% (sp={row_n['no_jump']['spur_in_10']}) | "
                  f"gJ=1.0={row_n['gammaJ_1']['mean_kc_err_pct']:5.2f}% (sp={row_n['gammaJ_1']['spur_in_10']}) | "
                  f"t_base={t_asm_base:.2f}s t_jump={t_asm_jump:.2f}s")

    # 3. Driven MMS check with gamma_J K_jump at N=29 (regular matched & 25%-jittered over-integrated)
    mms_check = {"regular": [], "jitter25": []}
    N_mms = 29
    h_mms = np.pi / (N_mms - 1)
    for cname, jit, itype, ncx, ppd in [
        ("regular", 0.0, "alternating", N_mms - 1, 3),
        ("jitter25", 0.25, "random", 2 * (N_mms - 1), 2),
    ]:
        coords, vecs, is_bnd = generate_cavity_mesh(
            Nx=N_mms, Ny=N_mms, Lx=np.pi, Ly=np.pi, interior_type=itype, jitter_frac=jit, seed=42
        )
        K_base, _, _, M, _, gdata = assemble_vnmm_dimensionless_fast(
            coords, vecs, basis="P1", tol_hat=0.80, s_div=6.0, ncx=ncx, ncy=ncx, points_per_dir=ppd, h_local=h_mms, return_gauss_data=True
        )
        jinfo_m = compute_jump_pairs_and_matrix(
            coords, vecs, h_mms, n_sub=4 * (N_mms - 1), basis="P1", tol_hat=0.80, build_jump_matrix=True
        )
        pts = gdata["pts"]
        wts = gdata["weights"]
        E_ex_g = np.column_stack([np.sin(pts[:, 0]) * np.cos(pts[:, 1]), -np.cos(pts[:, 0]) * np.sin(pts[:, 1])])
        curl_ex_g = 2.0 * np.sin(pts[:, 0]) * np.sin(pts[:, 1])
        nE_ex = float(np.sqrt(np.sum(np.sum(E_ex_g ** 2, axis=1) * wts)))
        nC_ex = float(np.sqrt(np.sum((curl_ex_g ** 2) * wts)))
        for g_j in [0.0, 0.5, 1.0, 5.0, 20.0]:
            K_use = K_base + g_j * jinfo_m["K_jump"]
            e_sol = solve_mms_field(coords, vecs, is_bnd, K_use, M, gdata, kappa=1.0)
            E_h, curl_h, _ = evaluate_discrete_field_at_gauss(e_sol, gdata)
            err_L2 = float(np.sqrt(np.sum(np.sum((E_h - E_ex_g) ** 2, axis=1) * wts)) / nE_ex * 100.0)
            err_curl = float(np.sqrt(np.sum(((curl_h - curl_ex_g) ** 2) * wts)) / nC_ex * 100.0)
            jm = eval_field_jump_and_pec_metrics(e_sol, jinfo_m, gdata)
            eta_dg = float((jm["jump_tan_L2_raw"] / np.sqrt(h_mms)) / max(jm["norm_curl_L2"], 1e-14))
            mms_check[cname].append({
                "gamma_J": float(g_j),
                "err_L2_pct": err_L2,
                "err_curl_pct": err_curl,
                "jump_tan_L2_rel": float(jm["jump_tan_L2_rel"]),
                "eta_DG": eta_dg,
            })
            print(f"[MMS {cname:8s} N=29] gamma_J={g_j:4.1f} | L2={err_L2:6.3f}% | curl={err_curl:6.3f}% | Jt={jm['jump_tan_L2_rel']*100:5.2f}% | eta_DG={eta_dg:.4f}")

    return {"sweep_21x21": sweep_21, "refinement_comparison": conv_cmp, "mms_gamma_j_check": mms_check}


def main():
    t0 = time.perf_counter()
    print("=" * 90)
    print("EXP 3: TANGENTIAL JUMPS, PEC CONTINUOUS TRACE, AND EXPLICIT JUMP PENALTY COMPARISON")
    print("=" * 90)
    part_a = run_part_a_jumps()
    part_b = run_part_b_jump_stabilization()
    payload = {
        "metadata": {"tol_hat": 0.80, "s_div": 6.0, "elapsed_s": float(time.perf_counter() - t0)},
        "part_a_jump_and_pec_quantification": part_a,
        "part_b_jump_stabilization_comparison": part_b,
    }
    out_path = save_json("exp3_tangential_jumps_and_pec_trace.json", payload)
    print(f"\nSaved: {out_path} ({payload['metadata']['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
