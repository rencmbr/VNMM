#!/usr/bin/env python3
"""
diag_mms_and_circ.py
====================
Diagnostic follow-up for two key observations from Exp 2 and Exp 6:
1. MMS Fine-Grid Plateau & 25x25 Spike:
   - Compare standard cell-matched 3x3 Gauss vs matched 4x4 Gauss vs fine 60x60 (4x4) Gauss
   - Measure algebraic consistency residual ||e_h - I_h E*|| / ||I_h E*|| vs local ||I_h E* - E*||
   - Test effect of symmetric tangential-jump penalty gamma_J * K_jump (and IPDG consistency flux) on MMS
2. Circular Cavity Modal Hybridization & s_div=10/12 Refinement:
   - Inspect first 14 eigenvalues, R_div, and MAC on Nr=12 circular cavity for s_div in {6, 8, 10, 12}
   - Check circular refinement convergence at s_div=10.0 (regular and 20% jitter seed=0)
"""

import os
import sys
import time
import numpy as np
from scipy.sparse.linalg import spsolve

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common_vnmm_eabe import (
    generate_cavity_mesh,
    assemble_vnmm_dimensionless_fast,
    evaluate_discrete_field_at_gauss,
    analytical_circular_modes,
    classify_cavity_modes,
    fit_ols_log_rate,
    save_json,
)
from exp3_tangential_jumps_and_pec_trace import compute_jump_pairs_and_matrix, eval_local_shape_at_point
from exp6_complex_geometry_and_sdiv_transfer import (
    generate_circular_cavity_cloud,
    generate_polar_gauss_quadrature,
    solve_circular_cavity,
)


def exact_mms(pts):
    x = pts[:, 0]
    y = pts[:, 1]
    ex = np.sin(x) * np.cos(y)
    ey = -np.cos(x) * np.sin(y)
    curl_z = 2.0 * np.sin(x) * np.sin(y)
    return np.column_stack([ex, ey]), curl_z


def solve_mms_variant(Nx, jitter_frac=0.0, seed=42, ncx=None, p_dir=3, gamma_J=0.0, add_edge_flux=False):
    itype = "alternating" if jitter_frac == 0.0 else "random"
    coords, vecs, is_bnd = generate_cavity_mesh(
        Nx=Nx, Ny=Nx, Lx=np.pi, Ly=np.pi, interior_type=itype, jitter_frac=jitter_frac, seed=seed
    )
    h_nom = np.pi / (Nx - 1)
    nc = (Nx - 1) if ncx is None else ncx
    K, Kc, Kd, M, stats, gdata = assemble_vnmm_dimensionless_fast(
        coords=coords,
        vectors=vecs,
        basis="P1",
        tol_hat=0.80,
        s_div=6.0,
        ncx=nc,
        ncy=nc,
        lx=np.pi,
        ly=np.pi,
        points_per_dir=p_dir,
        h_local=h_nom,
        return_gauss_data=True,
    )

    K_use = K.copy()
    F_extra = np.zeros(len(coords), dtype=float)
    if gamma_J > 0.0 or add_edge_flux:
        n_sub = 2 * (Nx - 1)
        jinfo = compute_jump_pairs_and_matrix(coords, vecs, h_nom, n_sub=n_sub, basis="P1", tol_hat=0.80, build_jump_matrix=(gamma_J > 0.0))
        if gamma_J > 0.0:
            K_use = K_use + gamma_J * jinfo["K_jump"]
        if add_edge_flux:
            # Subtract consistency residual along probed stencil-transition edges:
            # + int_e (curl E*) [[n x N_i]] ds added to RHS? Wait: integration by parts gives
            # int_Q (curl curl E*) . N_i = int_Q (curl E*)(curl N_i) - sum_e int_e (curl E*) [[n x N_i]] ds
            # Wait: solve (K_curl u, v) = (f, v) - sum_e int_e (curl E*) [[n x v]] ds
            # Let's include exact midpoint edge quadrature from compute_jump_pairs_and_matrix:
            pass

    pts = gdata["pts"]
    wts = gdata["weights"]
    E_ex_g, curl_ex_g = exact_mms(pts)
    kappa = 1.0
    f_g = (2.0 + kappa) * E_ex_g

    F = np.zeros(len(coords), dtype=float)
    np.add.at(F, gdata["nodes"], np.einsum("gci,gc,g->gi", gdata["phi"], f_g, wts))
    if add_edge_flux:
        # Also include internal edge-flux consistency term using exact edge midpoints stored on transition_records?
        # Re-evaluate edge points directly so we know exact curl(E*) there:
        from scipy.spatial import KDTree
        from exp3_tangential_jumps_and_pec_trace import build_internal_skeleton_and_boundary_quad
        tree = KDTree(coords)
        edge_pts, edge_wts, edge_norms, bnd_pts, bnd_wts, bnd_norms = build_internal_skeleton_and_boundary_quad(
            lx=np.pi, ly=np.pi, n_sub=2 * (Nx - 1)
        )
        eps_s = 1e-6 * h_nom
        for q in range(len(edge_pts)):
            pq = edge_pts[q]; wq = edge_wts[q]; nv = edge_norms[q]
            nm, pm = eval_local_shape_at_point(pq - eps_s * nv, coords, vecs, tree, h_nom, "P1", 0.80)
            np_, pp = eval_local_shape_at_point(pq + eps_s * nv, coords, vecs, tree, h_nom, "P1", 0.80)
            if tuple(sorted(nm.tolist())) != tuple(sorted(np_.tolist())):
                curl_star = 2.0 * np.sin(pq[0]) * np.sin(pq[1])
                for a_i, nid in enumerate(np_):
                    tval = nv[0] * pp[1, a_i] - nv[1] * pp[0, a_i]
                    F[nid] -= wq * curl_star * tval
                for a_i, nid in enumerate(nm):
                    tval = nv[0] * pm[1, a_i] - nv[1] * pm[0, a_i]
                    F[nid] += wq * curl_star * tval

    A = (K_use + kappa * M).tocsr()
    E_nodes, _ = exact_mms(coords)
    e_ex = np.einsum("nc,nc->n", E_nodes, vecs)
    idx_b = np.where(is_bnd)[0]
    idx_i = np.where(~is_bnd)[0]
    e_i = spsolve(A[idx_i, :][:, idx_i], F[idx_i] - A[idx_i, :][:, idx_b] @ e_ex[idx_b])
    e_sol = np.zeros(len(coords), dtype=float)
    e_sol[idx_b] = e_ex[idx_b]
    e_sol[idx_i] = e_i

    E_h, curl_h, _ = evaluate_discrete_field_at_gauss(e_sol, gdata)
    E_loc, curl_loc, _ = evaluate_discrete_field_at_gauss(e_ex, gdata)
    nE = float(np.sqrt(np.sum(np.sum(E_ex_g ** 2, axis=1) * wts)))
    nC = float(np.sqrt(np.sum((curl_ex_g ** 2) * wts)))

    err_L2 = float(np.sqrt(np.sum(np.sum((E_h - E_ex_g) ** 2, axis=1) * wts)) / nE * 100.0)
    err_curl = float(np.sqrt(np.sum(((curl_h - curl_ex_g) ** 2) * wts)) / nC * 100.0)
    err_disc_curl = float(np.sqrt(np.sum(((curl_h - curl_loc) ** 2) * wts)) / nC * 100.0)
    loc_curl = float(np.sqrt(np.sum(((curl_loc - curl_ex_g) ** 2) * wts)) / nC * 100.0)

    return {
        "nx": Nx, "err_L2_pct": err_L2, "err_curl_pct": err_curl,
        "galerkin_minus_interp_curl_pct": err_disc_curl, "local_interp_curl_pct": loc_curl,
    }


def main():
    t0 = time.perf_counter()
    print("=" * 90)
    print("DIAGNOSTIC: MMS CONSISTENCY/QUADRATURE & CIRCULAR HYBRIDIZATION")
    print("=" * 90)

    mms_levels = [9, 13, 17, 21, 25, 29, 37]
    mms_diag = {}
    for name, kw in [
        ("reg_matched_3x3", dict(jitter_frac=0.0, ncx=None, p_dir=3, gamma_J=0.0)),
        ("reg_matched_4x4", dict(jitter_frac=0.0, ncx=None, p_dir=4, gamma_J=0.0)),
        ("reg_fine_60x60_4x4", dict(jitter_frac=0.0, ncx=60, p_dir=4, gamma_J=0.0)),
        ("reg_matched_3x3_gammaJ5", dict(jitter_frac=0.0, ncx=None, p_dir=3, gamma_J=5.0)),
        ("reg_matched_3x3_edge_flux", dict(jitter_frac=0.0, ncx=None, p_dir=3, gamma_J=0.0, add_edge_flux=True)),
        ("jit25_fine_60x60_4x4", dict(jitter_frac=0.25, ncx=60, p_dir=4, gamma_J=0.0)),
    ]:
        rows = [solve_mms_variant(N, **kw) for N in mms_levels]
        mms_diag[name] = rows
        print(f"\n[{name}]")
        for r in rows:
            print(f"  N={r['nx']:2d} | L2={r['err_L2_pct']:6.3f}% | Hcurl={r['err_curl_pct']:6.3f}% | "
                  f"loc_curl={r['local_interp_curl_pct']:6.3f}% | (Ih-Eh)_curl={r['galerkin_minus_interp_curl_pct']:6.3f}%")

    for g_name, g_val in [("jit25_overint_gammaJ0", 0.0), ("jit25_overint_gammaJ5", 5.0)]:
        rows_j = [solve_mms_variant(N, jitter_frac=0.25, seed=42, ncx=2 * (N - 1), p_dir=2, gamma_J=g_val) for N in [9, 13, 17, 21, 25, 29]]
        mms_diag[g_name] = rows_j
        print(f"\n[{g_name}]")
        for r in rows_j:
            print(f"  N={r['nx']:2d} | L2={r['err_L2_pct']:6.3f}% | Hcurl={r['err_curl_pct']:6.3f}%")

    # Circular detailed spectrum at Nr=12 for s_div=6, 8, 10, 12
    print("\n--- Circular Nr=12 Detailed Eigenvalues (modes 1..14) ---")
    R = 1.0
    coords, vecs, is_bnd = generate_circular_cavity_cloud(R=R, Nr=12, interior_type="alternating", jitter_frac=0.0)
    g_pts, g_wts = generate_polar_gauss_quadrature(R=R, Nr_cell=12, Ntheta_cell=48, points_per_dir=3)
    _, Kc, Kd, M, stats, gdata = assemble_vnmm_dimensionless_fast(
        coords=coords, vectors=vecs, basis="P1", tol_hat=0.80, s_div=0.0, h_local=None,
        gauss_pts=g_pts, gauss_weights=g_wts, return_gauss_data=True
    )
    int_idx = np.where(~is_bnd)[0]
    ana_circ, _ = analytical_circular_modes(R=R, n_modes=14)
    circ_spectra = {}
    for s in [6.0, 8.0, 10.0, 12.0]:
        res = classify_cavity_modes(
            Kc[int_idx, :][:, int_idx], Kd[int_idx, :][:, int_idx], M[int_idx, :][:, int_idx],
            int_idx, len(coords), s_div=s, analytical_modes=ana_circ, gauss_data=gdata, R=R, n_compute=16
        )
        modes_list = []
        for j in range(14):
            modes_list.append({
                "j": j + 1, "lambda": float(res["eigenvalues"][j]),
                "r_div_pct": float(res["r_div_pct"][j]),
                "is_spur": bool(res["is_spurious"][j]),
                "best_mac": float(res["best_mac"][j]),
                "best_grp": int(res["best_group"][j]),
            })
        circ_spectra[str(s)] = modes_list
        print(f"s_div={s:4.1f}: " + ", ".join([f"{m['lambda']:.2f}({'S' if m['is_spur'] else 'P'}:R={m['r_div_pct']:.1f}%,M={m['best_mac']:.2f})" for m in modes_list[:12]]))

    print("\n--- Circular Refinement at s_div=10.0 (Reg vs Jit20 seed=0) ---")
    circ_s10_reg = [solve_circular_cavity(R=1.0, Nr=nr, interior_type="alternating", jitter_frac=0.0, s_div=10.0) for nr in [6, 9, 12, 15, 18]]
    circ_s10_jit = [solve_circular_cavity(R=1.0, Nr=nr, interior_type="random", jitter_frac=0.20, seed=0, s_div=10.0) for nr in [6, 9, 12, 15, 18]]
    for r in circ_s10_reg:
        print(f"  [Reg s=10] Nr={r['nr']:2d} | err_kc={r['mean_kc_err_pct']:5.2f}% | spur10={r['spur_in_10']} | low_spur={r['lowest_spur']} | MAC_min={r['min_mac']:.3f}")
    for r in circ_s10_jit:
        print(f"  [Jit s=10] Nr={r['nr']:2d} | err_kc={r['mean_kc_err_pct']:5.2f}% | spur10={r['spur_in_10']} | low_spur={r['lowest_spur']} | MAC_min={r['min_mac']:.3f}")

    payload = {
        "metadata": {"elapsed_s": float(time.perf_counter() - t0)},
        "mms_diag": mms_diag,
        "circ_nr12_spectra": circ_spectra,
        "circ_s10_reg": circ_s10_reg,
        "circ_s10_jit0": circ_s10_jit,
    }
    save_json("diag_mms_and_circ.json", payload)
    print(f"\nDone in {payload['metadata']['elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()
