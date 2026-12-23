#!/usr/bin/env python3
"""
exp2_mms_extended.py (R1-M7)
============================
Extended Method of Manufactured Solutions (MMS) study addressing R1-M7:
1. Compares canonical dimensionless selection (Tol_hat=0.80) vs legacy
   dimensional Tol_det=1e-4*(h/h_ref)^4 to diagnose the 25x25 non-monotonicity.
2. Extends regular-grid refinement to 8 levels (N in {9,13,17,21,25,29,37,45})
   for both P1 and L1 bases.
3. Separates local pointwise derivative interpolation error (exact nodal DoFs e*)
   from the global broken H(curl) semi-norm error in the Galerkin MMS solve.
4. Performs MMS convergence on random point clouds (25% jitter + random directors)
   across 5 independent seeds on all 8 grid levels.
5. Computes OLS log-log regression slopes, R^2, 95% CIs, and slope sensitivity
   across three fitting windows: all_8 (9..45), orig_6 (9..29), fine_4 (25..45).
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
    fit_ols_log_rate,
    save_json,
)


def exact_solution_mms_vec(pts):
    x = pts[:, 0]
    y = pts[:, 1]
    ex = np.sin(x) * np.cos(y)
    ey = -np.cos(x) * np.sin(y)
    return np.column_stack([ex, ey])


def exact_curl_mms_vec(pts):
    return 2.0 * np.sin(pts[:, 0]) * np.sin(pts[:, 1])


def run_single_mms(Nx, basis="P1", jitter_frac=0.0, interior_type="alternating", seed=42, use_legacy_tol=False, s_div=6.0, kappa=1.0):
    coords, vecs, is_bnd = generate_cavity_mesh(
        Nx=Nx, Ny=Nx, Lx=np.pi, Ly=np.pi, interior_type=interior_type, jitter_frac=jitter_frac, seed=seed
    )
    h_nom = np.pi / (Nx - 1)
    h_ref = np.pi / 20.0
    if use_legacy_tol:
        leg_tol = 1e-4 * (h_nom / h_ref) ** 4 if basis.upper() == "P1" else 1e-4 * (h_nom / h_ref)
    else:
        leg_tol = 1e-4 * (h_nom / h_ref) if basis.upper() == "L1" else None

    K, K_curl, K_div, M, stats, gauss_data = assemble_vnmm_dimensionless_fast(
        coords=coords,
        vectors=vecs,
        basis=basis,
        tol_hat=0.80,
        s_div=s_div,
        ncx=Nx - 1,
        ncy=Nx - 1,
        lx=np.pi,
        ly=np.pi,
        points_per_dir=3,
        h_local=h_nom,
        legacy_det_tolerance=leg_tol,
        return_gauss_data=True,
    )

    A_mat = (K + kappa * M).tocsr()
    pts = gauss_data["pts"]
    wts = gauss_data["weights"]
    nodes = gauss_data["nodes"]
    phi = gauss_data["phi"]

    E_ex_g = exact_solution_mms_vec(pts)
    curl_ex_g = exact_curl_mms_vec(pts)
    f_g = (2.0 + kappa) * E_ex_g

    # Vectorized RHS assembly: F[node] += sum_g w_g * (phi_g . f_g)
    local_F = np.einsum("gci,gc,g->gi", phi, f_g, wts)
    F = np.zeros(len(coords), dtype=float)
    np.add.at(F, nodes, local_F)

    E_ex_nodes = exact_solution_mms_vec(coords)
    e_exact = np.einsum("nc,nc->n", E_ex_nodes, vecs)

    idx_bnd = np.where(is_bnd)[0]
    idx_int = np.where(~is_bnd)[0]
    A_ii = A_mat[idx_int, :][:, idx_int]
    A_ib = A_mat[idx_int, :][:, idx_bnd]
    rhs_int = F[idx_int] - A_ib @ e_exact[idx_bnd]
    e_sol_int = spsolve(A_ii, rhs_int)

    e_sol = np.zeros(len(coords), dtype=float)
    e_sol[idx_bnd] = e_exact[idx_bnd]
    e_sol[idx_int] = e_sol_int

    err_dof_rel = float(np.max(np.abs(e_sol_int - e_exact[idx_int])) / np.max(np.abs(e_exact[idx_int])))

    # 1. Global Galerkin errors in L2 and broken H(curl) semi-norm
    E_h, curl_h, div_h = evaluate_discrete_field_at_gauss(e_sol, gauss_data)
    norm_E_sq = float(np.sum(np.sum(E_ex_g ** 2, axis=1) * wts))
    norm_curl_sq = float(np.sum((curl_ex_g ** 2) * wts))

    err_L2_rel = float(np.sqrt(np.sum(np.sum((E_h - E_ex_g) ** 2, axis=1) * wts) / norm_E_sq))
    err_curl_rel = float(np.sqrt(np.sum(((curl_h - curl_ex_g) ** 2) * wts) / norm_curl_sq))
    div_res_L2 = float(np.sqrt(np.sum((div_h ** 2) * wts)))

    # 2. Pure local interpolation errors using exact nodal projections e_exact
    E_interp, curl_interp, _ = evaluate_discrete_field_at_gauss(e_exact, gauss_data)
    loc_E_L2_rel = float(np.sqrt(np.sum(np.sum((E_interp - E_ex_g) ** 2, axis=1) * wts) / norm_E_sq))
    loc_curl_L2_rel = float(np.sqrt(np.sum(((curl_interp - curl_ex_g) ** 2) * wts) / norm_curl_sq))
    loc_curl_rms = float(np.sqrt(np.mean((curl_interp - curl_ex_g) ** 2)))

    return {
        "nx": int(Nx),
        "total_nodes": int(len(coords)),
        "interior_dofs": int(len(idx_int)),
        "h_nom": float(h_nom),
        "err_L2_pct": err_L2_rel * 100.0,
        "err_curl_pct": err_curl_rel * 100.0,
        "err_DoF_pct": err_dof_rel * 100.0,
        "div_res_L2": div_res_L2,
        "local_interp_L2_pct": loc_E_L2_rel * 100.0,
        "local_interp_curl_L2_pct": loc_curl_L2_rel * 100.0,
        "local_interp_curl_rms": loc_curl_rms,
        "k_mean": stats["k_mean"],
        "cond_hat_max": stats["cond_hat_max"],
    }


def compute_slope_sensitivity(rows):
    h = np.array([r["h_nom"] for r in rows])
    metrics = ["err_L2_pct", "err_curl_pct", "err_DoF_pct", "local_interp_curl_L2_pct"]
    windows = {
        "all_8_9_to_45": slice(0, len(rows)),
        "orig_6_9_to_29": slice(0, min(6, len(rows))),
        "fine_4_25_to_45": slice(max(0, len(rows) - 4), len(rows)),
    }
    out = {}
    for m in metrics:
        vals = np.array([r[m] for r in rows])
        out[m] = {}
        for wname, sl in windows.items():
            out[m][wname] = fit_ols_log_rate(h[sl], vals[sl])
    return out


def main():
    t0 = time.perf_counter()
    print("=" * 90)
    print("EXP 2: EXTENDED MMS STUDY (TOL_HAT DIAGNOSTIC, 8 LEVELS, RANDOM CLOUDS) (R1-M7)")
    print("=" * 90)

    levels = [9, 13, 17, 21, 25, 29, 37, 45]

    print("\n--- Part A: Regular P1 with Legacy Tol_det vs Dimensionless Tol_hat=0.80 ---")
    p1_legacy = [run_single_mms(N, basis="P1", jitter_frac=0.0, interior_type="alternating", use_legacy_tol=True) for N in levels]
    p1_dimless = [run_single_mms(N, basis="P1", jitter_frac=0.0, interior_type="alternating", use_legacy_tol=False) for N in levels]
    l1_reg = [run_single_mms(N, basis="L1", jitter_frac=0.0, interior_type="alternating", use_legacy_tol=True) for N in levels]

    for rl, rd in zip(p1_legacy, p1_dimless):
        print(f"N={rl['nx']:2d} | Legacy(1e-4*h^4): L2={rl['err_L2_pct']:6.3f}% Hcurl={rl['err_curl_pct']:6.3f}% | "
              f"Dimless(0.80): L2={rd['err_L2_pct']:6.3f}% Hcurl={rd['err_curl_pct']:6.3f}% (loc_curl={rd['local_interp_curl_L2_pct']:6.3f}%)")

    reg_slopes_leg = compute_slope_sensitivity(p1_legacy)
    reg_slopes_dim = compute_slope_sensitivity(p1_dimless)
    print("\nRegular P1 (Tol_hat=0.80) Slopes [L2 / Hcurl]:")
    for w in ["all_8_9_to_45", "orig_6_9_to_29", "fine_4_25_to_45"]:
        print(f"  {w:16s}: p_L2 = {reg_slopes_dim['err_L2_pct'][w]['p']:.2f} (R2={reg_slopes_dim['err_L2_pct'][w]['r2']:.4f}), "
              f"p_Hcurl = {reg_slopes_dim['err_curl_pct'][w]['p']:.2f} (R2={reg_slopes_dim['err_curl_pct'][w]['r2']:.4f}), "
              f"p_loc_curl = {reg_slopes_dim['local_interp_curl_L2_pct'][w]['p']:.2f}")

    # ------------------------------------------------------------------
    # Part B: Random Point Clouds (25% jitter + random directors, 5 seeds)
    # ------------------------------------------------------------------
    print("\n--- Part B: Random Clouds (25% Jitter + Random Directors, 5 Seeds, Tol_hat=0.80) ---")
    seeds = [42, 101, 202, 303, 404]
    rand_summary = []
    rand_per_seed = {str(s): [] for s in seeds}

    for N in levels:
        per_N = []
        for s in seeds:
            r = run_single_mms(N, basis="P1", jitter_frac=0.25, interior_type="random", seed=s, use_legacy_tol=False)
            per_N.append(r)
            rand_per_seed[str(s)].append(r)
        mean_row = {
            "nx": int(N),
            "h_nom": float(np.pi / (N - 1)),
            "interior_dofs": int(per_N[0]["interior_dofs"]),
            "err_L2_pct_mean": float(np.mean([x["err_L2_pct"] for x in per_N])),
            "err_L2_pct_std": float(np.std([x["err_L2_pct"] for x in per_N], ddof=1)),
            "err_curl_pct_mean": float(np.mean([x["err_curl_pct"] for x in per_N])),
            "err_curl_pct_std": float(np.std([x["err_curl_pct"] for x in per_N], ddof=1)),
            "err_DoF_pct_mean": float(np.mean([x["err_DoF_pct"] for x in per_N])),
            "err_DoF_pct_std": float(np.std([x["err_DoF_pct"] for x in per_N], ddof=1)),
            "div_res_L2_mean": float(np.mean([x["div_res_L2"] for x in per_N])),
            "local_interp_curl_L2_pct_mean": float(np.mean([x["local_interp_curl_L2_pct"] for x in per_N])),
            "local_interp_curl_L2_pct_std": float(np.std([x["local_interp_curl_L2_pct"] for x in per_N], ddof=1)),
            # Keys matching compute_slope_sensitivity
            "err_L2_pct": float(np.mean([x["err_L2_pct"] for x in per_N])),
            "err_curl_pct": float(np.mean([x["err_curl_pct"] for x in per_N])),
            "err_DoF_pct": float(np.mean([x["err_DoF_pct"] for x in per_N])),
            "local_interp_curl_L2_pct": float(np.mean([x["local_interp_curl_L2_pct"] for x in per_N])),
        }
        rand_summary.append(mean_row)
        print(f"[Rand5] N={N:2d} | L2={mean_row['err_L2_pct_mean']:6.3f}+/-{mean_row['err_L2_pct_std']:5.3f}% | "
              f"Hcurl={mean_row['err_curl_pct_mean']:6.3f}+/-{mean_row['err_curl_pct_std']:5.3f}% | "
              f"loc_curl={mean_row['local_interp_curl_L2_pct_mean']:6.3f}% | div={mean_row['div_res_L2_mean']:.2e}")

    rand_slopes = compute_slope_sensitivity(rand_summary)
    print("\nRandom P1 Mean Slopes [L2 / Hcurl / loc_curl]:")
    for w in ["all_8_9_to_45", "orig_6_9_to_29", "fine_4_25_to_45"]:
        print(f"  {w:16s}: p_L2 = {rand_slopes['err_L2_pct'][w]['p']:.2f} (R2={rand_slopes['err_L2_pct'][w]['r2']:.4f}), "
              f"p_Hcurl = {rand_slopes['err_curl_pct'][w]['p']:.2f} (R2={rand_slopes['err_curl_pct'][w]['r2']:.4f}), "
              f"p_loc_curl = {rand_slopes['local_interp_curl_L2_pct'][w]['p']:.2f}")

    payload = {
        "metadata": {
            "levels": levels,
            "s_div": 6.0,
            "kappa": 1.0,
            "tol_hat": 0.80,
            "random_jitter_frac": 0.25,
            "random_seeds": seeds,
            "elapsed_s": float(time.perf_counter() - t0),
        },
        "regular_p1_legacy_tol": p1_legacy,
        "regular_p1_dimless_tol_hat_080": p1_dimless,
        "regular_l1": l1_reg,
        "regular_slopes_legacy": reg_slopes_leg,
        "regular_slopes_dimless": reg_slopes_dim,
        "random_p1_5seed_summary": rand_summary,
        "random_p1_per_seed": rand_per_seed,
        "random_slopes": rand_slopes,
    }
    out_path = save_json("exp2_mms_extended.json", payload)
    print(f"\nSaved: {out_path} ({payload['metadata']['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
