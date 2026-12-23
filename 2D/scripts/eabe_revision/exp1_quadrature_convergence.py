#!/usr/bin/env python3
"""
exp1_quadrature_convergence.py (R1-M3)
=======================================
1. Diagnoses the legacy discrepancy between Table 8 (20x20, 3x3 Gauss -> 4.01%)
   and Table 10 (20x20, 4x4 Gauss -> 2.82%; 40x40, 4x4 -> 2.94%).
2. Performs an independent quadrature convergence study on fixed nodal cloud
   (21x21, 361 active DoFs) under the canonical dimensionless criterion (Tol_hat=0.80),
   tracking physical eigenvalues vs ultra-refined quadrature reference (80x80, 4x4),
   matrix Frobenius differences, and explicit SVD / generalized rank-nullity of K_curl.
3. Repeats a focused quadrature check on the 25%-jitter random-director cloud.
"""

import os
import sys
import time
import numpy as np
import scipy.linalg as la

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common_vnmm_eabe import (
    generate_cavity_mesh,
    apply_pec_boundary_conditions,
    assemble_vnmm_dimensionless_fast,
    analytical_rect_modes,
    save_json,
)


def evaluate_single_quadrature(
    coords,
    vectors,
    is_boundary,
    nc,
    p,
    s_div=6.0,
    tol_hat=0.80,
    legacy_det_tol=None,
    h_local=np.pi / 20.0,
):
    K, Kc, Kd, M, stats = assemble_vnmm_dimensionless_fast(
        coords=coords,
        vectors=vectors,
        basis="P1",
        tol_hat=tol_hat,
        s_div=s_div,
        ncx=nc,
        ncy=nc,
        lx=np.pi,
        ly=np.pi,
        points_per_dir=p,
        h_local=h_local,
        legacy_det_tolerance=legacy_det_tol,
        return_gauss_data=False,
    )
    K_red, M_red, _ = apply_pec_boundary_conditions(K, M, is_boundary)
    Kc_red = apply_pec_boundary_conditions(Kc, M, is_boundary)[0]
    Kd_red = apply_pec_boundary_conditions(Kd, M, is_boundary)[0]

    K_arr = K_red.toarray()
    Kc_arr = Kc_red.toarray()
    Kd_arr = Kd_red.toarray()
    M_arr = M_red.toarray()

    # Exact dense generalized eigensolve for fixed 361 DoFs
    vals, vecs = la.eigh(K_arr, M_arr)
    vals_pos = vals[vals > 0.05]
    vecs_pos = vecs[:, vals > 0.05]

    # Identify first 10 physical modes via R_div <= 50% (also verify no spur in first 10)
    phys_vals = []
    spur_vals = []
    for j in range(min(30, len(vals_pos))):
        v = vecs_pos[:, j]
        ec = float(v @ (Kc_arr @ v))
        ed = float(v @ (Kd_arr @ v))
        r_pct = (ed / ec) * 100.0 if ec > 1e-14 else 1e9
        if r_pct <= 50.0:
            phys_vals.append(float(vals_pos[j]))
        else:
            spur_vals.append((j + 1, float(vals_pos[j])))
    first10_phys = np.array(phys_vals[:10], dtype=float)
    spur_in_10 = sum(1 for (rank_idx, _) in spur_vals if rank_idx <= 10)
    lowest_spur = spur_vals[0][1] if spur_vals else None

    # Explicit rank / nullity criteria on K_curl_red
    svals_kc = la.svdvals(Kc_arr)
    sigma_max = float(svals_kc[0])
    sigma_min = float(svals_kc[-1])
    svd_tol = 1e-10 * sigma_max
    rank_svd = int(np.sum(svals_kc > svd_tol))
    nullity_svd = int(Kc_arr.shape[0] - rank_svd)

    vals_kc_gen = la.eigvalsh(Kc_arr, M_arr)
    gen_tol = 1e-6
    nullity_gen = int(np.sum(vals_kc_gen <= gen_tol))
    rank_gen = int(Kc_arr.shape[0] - nullity_gen)

    cond_K = float(np.linalg.cond(K_arr))

    return {
        "nc": int(nc),
        "p": int(p),
        "n_gauss": int(nc * nc * p * p),
        "stats": stats,
        "K_red": K_arr,
        "Kc_red": Kc_arr,
        "M_red": M_arr,
        "first10_phys_lambda": first10_phys,
        "spur_in_10": int(spur_in_10),
        "lowest_spur": lowest_spur,
        "cond_K": cond_K,
        "rank_svd": rank_svd,
        "nullity_svd": nullity_svd,
        "sigma_min_over_max": float(sigma_min / sigma_max),
        "rank_gen": rank_gen,
        "nullity_gen": nullity_gen,
        "min_gen_eig_Kcurl": float(vals_kc_gen[0]),
    }


def summarize_sweep(cases, ref_case, analytical_modes):
    ref_lam = ref_case["first10_phys_lambda"]
    ana_lam = np.array([m["lambda"] for m in analytical_modes[:10]], dtype=float)
    ana_kc = np.array([m["kc"] for m in analytical_modes[:10]], dtype=float)

    rep_idx = [0, 2, 3, 7, 8]  # TE_10, TE_11, TE_20, TE_22, TE_30
    rep_labels = [analytical_modes[i]["label"] for i in rep_idx]

    K_ref = ref_case["K_red"]
    M_ref = ref_case["M_red"]
    norm_K_ref = float(np.linalg.norm(K_ref, "fro"))
    norm_M_ref = float(np.linalg.norm(M_ref, "fro"))

    rows = []
    for c in cases:
        lam = c["first10_phys_lambda"]
        kc = np.sqrt(lam)
        err_ana_kc = np.abs(kc - ana_kc) / ana_kc * 100.0
        err_quad_lam = np.abs(lam - ref_lam) / ref_lam * 100.0
        rel_K = float(np.linalg.norm(c["K_red"] - K_ref, "fro") / norm_K_ref)
        rel_M = float(np.linalg.norm(c["M_red"] - M_ref, "fro") / norm_M_ref)

        rep_errs = {lbl: float(err_quad_lam[i]) for lbl, i in zip(rep_labels, rep_idx)}
        rows.append({
            "nc": c["nc"],
            "p": c["p"],
            "n_gauss": c["n_gauss"],
            "mean_kc_err_ana_pct": float(np.mean(err_ana_kc)),
            "max_kc_err_ana_pct": float(np.max(err_ana_kc)),
            "mean_lambda_diff_vs_ref_pct": float(np.mean(err_quad_lam)),
            "max_lambda_diff_vs_ref_pct": float(np.max(err_quad_lam)),
            "rep_mode_lambda_diff_vs_ref_pct": rep_errs,
            "rel_frob_K": rel_K,
            "rel_frob_M": rel_M,
            "rank_svd": c["rank_svd"],
            "nullity_svd": c["nullity_svd"],
            "sigma_min_over_max": c["sigma_min_over_max"],
            "rank_gen": c["rank_gen"],
            "nullity_gen": c["nullity_gen"],
            "min_gen_eig_Kcurl": c["min_gen_eig_Kcurl"],
            "cond_K": c["cond_K"],
            "spur_in_10": c["spur_in_10"],
            "lowest_spur": c["lowest_spur"],
            "k_mean": c["stats"]["k_mean"],
            "time_asm_s": c["stats"]["time_total_asm"],
            "first10_phys_lambda": lam.tolist(),
        })
    return rows


def main():
    t0 = time.perf_counter()
    print("=" * 90)
    print("EXP 1: INDEPENDENT QUADRATURE CONVERGENCE & LEGACY TABLE 8/10 DIAGNOSTIC (R1-M3)")
    print("=" * 90)

    ana_modes = analytical_rect_modes(np.pi, np.pi, n_modes=12)
    h_nom = np.pi / 20.0

    # ------------------------------------------------------------------
    # Part 1: Diagnostic (Dimensionless Tol_hat=0.80 vs Legacy det_tol=1e-4)
    # ------------------------------------------------------------------
    coords_reg, vecs_reg, bnd_reg = generate_cavity_mesh(
        Nx=21, Ny=21, Lx=np.pi, Ly=np.pi, interior_type="alternating", jitter_frac=0.0, seed=42
    )
    diag_pairs = [(10, 2), (20, 2), (20, 3), (20, 4), (40, 4)]
    diag_results = {"legacy_det_tol_1e4": [], "dimensionless_tol_hat_080": []}

    print("\n--- Part 1: Legacy (det_tol=1e-4) vs Dimensionless (tol_hat=0.80) ---")
    for nc, p in diag_pairs:
        c_leg = evaluate_single_quadrature(
            coords_reg, vecs_reg, bnd_reg, nc, p, s_div=6.0, tol_hat=0.80, legacy_det_tol=1e-4, h_local=h_nom
        )
        c_dim = evaluate_single_quadrature(
            coords_reg, vecs_reg, bnd_reg, nc, p, s_div=6.0, tol_hat=0.80, legacy_det_tol=None, h_local=h_nom
        )
        ana_kc = np.array([m["kc"] for m in ana_modes[:10]])
        e_leg = float(np.mean(np.abs(np.sqrt(c_leg["first10_phys_lambda"]) - ana_kc) / ana_kc * 100.0))
        e_dim = float(np.mean(np.abs(np.sqrt(c_dim["first10_phys_lambda"]) - ana_kc) / ana_kc * 100.0))
        diag_results["legacy_det_tol_1e4"].append({
            "nc": nc, "p": p, "n_gauss": nc*nc*p*p,
            "mean_kc_err_ana_pct": e_leg, "nullity_svd": c_leg["nullity_svd"],
            "k_mean": c_leg["stats"]["k_mean"], "lowest_spur": c_leg["lowest_spur"],
        })
        diag_results["dimensionless_tol_hat_080"].append({
            "nc": nc, "p": p, "n_gauss": nc*nc*p*p,
            "mean_kc_err_ana_pct": e_dim, "nullity_svd": c_dim["nullity_svd"],
            "k_mean": c_dim["stats"]["k_mean"], "lowest_spur": c_dim["lowest_spur"],
        })
        print(f"({nc:2d}x{nc:2d}, {p}x{p}, Ng={nc*nc*p*p:5d}) | Legacy(1e-4): err={e_leg:5.2f}% null={c_leg['nullity_svd']:3d} K={c_leg['stats']['k_mean']:.2f} "
              f"| Dimless(0.80): err={e_dim:5.2f}% null={c_dim['nullity_svd']:3d} K={c_dim['stats']['k_mean']:.2f}")

    # ------------------------------------------------------------------
    # Part 2: Full Independent Quadrature Convergence (Regular 21x21)
    # ------------------------------------------------------------------
    print("\n--- Part 2: Full Quadrature Convergence (Regular 21x21, tol_hat=0.80) ---")
    reg_pairs = [
        (10, 2), (10, 3), (10, 4),
        (20, 2), (20, 3), (20, 4), (20, 5),
        (30, 3), (30, 4),
        (40, 2), (40, 3), (40, 4),
        (60, 4),
    ]
    ref_reg = evaluate_single_quadrature(
        coords_reg, vecs_reg, bnd_reg, nc=80, p=4, s_div=6.0, tol_hat=0.80, h_local=h_nom
    )
    reg_cases = [
        evaluate_single_quadrature(coords_reg, vecs_reg, bnd_reg, nc=nc, p=p, s_div=6.0, tol_hat=0.80, h_local=h_nom)
        for nc, p in reg_pairs
    ]
    reg_cases.append(ref_reg)
    reg_rows = summarize_sweep(reg_cases, ref_reg, ana_modes)
    for r in reg_rows:
        print(f"({r['nc']:2d}x{r['nc']:2d}, {r['p']}x{r['p']}, Ng={r['n_gauss']:6d}) | err_ana={r['mean_kc_err_ana_pct']:5.2f}% | "
              f"diff_ref_lam={r['mean_lambda_diff_vs_ref_pct']:5.2f}% | dK={r['rel_frob_K']:.2e} | dM={r['rel_frob_M']:.2e} | "
              f"null={r['nullity_svd']:3d} (smin/smax={r['sigma_min_over_max']:.1e})")

    # ------------------------------------------------------------------
    # Part 3: Focused Quadrature Check (25%-jitter Random 21x21, seed=42)
    # ------------------------------------------------------------------
    print("\n--- Part 3: Quadrature Check (25% Jitter + Random Directors 21x21, tol_hat=0.80) ---")
    coords_jit, vecs_jit, bnd_jit = generate_cavity_mesh(
        Nx=21, Ny=21, Lx=np.pi, Ly=np.pi, interior_type="random", jitter_frac=0.25, seed=42
    )
    jit_pairs = [(10, 2), (20, 2), (20, 3), (20, 4), (30, 4), (40, 4)]
    ref_jit = evaluate_single_quadrature(
        coords_jit, vecs_jit, bnd_jit, nc=60, p=4, s_div=6.0, tol_hat=0.80, h_local=h_nom
    )
    jit_cases = [
        evaluate_single_quadrature(coords_jit, vecs_jit, bnd_jit, nc=nc, p=p, s_div=6.0, tol_hat=0.80, h_local=h_nom)
        for nc, p in jit_pairs
    ]
    jit_cases.append(ref_jit)
    jit_rows = summarize_sweep(jit_cases, ref_jit, ana_modes)
    for r in jit_rows:
        print(f"[Jit] ({r['nc']:2d}x{r['nc']:2d}, {r['p']}x{r['p']}, Ng={r['n_gauss']:5d}) | err_ana={r['mean_kc_err_ana_pct']:5.2f}% | "
              f"diff_ref_lam={r['mean_lambda_diff_vs_ref_pct']:5.2f}% | dK={r['rel_frob_K']:.2e} | null={r['nullity_svd']:3d} | spur={r['spur_in_10']}")

    payload = {
        "metadata": {
            "nx": 21,
            "ny": 21,
            "active_dofs": int(np.sum(~bnd_reg)),
            "s_div": 6.0,
            "tol_hat": 0.80,
            "svd_rank_criterion": "sigma_i > 1e-10 * sigma_max",
            "generalized_rank_criterion": "lambda_i(K_curl_red, M_red) > 1e-6",
            "reg_reference": "80x80 cells, 4x4 Gauss (Ng=102400)",
            "jit_reference": "60x60 cells, 4x4 Gauss (Ng=57600)",
            "elapsed_total_s": float(time.perf_counter() - t0),
        },
        "diagnostic_legacy_vs_dimensionless": diag_results,
        "regular_quadrature_convergence": reg_rows,
        "jitter_quadrature_convergence": jit_rows,
    }
    out_path = save_json("exp1_quadrature_convergence.json", payload)
    print(f"\nSaved: {out_path} (total runtime: {payload['metadata']['elapsed_total_s']:.2f}s)")


if __name__ == "__main__":
    main()
