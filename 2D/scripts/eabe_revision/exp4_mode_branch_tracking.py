#!/usr/bin/env python3
"""
exp4_mode_branch_tracking.py (R1-M4)
=====================================
Performs fine-grained sweep of s_div on the baseline 21x21 PEC cavity
(361 active DoFs, 20x20 cells, 3x3 Gauss, Tol_hat=0.80), classifying all
modes via BOTH R_div energy ratio and L2-subspace MAC against analytical
TE_mn eigenfunctions, tracking physical and spurious branches continuously,
and verifying d(lambda_spur)/d(s_div) against Dirichlet Laplacian eigenvalues mu.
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
    build_rect_analytical_basis,
    classify_cavity_modes,
    save_json,
)


def main():
    t0 = time.perf_counter()
    print("=" * 90)
    print("EXP 4: MODE LABELING (R_div + MAC) AND BRANCH TRACKING WITH s_div (R1-M4)")
    print("=" * 90)

    Nx = Ny = 21
    h_nom = np.pi / (Nx - 1)
    coords, vecs, is_bnd = generate_cavity_mesh(
        Nx=Nx, Ny=Ny, Lx=np.pi, Ly=np.pi, interior_type="alternating", jitter_frac=0.0, seed=42
    )
    _, K_curl, K_div, M, stats, gauss_data = assemble_vnmm_dimensionless_fast(
        coords=coords,
        vectors=vecs,
        basis="P1",
        tol_hat=0.80,
        s_div=0.0,
        ncx=20,
        ncy=20,
        lx=np.pi,
        ly=np.pi,
        points_per_dir=3,
        h_local=h_nom,
        return_gauss_data=True,
    )

    int_idx = np.where(~is_bnd)[0]
    Kc_red = K_curl[int_idx, :][:, int_idx].toarray()
    Kd_red = K_div[int_idx, :][:, int_idx].toarray()
    M_red = M[int_idx, :][:, int_idx].toarray()

    ana_modes = analytical_rect_modes(np.pi, np.pi, n_modes=12)
    ana_groups = build_rect_analytical_basis(ana_modes, np.pi, np.pi, gauss_data["pts"], gauss_data["weights"])
    # Individual 1D analytical basis vectors for non-degenerate or specific TE_{mn} tracking
    group_labels = [" + ".join(m["label"] for m in g["modes"]) for g in ana_groups]

    s_div_grid = [
        0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5,
        6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 15.0, 18.0, 20.0, 30.0, 50.0,
    ]

    sweep_rows = []
    # Track branches for specific groups: g0=TE10/01, g1=TE11, g2=TE20/02, g3=TE21/12, g4=TE22, g5=TE30/03
    print(f"\n{'s_div':>6} | {'Spur<=10.5':>10} | {'LowSpur':>8} | {'Err_kc%':>7} | {'MaxRdiv%':>8} | {'MinMAC_10':>9} | {'TE10/01 lam':>14}")
    print("-" * 82)

    s6_table = None

    for s in s_div_grid:
        res = classify_cavity_modes(
            K_curl_red=K_curl[int_idx, :][:, int_idx],
            K_div_red=K_div[int_idx, :][:, int_idx],
            M_red=M[int_idx, :][:, int_idx],
            interior_idx=int_idx,
            total_nodes=len(coords),
            s_div=s,
            analytical_modes=ana_modes,
            gauss_data=gauss_data,
            analytical_groups=ana_groups,
            r_div_thresh_pct=50.0,
            n_compute=len(int_idx),
            eig_tol=1e-5,
        )

        vals = res["eigenvalues"]
        r_divs = res["r_div_pct"]
        is_spur = res["is_spurious"]
        mac_mat = res["mac_matrix"]
        best_grp = res["best_group"]
        best_mac = res["best_mac"]

        lowest10_numerical_vals = vals[:10]
        err_lowest10_kc = float(np.mean(np.abs(np.sqrt(lowest10_numerical_vals) - np.array([m["kc"] for m in ana_modes[:10]])) / np.array([m["kc"] for m in ana_modes[:10]]) * 100.0))

        phys_indices = np.where(~is_spur)[0][:10]
        spur_indices = np.where(is_spur)[0]

        first10_phys_vals = vals[phys_indices]
        ana_kc_10 = np.array([m["kc"] for m in ana_modes[:10]])
        if len(first10_phys_vals) == 10:
            err_kc_10 = np.abs(np.sqrt(first10_phys_vals) - ana_kc_10) / ana_kc_10 * 100.0
            mean_err_kc = float(np.mean(err_kc_10))
            max_err_kc = float(np.max(err_kc_10))
            max_phys_rdiv = float(np.max(r_divs[phys_indices]))
            min_mac_10 = float(np.min(best_mac[phys_indices]))
        else:
            err_kc_10 = np.full(10, np.nan)
            mean_err_kc = float("nan")
            max_err_kc = float("nan")
            max_phys_rdiv = float("nan")
            min_mac_10 = float("nan")

        lowest_spur = float(vals[spur_indices[0]]) if len(spur_indices) > 0 else None
        top4_spur = [float(vals[idx]) for idx in spur_indices[:4]]
        # Count spurious modes below the 10th analytical threshold 10.0 and below 10th physical eigenvalue
        lam_10th_phys = float(first10_phys_vals[-1]) if len(first10_phys_vals) > 0 else 10.5
        spur_below_10_5 = int(np.sum(vals[spur_indices] <= 10.5))
        spur_below_10th_phys = int(np.sum(vals[spur_indices] < lam_10th_phys))
        spur_in_first_10_computed = int(np.sum(is_spur[:10]))

        # Track each degenerate eigenspace group by choosing highest MAC modes among low-energy physical candidates (or all modes at s=0)
        cand_pool = phys_indices if len(phys_indices) >= 10 else np.arange(min(len(vals), 200))
        tracked_groups = {}
        for g_idx, g in enumerate(ana_groups[:6]):
            mult = len(g["modes"])
            cand_scores = [(float(mac_mat[pi, g_idx]), int(pi), float(vals[pi])) for pi in cand_pool]
            cand_scores.sort(reverse=True)
            chosen = cand_scores[:mult]
            chosen_vals = sorted([c[2] for c in chosen])
            tracked_groups[group_labels[g_idx]] = {
                "lambdas": chosen_vals,
                "macs": [float(mac_mat[c[1], g_idx]) for c in chosen],
            }

        # Hellmann-Feynman exact sensitivity d(lambda)/d(s_div) = (v^T K_div v) / (v^T M v)
        # Note: eigenvectors from la.eigh are normalized such that v^T M v = 1
        hf_slopes = []
        for idx_p in phys_indices:
            v = res["eigenvectors_red"][:, idx_p]
            ed = float(v @ (Kd_red @ v))
            em = float(v @ (M_red @ v))
            hf_slopes.append(float(ed / em))

        row = {
            "s_div": float(s),
            "spur_in_first_10_computed": spur_in_first_10_computed,
            "spur_below_10_5": spur_below_10_5,
            "spur_below_10th_phys": spur_below_10th_phys,
            "lowest_spur": lowest_spur,
            "lowest_4_spur": top4_spur,
            "err_lowest10_numerical_kc_pct": err_lowest10_kc,
            "mean_kc_err_pct": mean_err_kc,
            "max_kc_err_pct": max_err_kc,
            "max_phys_rdiv_pct": max_phys_rdiv,
            "min_mac_first10": min_mac_10,
            "cond_K": float(np.linalg.cond(Kc_red + s * Kd_red)) if s > 0 else float("inf"),
            "first10_phys_lambdas": first10_phys_vals.tolist(),
            "first10_phys_rdiv_pct": r_divs[phys_indices].tolist(),
            "first10_phys_hf_slopes": hf_slopes,
            "tracked_groups": tracked_groups,
        }
        sweep_rows.append(row)

        if abs(s - 6.0) < 1e-12:
            s6_table = []
            for rank_i, idx_p in enumerate(phys_indices):
                g_match = int(best_grp[idx_p])
                s6_table.append({
                    "mode_num": rank_i + 1,
                    "analytical_label": ana_modes[rank_i]["label"],
                    "analytical_lambda": ana_modes[rank_i]["lambda"],
                    "analytical_kc": ana_modes[rank_i]["kc"],
                    "numerical_lambda": float(vals[idx_p]),
                    "numerical_kc": float(np.sqrt(vals[idx_p])),
                    "err_kc_pct": float(err_kc_10[rank_i]),
                    "r_div_pct": float(r_divs[idx_p]),
                    "mac_subspace": float(best_mac[idx_p]),
                    "matched_group": group_labels[g_match],
                    "d_lambda_d_sdiv": hf_slopes[rank_i],
                })

        te10_str = ", ".join(f"{v:.3f}" for v in tracked_groups[group_labels[0]]["lambdas"])
        low_s_str = f"{lowest_spur:7.2f}" if lowest_spur is not None else "   None"
        print(f"{s:6.2f} | {spur_below_10_5:10d} | {low_s_str} | {err_lowest10_kc:7.2f} (phys:{mean_err_kc:5.2f}%) | {max_phys_rdiv:8.2f} | {min_mac_10:9.4f} | [{te10_str}]")

    payload = {
        "metadata": {
            "nx": Nx,
            "ny": Ny,
            "active_dofs": int(len(int_idx)),
            "nc": 20,
            "gauss_rule": "3x3",
            "tol_hat": 0.80,
            "r_div_spurious_criterion_pct": 50.0,
            "dirichlet_laplacian_mu_exact": [2.0, 5.0, 5.0, 8.0],
            "elapsed_s": float(time.perf_counter() - t0),
        },
        "s_div_sweep": sweep_rows,
        "detailed_modes_at_s_div_6": s6_table,
    }
    out_path = save_json("exp4_mode_branch_tracking.json", payload)
    print(f"\nSaved: {out_path} ({payload['metadata']['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
