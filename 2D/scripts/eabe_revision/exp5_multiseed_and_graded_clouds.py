#!/usr/bin/env python3
"""
exp5_multiseed_and_graded_clouds.py (R1-M8, R1-m1)
===================================================
1. Part A (Multi-seed statistics):
   - 20 independent seeds (0..19) for local interpolation & conditioning under 25% jitter
     comparing Tol_hat = 0.05 vs 0.80 on N=29 and N=49.
   - 10 independent seeds (0..9) for 25%-jitter PEC cavity spectral convergence across all
     6 benchmark levels (15, 22, 29, 36, 43, 49) with s_div=6.0 and s_div=8.0, Tol_hat=0.80.
2. Part B (Strongly graded & anisotropic point clouds):
   - Smooth sinh-graded grids (beta=1.5 and beta=2.0; spacing ratios ~2.6x and ~4.0x)
     comparing global h_nom normalization vs local 6-NN spacing normalization (h_local=None).
   - Anisotropic grids (hx/hy = 2.0 and 3.0) with random interior directors.
"""

import os
import sys
import time
import numpy as np
import scipy.linalg as la
from scipy.sparse.linalg import eigsh

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common_vnmm_eabe import (
    generate_cavity_mesh,
    apply_pec_boundary_conditions,
    assemble_vnmm_dimensionless_fast,
    analytical_rect_modes,
    evaluate_discrete_field_at_gauss,
    fit_ols_log_rate,
    save_json,
)
from scripts.generate_convergence_l1_vs_p1_pi_figure_2d import exact_field_te11


def eval_te11_exact(pts):
    x = pts[:, 0]
    y = pts[:, 1]
    ex = np.cos(x) * np.sin(y)
    ey = -np.sin(x) * np.cos(y)
    curl_z = -2.0 * np.cos(x) * np.cos(y)
    return np.column_stack([ex, ey]), curl_z


def run_interpolation_stats(N, seeds, tol_hat, jitter_frac=0.25):
    e_rms_list, c_rms_list, cond_list, k_list, fb_list = [], [], [], [], []
    h_nom = np.pi / (N - 1)
    for s in seeds:
        coords, vecs, _ = generate_cavity_mesh(
            Nx=N, Ny=N, Lx=np.pi, Ly=np.pi, interior_type="random", jitter_frac=jitter_frac, seed=s
        )
        E_nodes, _ = eval_te11_exact(coords)
        e_exact = np.einsum("nc,nc->n", E_nodes, vecs)

        nc_eval = min(20, N - 1)
        g = assemble_vnmm_dimensionless_fast(
            coords=coords,
            vectors=vecs,
            basis="P1",
            tol_hat=tol_hat,
            ncx=nc_eval,
            ncy=nc_eval,
            lx=np.pi,
            ly=np.pi,
            points_per_dir=3,
            h_local=h_nom,
            return_stencils_only=True,
        )
        E_h, curl_h, _ = evaluate_discrete_field_at_gauss(e_exact, g)
        E_ex, curl_ex = eval_te11_exact(g["pts"])
        e_rms = float(np.sqrt(np.mean(np.sum((E_h - E_ex) ** 2, axis=1))))
        c_rms = float(np.sqrt(np.mean((curl_h - curl_ex) ** 2)))
        e_rms_list.append(e_rms)
        c_rms_list.append(c_rms)
        cond_list.append(float(np.max(g["conds_hat"])))
        k_list.append(float(np.mean(g["eff_ks"])))
        fb_list.append(int(g["n_fallback"]))

    return {
        "nx": N,
        "tol_hat": tol_hat,
        "n_seeds": len(seeds),
        "E_rms_mean": float(np.mean(e_rms_list)),
        "E_rms_std": float(np.std(e_rms_list, ddof=1)),
        "E_rms_min": float(np.min(e_rms_list)),
        "E_rms_max": float(np.max(e_rms_list)),
        "curl_rms_mean": float(np.mean(c_rms_list)),
        "curl_rms_std": float(np.std(c_rms_list, ddof=1)),
        "curl_rms_min": float(np.min(c_rms_list)),
        "curl_rms_max": float(np.max(c_rms_list)),
        "cond_hat_max_mean": float(np.mean(cond_list)),
        "cond_hat_max_worst": float(np.max(cond_list)),
        "k_avg_mean": float(np.mean(k_list)),
        "k_avg_std": float(np.std(k_list, ddof=1)),
        "total_fallbacks": int(np.sum(fb_list)),
    }


def solve_cavity_single(coords, vecs, is_bnd, ncx, ncy, s_div=6.0, tol_hat=0.80, h_local=None, n_compute=16, max_k=None):
    _, Kc, Kd, M, stats = assemble_vnmm_dimensionless_fast(
        coords=coords,
        vectors=vecs,
        basis="P1",
        tol_hat=tol_hat,
        s_div=0.0,
        ncx=ncx,
        ncy=ncy,
        lx=np.pi,
        ly=np.pi,
        points_per_dir=3,
        h_local=h_local,
        max_k=max_k,
        return_gauss_data=False,
    )
    Kc_r, M_r, int_idx = apply_pec_boundary_conditions(Kc, M, is_bnd)
    Kd_r = apply_pec_boundary_conditions(Kd, M, is_bnd)[0]
    K_r = (Kc_r + s_div * Kd_r).tocsr()

    if len(int_idx) <= 450:
        vals, vecs_r = la.eigh(K_r.toarray(), M_r.toarray())
    else:
        vals, vecs_r = eigsh(K_r, M=M_r, k=min(n_compute + 6, len(int_idx) - 2), sigma=-1e-3, which="LM")
        vals = np.real(vals)
        vecs_r = np.real(vecs_r)
        order = np.argsort(vals)
        vals = vals[order]
        vecs_r = vecs_r[:, order]

    pos = vals > 1e-4
    vals = vals[pos][:15]
    vecs_r = vecs_r[:, pos][:, :15]

    spur10 = 0
    phys_vals = []
    for j in range(len(vals)):
        v = vecs_r[:, j]
        ec = float(v @ (Kc_r @ v))
        ed = float(v @ (Kd_r @ v))
        r_pct = (ed / ec) * 100.0 if ec > 1e-14 else 1e9
        if r_pct > 50.0 and j < 10:
            spur10 += 1
        elif r_pct <= 50.0 and len(phys_vals) < 10:
            phys_vals.append(vals[j])

    ana_kc = np.array([m["kc"] for m in analytical_rect_modes(np.pi, np.pi, 10)])
    if len(phys_vals) == 10:
        kc_err = np.abs(np.sqrt(np.array(phys_vals)) - ana_kc) / ana_kc * 100.0
        mean_err = float(np.mean(kc_err))
        max_err = float(np.max(kc_err))
    else:
        mean_err = 999.0
        max_err = 999.0

    return {
        "mean_kc_err_pct": mean_err,
        "max_kc_err_pct": max_err,
        "spur_in_10": int(spur10),
        "stats": stats,
    }


def generate_sinh_graded_mesh(Nx, Ny, beta=1.5, interior_type="random", seed=42):
    """
    Smooth graded nodal distribution mapped via xi in [0,1] -> x = pi/2 * (1 + sinh(beta*(2*xi-1))/sinh(beta)),
    creating strong refinement near walls and rarefied interior (or anisotropic aspect ratios when Nx != Ny).
    Boundary directors follow staggered wall tangents along each non-uniform edge segment.
    """
    np.random.seed(seed)
    xi = np.linspace(0.0, 1.0, Nx)
    eta = np.linspace(0.0, 1.0, Ny)
    if abs(beta) > 1e-9:
        xs = np.pi * 0.5 * (1.0 + np.sinh(beta * (2.0 * xi - 1.0)) / np.sinh(beta))
        ys = np.pi * 0.5 * (1.0 + np.sinh(beta * (2.0 * eta - 1.0)) / np.sinh(beta))
    else:
        xs = np.pi * xi
        ys = np.pi * eta

    coords_l, vecs_l, bnd_l = [], [], []
    for j in range(1, Ny - 1):
        for i in range(1, Nx - 1):
            coords_l.append([xs[i], ys[j]])
            if interior_type == "random":
                th = np.random.uniform(0.0, 2.0 * np.pi)
                vecs_l.append([np.cos(th), np.sin(th)])
            else:
                ang = np.pi / 4.0 if (i + j) % 2 == 0 else 3.0 * np.pi / 4.0
                vecs_l.append([np.cos(ang), np.sin(ang)])
            bnd_l.append(False)

    for i in range(Nx - 1):
        xm = 0.5 * (xs[i] + xs[i + 1])
        coords_l.append([xm, 0.0]); vecs_l.append([1.0, 0.0]); bnd_l.append(True)
        coords_l.append([xm, np.pi]); vecs_l.append([1.0, 0.0]); bnd_l.append(True)
    for j in range(Ny - 1):
        ym = 0.5 * (ys[j] + ys[j + 1])
        coords_l.append([0.0, ym]); vecs_l.append([0.0, 1.0]); bnd_l.append(True)
        coords_l.append([np.pi, ym]); vecs_l.append([0.0, 1.0]); bnd_l.append(True)

    dxs = np.diff(xs)
    dys = np.diff(ys)
    ratio = float(max(dxs.max(), dys.max()) / min(dxs.min(), dys.min()))
    return np.asarray(coords_l, dtype=float), np.asarray(vecs_l, dtype=float), np.asarray(bnd_l, dtype=bool), ratio


def main():
    t0 = time.perf_counter()
    print("=" * 90)
    print("EXP 5: MULTI-SEED STATISTICS & GRADED / ANISOTROPIC CLOUDS (R1-M8, R1-m1)")
    print("=" * 90)

    # ------------------------------------------------------------------
    # Part A1: 20-seed interpolation & conditioning (25% jitter, N=29 & 49)
    # ------------------------------------------------------------------
    seeds_20 = list(range(20))
    interp_stats = []
    print("\n--- Part A1: 20-Seed Interpolation Stats (25% Jitter + Random Directors) ---")
    for N in [29, 49]:
        for th in [0.05, 0.80]:
            st = run_interpolation_stats(N, seeds_20, tol_hat=th, jitter_frac=0.25)
            interp_stats.append(st)
            print(f"N={N:2d} Tol_hat={th:4.2f} | E_rms={st['E_rms_mean']:.3e}+/-{st['E_rms_std']:.2e} | "
                  f"curl={st['curl_rms_mean']:.3e}+/-{st['curl_rms_std']:.2e} | worst_cond={st['cond_hat_max_worst']:.2f} | K={st['k_avg_mean']:.2f}")

    # ------------------------------------------------------------------
    # Part A2: 10-seed cavity spectral convergence (N in 15..49, 25% jitter)
    # ------------------------------------------------------------------
    seeds_10 = list(range(10))
    cav_levels = [15, 22, 29, 36, 43, 49]
    cav_multi = {"s_div_6": [], "s_div_8": []}

    print("\n--- Part A2: 10-Seed Cavity Convergence (25% Jitter + Random Directors) ---")
    for s_val, key in [(6.0, "s_div_6"), (8.0, "s_div_8")]:
        per_seed_errs = {s: [] for s in seeds_10}
        for N in cav_levels:
            h_nom = np.pi / (N - 1)
            errs, max_errs, spurs, k_means, conds = [], [], [], [], []
            for s in seeds_10:
                coords, vecs, is_bnd = generate_cavity_mesh(
                    Nx=N, Ny=N, Lx=np.pi, Ly=np.pi, interior_type="random", jitter_frac=0.25, seed=s
                )
                r = solve_cavity_single(coords, vecs, is_bnd, ncx=N - 1, ncy=N - 1, s_div=s_val, tol_hat=0.80, h_local=h_nom)
                errs.append(r["mean_kc_err_pct"])
                max_errs.append(r["max_kc_err_pct"])
                spurs.append(r["spur_in_10"])
                k_means.append(r["stats"]["k_mean"])
                conds.append(r["stats"]["cond_hat_max"])
                per_seed_errs[s].append(r["mean_kc_err_pct"])
            row = {
                "nx": N,
                "h_nom": h_nom,
                "mean_kc_err_mean": float(np.mean(errs)),
                "mean_kc_err_std": float(np.std(errs, ddof=1)),
                "mean_kc_err_min": float(np.min(errs)),
                "mean_kc_err_max": float(np.max(errs)),
                "max_spur_in_10": int(np.max(spurs)),
                "zero_spurious_rate": float(np.mean([sp == 0 for sp in spurs])),
                "k_avg_mean": float(np.mean(k_means)),
                "cond_hat_worst": float(np.max(conds)),
            }
            cav_multi[key].append(row)
            print(f"[{key}] N={N:2d} | err_kc={row['mean_kc_err_mean']:5.2f}+/-{row['mean_kc_err_std']:4.2f}% "
                  f"[{row['mean_kc_err_min']:4.2f}, {row['mean_kc_err_max']:4.2f}] | zero_spur={row['zero_spurious_rate']*100:5.1f}% | K={row['k_avg_mean']:.2f}")

        # Distribution of per-seed fitted slopes p
        h_arr = np.array([np.pi / (N - 1) for N in cav_levels])
        seed_rates = [fit_ols_log_rate(h_arr, per_seed_errs[s])["p"] for s in seeds_10]
        cav_multi[f"{key}_rate_stats"] = {
            "p_mean": float(np.mean(seed_rates)),
            "p_std": float(np.std(seed_rates, ddof=1)),
            "p_min": float(np.min(seed_rates)),
            "p_max": float(np.max(seed_rates)),
        }
        print(f"  -> Slope p across 10 seeds ({key}): {np.mean(seed_rates):.2f} +/- {np.std(seed_rates, ddof=1):.2f} [{np.min(seed_rates):.2f}, {np.max(seed_rates):.2f}]")

    # ------------------------------------------------------------------
    # Part B: Strongly Graded and Anisotropic Point Clouds
    # ------------------------------------------------------------------
    print("\n--- Part B: Graded & Anisotropic Clouds (Local 6-NN h_local vs Global h_nom) ---")
    graded_rows = []
    for label, Nx, Ny, beta, h_mode in [
        ("Graded_beta1.5_global_h",      25, 25, 1.5, "global"),
        ("Graded_beta1.5_local_h",       25, 25, 1.5, "local"),
        ("Graded_beta2.0_global_h",      25, 25, 2.0, "global"),
        ("Graded_beta2.0_local_h",       25, 25, 2.0, "local"),
        ("Graded_beta1.5_global_h_fine", 35, 35, 1.5, "global"),
        ("Graded_beta1.5_local_h_fine",  35, 35, 1.5, "local"),
        ("Aniso_2to1_global_h",          29, 15, 0.0, "global"),
        ("Aniso_2to1_local_h",           29, 15, 0.0, "local"),
        ("Aniso_3to1_global_h",          37, 13, 0.0, "global"),
        ("Aniso_3to1_local_h",           37, 13, 0.0, "local"),
    ]:
        coords, vecs, is_bnd, sp_ratio = generate_sinh_graded_mesh(Nx, Ny, beta=beta, interior_type="random", seed=42)
        h_loc_arg = max(np.pi / (Nx - 1), np.pi / (Ny - 1)) if h_mode == "global" else None
        r = solve_cavity_single(
            coords, vecs, is_bnd, ncx=max(Nx - 1, 20), ncy=max(Ny - 1, 20), s_div=6.0, tol_hat=0.80, h_local=h_loc_arg, max_k=24
        )
        r_s8 = solve_cavity_single(
            coords, vecs, is_bnd, ncx=max(Nx - 1, 20), ncy=max(Ny - 1, 20), s_div=8.0, tol_hat=0.80, h_local=h_loc_arg, max_k=24
        )
        # Also evaluate local TE11 interpolation RMS
        E_nodes, _ = eval_te11_exact(coords)
        e_ex = np.einsum("nc,nc->n", E_nodes, vecs)
        g = assemble_vnmm_dimensionless_fast(
            coords, vecs, basis="P1", tol_hat=0.80, ncx=20, ncy=20, points_per_dir=3, h_local=h_loc_arg, max_k=24, return_stencils_only=True
        )
        E_h, curl_h, _ = evaluate_discrete_field_at_gauss(e_ex, g)
        E_ex, curl_ex = eval_te11_exact(g["pts"])
        row = {
            "label": label,
            "nx": Nx,
            "ny": Ny,
            "beta": beta,
            "spacing_ratio": sp_ratio,
            "h_mode": h_mode,
            "mean_kc_err_pct": r["mean_kc_err_pct"],
            "spur_in_10": r["spur_in_10"],
            "mean_kc_err_pct_s8": r_s8["mean_kc_err_pct"],
            "spur_in_10_s8": r_s8["spur_in_10"],
            "k_mean": r["stats"]["k_mean"],
            "k_max": r["stats"]["k_max"],
            "cond_hat_max": r["stats"]["cond_hat_max"],
            "n_fallback": r["stats"]["n_fallback"],
            "te11_E_rms": float(np.sqrt(np.mean(np.sum((E_h - E_ex) ** 2, axis=1)))),
            "te11_curl_rms": float(np.sqrt(np.mean((curl_h - curl_ex) ** 2))),
        }
        graded_rows.append(row)
        print(f"{label:28s} (ratio={sp_ratio:4.2f}x) | s6: err={row['mean_kc_err_pct']:5.2f}% sp={row['spur_in_10']} | "
              f"s8: err={row['mean_kc_err_pct_s8']:5.2f}% sp={row['spur_in_10_s8']} | K={row['k_mean']:4.2f} (fb={row['n_fallback']:3d}) | cond={row['cond_hat_max']:.1f}")

    payload = {
        "metadata": {"elapsed_s": float(time.perf_counter() - t0)},
        "part_a_interpolation_20seeds": interp_stats,
        "part_a_cavity_10seeds": cav_multi,
        "part_b_graded_and_anisotropic": graded_rows,
    }
    out_path = save_json("exp5_multiseed_and_graded_clouds.json", payload)
    print(f"\nSaved: {out_path} ({payload['metadata']['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
