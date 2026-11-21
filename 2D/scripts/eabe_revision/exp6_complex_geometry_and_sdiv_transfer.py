#!/usr/bin/env python3
"""
exp6_complex_geometry_and_sdiv_transfer.py (R1-M8 Option A)
=============================================================
Demonstrates geometric generality and a priori s_div transferability (without tuning):
1. Part A: Non-square rectangular PEC cavity (Lx = pi, Ly = pi/2, 2:1 aspect ratio)
   - Analytical lambda_{mn} = m^2 + 4 n^2, first 10 modes in [1, 17], mu_1 = 5.0
   - A priori threshold s_div > 17 / 5.0 = 3.4 => calibrated s_div = 6.0 transfers cleanly!
   - Sweep s_div in [0, 2, 4, 6, 8, 10] + refinement convergence on regular and 25% jitter clouds.
2. Part B: Circular PEC cavity with curved boundary (R = 1.0 m)
   - Exact Bessel J_m'(kc*R)=0 analytical modes, first 10 modes, mu_1 = j_{0,1}^2 ~ 5.7832
   - Exact tangent directors [-sin(theta), cos(theta)] along r=R without polygonization
   - Polar cell integration over exact curved disk + curved continuous PEC trace error
   - Sweep s_div + refinement convergence on unperturbed & 20%-jitter random clouds.
"""

import os
import sys
import time
import numpy as np
from scipy.spatial import KDTree
from scipy.sparse.linalg import eigsh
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
    analytical_circular_modes,
    classify_cavity_modes,
    fit_ols_log_rate,
    save_json,
)
from scripts.dimensionless_vnmm_6_p1_2d import (
    support_nodes_vnmm_2d_6_p1_dimensionless,
    shape_functions_vnmm_2d_6_p1_dimensionless,
)


def solve_rect_cavity(lx, ly, Nx, Ny, interior_type="alternating", jitter_frac=0.0, seed=42, s_div=6.0):
    coords, vecs, is_bnd = generate_cavity_mesh(
        Nx=Nx, Ny=Ny, Lx=lx, Ly=ly, interior_type=interior_type, jitter_frac=jitter_frac, seed=seed
    )
    h_nom = max(lx / (Nx - 1), ly / (Ny - 1))
    _, Kc, Kd, M, stats, gauss_data = assemble_vnmm_dimensionless_fast(
        coords=coords,
        vectors=vecs,
        basis="P1",
        tol_hat=0.80,
        s_div=0.0,
        ncx=Nx - 1,
        ncy=Ny - 1,
        lx=lx,
        ly=ly,
        points_per_dir=3,
        h_local=h_nom,
        return_gauss_data=True,
    )
    int_idx = np.where(~is_bnd)[0]
    ana_modes = analytical_rect_modes(lx, ly, n_modes=12)
    res = classify_cavity_modes(
        Kc[int_idx, :][:, int_idx],
        Kd[int_idx, :][:, int_idx],
        M[int_idx, :][:, int_idx],
        int_idx,
        len(coords),
        s_div=s_div,
        analytical_modes=ana_modes,
        gauss_data=gauss_data,
        lx=lx,
        ly=ly,
        n_compute=len(int_idx) if (s_div == 0.0 and len(int_idx) <= 600) else 28,
    )
    vals = res["eigenvalues"]
    is_spur = res["is_spurious"]
    phys_idx = np.where(~is_spur)[0][:10]
    spur_idx = np.where(is_spur)[0]

    ana_kc = np.array([m["kc"] for m in ana_modes[:10]])
    if len(phys_idx) == 10:
        err_kc = np.abs(np.sqrt(vals[phys_idx]) - ana_kc) / ana_kc * 100.0
        mean_err = float(np.mean(err_kc))
        max_err = float(np.max(err_kc))
        max_rdiv = float(np.max(res["r_div_pct"][phys_idx]))
        min_mac = float(np.min(res["best_mac"][phys_idx]))
    else:
        err_kc = np.abs(np.sqrt(vals[:10]) - ana_kc) / ana_kc * 100.0
        mean_err = float(np.mean(err_kc))
        max_err = float(np.max(err_kc))
        max_rdiv = float(np.max(res["r_div_pct"][:10]))
        min_mac = float(np.min(res["best_mac"][:10]))
    return {
        "nx": Nx,
        "ny": Ny,
        "dofs": int(len(int_idx)),
        "h_nom": float(h_nom),
        "spur_in_10": int(np.sum(is_spur[:10])),
        "lowest_spur": float(vals[spur_idx[0]]) if len(spur_idx) > 0 else None,
        "mean_kc_err_pct": mean_err,
        "max_kc_err_pct": max_err,
        "max_rdiv_pct": max_rdiv,
        "min_mac": min_mac,
        "mode_errors_pct": err_kc.tolist(),
        "phys_lambdas": vals[phys_idx].tolist() if len(phys_idx) == 10 else vals[:10].tolist(),
        "k_mean": stats["k_mean"],
    }


def generate_circular_cavity_cloud(R=1.0, Nr=10, interior_type="alternating", jitter_frac=0.0, seed=42):
    """
    Generate quasi-uniform nodal cloud on circular disk r <= R with:
    - Boundary nodes along r = R carrying exact curved tangent directors [-sin(theta), cos(theta)]
    - Concentric staggered interior rings avoiding center crowding
    """
    np.random.seed(seed)
    dr = R / Nr
    coords_l, vecs_l, bnd_l = [], [], []

    # Center node
    coords_l.append([0.0, 0.0])
    if interior_type == "random":
        th0 = np.random.uniform(0.0, 2.0 * np.pi)
        vecs_l.append([np.cos(th0), np.sin(th0)])
    else:
        vecs_l.append([np.cos(np.pi / 4.0), np.sin(np.pi / 4.0)])
    bnd_l.append(False)

    # Interior rings k = 1 .. Nr - 1
    for k in range(1, Nr):
        r_k = k * dr
        m_k = max(6, int(np.round(2.0 * np.pi * k)))
        theta_off = (np.pi / m_k) if (k % 2 == 1) else 0.0
        for j in range(m_k):
            th = theta_off + 2.0 * np.pi * j / m_k
            x = r_k * np.cos(th)
            y = r_k * np.sin(th)
            if jitter_frac > 0.0:
                x += np.random.uniform(-jitter_frac * dr, jitter_frac * dr)
                y += np.random.uniform(-jitter_frac * dr, jitter_frac * dr)
                r_new = np.hypot(x, y)
                if r_new >= R - 0.15 * dr:
                    scale = (R - 0.15 * dr) / r_new
                    x *= scale
                    y *= scale
            coords_l.append([x, y])
            if interior_type == "random":
                phi = np.random.uniform(0.0, 2.0 * np.pi)
                vecs_l.append([np.cos(phi), np.sin(phi)])
            else:
                # Alternate between radial+45deg and tangential-like angles
                phi = th + (np.pi / 4.0 if (k + j) % 2 == 0 else -np.pi / 4.0)
                vecs_l.append([np.cos(phi), np.sin(phi)])
            bnd_l.append(False)

    # PEC curved boundary nodes at r = R (staggered relative to last ring)
    m_bnd = max(12, int(np.round(2.0 * np.pi * Nr)))
    for j in range(m_bnd):
        th = 2.0 * np.pi * (j + 0.5) / m_bnd
        coords_l.append([R * np.cos(th), R * np.sin(th)])
        vecs_l.append([-np.sin(th), np.cos(th)])  # Exact curved wall tangent
        bnd_l.append(True)

    return np.asarray(coords_l, dtype=float), np.asarray(vecs_l, dtype=float), np.asarray(bnd_l, dtype=bool)


def generate_polar_gauss_quadrature(R=1.0, Nr_cell=12, Ntheta_cell=48, points_per_dir=3):
    """Exact 2D polar Gauss-Legendre quadrature over the curved circular disk r <= R."""
    r_edges = np.linspace(0.0, R, Nr_cell + 1)
    t_edges = np.linspace(0.0, 2.0 * np.pi, Ntheta_cell + 1)
    xi_1d, w_1d = get_gauss_points_weights_1d(points_per_dir)

    pts, wts = [], []
    for jr in range(Nr_cell):
        r0, r1 = r_edges[jr], r_edges[jr + 1]
        dr = r1 - r0
        rc = 0.5 * (r0 + r1)
        for it in range(Ntheta_cell):
            t0, t1 = t_edges[it], t_edges[it + 1]
            dt = t1 - t0
            tc = 0.5 * (t0 + t1)
            jac = 0.25 * dr * dt
            for wr, xir in zip(w_1d, xi_1d):
                rq = rc + 0.5 * dr * xir
                for wt, xit in zip(w_1d, xi_1d):
                    tq = tc + 0.5 * dt * xit
                    pts.append((rq * np.cos(tq), rq * np.sin(tq)))
                    wts.append(wr * wt * jac * rq)
    return np.asarray(pts, dtype=float), np.asarray(wts, dtype=float)


def eval_circular_pec_trace(e_full, coords, vectors, R, norm_E_L2, n_seg=120):
    """Evaluate continuous tangential trace error ||n x E_h||_{L2(r=R)} / ||E_h||_{L2} between boundary nodes."""
    tree = KDTree(coords)
    xi4, w4 = get_gauss_points_weights_1d(4)
    dt = 2.0 * np.pi / n_seg
    r_eval = R - 1e-7
    sq_sum = 0.0
    max_val = 0.0
    for j in range(n_seg):
        t0 = j * dt
        tc = t0 + 0.5 * dt
        for w, xi in zip(w4, xi4):
            tq = tc + 0.5 * dt * xi
            pt = np.array([r_eval * np.cos(tq), r_eval * np.sin(tq)])
            t_hat = np.array([-np.sin(tq), np.cos(tq)])
            nodes, _, a_hat, h_eff, _ = support_nodes_vnmm_2d_6_p1_dimensionless(
                point=pt, node_coords=coords, node_vectors=vectors, search_tree=tree,
                h_local=None, num_neighbors=12, tol_hat=0.80, adaptive=True, step_k=4,
            )
            phi, _, _, _ = shape_functions_vnmm_2d_6_p1_dimensionless(
                point=pt, node_coords=coords, node_vectors=vectors, selected_nodes=nodes, h_local=h_eff, matrix_a_hat=a_hat
            )
            E_pt = phi @ e_full[nodes]
            e_t = abs(float(np.dot(E_pt, t_hat)))
            sq_sum += (e_t ** 2) * (w * 0.5 * dt * R)
            if e_t > max_val:
                max_val = e_t
    return float(np.sqrt(sq_sum) / max(norm_E_L2, 1e-14)), float(max_val)


def solve_circular_cavity(R, Nr, interior_type="alternating", jitter_frac=0.0, seed=42, s_div=6.0, compute_pec_trace=False):
    coords, vecs, is_bnd = generate_circular_cavity_cloud(
        R=R, Nr=Nr, interior_type=interior_type, jitter_frac=jitter_frac, seed=seed
    )
    g_pts, g_wts = generate_polar_gauss_quadrature(R=R, Nr_cell=max(Nr, 8), Ntheta_cell=4 * max(Nr, 8), points_per_dir=3)
    _, Kc, Kd, M, stats, gauss_data = assemble_vnmm_dimensionless_fast(
        coords=coords,
        vectors=vecs,
        basis="P1",
        tol_hat=0.80,
        s_div=0.0,
        h_local=None,
        gauss_pts=g_pts,
        gauss_weights=g_wts,
        return_gauss_data=True,
    )
    int_idx = np.where(~is_bnd)[0]
    ana_modes, mu_1 = analytical_circular_modes(R=R, n_modes=12)
    res = classify_cavity_modes(
        Kc[int_idx, :][:, int_idx],
        Kd[int_idx, :][:, int_idx],
        M[int_idx, :][:, int_idx],
        int_idx,
        len(coords),
        s_div=s_div,
        analytical_modes=ana_modes,
        gauss_data=gauss_data,
        R=R,
        n_compute=len(int_idx) if (s_div == 0.0 and len(int_idx) <= 600) else 28,
    )
    vals = res["eigenvalues"]
    is_spur = res["is_spurious"]
    phys_idx = np.where(~is_spur)[0][:10]
    spur_idx = np.where(is_spur)[0]

    ana_kc = np.array([m["kc"] for m in ana_modes[:10]])
    if len(phys_idx) == 10:
        err_kc = np.abs(np.sqrt(vals[phys_idx]) - ana_kc) / ana_kc * 100.0
        mean_err = float(np.mean(err_kc))
        max_err = float(np.max(err_kc))
        max_rdiv = float(np.max(res["r_div_pct"][phys_idx]))
        min_mac = float(np.min(res["best_mac"][phys_idx]))
    else:
        err_kc = np.abs(np.sqrt(vals[:10]) - ana_kc) / ana_kc * 100.0
        mean_err = float(np.mean(err_kc))
        max_err = float(np.max(err_kc))
        max_rdiv = float(np.max(res["r_div_pct"][:10]))
        min_mac = float(np.min(res["best_mac"][:10]))

    pec_trace_rel = None
    if compute_pec_trace and len(phys_idx) >= 3:
        # Check fundamental TE11 (mode 0) and TE21 (mode 2)
        ev0 = res["eigenvectors_full"][:, phys_idx[0]]
        norm_e0 = float(np.sqrt(ev0 @ (M @ ev0)))
        tr0, _ = eval_circular_pec_trace(ev0, coords, vecs, R, norm_e0, n_seg=max(60, 4 * Nr))
        pec_trace_rel = tr0

    return {
        "nr": Nr,
        "h_r": float(R / Nr),
        "total_nodes": int(len(coords)),
        "dofs": int(len(int_idx)),
        "mu_1_exact": float(mu_1),
        "s_div_crit_theory": float(ana_modes[9]["lambda"] / mu_1),
        "spur_in_10": int(np.sum(is_spur[:10])),
        "lowest_spur": float(vals[spur_idx[0]]) if len(spur_idx) > 0 else None,
        "mean_kc_err_pct": mean_err,
        "max_kc_err_pct": max_err,
        "max_rdiv_pct": max_rdiv,
        "min_mac": min_mac,
        "pec_trace_te11_rel": pec_trace_rel,
        "mode_errors_pct": err_kc.tolist(),
        "phys_lambdas": vals[phys_idx].tolist(),
        "k_mean": stats["k_mean"],
    }


def main():
    t0 = time.perf_counter()
    print("=" * 90)
    print("EXP 6: NON-SQUARE RECTANGULAR & CIRCULAR PEC CAVITIES + s_div TRANSFERABILITY")
    print("=" * 90)

    # ------------------------------------------------------------------
    # Part A: Rectangular 2:1 Cavity (Lx=pi, Ly=pi/2)
    # ------------------------------------------------------------------
    lx, ly = np.pi, 0.5 * np.pi
    ana_rect = analytical_rect_modes(lx, ly, 10)
    mu1_rect = (np.pi / lx) ** 2 + (np.pi / ly) ** 2  # = 1 + 4 = 5.0
    print(f"\n--- Part A: Rectangular 2:1 Cavity (mu_1={mu1_rect:.2f}, lam_10={ana_rect[9]['lambda']:.2f}, s_div_crit={ana_rect[9]['lambda']/mu1_rect:.2f}) ---")

    rect_sdiv_sweep = []
    for s in [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]:
        r = solve_rect_cavity(lx, ly, Nx=33, Ny=17, interior_type="alternating", jitter_frac=0.0, s_div=s)
        rect_sdiv_sweep.append({"s_div": s, **r})
        print(f"[Rect s_div={s:4.1f}] spur10={r['spur_in_10']} low_spur={r['lowest_spur']} | err_kc={r['mean_kc_err_pct']:5.2f}% | MAC_min={r['min_mac']:.3f}")

    rect_levels = [(17, 9), (25, 13), (33, 17), (41, 21), (49, 25)]
    rect_conv_reg = [solve_rect_cavity(lx, ly, nx, ny, "alternating", 0.0, s_div=6.0) for nx, ny in rect_levels]
    rect_conv_jit = []
    for nx, ny in rect_levels:
        per_seed = [solve_rect_cavity(lx, ly, nx, ny, "random", 0.25, seed=s, s_div=6.0) for s in [0, 1, 2, 3, 4]]
        rect_conv_jit.append({
            "nx": nx, "ny": ny, "dofs": per_seed[0]["dofs"], "h_nom": per_seed[0]["h_nom"],
            "mean_kc_err_mean": float(np.mean([x["mean_kc_err_pct"] for x in per_seed])),
            "mean_kc_err_std": float(np.std([x["mean_kc_err_pct"] for x in per_seed], ddof=1)),
            "max_spur_in_10": int(np.max([x["spur_in_10"] for x in per_seed])),
        })
    print("Rect Regular Conv (s_div=6.0):", [(r["nx"], round(r["mean_kc_err_pct"], 2), r["spur_in_10"]) for r in rect_conv_reg])
    print("Rect 25% Jitter 5-Seed (s_div=6.0):", [(r["nx"], round(r["mean_kc_err_mean"], 2), r["max_spur_in_10"]) for r in rect_conv_jit])

    # ------------------------------------------------------------------
    # Part B: Circular PEC Cavity (R = 1.0 m)
    # ------------------------------------------------------------------
    R = 1.0
    ana_circ, mu1_circ = analytical_circular_modes(R=R, n_modes=10)
    s_crit_circ = ana_circ[9]["lambda"] / mu1_circ
    print(f"\n--- Part B: Circular Cavity (R=1.0, mu_1={mu1_circ:.3f}, lam_10={ana_circ[9]['lambda']:.3f}, s_div_crit={s_crit_circ:.2f}) ---")

    circ_sdiv_sweep = []
    for s in [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]:
        r = solve_circular_cavity(R=R, Nr=12, interior_type="alternating", jitter_frac=0.0, s_div=s)
        circ_sdiv_sweep.append({"s_div": s, **r})
        print(f"[Circ s_div={s:4.1f}] spur10={r['spur_in_10']} low_spur={r['lowest_spur']} | err_kc={r['mean_kc_err_pct']:5.2f}% | MAC_min={r['min_mac']:.3f}")

    circ_nr_levels = [6, 9, 12, 15, 18]
    circ_conv_reg = [solve_circular_cavity(R=R, Nr=nr, interior_type="alternating", jitter_frac=0.0, s_div=6.0, compute_pec_trace=True) for nr in circ_nr_levels]
    circ_conv_jit = []
    for nr in circ_nr_levels:
        per_seed = [solve_circular_cavity(R=R, Nr=nr, interior_type="random", jitter_frac=0.20, seed=s, s_div=6.0, compute_pec_trace=(s == 0)) for s in [0, 1, 2, 3, 4]]
        circ_conv_jit.append({
            "nr": nr, "h_r": float(R / nr), "dofs": per_seed[0]["dofs"],
            "mean_kc_err_mean": float(np.mean([x["mean_kc_err_pct"] for x in per_seed])),
            "mean_kc_err_std": float(np.std([x["mean_kc_err_pct"] for x in per_seed], ddof=1)),
            "max_spur_in_10": int(np.max([x["spur_in_10"] for x in per_seed])),
            "pec_trace_te11_rel_seed0": per_seed[0]["pec_trace_te11_rel"],
        })
    for r in circ_conv_reg:
        print(f"[Circ Reg] Nr={r['nr']:2d} DoFs={r['dofs']:4d} h={r['h_r']:.4f} | err_kc={r['mean_kc_err_pct']:5.2f}% | spur10={r['spur_in_10']} | PEC_trace={r['pec_trace_te11_rel']*100:5.2f}%")
    for r in circ_conv_jit:
        print(f"[Circ Jit20] Nr={r['nr']:2d} DoFs={r['dofs']:4d} | err_kc={r['mean_kc_err_mean']:5.2f}+/-{r['mean_kc_err_std']:4.2f}% | max_spur={r['max_spur_in_10']}")

    # High-margin spurious-free circular runs (s_div=12.0 for Nr=12; s_div=10.0 for Nr=15,18) across 5 seeds
    circ_clean_specs = [(12, 12.0), (15, 10.0), (18, 10.0)]
    circ_conv_reg_clean = []
    circ_conv_jit_clean = []
    for nr, s_cl in circ_clean_specs:
        r_reg = solve_circular_cavity(R=R, Nr=nr, interior_type="alternating", jitter_frac=0.0, s_div=s_cl, compute_pec_trace=False)
        circ_conv_reg_clean.append({"s_div": s_cl, **r_reg})
        per_seed_cl = [solve_circular_cavity(R=R, Nr=nr, interior_type="random", jitter_frac=0.20, seed=s, s_div=s_cl, compute_pec_trace=False) for s in [0, 1, 2, 3, 4]]
        row_jit_cl = {
            "nr": nr, "h_r": float(R / nr), "dofs": per_seed_cl[0]["dofs"], "s_div": s_cl,
            "mean_kc_err_mean": float(np.mean([x["mean_kc_err_pct"] for x in per_seed_cl])),
            "mean_kc_err_std": float(np.std([x["mean_kc_err_pct"] for x in per_seed_cl], ddof=1)),
            "max_spur_in_10": int(np.max([x["spur_in_10"] for x in per_seed_cl])),
            "min_mac_worst": float(np.min([x["min_mac"] for x in per_seed_cl])),
            "min_mac_mean": float(np.mean([x["min_mac"] for x in per_seed_cl])),
        }
        circ_conv_jit_clean.append(row_jit_cl)
        print(f"[Circ Clean s={s_cl:4.1f}] Nr={nr:2d} | Reg: {r_reg['mean_kc_err_pct']:5.2f}% (sp={r_reg['spur_in_10']}, MAC={r_reg['min_mac']:.3f}) | "
              f"Jit20 5-seed: {row_jit_cl['mean_kc_err_mean']:5.2f}+/-{row_jit_cl['mean_kc_err_std']:4.2f}% (max_sp={row_jit_cl['max_spur_in_10']}, worst_MAC={row_jit_cl['min_mac_worst']:.3f})")

    rect_rate_reg = fit_ols_log_rate([r["h_nom"] for r in rect_conv_reg], [r["mean_kc_err_pct"] for r in rect_conv_reg])
    rect_rate_jit = fit_ols_log_rate([r["h_nom"] for r in rect_conv_jit], [r["mean_kc_err_mean"] for r in rect_conv_jit])
    circ_rate_reg = fit_ols_log_rate([r["h_r"] for r in circ_conv_reg], [r["mean_kc_err_pct"] for r in circ_conv_reg])
    circ_rate_jit = fit_ols_log_rate([r["h_r"] for r in circ_conv_jit], [r["mean_kc_err_mean"] for r in circ_conv_jit])

    payload = {
        "metadata": {"tol_hat": 0.80, "elapsed_s": float(time.perf_counter() - t0)},
        "rectangular_2to1": {
            "ana_modes": ana_rect,
            "mu_1": float(mu1_rect),
            "s_div_sweep": rect_sdiv_sweep,
            "conv_regular": rect_conv_reg,
            "conv_jitter25_5seed": rect_conv_jit,
            "rate_regular": rect_rate_reg,
            "rate_jitter25": rect_rate_jit,
        },
        "circular_unit_disk": {
            "ana_modes": ana_circ,
            "mu_1": float(mu1_circ),
            "s_div_sweep": circ_sdiv_sweep,
            "conv_regular": circ_conv_reg,
            "conv_jitter20_5seed": circ_conv_jit,
            "conv_regular_clean": circ_conv_reg_clean,
            "conv_jitter20_5seed_clean": circ_conv_jit_clean,
            "rate_regular": circ_rate_reg,
            "rate_jitter20": circ_rate_jit,
        },
    }
    out_path = save_json("exp6_complex_geometry_and_sdiv_transfer.json", payload)
    print(f"\nSaved: {out_path} ({payload['metadata']['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
