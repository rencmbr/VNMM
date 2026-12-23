"""
L-Shaped PEC Cavity Benchmark with Costabel-Dauge Weighted Regularization (2D VNMM).

Canonical domain (Costabel & Dauge 2002; Dauge 2003):
    Omega_L = [-1, 1]^2 \\ ((0, 1] x [-1, 0))
with a 270-degree reentrant PEC corner at (0, 0), homogeneous isotropic medium
(eps_r = 1.0, mu_r = 1.0), and first 5 exact Maxwell (TE_z) eigenvalues:
    lambda_1 = 1.47562182408   (singular, r^{-1/3})
    lambda_2 = 3.53403136678   (regular)
    lambda_3 = 9.86960440109   (pi^2, double degenerate, regular)
    lambda_4 = 9.86960440109   (pi^2, double degenerate, regular)
    lambda_5 = 11.3894793979   (singular, r^{-1/3})
    (lambda_6 ~ 12.573 lies strictly above BAND_MAX = 12.2.)

Experiments (3x3 Gauss quadrature throughout, matching Sections IV-C and V-D):
  1. Three-regime comparison on n_h=14 (N=639, eta=0%, +-45 deg):
     - Unregularized (s_div=0.0)
     - Classical unweighted (s_div=6.0, w=1)
     - Costabel-Dauge (s_div=6.0, r0=0.75) for gamma in {0.5, 2/3, 1.0, 1.5}
     - Costabel-Dauge (s_div=7.0, r0=0.75, gamma=2.0) [s_div(h) = 6 * n_h / 12]
  2. Spatial convergence:
     - Unweighted (s_div=6.0, w=1): n_h in {10, 14, 18}, eta=0%
     - CD-1 (s_div=6.0, gamma=1.5, r0=0.75): n_h in {10, 14, 18}, eta=0% and eta=25% (3 seeds)
     - CD-2 (s_div(h)=6*(n_h/12), gamma=2.0, r0=0.75): n_h in {12, 14, 18}, eta=0% and eta=25% (3 seeds)
  3. Director robustness check at n_h=14, eta=25%, 3 seeds:
     - CD-1 and CD-2 with purely random interior directors U(0, 2*pi).

Generates two 300-DPI figures directly into paper/VNMM2D-Multimateriais/figures/:
  - Geometria_Cavidade_L_CD.png
  - VNMM_L_Cavity_Costabel_Dauge.png
"""

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import scipy.linalg as la
from scipy.sparse import csr_matrix
from scipy.spatial import KDTree

DIR_EXP = Path(__file__).resolve().parent
DIR_2D = DIR_EXP.parent
ROOT_DIR = DIR_2D.parent
FIG_DIR = ROOT_DIR / "paper" / "VNMM2D-Multimateriais" / "figures"

for p in [str(DIR_2D), str(ROOT_DIR), str(DIR_EXP)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.support_nodes_vnmm_2d_6_p1 import support_nodes_vnmm_2d_6_p1
from src.gauss_quadrature_2d import get_gauss_points_weights_1d

# Exact Maxwell (TE_z) eigenvalues on L-shaped domain [-1,1]^2 \ (0,1]x[-1,0)
REF_LAMBDAS = np.array([
    1.47562182408,
    3.53403136678,
    9.86960440109,
    9.86960440109,
    11.3894793979,
])
BAND_MAX = 12.2
RDIV_THRESH = 5.0


def is_inside_L(x, y, tol=1e-12):
    if x < -1.0 - tol or x > 1.0 + tol or y < -1.0 - tol or y > 1.0 + tol:
        return False
    if x > tol and y < -tol:
        return False
    return True


def is_L_corner_vertex(x, y, tol=1e-9):
    corners = [
        (0.0, 0.0),    # reentrant corner (270 deg)
        (-1.0, -1.0),  # convex corners
        (-1.0, 1.0),
        (1.0, 1.0),
        (1.0, 0.0),
        (0.0, -1.0),
    ]
    return any(abs(x - cx) < tol and abs(y - cy) < tol for cx, cy in corners)


def generate_L_cloud(n_half=14, jitter_frac=0.0, seed=42, random_dirs=False, exclude_reentrant_vertex=True):
    """
    Generate structured/jittered point cloud on Omega_L with n_half intervals per unit length.
    Excludes corner vertices so no artificial zero-vector constraint is imposed at (0,0)
    or convex corners where two orthogonal walls meet.
    """
    rng = np.random.default_rng(seed)
    axis = np.linspace(-1.0, 1.0, 2 * n_half + 1)
    h = 1.0 / n_half

    coords_list, vectors_list, is_pec_list = [], [], []

    for i, x0 in enumerate(axis):
        for j, y0 in enumerate(axis):
            if not is_inside_L(x0, y0):
                continue

            if is_L_corner_vertex(x0, y0):
                if (abs(x0) < 1e-9 and abs(y0) < 1e-9) and not exclude_reentrant_vertex:
                    pass
                else:
                    continue

            is_pec = False
            t_pec = None
            if abs(x0 + 1.0) < 1e-9:
                is_pec = True; t_pec = np.array([0.0, 1.0])
            elif abs(y0 - 1.0) < 1e-9:
                is_pec = True; t_pec = np.array([1.0, 0.0])
            elif abs(x0 - 1.0) < 1e-9 and y0 > -1e-9:
                is_pec = True; t_pec = np.array([0.0, 1.0])
            elif abs(y0 + 1.0) < 1e-9 and x0 < 1e-9:
                is_pec = True; t_pec = np.array([1.0, 0.0])
            elif abs(y0) < 1e-9 and x0 > 1e-9:
                is_pec = True; t_pec = np.array([1.0, 0.0])
            elif abs(x0) < 1e-9 and y0 < -1e-9:
                is_pec = True; t_pec = np.array([0.0, 1.0])

            if is_pec:
                xp, yp = x0, y0
                t = t_pec
            else:
                if jitter_frac > 0.0:
                    for _ in range(50):
                        jx = rng.uniform(-0.5 * jitter_frac * h, 0.5 * jitter_frac * h)
                        jy = rng.uniform(-0.5 * jitter_frac * h, 0.5 * jitter_frac * h)
                        xc, yc = x0 + jx, y0 + jy
                        if is_inside_L(xc, yc, tol=-0.05 * h):
                            xp, yp = xc, yc
                            break
                    else:
                        xp, yp = x0, y0
                else:
                    xp, yp = x0, y0

                if random_dirs:
                    ang = rng.uniform(0.0, 2.0 * np.pi)
                else:
                    ang = np.pi / 4.0 if (i + j) % 2 == 0 else 3.0 * np.pi / 4.0
                t = np.array([np.cos(ang), np.sin(ang)])

            coords_list.append([xp, yp])
            vectors_list.append(t)
            is_pec_list.append(is_pec)

    return np.array(coords_list), np.array(vectors_list), np.array(is_pec_list, dtype=bool)


def match_one_to_one(candidates, refs):
    """Greedy one-to-one matching (used only for diagnostics when s_div=0 or fewer modes found)."""
    cand = list(candidates)
    matched = []
    for r in refs:
        if not cand:
            matched.append(np.nan)
            continue
        diffs = [abs(c - r) for c in cand]
        idx = int(np.argmin(diffs))
        matched.append(cand.pop(idx))
    return np.array(matched)


def solve_L_cavity(
    coords,
    vectors,
    is_pec,
    Nc=28,
    gauss_pts=3,
    tol_hat=0.5,
    s_div=6.0,
    cd_gamma=None,
    cd_r0=0.75,
    corner_subdiv_r=0.35,
    rdiv_thresh=RDIV_THRESH,
):
    """
    Assemble and solve the L-shaped PEC cavity generalized eigenproblem:
        (K_curl + s_div * K_div) e = lambda M e
    with optional Costabel-Dauge weight:
        w_CD(r) = min(1.0, (r / cd_r0)^(2 * cd_gamma))
    When cd_gamma is None, w_CD(r) = 1.0 everywhere (unweighted classical penalty).
    """
    t0 = time.time()
    total_nodes = len(coords)
    tree = KDTree(coords)

    edges = np.linspace(-1.0, 1.0, Nc + 1)
    dx_c_nom = 2.0 / Nc

    xi_base, w_base = get_gauss_points_weights_1d(gauss_pts)
    xi_corn, w_corn = get_gauss_points_weights_1d(max(gauss_pts, 3))

    rows_Kc, cols_Kc, data_Kc = [], [], []
    rows_Kd, cols_Kd, data_Kd = [], [], []
    rows_M, cols_M, data_M = [], [], []

    n_fallback = 0
    n_qpts = 0
    k_eff_list = []

    for j in range(Nc):
        y0, y1 = edges[j], edges[j + 1]
        dy_c = y1 - y0
        yc = 0.5 * (y0 + y1)
        for i in range(Nc):
            x0, x1 = edges[i], edges[i + 1]
            dx_c = x1 - x0
            xc = 0.5 * (x0 + x1)
            if not is_inside_L(xc, yc):
                continue

            rc = np.hypot(xc, yc)
            touches_corner = (x0 <= 1e-12 and x1 >= -1e-12 and y0 <= 1e-12 and y1 >= -1e-12) or (rc < 1.5 * dx_c_nom)
            if touches_corner:
                n_sub = 4
                xi_1d, w_1d = xi_corn, w_corn
            elif rc < corner_subdiv_r:
                n_sub = 2
                xi_1d, w_1d = xi_corn, w_corn
            else:
                n_sub = 1
                xi_1d, w_1d = xi_base, w_base

            sub_dx = dx_c / n_sub
            sub_dy = dy_c / n_sub
            sub_det_J = 0.25 * sub_dx * sub_dy

            for sy in range(n_sub):
                syc = y0 + (sy + 0.5) * sub_dy
                for sx in range(n_sub):
                    sxc = x0 + (sx + 0.5) * sub_dx
                    for wi, xi in zip(w_1d, xi_1d):
                        xg = sxc + 0.5 * sub_dx * xi
                        for wj, eta in zip(w_1d, xi_1d):
                            yg = syc + 0.5 * sub_dy * eta
                            if not is_inside_L(xg, yg):
                                continue

                            Pg = np.array([xg, yg])
                            wg = wi * wj * sub_det_J
                            dists, _ = tree.query(Pg, k=6)
                            h_loc = float(np.mean(dists))
                            tol_local = tol_hat * (h_loc ** 4)

                            sel_local, det_A, matrix_A, eff_k = support_nodes_vnmm_2d_6_p1(
                                P=Pg,
                                nodes_coords=coords,
                                nodes_vectors=vectors,
                                search_tree=tree,
                                K=12,
                                Tol_det=tol_local,
                                adaptive=True,
                            )
                            if sel_local is None or det_A < 1e-18:
                                n_fallback += 1
                                continue

                            k_eff_list.append(eff_k)
                            n_qpts += 1

                            beta = np.linalg.inv(matrix_A)
                            Phi_g = beta[0:2, :]
                            rot_Phi = beta[4, :] - beta[3, :]
                            div_Phi = beta[2, :] + beta[5, :]

                            if cd_gamma is None:
                                w_cd = 1.0
                            else:
                                rg = np.hypot(xg, yg)
                                w_cd = min(1.0, (rg / cd_r0) ** (2.0 * cd_gamma))

                            rot_outer = np.outer(rot_Phi, rot_Phi) * wg
                            div_outer = (w_cd * np.outer(div_Phi, div_Phi)) * wg
                            mass_outer = (Phi_g.T @ Phi_g) * wg

                            for a in range(6):
                                Ia = sel_local[a]
                                for b in range(6):
                                    Ib = sel_local[b]
                                    rows_Kc.append(Ia); cols_Kc.append(Ib); data_Kc.append(rot_outer[a, b])
                                    rows_Kd.append(Ia); cols_Kd.append(Ib); data_Kd.append(div_outer[a, b])
                                    rows_M.append(Ia); cols_M.append(Ib); data_M.append(mass_outer[a, b])

    Kc = csr_matrix((data_Kc, (rows_Kc, cols_Kc)), shape=(total_nodes, total_nodes), dtype=float)
    Kd = csr_matrix((data_Kd, (rows_Kd, cols_Kd)), shape=(total_nodes, total_nodes), dtype=float)
    M = csr_matrix((data_M, (rows_M, cols_M)), shape=(total_nodes, total_nodes), dtype=float)

    act_idx = np.where(~is_pec)[0]
    Kc_red = Kc[act_idx, :][:, act_idx].toarray()
    Kd_red = Kd[act_idx, :][:, act_idx].toarray()
    M_red = M[act_idx, :][:, act_idx].toarray()

    Kc_red = 0.5 * (Kc_red + Kc_red.T)
    Kd_red = 0.5 * (Kd_red + Kd_red.T)
    M_red = 0.5 * (M_red + M_red.T)

    K_tot = Kc_red + s_div * Kd_red
    vals, vecs = la.eigh(K_tot, M_red)

    pos_mask = vals > 1e-4
    pos_vals = vals[pos_mask]
    pos_vecs = vecs[:, pos_mask]

    band_mask = pos_vals <= BAND_MAX
    band_vals = pos_vals[band_mask]
    band_vecs = pos_vecs[:, band_mask]

    band_rdiv = np.empty(len(band_vals), dtype=float)
    for m in range(len(band_vals)):
        v = band_vecs[:, m]
        e_curl = float(v @ (Kc_red @ v))
        e_div = float(v @ (Kd_red @ v))
        denom = e_curl + e_div
        band_rdiv[m] = (e_div / denom * 100.0) if denom > 0.0 else 100.0

    acc_mask = band_rdiv < rdiv_thresh
    rej_mask = ~acc_mask

    acc_vals = band_vals[acc_mask]
    acc_rdiv = band_rdiv[acc_mask]
    rej_vals = band_vals[rej_mask]
    rej_rdiv = band_rdiv[rej_mask]

    if s_div > 0.0:
        first5 = acc_vals[:5]
        first5_rdiv = acc_rdiv[:5]
        if len(first5) == 5:
            mode_vals = first5
            mode_rdiv = first5_rdiv
        else:
            mode_vals = match_one_to_one(acc_vals if len(acc_vals) > 0 else band_vals, REF_LAMBDAS)
            mode_rdiv = np.full(5, np.nan)
            for idx_m, mv in enumerate(mode_vals):
                if np.isnan(mv):
                    continue
                pos_i = int(np.argmin(np.abs(pos_vals - mv)))
                v = pos_vecs[:, pos_i]
                ec = float(v @ (Kc_red @ v))
                ed = float(v @ (Kd_red @ v))
                mode_rdiv[idx_m] = (ed / (ec + ed) * 100.0) if (ec + ed) > 0 else 100.0
        errs = np.abs(mode_vals - REF_LAMBDAS) / REF_LAMBDAS * 100.0
    else:
        mode_vals = match_one_to_one(pos_vals, REF_LAMBDAS)
        errs = np.abs(mode_vals - REF_LAMBDAS) / REF_LAMBDAS * 100.0
        mode_rdiv = np.zeros(5, dtype=float)
        for idx_m, mv in enumerate(mode_vals):
            pos_i = int(np.argmin(np.abs(pos_vals - mv)))
            v = pos_vecs[:, pos_i]
            ec = float(v @ (Kc_red @ v))
            ed = float(v @ (Kd_red @ v))
            mode_rdiv[idx_m] = (ed / (ec + ed) * 100.0) if (ec + ed) > 0 else 100.0

    # Also compute exact_matched errors for unweighted locked case reporting
    first_acc_locked = (s_div > 0.0) and (len(acc_vals) < 5)

    elapsed = time.time() - t0
    return {
        "n_nodes": int(total_nodes),
        "n_active": int(len(act_idx)),
        "n_qpts": int(n_qpts),
        "n_fallback": int(n_fallback),
        "k_eff_mean": float(np.mean(k_eff_list)) if k_eff_list else 0.0,
        "s_div": float(s_div),
        "cd_gamma": None if cd_gamma is None else float(cd_gamma),
        "cd_r0": float(cd_r0),
        "gauss_pts": int(gauss_pts),
        "n_raw_band": int(len(band_vals)),
        "n_acc_band": int(len(acc_vals)),
        "n_rej_band": int(len(rej_vals)),
        "max_rdiv_acc": float(np.max(acc_rdiv)) if len(acc_rdiv) > 0 else None,
        "min_rdiv_rej": float(np.min(rej_rdiv)) if len(rej_rdiv) > 0 else None,
        "raw_vals_band": [float(x) for x in band_vals],
        "acc_vals_band": [float(x) for x in acc_vals],
        "acc_rdiv_band": [float(x) for x in acc_rdiv],
        "rej_vals_band": [float(x) for x in rej_vals],
        "rej_rdiv_band": [float(x) for x in rej_rdiv],
        "mode_vals": [float(x) if not np.isnan(x) else None for x in mode_vals],
        "mode_errs": [float(x) if not np.isnan(x) else None for x in errs],
        "mode_rdiv": [float(x) if not np.isnan(x) else None for x in mode_rdiv],
        "mean_err": float(np.nanmean(errs)),
        "err_lam1": float(errs[0]) if not np.isnan(errs[0]) else None,
        "err_lam5": float(errs[4]) if not np.isnan(errs[4]) else None,
        "first_acc_locked": bool(first_acc_locked),
        "elapsed_s": float(elapsed),
    }


def fmt_row(label, r):
    max_acc = f"{r['max_rdiv_acc']:.2f}%" if r["max_rdiv_acc"] is not None else "—"
    min_rej = f"{r['min_rdiv_rej']:.2f}%" if r["min_rdiv_rej"] is not None else "—"
    l1v = r["mode_vals"][0]
    l1e = r["err_lam1"]
    l5v = r["mode_vals"][4]
    l5e = r["err_lam5"]
    l1s = f"{l1v:.4f} ({l1e:5.2f}%)" if l1v is not None else "   nan (  nan%)"
    l5s = f"{l5v:.4f} ({l5e:5.2f}%)" if l5v is not None else "   nan (  nan%)"
    return (
        f"{label:<30} | N={r['n_nodes']:4d} (act={r['n_active']:4d}) | "
        f"raw={r['n_raw_band']:2d} acc={r['n_acc_band']:2d} rej={r['n_rej_band']:2d} | "
        f"Rd: {max_acc:>6} / {min_rej:>6} | "
        f"l1={l1s} | l5={l5s} | mean={r['mean_err']:5.2f}% ({r['elapsed_s']:.1f}s)"
    )


def plot_figures(results):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.5,
    })

    # ------------------------------------------------------------------
    # FIGURE 1: Geometria_Cavidade_L_CD.png (1x2 panel)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.7), dpi=300)

    # Panel (a): L-shaped cavity geometry + n_h=10 node cloud & directors
    ax = axes[0]
    c_plot, v_plot, p_plot = generate_L_cloud(n_half=10, jitter_frac=0.0, seed=42, random_dirs=False)
    poly_x = [-1, 0, 0, 1, 1, -1, -1]
    poly_y = [-1, -1, 0, 0, 1, 1, -1]
    ax.fill(poly_x, poly_y, facecolor="#EEF4FB", edgecolor="black", linewidth=1.8, zorder=1)
    # Highlight excluded cutout lightly
    ax.add_patch(patches.Rectangle((0, -1), 1, 1, facecolor="#F5F5F5", edgecolor="#B0B0B0",
                                   linestyle="--", linewidth=0.9, hatch="///", alpha=0.5, zorder=0))

    # Interior directors as headless rods (nematic lines) + dots
    int_m = ~p_plot
    pec_m = p_plot
    half_len = 0.036
    for (x, y), (tx, ty) in zip(c_plot[int_m], v_plot[int_m]):
        ax.plot([x - half_len * tx, x + half_len * tx],
                [y - half_len * ty, y + half_len * ty],
                color="#1565C0", linewidth=0.95, zorder=3)
    ax.scatter(c_plot[int_m, 0], c_plot[int_m, 1], s=7, color="#1565C0", zorder=4, label=r"Interior nodes ($\pm 45^\circ$)")

    for (x, y), (tx, ty) in zip(c_plot[pec_m], v_plot[pec_m]):
        ax.plot([x - 1.15 * half_len * tx, x + 1.15 * half_len * tx],
                [y - 1.15 * half_len * ty, y + 1.15 * half_len * ty],
                color="#C62828", linewidth=1.25, zorder=3)
    ax.scatter(c_plot[pec_m, 0], c_plot[pec_m, 1], s=11, color="#C62828", marker="s", zorder=4, label=r"PEC wall nodes ($\mathbf{t}_k = \boldsymbol{\tau}$)")

    # Highlight 270-deg reentrant corner at (0,0)
    ax.scatter([0.0], [0.0], s=80, facecolor="#FFEB3B", edgecolor="#111111", linewidth=1.2, zorder=6,
               label=r"Reentrant corner ($270^\circ$)")
    arc = patches.Arc((0, 0), 0.34, 0.34, angle=0, theta1=0, theta2=270, color="#E65100", linewidth=1.3, linestyle="--", zorder=5)
    ax.add_patch(arc)
    ax.text(0.50, -0.50, "Excluded\nquadrant", ha="center", va="center", fontsize=8.5, color="#666666")
    ax.annotate(r"$270^\circ$", xy=(-0.15, 0.14), xytext=(-0.47, 0.42),
                fontsize=9, color="#BF360C", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#BF360C", lw=1.0))

    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.12, 1.12)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$ (m)")
    ax.set_ylabel(r"$y$ (m)")
    ax.set_title(r"(a) $\Omega_L$ geometry and cloud ($n_h = 10$, $N = 335$)")
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.02), framealpha=0.94, edgecolor="#CCCCCC", fontsize=7.6)
    ax.grid(False)

    # Panel (b): 2D contour/heatmap of Costabel-Dauge radial weight w_CD(r)
    ax = axes[1]
    gamma_plot = 1.5
    r0_plot = 0.75
    gx = np.linspace(-1.0, 1.0, 320)
    gy = np.linspace(-1.0, 1.0, 320)
    XX, YY = np.meshgrid(gx, gy)
    RR = np.hypot(XX, YY)
    WW = np.minimum(1.0, (RR / r0_plot) ** (2.0 * gamma_plot))
    WW = np.where((XX > 0.0) & (YY < 0.0), np.nan, WW)

    im = ax.imshow(
        WW,
        extent=[-1.0, 1.0, -1.0, 1.0],
        origin="lower",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        interpolation="bilinear",
    )
    ax.plot(poly_x, poly_y, color="black", linewidth=1.6)
    arc_r0 = patches.Arc((0, 0), 2 * r0_plot, 2 * r0_plot, angle=0, theta1=0, theta2=270,
                         color="white", linewidth=1.6, linestyle="--")
    ax.add_patch(arc_r0)
    ax.text(-0.46, 0.44, r"$r = r_0$", color="white", fontsize=9.2, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#1F4E5F", edgecolor="none", alpha=0.65))
    ax.text(-0.08, -0.10, r"$w_{\mathrm{CD}} \to 0$", color="white", fontsize=8.3, ha="right", va="top")
    ax.text(0.50, -0.50, r"Excluded" + "\n" + r"quadrant", ha="center", va="center", fontsize=8.5, color="#666666")
    ax.scatter([0.0], [0.0], s=65, facecolor="#FFEB3B", edgecolor="#111111", linewidth=1.1, zorder=5)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$w_{\mathrm{CD}}(r) = \min\!\left(1,\, (r/r_0)^{2\gamma}\right)$")
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$ (m)")
    ax.set_ylabel(r"$y$ (m)")
    ax.set_title("(b) Costabel–Dauge weight ($\\gamma = 1.5,\\; r_0 = 0.75$)")

    fig.tight_layout(w_pad=2.2)
    out1 = FIG_DIR / "Geometria_Cavidade_L_CD.png"
    fig.savefig(out1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out1}")

    # ------------------------------------------------------------------
    # FIGURE 2: VNMM_L_Cavity_Costabel_Dauge.png (1x2 panel)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7), dpi=300)

    # Panel (a): Spectrum comparison in (0, 12.2] at n_h=14 (N=639)
    ax = axes[0]
    exp1 = {r["label"]: r for r in results["exp1_sweep"]}
    rows_spec = [
        ("Exact\n(Dauge)", REF_LAMBDAS, [], "#111111", "exact"),
        ("Unreg.\n($s_{\\mathrm{div}}=0$)", [], exp1["Unreg (s_div=0)"]["raw_vals_band"], "#757575", "unreg"),
        ("Unweighted\n($w \\equiv 1$)", exp1["Unweighted (s_div=6, w=1)"]["acc_vals_band"],
         exp1["Unweighted (s_div=6, w=1)"]["rej_vals_band"], "#C62828", "reg"),
        ("CD-1\n($\\gamma=1.5$)", exp1["CD g=1.50, r0=0.75, s=6"]["acc_vals_band"],
         exp1["CD g=1.50, r0=0.75, s=6"]["rej_vals_band"], "#1565C0", "reg"),
        ("CD-2\n($\\gamma=2.0$)", exp1["CD g=2.00, r0=0.75, s=7"]["acc_vals_band"],
         exp1["CD g=2.00, r0=0.75, s=7"]["rej_vals_band"], "#2E7D32", "reg"),
    ]

    # Exact reference dashed horizontal lines
    for i_ref, rv in enumerate(REF_LAMBDAS[:3].tolist() + [REF_LAMBDAS[4]]):
        ax.axhline(rv, color="#BDBDBD", linestyle=":", linewidth=0.9, zorder=0)

    x_pos = np.arange(len(rows_spec))
    for xi, (lbl, acc_v, rej_v, col, kind) in enumerate(rows_spec):
        if kind == "exact":
            for rv in acc_v:
                ax.plot([xi - 0.25, xi + 0.25], [rv, rv], color=col, linewidth=2.4, zorder=4)
        elif kind == "unreg":
            # Show all 100+ raw eigenvalues as tiny gray horizontal ticks / markers
            ax.scatter(np.full(len(rej_v), xi) + np.linspace(-0.20, 0.20, len(rej_v)),
                       rej_v, s=8, color=col, alpha=0.55, marker="o", zorder=2,
                       label=f"Raw/rejected ({len(rej_v)} in band)" if xi == 1 else None)
        else:
            if acc_v:
                ax.scatter(np.full(len(acc_v), xi), acc_v, s=46, color=col, marker="o",
                           edgecolor="white", linewidth=0.5, zorder=4,
                           label="Accepted ($R_{\\mathrm{div}} < 5\\%$)" if xi == 3 else None)
            if rej_v:
                ax.scatter(np.full(len(rej_v), xi), rej_v, s=52, color="#E65100", marker="x",
                           linewidth=1.5, zorder=5,
                           label="Rejected ($R_{\\mathrm{div}} \\geq 5\\%$)" if xi == 2 else None)

    ax.annotate(r"$\lambda_1$ locked out", xy=(2.0, 5.25), xytext=(1.55, 6.95),
                fontsize=7.6, color="#BF360C", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#BF360C", lw=0.9))
    ax.annotate(r"$\lambda_1$ recovered", xy=(4.0, 1.523), xytext=(3.05, 0.35),
                fontsize=7.6, color="#1B5E20", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#1B5E20", lw=0.9))

    ax.set_xticks(x_pos)
    ax.set_xticklabels([r[0] for r in rows_spec], fontsize=8.4)
    ax.set_ylim(0.0, 12.6)
    ax.set_ylabel(r"Eigenvalue $\lambda = k_0^2$")
    ax.set_title(r"(a) Spectrum in $(10^{-4}, 12.2]$ ($n_h = 14,\; N = 639,\; \eta = 0\%$)")
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.62), fontsize=7.6, framealpha=0.92, edgecolor="#CCCCCC")
    ax.grid(axis="y", linestyle=":", alpha=0.35)

    # Panel (b): Convergence of lambda_1 and 5-mode mean error vs N
    ax = axes[1]
    e2 = results["exp2_convergence"]

    def collect(group):
        sub = [r for r in e2 if r["group"] == group]
        sub.sort(key=lambda r: r["n_nodes"])
        return (
            np.array([r["n_nodes"] for r in sub]),
            np.array([np.nan if r["err_lam1"] is None else r["err_lam1"] for r in sub], dtype=float),
            np.array([r["err_lam1_std"] for r in sub], dtype=float),
            np.array([np.nan if r["mean_err"] is None else r["mean_err"] for r in sub], dtype=float),
            np.array([r["mean_err_std"] for r in sub], dtype=float),
        )

    N_u, l1_u, _, m_u, _ = collect("unweighted_eta0")
    N_c1_0, l1_c1_0, _, m_c1_0, _ = collect("cd1_eta0")
    N_c1_25, l1_c1_25, s1_c1_25, m_c1_25, sm_c1_25 = collect("cd1_eta25")
    N_c2_0, l1_c2_0, _, m_c2_0, _ = collect("cd2_eta0")
    N_c2_25, l1_c2_25, s1_c2_25, m_c2_25, sm_c2_25 = collect("cd2_eta25")

    ax.plot(N_u, l1_u, color="#C62828", marker="s", linestyle="--", linewidth=1.6, markersize=6,
            label=r"Unweighted ($w \equiv 1$), $\lambda_1$ ($\eta=0\%$)")
    ax.plot(N_c1_0, l1_c1_0, color="#1565C0", marker="o", linestyle="-", linewidth=1.7, markersize=6,
            label=r"CD-1 ($\gamma=1.5$), $\lambda_1$ ($\eta=0\%$)")
    ax.errorbar(N_c1_25, l1_c1_25, yerr=s1_c1_25, color="#1565C0", marker="o", linestyle=":", linewidth=1.3,
                markersize=5, capsize=3, alpha=0.85, label=r"CD-1 ($\gamma=1.5$), $\lambda_1$ ($\eta=25\%$)")
    ax.plot(N_c2_0, l1_c2_0, color="#2E7D32", marker="^", linestyle="-", linewidth=1.7, markersize=6.5,
            label=r"CD-2 ($\gamma=2.0$), $\lambda_1$ ($\eta=0\%$)")
    ax.errorbar(N_c2_25, l1_c2_25, yerr=s1_c2_25, color="#2E7D32", marker="^", linestyle=":", linewidth=1.3,
                markersize=5.5, capsize=3, alpha=0.85, label=r"CD-2 ($\gamma=2.0$), $\lambda_1$ ($\eta=25\%$)")
    ax.plot(N_c2_0, m_c2_0, color="#6A1B9A", marker="D", linestyle="-.", linewidth=1.5, markersize=5.2,
            label=r"CD-2 ($\gamma=2.0$), 5-mode mean ($\eta=0\%$)")

    ax.set_yscale("log")
    ax.set_xlabel(r"Total nodes $N$")
    ax.set_ylabel(r"Relative eigenvalue error (%)")
    ax.set_ylim(0.5, 250.0)
    ax.set_xlim(440, 1090)
    ax.set_title("(b) Error decay vs. $N$: locking ($w \\equiv 1$) vs. Costabel–Dauge")
    ax.legend(loc="center", bbox_to_anchor=(0.50, 0.68), ncol=2, fontsize=6.9,
              framealpha=0.95, edgecolor="#CCCCCC", columnspacing=0.9, handlelength=2.1)
    ax.grid(True, which="both", linestyle=":", alpha=0.35)

    fig.tight_layout(w_pad=2.2)
    out2 = FIG_DIR / "VNMM_L_Cavity_Costabel_Dauge.png"
    fig.savefig(out2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out2}")


def summarize_multi(runs):
    l1s = [r["err_lam1"] for r in runs if r["err_lam1"] is not None]
    l5s = [r["err_lam5"] for r in runs if r["err_lam5"] is not None]
    means = [r["mean_err"] for r in runs]
    accs = [r["n_acc_band"] for r in runs]
    rejs = [r["n_rej_band"] for r in runs]
    max_accs = [r["max_rdiv_acc"] for r in runs if r["max_rdiv_acc"] is not None]
    min_rejs = [r["min_rdiv_rej"] for r in runs if r["min_rdiv_rej"] is not None]
    return {
        "n_nodes": runs[0]["n_nodes"],
        "n_active": runs[0]["n_active"],
        "err_lam1": float(np.mean(l1s)) if l1s else None,
        "err_lam1_std": float(np.std(l1s)) if l1s else 0.0,
        "err_lam5": float(np.mean(l5s)) if l5s else None,
        "err_lam5_std": float(np.std(l5s)) if l5s else 0.0,
        "mean_err": float(np.mean(means)),
        "mean_err_std": float(np.std(means)),
        "n_acc_list": accs,
        "n_rej_list": rejs,
        "max_rdiv_acc": float(np.max(max_accs)) if max_accs else None,
        "min_rdiv_rej": float(np.min(min_rejs)) if min_rejs else None,
        "runs": runs,
    }


def main():
    results = {
        "ref_lambdas": [float(x) for x in REF_LAMBDAS],
        "band_max": BAND_MAX,
        "rdiv_thresh": RDIV_THRESH,
        "gauss_pts": 3,
        "exp1_sweep": [],
        "exp2_convergence": [],
        "exp3_directors": [],
    }

    # ------------------------------------------------------------------
    # EXPERIMENT 1: Three-regime comparison on n_h=14 (N=639, 3x3 Gauss)
    # ------------------------------------------------------------------
    print("=" * 130)
    print("  EXPERIMENT 1: L-CAVITY THREE-REGIME COMPARISON (n_h=14, Nc=28, 3x3 Gauss, eta=0%, +-45 deg, band<=12.2)")
    print("=" * 130)
    c14, v14, p14 = generate_L_cloud(n_half=14, jitter_frac=0.0, seed=42, random_dirs=False)
    print(f"Baseline cloud: {len(c14)} nodes ({int(np.sum(~p14))} active, {int(np.sum(p14))} PEC)")

    exp1_configs = [
        ("Unreg (s_div=0)",            0.0, None, 0.75),
        ("Unweighted (s_div=6, w=1)",  6.0, None, 0.75),
        ("CD g=0.50, r0=0.75, s=6",    6.0, 0.50, 0.75),
        ("CD g=0.67, r0=0.75, s=6",    6.0, 2.0 / 3.0, 0.75),
        ("CD g=1.00, r0=0.75, s=6",    6.0, 1.00, 0.75),
        ("CD g=1.50, r0=0.75, s=6",    6.0, 1.50, 0.75),
        ("CD g=2.00, r0=0.75, s=7",    7.0, 2.00, 0.75),
    ]
    for lbl, sd, gm, r0 in exp1_configs:
        r = solve_L_cavity(c14, v14, p14, Nc=28, gauss_pts=3, s_div=sd, cd_gamma=gm, cd_r0=r0)
        r["label"] = lbl
        results["exp1_sweep"].append(r)
        print(fmt_row(lbl, r))

    print("\nDetailed 5-mode table (Exp 1):")
    for r in results["exp1_sweep"]:
        mstr = " | ".join(
            f"{v:6.3f}({e:5.2f}%)" if v is not None else "   nan(  nan%)"
            for v, e in zip(r["mode_vals"], r["mode_errs"])
        )
        print(f"{r['label']:<28} | {mstr} | mean={r['mean_err']:5.2f}% | acc={r['n_acc_band']} rej={r['n_rej_band']}")

    # ------------------------------------------------------------------
    # EXPERIMENT 2: Spatial convergence (eta=0% and eta=25%, 3 seeds)
    # ------------------------------------------------------------------
    print("\n" + "=" * 130)
    print("  EXPERIMENT 2: SPATIAL CONVERGENCE (3x3 Gauss, +-45 deg, band<=12.2)")
    print("=" * 130)

    # Unweighted (eta=0%)
    for nh in [12, 14, 18]:
        c, v, p = generate_L_cloud(n_half=nh, jitter_frac=0.0, seed=42, random_dirs=False)
        r = solve_L_cavity(c, v, p, Nc=2 * nh, gauss_pts=3, s_div=6.0, cd_gamma=None, cd_r0=0.75)
        entry = summarize_multi([r])
        entry.update({"group": "unweighted_eta0", "n_half": nh, "eta": 0.0, "s_div": 6.0, "cd_gamma": None, "cd_r0": 0.75})
        results["exp2_convergence"].append(entry)
        print(fmt_row(f"Unwt nh={nh} eta=0%", r))

    # CD-1 (s_div=6.0, gamma=1.5, r0=0.75)
    for eta, seeds in [(0.0, [42]), (0.25, [1, 2, 3])]:
        for nh in [12, 14, 18]:
            runs = []
            for sd_seed in seeds:
                c, v, p = generate_L_cloud(n_half=nh, jitter_frac=eta, seed=sd_seed, random_dirs=False)
                runs.append(solve_L_cavity(c, v, p, Nc=2 * nh, gauss_pts=3, s_div=6.0, cd_gamma=1.5, cd_r0=0.75))
            entry = summarize_multi(runs)
            entry.update({"group": f"cd1_eta{int(eta*100)}", "n_half": nh, "eta": eta, "s_div": 6.0, "cd_gamma": 1.5, "cd_r0": 0.75})
            results["exp2_convergence"].append(entry)
            min_rej_s = f"{entry['min_rdiv_rej']:.2f}%" if entry["min_rdiv_rej"] is not None else "—"
            max_acc_s = f"{entry['max_rdiv_acc']:.2f}%" if entry["max_rdiv_acc"] is not None else "—"
            l1_s = f"{entry['err_lam1']:.2f}+/-{entry['err_lam1_std']:.2f}%" if entry['err_lam1'] is not None else "nan"
            l5_s = f"{entry['err_lam5']:.2f}+/-{entry['err_lam5_std']:.2f}%" if entry['err_lam5'] is not None else "nan"
            print(
                f"CD-1 nh={nh:2d} eta={int(eta*100):2d}% (N={entry['n_nodes']:4d}) | "
                f"acc={entry['n_acc_list']} rej={entry['n_rej_list']} | Rd={max_acc_s}/{min_rej_s} | "
                f"l1={l1_s} | "
                f"l5={l5_s} | "
                f"mean={entry['mean_err']:.2f}+/-{entry['mean_err_std']:.2f}%"
            )

    # CD-2 (s_div(h)=6*(nh/12), gamma=2.0, r0=0.75)
    for eta, seeds in [(0.0, [42]), (0.25, [1, 2, 3])]:
        for nh in [12, 14, 18]:
            sd = 6.0 * (nh / 12.0)
            runs = []
            for sd_seed in seeds:
                c, v, p = generate_L_cloud(n_half=nh, jitter_frac=eta, seed=sd_seed, random_dirs=False)
                runs.append(solve_L_cavity(c, v, p, Nc=2 * nh, gauss_pts=3, s_div=sd, cd_gamma=2.0, cd_r0=0.75))
            entry = summarize_multi(runs)
            entry.update({"group": f"cd2_eta{int(eta*100)}", "n_half": nh, "eta": eta, "s_div": sd, "cd_gamma": 2.0, "cd_r0": 0.75})
            results["exp2_convergence"].append(entry)
            min_rej_s = f"{entry['min_rdiv_rej']:.2f}%" if entry["min_rdiv_rej"] is not None else "—"
            max_acc_s = f"{entry['max_rdiv_acc']:.2f}%" if entry["max_rdiv_acc"] is not None else "—"
            l1_s = f"{entry['err_lam1']:.2f}+/-{entry['err_lam1_std']:.2f}%" if entry['err_lam1'] is not None else "nan"
            l5_s = f"{entry['err_lam5']:.2f}+/-{entry['err_lam5_std']:.2f}%" if entry['err_lam5'] is not None else "nan"
            print(
                f"CD-2 nh={nh:2d} s={sd:3.1f} eta={int(eta*100):2d}% (N={entry['n_nodes']:4d}) | "
                f"acc={entry['n_acc_list']} rej={entry['n_rej_list']} | Rd={max_acc_s}/{min_rej_s} | "
                f"l1={l1_s} | "
                f"l5={l5_s} | "
                f"mean={entry['mean_err']:.2f}+/-{entry['mean_err_std']:.2f}%"
            )

    # ------------------------------------------------------------------
    # EXPERIMENT 3: Random interior directors at n_h=14, eta=25%, 3 seeds
    # ------------------------------------------------------------------
    print("\n" + "=" * 130)
    print("  EXPERIMENT 3: RANDOM INTERIOR DIRECTORS (n_h=14, N=639, eta=25%, 3 seeds, 3x3 Gauss)")
    print("=" * 130)
    for name, sd, gm in [("CD-1 (s=6, g=1.5)", 6.0, 1.5), ("CD-2 (s=7, g=2.0)", 7.0, 2.0)]:
        runs = []
        for seed in [1, 2, 3]:
            c, v, p = generate_L_cloud(n_half=14, jitter_frac=0.25, seed=seed, random_dirs=True)
            r = solve_L_cavity(c, v, p, Nc=28, gauss_pts=3, s_div=sd, cd_gamma=gm, cd_r0=0.75)
            r["label"] = f"{name} seed={seed}"
            runs.append(r)
            print(fmt_row(r["label"], r))
        entry = summarize_multi(runs)
        entry.update({"name": name, "s_div": sd, "cd_gamma": gm, "cd_r0": 0.75})
        results["exp3_directors"].append(entry)
        l1_s = f"{entry['err_lam1']:.2f}+/-{entry['err_lam1_std']:.2f}%" if entry['err_lam1'] is not None else "nan"
        print(
            f"  >> Summary {name}: acc={entry['n_acc_list']} rej={entry['n_rej_list']} | "
            f"l1={l1_s} | "
            f"mean={entry['mean_err']:.2f}+/-{entry['mean_err_std']:.2f}%"
        )

    out_path = DIR_EXP / "results" / "l_cavity_costabel_dauge_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to: {out_path}")

    plot_figures(results)


if __name__ == "__main__":
    main()
