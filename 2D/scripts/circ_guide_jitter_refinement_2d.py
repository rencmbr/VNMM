"""
Bimaterial Anisotropic Waveguide with Internal Circular PEC Cylinders (Section 5.2):
Local refinement near the circular PEC boundaries (r_hole = 1/3 m at (+-1, 0))
under 25% nodal jitter, 3x3 Gauss quadrature (with 2x2 subcells near cylinders),
s_div = 0.0, and local h^4-scaled determinant tolerance, comparing:
  (A) Orthogonal +-45 deg interior directors across 3 seeds [1, 100, 2024]
  (B) Purely random interior directors (U(0, 2*pi)) across 3 seeds [1, 100, 2024]
"""

import sys
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.linalg as la
from scipy.sparse import csr_matrix
from scipy.spatial import KDTree

DIR_EXP = Path(__file__).resolve().parent
DIR_2D = DIR_EXP.parent
ROOT_DIR = DIR_2D.parent

for p in [str(DIR_2D), str(ROOT_DIR), str(DIR_EXP)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.support_nodes_vnmm_2d_6_p1 import support_nodes_vnmm_2d_6_p1
from scripts.anisotropic_waveguide_thesis_2d import is_inside_circ_guide
from src.gauss_quadrature_2d import get_gauss_points_weights_1d

REF_LAMBDAS = np.array([0.051876, 0.205316, 0.247201, 0.423569, 0.625603])


def generate_circ_cloud(
    Nx1=17, Nx2=17, Ny=17, N_circle=20,
    ring_offsets=None, n_ring_ang=26,
    jitter_frac=0.25, seed=1, random_dirs=False
):
    rng = np.random.default_rng(seed)
    r_hole = 1.0 / 3.0

    x1_grid = np.linspace(-2.0, 0.0, Nx1)
    x2_grid = np.linspace(0.0, 2.0, Nx2)
    x_all = np.unique(np.concatenate([x1_grid, x2_grid]))
    y_all = np.linspace(-1.0, 1.0, Ny)

    dx_nom = x_all[1] - x_all[0]
    dy_nom = y_all[1] - y_all[0]

    coords_list, vectors_list, is_pec_list, mat_ids_list = [], [], [], []

    # 1. Base grid nodes (interior, interface x=0, outer PEC)
    for i, x0 in enumerate(x_all):
        for j, y0 in enumerate(y_all):
            if not is_inside_circ_guide(x0, y0, r_hole=r_hole):
                continue

            is_int = (abs(x0) < 1e-6)
            is_outer_x = (abs(x0 + 2.0) < 1e-6 or abs(x0 - 2.0) < 1e-6)
            is_outer_y = (abs(y0 + 1.0) < 1e-6 or abs(y0 - 1.0) < 1e-6)

            if is_outer_x:
                is_pec = True; t = np.array([0.0, 1.0]); xp, yp = x0, y0
            elif is_outer_y:
                is_pec = True; t = np.array([1.0, 0.0]); xp, yp = x0, y0
            elif is_int:
                is_pec = False; t = np.array([0.0, 1.0]); xp, yp = x0, y0
            else:
                is_pec = False
                min_dc = min(
                    abs(np.hypot(x0 + 1.0, y0) - r_hole),
                    abs(np.hypot(x0 - 1.0, y0) - r_hole),
                )
                if ring_offsets and min_dc < max(ring_offsets) + 0.4 * dx_nom:
                    continue

                xp, yp = x0, y0
                if jitter_frac > 0.0:
                    for _ in range(50):
                        jx = rng.uniform(-0.5 * jitter_frac * dx_nom, 0.5 * jitter_frac * dx_nom)
                        jy = rng.uniform(-0.5 * jitter_frac * dy_nom, 0.5 * jitter_frac * dy_nom)
                        xn, yn = x0 + jx, y0 + jy
                        if (is_inside_circ_guide(xn, yn, r_hole=r_hole + 0.02)
                            and abs(xn) > 0.08 * dx_nom
                            and np.sign(xn) == np.sign(x0)):
                            xp, yp = xn, yn
                            break

                if random_dirs:
                    ang = rng.uniform(0.0, 2.0 * np.pi)
                else:
                    ang = np.pi / 4.0 if (i + j) % 2 == 0 else 3.0 * np.pi / 4.0
                t = np.array([np.cos(ang), np.sin(ang)])

            m_id = 0 if is_int else (1 if xp < 0.0 else 2)
            coords_list.append([xp, yp])
            vectors_list.append(t)
            is_pec_list.append(is_pec)
            mat_ids_list.append(m_id)

    # 2. Circular PEC boundary nodes
    thetas_b = np.linspace(0.0, 2.0 * np.pi, N_circle, endpoint=False)
    for xc, m_id in [(-1.0, 1), (1.0, 2)]:
        for th in thetas_b:
            xb = xc + r_hole * np.cos(th)
            yb = r_hole * np.sin(th)
            t_circ = np.array([-np.sin(th), np.cos(th)])
            coords_list.append([xb, yb])
            vectors_list.append(t_circ)
            is_pec_list.append(True)
            mat_ids_list.append(m_id)

    # 3. Local concentric interior rings around both PEC cylinders
    if ring_offsets:
        thetas_r = np.linspace(0.0, 2.0 * np.pi, n_ring_ang, endpoint=False)
        for idx_r, dr in enumerate(ring_offsets):
            r_ring = r_hole + dr
            step_r = dr - (ring_offsets[idx_r - 1] if idx_r > 0 else 0.0)
            for xc, m_id in [(-1.0, 1), (1.0, 2)]:
                for k_th, th in enumerate(thetas_r):
                    th_shift = th + (0.5 * (2.0 * np.pi / n_ring_ang) if idx_r % 2 == 1 else 0.0)
                    x0 = xc + r_ring * np.cos(th_shift)
                    y0 = r_ring * np.sin(th_shift)
                    if not is_inside_circ_guide(x0, y0, r_hole=r_hole + 0.01):
                        continue
                    if (m_id == 1 and x0 >= -0.02) or (m_id == 2 and x0 <= 0.02):
                        continue
                    xp, yp = x0, y0
                    if jitter_frac > 0.0:
                        jx = rng.uniform(-0.35 * jitter_frac * step_r, 0.35 * jitter_frac * step_r)
                        jy = rng.uniform(-0.35 * jitter_frac * step_r, 0.35 * jitter_frac * step_r)
                        xn, yn = x0 + jx, y0 + jy
                        if (is_inside_circ_guide(xn, yn, r_hole=r_hole + 0.008)
                            and ((m_id == 1 and xn < -0.015) or (m_id == 2 and xn > 0.015))):
                            xp, yp = xn, yn
                    if random_dirs:
                        ang = rng.uniform(0.0, 2.0 * np.pi)
                    else:
                        ang = np.pi / 4.0 if (idx_r + k_th) % 2 == 0 else 3.0 * np.pi / 4.0
                    coords_list.append([xp, yp])
                    vectors_list.append([np.cos(ang), np.sin(ang)])
                    is_pec_list.append(False)
                    mat_ids_list.append(m_id)

    return (
        np.array(coords_list, dtype=float),
        np.array(vectors_list, dtype=float),
        np.array(is_pec_list, dtype=bool),
        np.array(mat_ids_list, dtype=int),
    )


def solve_circ_guide(
    coords, vectors, is_pec, mat_ids,
    Ncx=32, Ncy=16, gp=3, tol_base=5e-4,
    h_nom=0.125, h_ring=None, r_ring_max=0.0, subcell_cyl=True
):
    r_hole = 1.0 / 3.0
    total_nodes = len(coords)

    subsets = {}
    for m in [1, 2]:
        cand = np.where((mat_ids == m) | (mat_ids == 0))[0]
        subsets[m] = {
            "indices": cand,
            "coords": coords[cand],
            "vectors": vectors[cand],
            "tree": KDTree(coords[cand]),
        }

    x_edges = np.linspace(-2.0, 2.0, Ncx + 1)
    y_edges = np.linspace(-1.0, 1.0, Ncy + 1)
    mu_map = {1: 1.0, 2: 3.0}
    eps_map = {
        1: np.array([[1.0, 0.0], [0.0, 2.0]], dtype=complex),
        2: np.array([[3.0, -2j], [2j, 8.0]], dtype=complex),
    }

    xi_1d, w_1d = get_gauss_points_weights_1d(gp)
    rows_Kc, cols_Kc, data_Kc = [], [], []
    rows_M, cols_M, data_M = [], [], []

    for j in range(Ncy):
        y0, y1 = y_edges[j], y_edges[j + 1]
        dy_c = y1 - y0
        yc = 0.5 * (y0 + y1)
        for i in range(Ncx):
            x0, x1 = x_edges[i], x_edges[i + 1]
            dx_c = x1 - x0
            xc = 0.5 * (x0 + x1)

            dmin = min(np.hypot(xc + 1.0, yc), np.hypot(xc - 1.0, yc))
            near_cyl = subcell_cyl and (dmin < r_hole + 0.30)

            if not near_cyl and not is_inside_circ_guide(xc, yc, r_hole=r_hole):
                continue

            target_mat = 1 if xc < 0.0 else 2
            sub = subsets[target_mat]
            mu_r = mu_map[target_mat]
            eps_tensor = eps_map[target_mat]

            n_sub = 2 if near_cyl else 1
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
                            if not is_inside_circ_guide(xg, yg, r_hole=r_hole):
                                continue

                            dg = min(np.hypot(xg + 1.0, yg), np.hypot(xg - 1.0, yg)) - r_hole
                            h_loc = h_ring if (h_ring is not None and dg < r_ring_max + 0.5 * h_nom) else h_nom
                            tol_loc = tol_base * (h_loc / 0.125) ** 4

                            Pg = np.array([xg, yg])
                            wg = wi * wj * sub_det_J

                            sel_local, _, matrix_A, _ = support_nodes_vnmm_2d_6_p1(
                                P=Pg,
                                nodes_coords=sub["coords"],
                                nodes_vectors=sub["vectors"],
                                search_tree=sub["tree"],
                                K=14,
                                Tol_det=tol_loc,
                                adaptive=True,
                            )
                            sel_global = sub["indices"][sel_local]
                            beta = np.linalg.inv(matrix_A)
                            Phi_g = beta[0:2, :]
                            rot_Phi = beta[4, :] - beta[3, :]

                            rot_outer = (1.0 / mu_r) * np.outer(rot_Phi, rot_Phi) * wg
                            vec_dot = (Phi_g.T @ eps_tensor @ Phi_g) * wg

                            for a in range(6):
                                Ia = sel_global[a]
                                for b in range(6):
                                    Ib = sel_global[b]
                                    rows_Kc.append(Ia); cols_Kc.append(Ib); data_Kc.append(rot_outer[a, b])
                                    rows_M.append(Ia); cols_M.append(Ib); data_M.append(vec_dot[a, b])

    Kc = csr_matrix((data_Kc, (rows_Kc, cols_Kc)), shape=(total_nodes, total_nodes), dtype=complex)
    M = csr_matrix((data_M, (rows_M, cols_M)), shape=(total_nodes, total_nodes), dtype=complex)

    int_idx = np.where(~is_pec)[0]
    Kc_red = Kc[int_idx, :][:, int_idx].toarray()
    M_red = M[int_idx, :][:, int_idx].toarray()
    Kc_red = 0.5 * (Kc_red + Kc_red.conj().T)
    M_red = 0.5 * (M_red + M_red.conj().T)

    vals, _ = la.eigh(Kc_red, M_red)
    pv = vals[vals > 1e-4]
    matched_vals, matched_errs = [], []
    for r in REF_LAMBDAS:
        idx = np.argmin(np.abs(pv - r))
        v = float(pv[idx])
        matched_vals.append(v)
        matched_errs.append(abs(v - r) / r * 100.0)

    return np.array(matched_vals), np.array(matched_errs), len(int_idx)


def plot_refinement_results(nodes, errs_A, mean_A, std_A, errs_B, mean_B, std_B, out_paths):
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
    })
    nodes = np.asarray(nodes, dtype=int)
    errs_A = np.asarray(errs_A, dtype=float)
    errs_B = np.asarray(errs_B, dtype=float)
    mean_A = np.asarray(mean_A, dtype=float)
    std_A = np.asarray(std_A, dtype=float)
    mean_B = np.asarray(mean_B, dtype=float)
    std_B = np.asarray(std_B, dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6))

    # --- Panel (a): Overall Mean Relative Error vs. Number of Nodes ---
    ax0 = axes[0]
    dx_dodge = 10
    ax0.errorbar(
        nodes - dx_dodge, mean_A, yerr=std_A,
        fmt="-o", color="#0D47A1", linewidth=2.2, markersize=7,
        capsize=4, capthick=1.5, label=r"(A) Orthogonal $\pm 45^\circ$ (5-mode mean)"
    )
    ax0.errorbar(
        nodes + dx_dodge, mean_B, yerr=std_B,
        fmt="--s", color="#C62828", linewidth=2.2, markersize=7,
        capsize=4, capthick=1.5, label=r"(B) Random $\theta_i \sim \mathcal{U}(0,2\pi)$ (5-mode mean)"
    )
    bbox_kw = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.82)
    for i, (x, ya, yb) in enumerate(zip(nodes, mean_A, mean_B)):
        off_a = (8, -14) if i < 2 else (-36, -14)
        off_b = (8, 8) if i < 2 else (-36, 9)
        ax0.annotate(f"{ya:.2f}%", (x - dx_dodge, ya), textcoords="offset points", xytext=off_a,
                     fontsize=8.8, fontweight="bold", color="#0D47A1", bbox=bbox_kw)
        ax0.annotate(f"{yb:.2f}%", (x + dx_dodge, yb), textcoords="offset points", xytext=off_b,
                     fontsize=8.8, fontweight="bold", color="#C62828", bbox=bbox_kw)

    ax0.set_title("(a) Mean Eigenvalue Error vs. Nodes\n" + r"(Jitter $\eta = 25\%$, Mean $\pm$ Std, 3 Seeds)",
                  fontsize=11, fontweight="bold")
    ax0.set_xlabel("Number of Nodes ($N$)", fontsize=10.5)
    ax0.set_ylabel("Relative Eigenvalue Error (%)", fontsize=10.5)
    ax0.set_xticks(nodes)
    ax0.set_xlim(500, 1290)
    ax0.set_ylim(0.0, 4.8)
    ax0.grid(True, linestyle=":", alpha=0.65)
    ax0.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # --- Panels (b) and (c): Per-Mode Relative Error vs. Number of Nodes ---
    mode_colors = ["#D32F2F", "#1565C0", "#2E7D32", "#6A1B9A", "#EF6C00"]
    mode_markers = ["o", "s", "^", "D", "v"]
    panel_specs = [
        (axes[1], errs_A, mean_A, "(b) Per-Mode Error vs. Nodes\n" + r"Approach (A): Orthogonal $\pm 45^\circ$"),
        (axes[2], errs_B, mean_B, "(c) Per-Mode Error vs. Nodes\n" + r"Approach (B): Random Directors $\mathcal{U}(0,2\pi)$"),
    ]
    for ax, err_mat, mean_vec, title in panel_specs:
        for m_idx in range(5):
            ax.plot(
                nodes, err_mat[:, m_idx],
                marker=mode_markers[m_idx], color=mode_colors[m_idx],
                linewidth=1.8, markersize=6, alpha=0.9,
                label=f"Mode {m_idx + 1} ($\\lambda_{m_idx + 1}={REF_LAMBDAS[m_idx]:.3f}$)"
            )
        ax.plot(
            nodes, mean_vec,
            "k--*", linewidth=2.2, markersize=8,
            label="5-Mode Mean Error"
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Number of Nodes ($N$)", fontsize=10.5)
        ax.set_ylabel("Relative Eigenvalue Error (%)", fontsize=10.5)
        ax.set_xticks(nodes)
        ax.set_xlim(500, 1290)
        ax.set_ylim(0.0, 8.8)
        ax.grid(True, linestyle=":", alpha=0.65)
        ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    plt.tight_layout()
    for p in out_paths:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=250, bbox_inches="tight")
        print(f"Saved figure: {p}")
    plt.close(fig)


def main():
    print("=" * 98)
    print("  BIMATERIAL CIRCULAR-PEC ANISOTROPIC WAVEGUIDE: JITTER & CYLINDER REFINEMENT (s_div=0, gp=3)")
    print("=" * 98)

    levels = [
        ("Base + Sub.",     17, 17, 17, 20, None,          0,  (32, 16), 0.125,  None,  0.0),
        ("Interm. + Rings", 21, 21, 21, 28, [0.07, 0.14],  26, (40, 20), 0.100,  0.07,  0.14),
        ("Med + Rings",     25, 25, 25, 36, [0.055, 0.11], 32, (48, 24), 0.0833, 0.055, 0.11),
    ]
    seeds = [1, 100, 2024]

    results = {}
    nodes_list = []

    for key, tag, rdir in [
        ("A", "Approach (A): Orthogonal +-45 deg interior directors (eta=25%, 3 seeds)", False),
        ("B", "Approach (B): Purely Random interior directors (eta=25%, 3 seeds)", True),
    ]:
        print(f"\n--- {tag} ---")
        errs_lvl, means_lvl, stds_lvl = [], [], []
        for name, nx1, nx2, ny, nc, roff, nang, cells, hn, hr, rmax in levels:
            t0 = time.time()
            all_errs = []
            for s in seeds:
                c, v, p, m = generate_circ_cloud(
                    nx1, nx2, ny, nc, ring_offsets=roff, n_ring_ang=nang,
                    jitter_frac=0.25, seed=s, random_dirs=rdir
                )
                _, errs, act = solve_circ_guide(
                    c, v, p, m, Ncx=cells[0], Ncy=cells[1],
                    gp=3, tol_base=5e-4, h_nom=hn, h_ring=hr, r_ring_max=rmax
                )
                all_errs.append(errs)
            if key == "A":
                nodes_list.append(len(c))
            all_errs = np.array(all_errs)
            m_errs = np.mean(all_errs, axis=0)
            ov_m = float(np.mean(np.mean(all_errs, axis=1)))
            ov_s = float(np.std(np.mean(all_errs, axis=1)))
            errs_lvl.append(m_errs)
            means_lvl.append(ov_m)
            stds_lvl.append(ov_s)
            print(f"{name:<16} | Nodes: {len(c):4d} (Act: {act:4d}) | Cells: {cells[0]}x{cells[1]} | "
                  f"Errs: {np.round(m_errs, 2)} | Mean: {ov_m:.2f}+-{ov_s:.2f}% ({time.time()-t0:.1f}s)")
        results[key] = (errs_lvl, means_lvl, stds_lvl)

    out_fig = ROOT_DIR / "paper" / "VNMM2D-Multimateriais" / "figures" / "VNMM_Circ_Guide_Refinement_Error.png"
    plot_refinement_results(
        nodes_list,
        results["A"][0], results["A"][1], results["A"][2],
        results["B"][0], results["B"][1], results["B"][2],
        [out_fig],
    )


if __name__ == "__main__":
    main()
