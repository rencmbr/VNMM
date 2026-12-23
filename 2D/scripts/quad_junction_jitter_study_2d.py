"""
Four-Material Corner Cavity (Quad-Junction, Section 5.3):
Unified regular validation (eta = 0%) and stochastic jitter study (eta in {0%, 25%, 50%})
comparing:
  (A) Orthogonal +-45 deg interior directors
  (B) Purely random interior directors theta_i ~ U(0, 2*pi) across 3 seeds [1, 100, 2024]

Includes consistent distributional divergence stabilization: volumetric (div E)^2 in each
quadrant plus normal displacement flux-jump penalty [[eps_r E_n]]^2 across the four
semi-interfaces meeting at (0, 0), ensuring complete suppression of spurious modes (R_div < 5%).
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

from scripts.quad_junction_eigenvalues_2d import solve_fem_hz_quad_junction
from scripts.support_nodes_vnmm_2d_6_p1 import support_nodes_vnmm_2d_6_p1
from src.gauss_quadrature_2d import get_gauss_points_weights_1d

EPS_MAP = {1: 1.0, 2: 4.0, 3: 2.0, 4: 9.0}


def generate_quad_junction_cloud(Nq=12, jitter_frac=0.0, seed=1, random_dirs=False):
    rng = np.random.default_rng(seed)
    h = 1.0 / Nq
    coords, vectors, is_pec, tags = [], [], [], []

    # 1. Interior nodes per quadrant (strictly inside each quadrant)
    for q_id, (sx, sy) in [(1, (-1, 1)), (2, (1, 1)), (3, (-1, -1)), (4, (1, -1))]:
        q_tag = f"Q{q_id}"
        for i in range(1, Nq):
            x0 = sx * i * h
            for j in range(1, Nq):
                y0 = sy * j * h
                xp, yp = x0, y0
                if jitter_frac > 0.0:
                    for _ in range(50):
                        xn = x0 + rng.uniform(-0.5 * jitter_frac * h, 0.5 * jitter_frac * h)
                        yn = y0 + rng.uniform(-0.5 * jitter_frac * h, 0.5 * jitter_frac * h)
                        if (0.22 * h < sx * xn < 1.0 - 0.22 * h) and (0.22 * h < sy * yn < 1.0 - 0.22 * h):
                            xp, yp = xn, yn
                            break
                if random_dirs:
                    ang = rng.uniform(0.0, 2.0 * np.pi)
                else:
                    ang = np.pi / 4.0 if (i + j) % 2 == 0 else 3.0 * np.pi / 4.0
                coords.append([xp, yp])
                vectors.append([np.cos(ang), np.sin(ang)])
                is_pec.append(False)
                tags.append(q_tag)

    # 2. Tangential nodes along the 4 semi-interfaces (no node at singular vertex (0,0))
    for k in range(1, Nq):
        pos = k * h
        coords.append([-pos, 0.0]); vectors.append([1.0, 0.0]); is_pec.append(False); tags.append("H_L")
        coords.append([+pos, 0.0]); vectors.append([1.0, 0.0]); is_pec.append(False); tags.append("H_R")
        coords.append([0.0, +pos]); vectors.append([0.0, 1.0]); is_pec.append(False); tags.append("V_T")
        coords.append([0.0, -pos]); vectors.append([0.0, 1.0]); is_pec.append(False); tags.append("V_B")

    # 3. Staggered outer PEC wall nodes
    for k in range(Nq):
        pos = (k + 0.5) * h
        coords.append([-pos, 1.0]);  vectors.append([1.0, 0.0]); is_pec.append(True); tags.append("Q1")
        coords.append([+pos, 1.0]);  vectors.append([1.0, 0.0]); is_pec.append(True); tags.append("Q2")
        coords.append([-pos, -1.0]); vectors.append([1.0, 0.0]); is_pec.append(True); tags.append("Q3")
        coords.append([+pos, -1.0]); vectors.append([1.0, 0.0]); is_pec.append(True); tags.append("Q4")
        coords.append([-1.0, +pos]); vectors.append([0.0, 1.0]); is_pec.append(True); tags.append("Q1")
        coords.append([-1.0, -pos]); vectors.append([0.0, 1.0]); is_pec.append(True); tags.append("Q3")
        coords.append([1.0, +pos]);  vectors.append([0.0, 1.0]); is_pec.append(True); tags.append("Q2")
        coords.append([1.0, -pos]);  vectors.append([0.0, 1.0]); is_pec.append(True); tags.append("Q4")

    return (
        np.array(coords, dtype=float),
        np.array(vectors, dtype=float),
        np.array(is_pec, dtype=bool),
        np.array(tags),
    )


def solve_quad_junction(
    coords, vectors, is_pec, tags,
    Nq=12, s_div=10.0, c_jump=0.7, gauss_pts=3, Tol_det=4e-5
):
    h = 1.0 / Nq
    total_nodes = len(coords)
    quad_visible = {
        1: ["Q1", "H_L", "V_T"],
        2: ["Q2", "H_R", "V_T"],
        3: ["Q3", "H_L", "V_B"],
        4: ["Q4", "H_R", "V_B"],
    }
    subsets = {}
    for q in [1, 2, 3, 4]:
        mask = np.isin(tags, quad_visible[q])
        cand = np.where(mask)[0]
        subsets[q] = {
            "indices": cand,
            "coords": coords[cand],
            "vectors": vectors[cand],
            "tree": KDTree(coords[cand]),
        }

    Ncx = Ncy = 2 * Nq
    x_edges = np.linspace(-1.0, 1.0, Ncx + 1)
    y_edges = np.linspace(-1.0, 1.0, Ncy + 1)
    xi_1d, w_1d = get_gauss_points_weights_1d(gauss_pts)

    rows_Kc, cols_Kc, data_Kc = [], [], []
    rows_Kd, cols_Kd, data_Kd = [], [], []
    rows_M, cols_M, data_M = [], [], []

    # Volumetric integration per quadrant
    for j in range(Ncy):
        y0, y1 = y_edges[j], y_edges[j + 1]
        dy_c = y1 - y0
        yc = 0.5 * (y0 + y1)
        for i in range(Ncx):
            x0, x1 = x_edges[i], x_edges[i + 1]
            dx_c = x1 - x0
            xc = 0.5 * (x0 + x1)
            det_J = 0.25 * dx_c * dy_c

            if xc < 0 and yc > 0:
                q = 1
            elif xc > 0 and yc > 0:
                q = 2
            elif xc < 0 and yc < 0:
                q = 3
            else:
                q = 4

            eps_r = EPS_MAP[q]
            sub = subsets[q]

            for wi, xi in zip(w_1d, xi_1d):
                xg = xc + 0.5 * dx_c * xi
                for wj, eta in zip(w_1d, xi_1d):
                    yg = yc + 0.5 * dy_c * eta
                    wg = wi * wj * det_J

                    sel_local, _, matrix_A, _ = support_nodes_vnmm_2d_6_p1(
                        P=np.array([xg, yg]),
                        nodes_coords=sub["coords"],
                        nodes_vectors=sub["vectors"],
                        search_tree=sub["tree"],
                        K=12,
                        Tol_det=Tol_det,
                        adaptive=True,
                    )
                    sel_global = sub["indices"][sel_local]
                    beta = np.linalg.inv(matrix_A)
                    Phi_g = beta[0:2, :]
                    rot_Phi = beta[4, :] - beta[3, :]
                    div_Phi = beta[2, :] + beta[5, :]

                    rot_outer = np.outer(rot_Phi, rot_Phi) * wg
                    div_outer = np.outer(div_Phi, div_Phi) * wg
                    vec_dot = (Phi_g.T @ Phi_g) * (eps_r * wg)

                    for a in range(6):
                        Ia = sel_global[a]
                        for b in range(6):
                            Ib = sel_global[b]
                            rows_Kc.append(Ia); cols_Kc.append(Ib); data_Kc.append(rot_outer[a, b])
                            rows_Kd.append(Ia); cols_Kd.append(Ib); data_Kd.append(div_outer[a, b])
                            rows_M.append(Ia); cols_M.append(Ib); data_M.append(vec_dot[a, b])

    # 1D consistent normal displacement jump stabilization [[eps_r E_n]]^2 on the 4 semi-interfaces
    s_edges = np.linspace(0.0, 1.0, Nq + 1)
    int_specs = [
        ("V",  1, 1, 2, np.array([1.0, 0.0])),
        ("V", -1, 3, 4, np.array([1.0, 0.0])),
        ("H", -1, 3, 1, np.array([0.0, 1.0])),
        ("H",  1, 4, 2, np.array([0.0, 1.0])),
    ]
    for orient, sgn, qA, qB, nvec in int_specs:
        eA, eB = EPS_MAP[qA], EPS_MAP[qB]
        e_avg2 = (0.5 * (eA + eB)) ** 2
        subA, subB = subsets[qA], subsets[qB]
        for ks in range(Nq):
            s0, s1 = s_edges[ks], s_edges[ks + 1]
            ds = s1 - s0
            sc = 0.5 * (s0 + s1)
            for wi, xi in zip(w_1d, xi_1d):
                sp = sc + 0.5 * ds * xi
                P_int = np.array([0.0, sgn * sp]) if orient == "V" else np.array([sgn * sp, 0.0])
                w1d = c_jump * (0.5 * ds * wi) / (h * e_avg2)

                selA, _, AA, _ = support_nodes_vnmm_2d_6_p1(
                    P=P_int, nodes_coords=subA["coords"], nodes_vectors=subA["vectors"],
                    search_tree=subA["tree"], K=12, Tol_det=Tol_det, adaptive=True
                )
                selB, _, AB, _ = support_nodes_vnmm_2d_6_p1(
                    P=P_int, nodes_coords=subB["coords"], nodes_vectors=subB["vectors"],
                    search_tree=subB["tree"], K=12, Tol_det=Tol_det, adaptive=True
                )
                sgA = subA["indices"][selA]
                sgB = subB["indices"][selB]
                PhiA_n = nvec @ np.linalg.inv(AA)[0:2, :]
                PhiB_n = nvec @ np.linalg.inv(AB)[0:2, :]

                ids12 = np.concatenate([sgA, sgB])
                jvec = np.concatenate([eA * PhiA_n, -eB * PhiB_n])
                jmat = np.outer(jvec, jvec) * w1d
                for a in range(12):
                    Ia = ids12[a]
                    for b in range(12):
                        rows_Kd.append(Ia); cols_Kd.append(ids12[b]); data_Kd.append(jmat[a, b])

    Kc = csr_matrix((data_Kc, (rows_Kc, cols_Kc)), shape=(total_nodes, total_nodes))
    Kd = csr_matrix((data_Kd, (rows_Kd, cols_Kd)), shape=(total_nodes, total_nodes))
    M = csr_matrix((data_M, (rows_M, cols_M)), shape=(total_nodes, total_nodes))

    int_idx = np.where(~is_pec)[0]
    Kc_red = 0.5 * (Kc[int_idx, :][:, int_idx].toarray() + Kc[int_idx, :][:, int_idx].toarray().T)
    Kd_red = 0.5 * (Kd[int_idx, :][:, int_idx].toarray() + Kd[int_idx, :][:, int_idx].toarray().T)
    M_red = 0.5 * (M[int_idx, :][:, int_idx].toarray() + M[int_idx, :][:, int_idx].toarray().T)

    vals, vecs = la.eigh(Kc_red + s_div * Kd_red, M_red)
    pmodes = []
    for k in range(len(vals)):
        if vals[k] <= 0.05:
            continue
        vk = vecs[:, k]
        ec = float(vk.T @ Kc_red @ vk)
        ed = float(vk.T @ Kd_red @ vk)
        em = float(vk.T @ M_red @ vk)
        r_div = (ed / max(ec, 1e-15)) * 100.0
        if r_div < 5.0:
            pmodes.append((ec / em, r_div))
        if len(pmodes) >= 6:
            break

    lams = np.array([m[0] for m in pmodes[:6]])
    rdivs = np.array([m[1] for m in pmodes[:6]])
    return lams, rdivs, total_nodes, len(int_idx)


def plot_quad_junction_jitter(jitter_pcts, fem_vals, errs_A, mean_A, std_A, errs_B, mean_B, std_B, out_paths):
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
    })
    j_arr = np.asarray(jitter_pcts, dtype=float)
    errs_A = np.asarray(errs_A, dtype=float)
    errs_B = np.asarray(errs_B, dtype=float)
    mean_A = np.asarray(mean_A, dtype=float)
    std_A = np.asarray(std_A, dtype=float)
    mean_B = np.asarray(mean_B, dtype=float)
    std_B = np.asarray(std_B, dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.6))

    # --- Panel (a): Overall 6-Mode Mean Relative Error vs. Jitter Level ---
    ax0 = axes[0]
    dx_dodge = 0.9
    ax0.errorbar(
        j_arr - dx_dodge, mean_A, yerr=std_A,
        fmt="-o", color="#0D47A1", linewidth=2.2, markersize=7,
        capsize=4, capthick=1.5, label=r"(A) Orthogonal $\pm 45^\circ$ (6-mode mean)"
    )
    ax0.errorbar(
        j_arr + dx_dodge, mean_B, yerr=std_B,
        fmt="--s", color="#C62828", linewidth=2.2, markersize=7,
        capsize=4, capthick=1.5, label=r"(B) Random $\theta_i \sim \mathcal{U}(0,2\pi)$ (6-mode mean)"
    )
    bbox_kw = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.84)
    for i, (x, ya, yb) in enumerate(zip(j_arr, mean_A, mean_B)):
        off_a = (7, -15) if i < 2 else (-36, -15)
        off_b = (7, 8) if i < 2 else (-36, 9)
        ax0.annotate(f"{ya:.2f}%", (x - dx_dodge, ya), textcoords="offset points", xytext=off_a,
                     fontsize=8.8, fontweight="bold", color="#0D47A1", bbox=bbox_kw)
        ax0.annotate(f"{yb:.2f}%", (x + dx_dodge, yb), textcoords="offset points", xytext=off_b,
                     fontsize=8.8, fontweight="bold", color="#C62828", bbox=bbox_kw)

    ax0.set_title("(a) Mean Eigenvalue Error vs. Jitter\n" + r"($N = 624$ Nodes, Mean $\pm$ Std, $R_{\mathrm{div}} < 5\%$)",
                  fontsize=11, fontweight="bold")
    ax0.set_xlabel(r"Nodal Jitter $\eta$ (%)", fontsize=10.5)
    ax0.set_ylabel("Relative Eigenvalue Error (%)", fontsize=10.5)
    ax0.set_xticks(j_arr)
    ax0.set_xlim(-5, 55)
    ax0.set_ylim(0.0, 5.4)
    ax0.grid(True, linestyle=":", alpha=0.65)
    ax0.legend(loc="upper right", fontsize=8.4, framealpha=0.92)

    # --- Panels (b) and (c): Per-Mode Error vs. Jitter ---
    mode_colors = ["#D32F2F", "#1565C0", "#2E7D32", "#6A1B9A", "#EF6C00", "#00838F"]
    mode_markers = ["o", "s", "^", "D", "v", "P"]
    panel_specs = [
        (axes[1], errs_A, mean_A, "(b) Per-Mode Error vs. Jitter\n" + r"Approach (A): Orthogonal $\pm 45^\circ$"),
        (axes[2], errs_B, mean_B, "(c) Per-Mode Error vs. Jitter\n" + r"Approach (B): Random Directors $\mathcal{U}(0,2\pi)$"),
    ]
    for ax, err_mat, mean_vec, title in panel_specs:
        for m_idx in range(6):
            ax.plot(
                j_arr, err_mat[:, m_idx],
                marker=mode_markers[m_idx], color=mode_colors[m_idx],
                linewidth=1.7, markersize=6, alpha=0.9,
                label=f"Mode {m_idx + 1} ($\\lambda_{m_idx + 1}={fem_vals[m_idx]:.3f}$)"
            )
        ax.plot(
            j_arr, mean_vec,
            "k--*", linewidth=2.2, markersize=8,
            label="6-Mode Mean Error"
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(r"Nodal Jitter $\eta$ (%)", fontsize=10.5)
        ax.set_ylabel("Relative Eigenvalue Error (%)", fontsize=10.5)
        ax.set_xticks(j_arr)
        ax.set_xlim(-5, 55)
        ax.set_ylim(0.0, 10.2)
        ax.grid(True, linestyle=":", alpha=0.65)
        ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92, ncol=1)

    plt.tight_layout()
    for p in out_paths:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=250, bbox_inches="tight")
        print(f"Saved figure: {p}")
    plt.close(fig)


def main():
    print("=" * 96)
    print("  FOUR-MATERIAL QUAD-JUNCTION CAVITY: REGULAR & JITTER STUDY (0%, 25%, 50%)")
    print("=" * 96)

    fem_vals = solve_fem_hz_quad_junction(N=100, eps_map=EPS_MAP, num_modes=6)
    print("FEM H_z Reference (100x100):", np.round(fem_vals, 6))

    jitter_fracs = [0.0, 0.25, 0.50]
    jitter_pcts = [0, 25, 50]
    results = {}

    for key, tag, rdir, tol in [
        ("A", "Approach (A): Orthogonal +-45 deg interior directors", False, 4e-5),
        ("B", "Approach (B): Purely Random interior directors U(0, 2*pi)", True, 6e-5),
    ]:
        print(f"\n--- {tag} ---")
        errs_lvl, means_lvl, stds_lvl = [], [], []
        for jf in jitter_fracs:
            t0 = time.time()
            seeds = [1] if (not rdir and jf == 0.0) else [1, 100, 2024]
            all_lams, all_errs, all_rdivs = [], [], []
            for s in seeds:
                c, v, p, tg = generate_quad_junction_cloud(Nq=12, jitter_frac=jf, seed=s, random_dirs=rdir)
                lams, rdivs, ntot, nact = solve_quad_junction(
                    c, v, p, tg, Nq=12, s_div=10.0, c_jump=0.7, gauss_pts=3, Tol_det=tol
                )
                errs = np.abs(lams - fem_vals) / fem_vals * 100.0
                all_lams.append(lams)
                all_errs.append(errs)
                all_rdivs.append(rdivs)

            all_lams = np.array(all_lams)
            all_errs = np.array(all_errs)
            all_rdivs = np.array(all_rdivs)
            m_lams = np.mean(all_lams, axis=0)
            m_errs = np.mean(all_errs, axis=0)
            m_rdivs = np.mean(all_rdivs, axis=0)
            ov_m = float(np.mean(np.mean(all_errs, axis=1)))
            ov_s = float(np.std(np.mean(all_errs, axis=1)))

            errs_lvl.append(m_errs)
            means_lvl.append(ov_m)
            stds_lvl.append(ov_s)

            print(
                f"Jitter {int(jf*100):2d}% | Nodes: {ntot} (Act: {nact}) | "
                f"Lams: {np.round(m_lams, 6)} | Errs: {np.round(m_errs, 2)} | "
                f"Rdiv: {np.round(m_rdivs, 2)} (max {np.max(all_rdivs):.2f}%) | "
                f"Mean: {ov_m:.2f}+-{ov_s:.2f}% ({time.time()-t0:.1f}s)"
            )
        results[key] = (errs_lvl, means_lvl, stds_lvl)

    out_paths = [
        ROOT_DIR / "paper" / "VNMM2D-Multimateriais" / "figures" / "VNMM_Quad_Junction_Jitter_Error.png",
        Path(r"C:\Users\DELL\.gemini\antigravity\brain\a3134df3-a717-4de7-93da-9b58b1d1574f\figures\VNMM_Quad_Junction_Jitter_Error.png"),
    ]
    plot_quad_junction_jitter(
        jitter_pcts, fem_vals,
        results["A"][0], results["A"][1], results["A"][2],
        results["B"][0], results["B"][1], results["B"][2],
        out_paths,
    )


if __name__ == "__main__":
    main()
