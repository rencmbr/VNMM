"""
Unified Spectral Validation for the Bimaterial Dielectric-Loaded Cavity (2D VNMM).

Runs all three cavity studies using a SINGLE consistent discretization:
  - Domain: [0, pi] x [0, pi] m, interface at x = pi/2
  - Nodes: 441 total (Nx1=11, Nx2=11, Ny=21 -> 361 active, 80 staggered PEC)
  - Interior directors: random unit vectors theta_i ~ U(0, 2*pi)
  - Integration: 16x16 background grid, 2x2 Gauss quadrature, s_div = 6.0

Studies:
  1. Regular Cavity Validation (eta = 0%, eps_r2 = 4.0): 8 modes vs transcendental roots.
  2. Stochastic Nodal Perturbation / Jitter (eta in {0%, 10%, 25%, 40%, 50%}, N_seeds = 3).
  3. Dielectric Contrast Sweep (eps_r2 in {2.25, 4.0, 9.8, 16.0}, eta = 0%).
"""

import sys
from pathlib import Path
import numpy as np
import scipy.linalg as la
from scipy.sparse import csr_matrix
from scipy.spatial import KDTree
import matplotlib.pyplot as plt
import matplotlib.patches as patches

DIR_EXP = Path(__file__).resolve().parent
DIR_2D = DIR_EXP.parent
ROOT_DIR = DIR_2D.parent

for p in [str(DIR_2D), str(ROOT_DIR), str(DIR_EXP)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.support_nodes_vnmm_2d_6_p1 import support_nodes_vnmm_2d_6_p1
from scripts.dielectric_cavity_eigenvalues_2d import (
    compute_analytical_dielectric_cavity_modes,
    plot_dielectric_resonant_modes,
)
from src.gauss_quadrature_2d import get_gauss_points_weights_1d


def generate_unified_cavity_cloud(
    Lx=np.pi, Ly=np.pi, x_int=np.pi / 2.0,
    Nx1=11, Nx2=11, Ny=21,
    jitter_frac=0.0, seed=42, random_dirs=True
):
    """
    Staggered bimaterial cavity cloud (625 nodes for 13/13/25):
    - Interior nodes: random unit director vectors theta_i ~ U(0, 2*pi) when random_dirs=True,
      or deterministic +-45 deg checkerboard when random_dirs=False,
      with optional uniform jitter in [-jitter_frac*dx, +jitter_frac*dx].
    - Interface nodes (x = x_int, mat_id = 0): purely tangential (0, 1).
    - PEC boundary nodes (is_pec = True): staggered, purely tangential.
    """
    rng = np.random.default_rng(seed)
    dx1 = x_int / (Nx1 - 1)
    dx2 = (Lx - x_int) / (Nx2 - 1)
    dy = Ly / (Ny - 1)

    coords, vectors, is_pec, mat_ids = [], [], [], []

    # 1. Interior Region 1
    for j in range(1, Ny - 1):
        y = j * dy
        for i in range(1, Nx1 - 1):
            x = i * dx1
            jx = rng.uniform(-jitter_frac * dx1, jitter_frac * dx1) if jitter_frac > 0 else 0.0
            jy = rng.uniform(-jitter_frac * dy, jitter_frac * dy) if jitter_frac > 0 else 0.0
            coords.append([np.clip(x + jx, 0.05 * dx1, x_int - 0.05 * dx1),
                           np.clip(y + jy, 0.05 * dy, Ly - 0.05 * dy)])
            if random_dirs:
                th = rng.uniform(0.0, 2.0 * np.pi)
            else:
                th = np.pi / 4.0 if (i + j) % 2 == 0 else 3.0 * np.pi / 4.0
            vectors.append([np.cos(th), np.sin(th)])
            is_pec.append(False)
            mat_ids.append(1)

    # 2. Interior Region 2
    for j in range(1, Ny - 1):
        y = j * dy
        for i in range(1, Nx2 - 1):
            x = x_int + i * dx2
            jx = rng.uniform(-jitter_frac * dx2, jitter_frac * dx2) if jitter_frac > 0 else 0.0
            jy = rng.uniform(-jitter_frac * dy, jitter_frac * dy) if jitter_frac > 0 else 0.0
            coords.append([np.clip(x + jx, x_int + 0.05 * dx2, Lx - 0.05 * dx2),
                           np.clip(y + jy, 0.05 * dy, Ly - 0.05 * dy)])
            if random_dirs:
                th = rng.uniform(0.0, 2.0 * np.pi)
            else:
                th = np.pi / 4.0 if (i + j) % 2 == 0 else 3.0 * np.pi / 4.0
            vectors.append([np.cos(th), np.sin(th)])
            is_pec.append(False)
            mat_ids.append(2)

    # 3. Interface Gamma_int (x = x_int)
    for j in range(1, Ny - 1):
        coords.append([x_int, j * dy])
        vectors.append([0.0, 1.0])
        is_pec.append(False)
        mat_ids.append(0)

    # 4. Staggered PEC walls
    for i in range(Nx1 - 1):
        coords.append([(i + 0.5) * dx1, 0.0])
        vectors.append([1.0, 0.0]); is_pec.append(True); mat_ids.append(1)
        coords.append([(i + 0.5) * dx1, Ly])
        vectors.append([1.0, 0.0]); is_pec.append(True); mat_ids.append(1)

    for i in range(Nx2 - 1):
        coords.append([x_int + (i + 0.5) * dx2, 0.0])
        vectors.append([1.0, 0.0]); is_pec.append(True); mat_ids.append(2)
        coords.append([x_int + (i + 0.5) * dx2, Ly])
        vectors.append([1.0, 0.0]); is_pec.append(True); mat_ids.append(2)

    for j in range(Ny - 1):
        coords.append([0.0, (j + 0.5) * dy])
        vectors.append([0.0, 1.0]); is_pec.append(True); mat_ids.append(1)
        coords.append([Lx, (j + 0.5) * dy])
        vectors.append([0.0, 1.0]); is_pec.append(True); mat_ids.append(2)

    return (
        np.array(coords, dtype=float),
        np.array(vectors, dtype=float),
        np.array(is_pec, dtype=bool),
        np.array(mat_ids, dtype=int),
    )


def solve_unified_cavity(
    coords, vectors, is_pec, mat_ids,
    Lx=np.pi, Ly=np.pi, x_int=np.pi / 2.0,
    eps1=1.0, eps2=4.0, Ncx=20, Ncy=20, points_per_dir=2, s_div=6.0, Tol_det=5e-4
):
    total_nodes = len(coords)
    subsets = {}
    for m in [1, 2]:
        idx = np.where((mat_ids == m) | (mat_ids == 0))[0]
        subsets[m] = {
            "indices": idx,
            "coords": coords[idx],
            "vectors": vectors[idx],
            "tree": KDTree(coords[idx]),
        }

    xi_1d, w_1d = get_gauss_points_weights_1d(points_per_dir)
    x_edges = np.linspace(0.0, Lx, Ncx + 1)
    y_edges = np.linspace(0.0, Ly, Ncy + 1)

    rows_Kc, cols_Kc, data_Kc = [], [], []
    rows_Kd, cols_Kd, data_Kd = [], [], []
    rows_M, cols_M, data_M = [], [], []

    for j in range(Ncy):
        y0, y1 = y_edges[j], y_edges[j + 1]
        dy_c = y1 - y0
        yc = 0.5 * (y0 + y1)
        for i in range(Ncx):
            x0, x1 = x_edges[i], x_edges[i + 1]
            dx_c = x1 - x0
            xc = 0.5 * (x0 + x1)
            det_J = 0.25 * dx_c * dy_c

            target_mat = 1 if xc < x_int else 2
            eps_r = eps1 if target_mat == 1 else eps2
            sub = subsets[target_mat]

            for wi, xi in zip(w_1d, xi_1d):
                xg = xc + 0.5 * dx_c * xi
                for wj, eta in zip(w_1d, xi_1d):
                    yg = yc + 0.5 * dy_c * eta
                    Pg = np.array([xg, yg])
                    wg = wi * wj * det_J

                    sel_local, _, matrix_A, _ = support_nodes_vnmm_2d_6_p1(
                        P=Pg,
                        nodes_coords=sub["coords"],
                        nodes_vectors=sub["vectors"],
                        search_tree=sub["tree"],
                        K=12, Tol_det=Tol_det, adaptive=True,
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

    Kc = csr_matrix((data_Kc, (rows_Kc, cols_Kc)), shape=(total_nodes, total_nodes))
    Kd = csr_matrix((data_Kd, (rows_Kd, cols_Kd)), shape=(total_nodes, total_nodes))
    M = csr_matrix((data_M, (rows_M, cols_M)), shape=(total_nodes, total_nodes))

    active_idx = np.where(~is_pec)[0]
    Kc_red = Kc[active_idx, :][:, active_idx].toarray()
    Kd_red = Kd[active_idx, :][:, active_idx].toarray()
    M_red = M[active_idx, :][:, active_idx].toarray()

    K_total = Kc_red + s_div * Kd_red
    evals, evecs = la.eigh(K_total, M_red)

    physical_modes = []
    for k in range(len(evals)):
        lam = evals[k]
        if lam < 1e-4:
            continue
        v = evecs[:, k]
        e_full = np.zeros(total_nodes)
        e_full[active_idx] = v

        e_curl = float(v.T @ Kc_red @ v)
        e_div = float(v.T @ Kd_red @ v)
        r_div = e_div / max(e_curl + e_div, 1e-15) * 100.0

        if r_div < 10.0:
            physical_modes.append({
                "lambda": lam,
                "kc": np.sqrt(lam),
                "r_div": r_div,
                "e_full": e_full,
                "eigenvector": e_full,
            })

    return {
        "physical_modes": physical_modes,
        "coords": coords,
        "vectors": vectors,
        "is_pec": is_pec,
        "mat_ids": mat_ids,
        "node_coords": coords,
        "node_vectors": vectors,
        "node_mat_ids": mat_ids,
        "subsets": subsets,
        "total_nodes": total_nodes,
        "active_nodes": len(active_idx),
        "pec_nodes": int(np.sum(is_pec)),
    }


def plot_jitter_figure(results_by_jitter, out_path):
    plt.rcParams.update({"font.family": "serif", "font.size": 10})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=220)

    # (a) 25% Jitter Geometry
    ax1 = axes[0]
    Lx, Ly, x_int = np.pi, np.pi, np.pi / 2.0
    coords, _, is_pec, mat_ids = generate_unified_cavity_cloud(
        Lx=Lx, Ly=Ly, x_int=x_int, Nx1=13, Nx2=13, Ny=25, jitter_frac=0.25, seed=1
    )
    ax1.axvspan(0, x_int, color="#E3F2FD", alpha=0.35)
    ax1.axvspan(x_int, Lx, color="#FFF3E0", alpha=0.35)
    ax1.axvline(x_int, color="#D32F2F", linestyle="--", linewidth=1.8, label=r"Interface $\Gamma_{\mathrm{int}}$")
    m1 = (~is_pec) & (mat_ids == 1)
    m2 = (~is_pec) & (mat_ids == 2)
    mi = mat_ids == 0
    ax1.scatter(coords[m1, 0], coords[m1, 1], c="#1565C0", s=18, alpha=0.85, label=r"Mat 1 ($\varepsilon_{r1}=1$)")
    ax1.scatter(coords[m2, 0], coords[m2, 1], c="#E65100", s=18, alpha=0.85, label=r"Mat 2 ($\varepsilon_{r2}=4$)")
    ax1.scatter(coords[mi, 0], coords[mi, 1], c="#2E7D32", marker="D", s=24, zorder=4, label="Interface Nodes")
    ax1.scatter(coords[is_pec, 0], coords[is_pec, 1], c="black", marker="s", s=14, label="PEC Boundary")
    ax1.set_title("(a) Deformed Cloud (Jitter $\\eta = 25\\%$)\nRandom Interior Directors", fontweight="bold")
    ax1.set_xlabel("X (m)"); ax1.set_ylabel("Y (m)")
    ax1.set_xlim(-0.1, Lx + 0.1); ax1.set_ylim(-0.1, Ly + 0.1); ax1.set_aspect("equal")
    ax1.legend(loc="lower left", fontsize=7.5, framealpha=0.92, ncol=2)

    # (b) Relative kc error vs Jitter
    ax2 = axes[1]
    j_pcts = [r["jitter_pct"] for r in results_by_jitter]
    m1_mean = [r["mode1_err_mean"] for r in results_by_jitter]
    m1_std = [r["mode1_err_std"] for r in results_by_jitter]
    m6_mean = [r["mean6_err_mean"] for r in results_by_jitter]
    m6_std = [r["mean6_err_std"] for r in results_by_jitter]

    ax2.errorbar(j_pcts, m1_mean, yerr=m1_std, fmt="-o", color="#1565C0", linewidth=2, markersize=6, capsize=4, label="Mode 1 Error (%)")
    ax2.errorbar(j_pcts, m6_mean, yerr=m6_std, fmt="-s", color="#2E7D32", linewidth=2, markersize=6, capsize=4, label="Mean Error (6 Modes)")
    ax2.axhline(2.0, color="gray", linestyle=":", linewidth=1.2)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.set_title("(b) Spectral Accuracy vs. Jitter Level\nMean $\\pm$ Std across 10 Seeds", fontweight="bold")
    ax2.set_xlabel("Nodal Jitter $\\eta$ (%)"); ax2.set_ylabel("Relative Error in $k_c$ (%)")
    y2_top = max(max(np.array(m1_mean) + np.array(m1_std)), max(np.array(m6_mean) + np.array(m6_std))) + 1.2
    ax2.set_xticks(j_pcts); ax2.set_ylim(0, y2_top)
    ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # (c) Spurious mode suppression R_div vs Jitter
    ax3 = axes[2]
    r_div_mean = [r["r_div_mean"] for r in results_by_jitter]
    r_div_max = [r["r_div_max"] for r in results_by_jitter]
    ax3.plot(j_pcts, r_div_mean, "-^", color="#D84315", linewidth=2.2, markersize=7, label=r"Mean $\bar{R}_{\mathrm{div}}$ (%)")
    ax3.plot(j_pcts, r_div_max, "o--", color="#6A1B9A", linewidth=1.8, markersize=6, label=r"Max $R_{\mathrm{div},\max}$ (%)")
    ax3.axhline(10.0, color="#C62828", linestyle="--", linewidth=1.3, label="Filter Threshold (10%)")
    ax3.grid(True, linestyle=":", alpha=0.5)
    ax3.set_title("(c) Divergence Purity under Jitter\nMean & Max $R_{\\mathrm{div}}$ ($< 10\\%$ Filter)", fontweight="bold")
    ax3.set_xlabel("Nodal Jitter $\\eta$ (%)"); ax3.set_ylabel(r"Divergence Energy Ratio $R_{\mathrm{div}}$ (%)")
    ax3.set_xticks(j_pcts); ax3.set_ylim(0, 11.8)
    ax3.legend(loc="center right", fontsize=8.2, framealpha=0.92)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_contrast_figure(contrast_results, out_path):
    plt.rcParams.update({"font.family": "serif", "font.size": 10})
    fig, ax1 = plt.subplots(figsize=(7.6, 5.0), dpi=220)

    eps_vals = [r["eps2"] for r in contrast_results]
    kc_ref = [r["kc_ref1"] for r in contrast_results]
    kc_num0 = [r["kc_num1"] for r in contrast_results]
    err0 = [r["err1"] for r in contrast_results]
    has_25 = all("kc_num1_25" in r for r in contrast_results)

    x_pos = np.arange(len(eps_vals))
    ax1.plot(x_pos, kc_ref, "k-d", linewidth=2.2, markersize=7, zorder=5, label=r"Analytical $k_c$ ($\mathrm{TE}_{01}$)")
    ax1.plot(x_pos, kc_num0, "b--s", linewidth=2.0, markersize=6, zorder=4, label=r"2D VNMM ($\eta = 0\%$)")
    if has_25:
        kc_num25 = [r["kc_num1_25"] for r in contrast_results]
        err25 = [r["err1_25"] for r in contrast_results]
        ax1.plot(x_pos, kc_num25, "g-.^", linewidth=2.0, markersize=6.5, zorder=4, label=r"2D VNMM ($\eta = 25\%$, 10-seed mean)")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"$\\varepsilon_{{r2}} = {e:.2f}$" for e in eps_vals])
    ax1.set_xlabel(r"Dielectric Permittivity $\varepsilon_{r2}$ ($\varepsilon_{r1} = 1.0$)")
    ax1.set_ylabel(r"Fundamental Cutoff Wavenumber $k_c$ (rad/m)", color="black")
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax2 = ax1.twinx()
    if has_25:
        w = 0.22
        ax2.bar(x_pos - w / 2, err0, width=w, color="#1565C0", alpha=0.25, label=r"Rel. Error ($\eta = 0\%$)")
        ax2.bar(x_pos + w / 2, err25, width=w, color="#2E7D32", alpha=0.30, label=r"Rel. Error ($\eta = 25\%$)")
        ax2.set_ylim(0, max(4.2, max(err0) + 1.0))
    else:
        ax2.bar(x_pos, err0, width=0.32, color="#D32F2F", alpha=0.28, label="Mode 1 Rel. Error (%)")
        ax2.set_ylim(0, max(3.5, max(err0) + 1.0))
    ax2.set_ylabel("Mode 1 Relative Error (%)", color="#333333")
    ax2.tick_params(axis="y", labelcolor="#333333")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.0, framealpha=0.92)
    ax1.set_title("Dielectric Contrast Sensitivity ($\\varepsilon_{r2}/\\varepsilon_{r1}$ up to $16:1$)\nAnalytical vs. 2D VNMM ($\\eta = 0\\%$ and $\\eta = 25\\%$)", fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    Lx, Ly, x_int = np.pi, np.pi, np.pi / 2.0
    eps1, eps2 = 1.0, 4.0
    fig_dir = ROOT_DIR / "paper" / "VNMM2D-Multimateriais" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ==========================================================================
    # STUDY 1: REGULAR DIELECTRIC CAVITY VALIDATION (8 MODES)
    # ==========================================================================
    print("=" * 88)
    print("  STUDY 1: REGULAR DIELECTRIC CAVITY (RANDOM INTERIOR DIRECTORS, 625 NODES)")
    print("=" * 88)
    ref8 = compute_analytical_dielectric_cavity_modes(Lx=Lx, Ly=Ly, d=x_int, eps1=eps1, eps2=eps2, max_modes=8)
    coords0, vecs0, pec0, mats0 = generate_unified_cavity_cloud(
        Lx=Lx, Ly=Ly, x_int=x_int, Nx1=13, Nx2=13, Ny=25, jitter_frac=0.0, seed=1
    )
    res_reg = solve_unified_cavity(coords0, vecs0, pec0, mats0, Lx=Lx, Ly=Ly, x_int=x_int, eps1=eps1, eps2=eps2)
    phys_reg = res_reg["physical_modes"]

    print(f"Nodes: {res_reg['total_nodes']} (Active: {res_reg['active_nodes']}, PEC: {res_reg['pec_nodes']})")
    print(f"{'Mode':<5} | {'Type':<9} | {'lam_ex':<10} | {'lam_VNMM':<10} | {'kc_ex':<9} | {'kc_VNMM':<9} | {'Err(%)':<7} | {'R_div(%)':<8}")
    print("-" * 82)
    errs8 = []
    for i in range(8):
        r, n = ref8[i], phys_reg[i]
        ek = abs(n["kc"] - r["k0"]) / r["k0"] * 100.0
        errs8.append(ek)
        print(f"{i+1:<5} | {r['desc']:<9} | {r['lambda']:<10.6f} | {n['lambda']:<10.6f} | {r['k0']:<9.6f} | {n['kc']:<9.6f} | {ek:<7.2f} | {n['r_div']:<8.3f}")
    print(f"Mean Error (8 modes): {np.mean(errs8):.2f}% | Max Error: {np.max(errs8):.2f}%")

    plot_dielectric_resonant_modes(
        results=res_reg, analytical_modes=ref8, Lx=Lx, Ly=Ly, x_int=x_int,
        output_path=str(fig_dir / "VNMM_Dielectric_Cavity_Modes.png"), show=False
    )

    # ==========================================================================
    # STUDY 2: JITTER SENSITIVITY (0% - 50%, 10 SEEDS, SAME 625-NODE CAVITY)
    # ==========================================================================
    print("\n" + "=" * 88)
    print("  STUDY 2: JITTER SENSITIVITY (0% TO 50%, 10 SEEDS, SAME DISCRETIZATION)")
    print("=" * 88)
    ref6 = ref8[:6]
    ref_kc6 = np.array([m["k0"] for m in ref6])
    jitter_levels = [0.0, 0.10, 0.25, 0.40, 0.50]
    SEEDS_10 = [1, 10, 42, 100, 202, 505, 777, 1024, 2024, 4096]
    results_by_jitter = []

    for j_frac in jitter_levels:
        kc_runs, err_runs, rdiv_runs = [], [], []
        for s in SEEDS_10:
            c, v, p, m = generate_unified_cavity_cloud(
                Lx=Lx, Ly=Ly, x_int=x_int, Nx1=13, Nx2=13, Ny=25,
                jitter_frac=j_frac, seed=s, random_dirs=True
            )
            res = solve_unified_cavity(c, v, p, m, Lx=Lx, Ly=Ly, x_int=x_int, eps1=eps1, eps2=eps2)
            pm = res["physical_modes"][:6]
            if len(pm) < 6:
                raise RuntimeError(f"Only {len(pm)} physical modes at jitter={j_frac}, seed={s}")
            kcs = np.array([x["kc"] for x in pm])
            errs = np.abs(kcs - ref_kc6) / ref_kc6 * 100.0
            rdivs = np.array([x["r_div"] for x in pm])
            kc_runs.append(kcs); err_runs.append(errs); rdiv_runs.append(rdivs)

        kc_runs = np.array(kc_runs); err_runs = np.array(err_runs); rdiv_runs = np.array(rdiv_runs)
        entry = {
            "jitter_pct": int(round(j_frac * 100)),
            "kc_mean": np.mean(kc_runs, axis=0),
            "kc_std": np.std(kc_runs, axis=0),
            "err_mean": np.mean(err_runs, axis=0),
            "err_std": np.std(err_runs, axis=0),
            "mode1_err_mean": float(np.mean(err_runs[:, 0])),
            "mode1_err_std": float(np.std(err_runs[:, 0])),
            "mean6_err_mean": float(np.mean(np.mean(err_runs, axis=1))),
            "mean6_err_std": float(np.std(np.mean(err_runs, axis=1))),
            "r_div_mean": float(np.mean(np.mean(rdiv_runs, axis=1))),
            "r_div_std": float(np.std(np.mean(rdiv_runs, axis=1))),
            "r_div_max": float(np.max(rdiv_runs)),
        }
        results_by_jitter.append(entry)
        print(f"Jitter {entry['jitter_pct']:2d}% | Mode 1: {entry['kc_mean'][0]:.4f}±{entry['kc_std'][0]:.4f} "
              f"({entry['mode1_err_mean']:.2f}±{entry['mode1_err_std']:.2f}%) | "
              f"Mean 6: {entry['mean6_err_mean']:.2f}±{entry['mean6_err_std']:.2f}% | "
              f"R_div mean={entry['r_div_mean']:.2f}% | R_div max={entry['r_div_max']:.2f}%")

    print("\nMode-by-mode Jitter Table (kc and % error, 10 seeds):")
    for m_idx in range(6):
        row = f"Mode {m_idx+1} (ref {ref_kc6[m_idx]:.4f}): " + " | ".join(
            f"{r['jitter_pct']}%: {r['kc_mean'][m_idx]:.4f} ({r['err_mean'][m_idx]:.2f}%)"
            for r in results_by_jitter
        )
        print("  " + row)

    plot_jitter_figure(results_by_jitter, fig_dir / "VNMM_Jitter_Detailed_Study.png")

    # ==========================================================================
    # STUDY 3: DIELECTRIC CONTRAST SWEEP (eps_r2 in {2.25, 4.0, 9.8, 16.0})
    # ==========================================================================
    print("\n" + "=" * 88)
    print("  STUDY 3: DIELECTRIC CONTRAST SWEEP (eta=0% seed=1 & eta=25% 10-seed mean)")
    print("=" * 88)
    contrast_results = []
    for er2 in [2.25, 4.0, 9.8, 16.0]:
        ref_c = compute_analytical_dielectric_cavity_modes(Lx=Lx, Ly=Ly, d=x_int, eps1=1.0, eps2=er2, max_modes=4)
        res_c = solve_unified_cavity(coords0, vecs0, pec0, mats0, Lx=Lx, Ly=Ly, x_int=x_int, eps1=1.0, eps2=er2)
        pm_c = res_c["physical_modes"][:4]
        errs_c = [abs(pm_c[i]["kc"] - ref_c[i]["k0"]) / ref_c[i]["k0"] * 100.0 for i in range(4)]
        rdivs_c = [pm_c[i]["r_div"] for i in range(4)]

        kc1_25, err1_25, rdiv1_25 = [], [], []
        for s in SEEDS_10:
            cs, vs, ps, ms = generate_unified_cavity_cloud(
                Lx=Lx, Ly=Ly, x_int=x_int, Nx1=13, Nx2=13, Ny=25,
                jitter_frac=0.25, seed=s, random_dirs=True
            )
            res_25 = solve_unified_cavity(cs, vs, ps, ms, Lx=Lx, Ly=Ly, x_int=x_int, eps1=1.0, eps2=er2)
            pm_25 = res_25["physical_modes"][:4]
            kc1_25.append(pm_25[0]["kc"])
            err1_25.append(abs(pm_25[0]["kc"] - ref_c[0]["k0"]) / ref_c[0]["k0"] * 100.0)
            rdiv1_25.append(pm_25[0]["r_div"])

        contrast_results.append({
            "eps2": er2,
            "kc_ref1": ref_c[0]["k0"],
            "kc_num1": pm_c[0]["kc"],
            "err1": errs_c[0],
            "mean4_err": float(np.mean(errs_c)),
            "r_div1": rdivs_c[0],
            "kc_num1_25": float(np.mean(kc1_25)),
            "err1_25": float(np.mean(err1_25)),
            "err1_25_std": float(np.std(err1_25)),
            "r_div1_25": float(np.mean(rdiv1_25)),
            "r_div1_25_max": float(np.max(rdiv1_25)),
        })
        print(f"eps_r2 = {er2:5.2f} | ref {ref_c[0]['k0']:.4f} | "
              f"0%: kc={pm_c[0]['kc']:.4f} ({errs_c[0]:.2f}%, Rd1={rdivs_c[0]:.2f}%) | "
              f"25% (10s): kc={np.mean(kc1_25):.4f} ({np.mean(err1_25):.2f}±{np.std(err1_25):.2f}%, "
              f"Rd1_mean={np.mean(rdiv1_25):.2f}%, max={np.max(rdiv1_25):.2f}%)")

    plot_contrast_figure(contrast_results, fig_dir / "VNMM_Dielectric_Contrast_Sweep.png")

    # ==========================================================================
    # STUDY 4: 2x2 FACTORIAL ABLATION (POSITIONS vs. DIRECTORS, eta=25%, 10 SEEDS)
    # ==========================================================================
    print("\n" + "=" * 88)
    print("  STUDY 4: 2x2 FACTORIAL ABLATION (POSITIONS vs DIRECTORS, 625 NODES, 10 SEEDS)")
    print("=" * 88)
    ablation_specs = [
        ("Case A: Fixed Pos + Fixed +-45 deg",    0.00, False, [1]),
        ("Case B: Jitter 25% + Fixed +-45 deg",   0.25, False, SEEDS_10),
        ("Case C: Fixed Pos + Random dirs",       0.00, True,  SEEDS_10),
        ("Case D: Jitter 25% + Random dirs",      0.25, True,  SEEDS_10),
    ]
    for label, j_frac, rdir, s_list in ablation_specs:
        m1_errs, m6_means, rdivs_all = [], [], []
        for s in s_list:
            c, v, p, m = generate_unified_cavity_cloud(
                Lx=Lx, Ly=Ly, x_int=x_int, Nx1=13, Nx2=13, Ny=25,
                jitter_frac=j_frac, seed=s, random_dirs=rdir
            )
            res = solve_unified_cavity(c, v, p, m, Lx=Lx, Ly=Ly, x_int=x_int, eps1=eps1, eps2=eps2)
            pm = res["physical_modes"][:6]
            kcs = np.array([x["kc"] for x in pm])
            errs = np.abs(kcs - ref_kc6) / ref_kc6 * 100.0
            rdivs = np.array([x["r_div"] for x in pm])
            m1_errs.append(errs[0])
            m6_means.append(np.mean(errs))
            rdivs_all.append(rdivs)
        rdivs_arr = np.array(rdivs_all)
        print(f"{label:<38} | Mode 1: {np.mean(m1_errs):.2f}±{np.std(m1_errs):.2f}% | "
              f"Mean 6: {np.mean(m6_means):.2f}±{np.std(m6_means):.2f}% | "
              f"R_div mean={np.mean(rdivs_arr):.2f}%, max={np.max(rdivs_arr):.2f}%")

    print("\nAll unified cavity figures saved!")


if __name__ == "__main__":
    main()
