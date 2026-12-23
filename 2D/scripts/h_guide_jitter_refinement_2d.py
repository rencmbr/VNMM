"""
H-Shaped Anisotropic Ridge Waveguide (2D VNMM):
1. Jitter study (eta in {0%, 25%, 50%}) with random interior directors (3 seeds).
2. Spatial refinement study (3 nodal densities) at eta = 25% with random interior directors.
"""

import sys
from pathlib import Path
import time
import numpy as np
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
from src.gauss_quadrature_2d import get_gauss_points_weights_1d

REF_LAMBDAS = np.array([0.041212, 0.400641, 0.786745, 0.998524, 1.638579])


def is_inside_H(x, y, tol=1e-12):
    if x < -2.5 - tol or x > 2.5 + tol or y < -1.5 - tol or y > 1.5 + tol:
        return False
    if -1.0 + tol < x < 1.0 - tol and y > 0.5 + tol:
        return False
    if -1.0 + tol < x < 1.0 - tol and y < -0.5 - tol:
        return False
    return True


def generate_H_cloud(nx_side=11, nx_mid=15, ny_side=21, jitter_frac=0.0, seed=42, random_dirs=True):
    rng = np.random.default_rng(seed)
    x_left = np.linspace(-2.5, -1.0, nx_side)
    x_mid = np.linspace(-1.0, 1.0, nx_mid)
    x_right = np.linspace(1.0, 2.5, nx_side)
    x_all = np.unique(np.concatenate([x_left, x_mid, x_right]))
    y_all = np.linspace(-1.5, 1.5, ny_side)

    dx_min = min(np.min(np.diff(x_all)), np.min(np.diff(y_all)))
    dy_min = np.min(np.diff(y_all))

    coords_list, vectors_list, is_pec_list = [], [], []

    for i, x0 in enumerate(x_all):
        for j, y0 in enumerate(y_all):
            if not is_inside_H(x0, y0):
                continue
            is_pec = False
            t_pec = np.array([0.0, 0.0])

            if abs(x0 - (-2.5)) < 1e-6 or abs(x0 - 2.5) < 1e-6:
                is_pec = True; t_pec = np.array([0.0, 1.0])
            elif (abs(y0 - 1.5) < 1e-6 or abs(y0 - (-1.5)) < 1e-6) and (x0 <= -1.0 + 1e-6 or x0 >= 1.0 - 1e-6):
                is_pec = True; t_pec = np.array([1.0, 0.0])
            elif (abs(x0 - (-1.0)) < 1e-6 or abs(x0 - 1.0) < 1e-6) and abs(y0) >= 0.5 - 1e-6:
                is_pec = True; t_pec = np.array([0.0, 1.0])
            elif (abs(y0 - 0.5) < 1e-6 or abs(y0 - (-0.5)) < 1e-6) and abs(x0) <= 1.0 + 1e-6:
                is_pec = True; t_pec = np.array([1.0, 0.0])

            if is_pec:
                t = t_pec / np.linalg.norm(t_pec)
                xp, yp = x0, y0
            else:
                if jitter_frac > 0.0:
                    for _ in range(50):
                        jx = rng.uniform(-0.5 * jitter_frac * dx_min, 0.5 * jitter_frac * dx_min)
                        jy = rng.uniform(-0.5 * jitter_frac * dy_min, 0.5 * jitter_frac * dy_min)
                        if is_inside_H(x0 + jx, y0 + jy, tol=-0.05 * dx_min):
                            xp, yp = x0 + jx, y0 + jy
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


def solve_H_guide(coords, vectors, is_pec, Ncx=24, Ncy=16, Tol_det=5e-4, s_div=0.0):
    total_nodes = len(coords)
    tree = KDTree(coords)
    x_edges = np.linspace(-2.5, 2.5, Ncx + 1)
    y_edges = np.linspace(-1.5, 1.5, Ncy + 1)

    eps_tensor = np.array([[1.0, -1j], [1j, 4.0]], dtype=complex)
    mu_r = 1.0
    xi_1d, w_1d = get_gauss_points_weights_1d(2)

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
            if not is_inside_H(xc, yc):
                continue
            det_J = 0.25 * dx_c * dy_c
            for wi, xi in zip(w_1d, xi_1d):
                xg = xc + 0.5 * dx_c * xi
                for wj, eta in zip(w_1d, xi_1d):
                    yg = yc + 0.5 * dy_c * eta
                    if not is_inside_H(xg, yg):
                        continue
                    Pg = np.array([xg, yg])
                    wg = wi * wj * det_J
                    sel_local, _, matrix_A, _ = support_nodes_vnmm_2d_6_p1(
                        P=Pg, nodes_coords=coords, nodes_vectors=vectors,
                        search_tree=tree, K=14, Tol_det=Tol_det, adaptive=True
                    )
                    beta = np.linalg.inv(matrix_A)
                    Phi_g = beta[0:2, :]
                    rot_Phi = beta[4, :] - beta[3, :]
                    div_eps_Phi = (
                        eps_tensor[0, 0] * beta[2, :]
                        + eps_tensor[0, 1] * beta[4, :]
                        + eps_tensor[1, 0] * beta[3, :]
                        + eps_tensor[1, 1] * beta[5, :]
                    )
                    rot_outer = (1.0 / mu_r) * np.outer(rot_Phi, rot_Phi) * wg
                    div_outer = np.outer(div_eps_Phi.conj(), div_eps_Phi) * wg
                    vec_dot = (Phi_g.T @ eps_tensor @ Phi_g) * wg
                    for a in range(6):
                        Ia = sel_local[a]
                        for b in range(6):
                            Ib = sel_local[b]
                            rows_Kc.append(Ia); cols_Kc.append(Ib); data_Kc.append(rot_outer[a, b])
                            rows_Kd.append(Ia); cols_Kd.append(Ib); data_Kd.append(div_outer[a, b])
                            rows_M.append(Ia); cols_M.append(Ib); data_M.append(vec_dot[a, b])

    Kc = csr_matrix((data_Kc, (rows_Kc, cols_Kc)), shape=(total_nodes, total_nodes), dtype=complex)
    Kd = csr_matrix((data_Kd, (rows_Kd, cols_Kd)), shape=(total_nodes, total_nodes), dtype=complex)
    M = csr_matrix((data_M, (rows_M, cols_M)), shape=(total_nodes, total_nodes), dtype=complex)

    int_idx = np.where(~is_pec)[0]
    Kc_red = Kc[int_idx, :][:, int_idx].toarray()
    Kd_red = Kd[int_idx, :][:, int_idx].toarray()
    M_red = M[int_idx, :][:, int_idx].toarray()
    K_tot = 0.5 * ((Kc_red + s_div * Kd_red) + (Kc_red + s_div * Kd_red).conj().T)
    M_red = 0.5 * (M_red + M_red.conj().T)

    vals, _ = la.eigh(K_tot, M_red)
    # Match physical eigenvalues (ignoring zero-frequency DC modes < 1e-4)
    phys_vals = vals[vals > 1e-4]
    matched_vals = []
    matched_errs = []
    for r in REF_LAMBDAS:
        idx = np.argmin(np.abs(phys_vals - r))
        v = float(phys_vals[idx])
        matched_vals.append(v)
        matched_errs.append(abs(v - r) / r * 100.0)
    return np.array(matched_vals), np.array(matched_errs), len(int_idx)


def main():
    print("=" * 88)
    print("  H-SHAPED ANISOTROPIC WAVEGUIDE: JITTER STUDY (0%, 25%, 50%)")
    print("=" * 88)

    # 1. Baseline 0% with +-45 deg for comparison
    c_reg, v_reg, p_reg = generate_H_cloud(11, 15, 21, jitter_frac=0.0, seed=42, random_dirs=False)
    vals_45, errs_45, n_act = solve_H_guide(c_reg, v_reg, p_reg, Ncx=24, Ncy=16)
    print(f"0% (+-45 deg) | Nodes: {len(c_reg)} (Act: {n_act}) | Vals: {np.round(vals_45, 6)} | Errs: {np.round(errs_45, 2)} | Mean: {np.mean(errs_45):.2f}%")

    # 2. Random interior directors at jitter = 0%, 25%, 50% (3 seeds each)
    for j_frac in [0.0, 0.25, 0.50]:
        seeds = [1, 100, 2024]
        all_vals, all_errs = [], []
        for s in seeds:
            c, v, p = generate_H_cloud(11, 15, 21, jitter_frac=j_frac, seed=s, random_dirs=True)
            vals, errs, n_act = solve_H_guide(c, v, p, Ncx=24, Ncy=16)
            all_vals.append(vals)
            all_errs.append(errs)
        all_vals = np.array(all_vals)
        all_errs = np.array(all_errs)
        mean_vals = np.mean(all_vals, axis=0)
        mean_errs = np.mean(all_errs, axis=0)
        overall_mean = np.mean(np.mean(all_errs, axis=1))
        overall_std = np.std(np.mean(all_errs, axis=1))
        print(f"{int(j_frac*100):2d}% (Random)  | Nodes: {len(c)} (Act: {n_act}) | "
              f"Mean Vals: {np.round(mean_vals, 6)} | Mean Errs: {np.round(mean_errs, 2)} | "
              f"Overall Mean: {overall_mean:.2f}±{overall_std:.2f}%")

    print("\n" + "=" * 88)
    print("  H-SHAPED ANISOTROPIC WAVEGUIDE: REFINEMENT STUDY AT JITTER = 25% (RANDOM DIRS)")
    print("=" * 88)

    configs = [
        ("Coarse (Base)", 11, 15, 21, 24, 16),
        ("Medium",        16, 22, 31, 36, 24),
        ("Fine",          21, 29, 41, 48, 32),
    ]
    for name, nxs, nxm, nys, ncx, ncy in configs:
        t0 = time.time()
        c, v, p = generate_H_cloud(nxs, nxm, nys, jitter_frac=0.25, seed=1, random_dirs=True)
        vals, errs, n_act = solve_H_guide(c, v, p, Ncx=ncx, Ncy=ncy)
        print(f"{name:<13} | Nodes: {len(c):4d} (Act: {n_act:4d}) | Cells: {ncx}x{ncy} | "
              f"Vals: {np.round(vals, 6)} | Errs: {np.round(errs, 2)} | Mean: {np.mean(errs):.2f}% ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
