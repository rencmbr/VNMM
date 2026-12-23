"""
H-Shaped Anisotropic Ridge Waveguide with True Meshless Local Corner Refinement
around the four 90-degree reentrant corners (+-1.0, +-0.5), jitter = 25%,
and random interior director vectors.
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
from scripts.h_guide_jitter_refinement_2d import generate_H_cloud, is_inside_H, REF_LAMBDAS
from src.gauss_quadrature_2d import get_gauss_points_weights_1d


def add_local_corner_nodes(coords, vectors, is_pec, radii, n_ang=7, jitter_frac=0.25, seed=1):
    """
    Adds targeted meshless points in the 270-deg interior wedges and adjacent PEC
    walls around all 4 reentrant corners (+-1.0, +-0.5), avoiding duplicates.
    """
    rng = np.random.default_rng(seed + 999)
    new_c = list(coords)
    new_v = list(vectors)
    new_p = list(is_pec)
    tree_existing = KDTree(coords)

    corners = [(-1.0, 0.5), (1.0, 0.5), (-1.0, -0.5), (1.0, -0.5)]
    for cx, cy in corners:
        for r_idx, r in enumerate(radii):
            dr = r - (radii[r_idx - 1] if r_idx > 0 else 0.0)
            # 1. Interior points in 270-deg wedge around (cx, cy)
            for k in range(n_ang * 4):
                phi = 2.0 * np.pi * k / (n_ang * 4)
                x0 = cx + r * np.cos(phi)
                y0 = cy + r * np.sin(phi)
                # Strictly interior inside H
                if not is_inside_H(x0, y0, tol=-0.012):
                    continue
                if jitter_frac > 0:
                    jx = rng.uniform(-0.35 * jitter_frac * dr, 0.35 * jitter_frac * dr)
                    jy = rng.uniform(-0.35 * jitter_frac * dr, 0.35 * jitter_frac * dr)
                    xp, yp = x0 + jx, y0 + jy
                    if not is_inside_H(xp, yp, tol=-0.008):
                        xp, yp = x0, y0
                else:
                    xp, yp = x0, y0

                # Avoid overlapping existing nodes
                d_near, _ = tree_existing.query([xp, yp])
                if d_near < 0.45 * min(dr, r):
                    continue
                # Also avoid overlapping previously added corner nodes
                if any(np.hypot(xp - oc[0], yp - oc[1]) < 0.45 * min(dr, r) for oc in new_c[len(coords):]):
                    continue

                th = rng.uniform(0.0, 2.0 * np.pi)
                new_c.append([xp, yp])
                new_v.append([np.cos(th), np.sin(th)])
                new_p.append(False)

            # 2. Extra PEC wall nodes near the corner along the horizontal & vertical edges
            sx = -1.0 if cx < 0 else 1.0
            sy = -1.0 if cy < 0 else 1.0
            wall_candidates = [
                (cx, cy + sy * r, [0.0, 1.0]),      # vertical wall y > 0.5 or y < -0.5
                (cx - sx * r, cy, [1.0, 0.0]),      # horizontal notch wall |x| <= 1.0
            ]
            for wx, wy, wvec in wall_candidates:
                if not is_inside_H(wx, wy, tol=1e-9):
                    continue
                d_near, _ = tree_existing.query([wx, wy])
                if d_near < 0.35 * dr:
                    continue
                if any(np.hypot(wx - oc[0], wy - oc[1]) < 0.35 * dr for oc in new_c[len(coords):]):
                    continue
                new_c.append([wx, wy])
                new_v.append(wvec)
                new_p.append(True)

    return np.array(new_c), np.array(new_v), np.array(new_p, dtype=bool)


def solve_H_local(coords, vectors, is_pec, Ncx=32, Ncy=22, gauss_pts=2, Tol_det=1e-4):
    total_nodes = len(coords)
    tree = KDTree(coords)
    x_edges = np.linspace(-2.5, 2.5, Ncx + 1)
    y_edges = np.linspace(-1.5, 1.5, Ncy + 1)

    eps_tensor = np.array([[1.0, -1j], [1j, 4.0]], dtype=complex)
    mu_r = 1.0
    xi_1d, w_1d = get_gauss_points_weights_1d(gauss_pts)
    xi_fine, w_fine = get_gauss_points_weights_1d(gauss_pts + 1)

    corners = [(-1.0, 0.5), (1.0, 0.5), (-1.0, -0.5), (1.0, -0.5)]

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
            if not is_inside_H(xc, yc):
                continue
            det_J = 0.25 * dx_c * dy_c
            near_corner = any(np.hypot(xc - cx, yc - cy) < 0.35 for cx, cy in corners)
            n_sub = 2 if near_corner else 1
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
                            if not is_inside_H(xg, yg):
                                continue
                            Pg = np.array([xg, yg])
                            wg = wi * wj * sub_det_J
                            sel_local, _, matrix_A, _ = support_nodes_vnmm_2d_6_p1(
                                P=Pg, nodes_coords=coords, nodes_vectors=vectors,
                                search_tree=tree, K=14, Tol_det=Tol_det, adaptive=True
                            )
                            beta = np.linalg.inv(matrix_A)
                            Phi_g = beta[0:2, :]
                            rot_Phi = beta[4, :] - beta[3, :]
                            rot_outer = (1.0 / mu_r) * np.outer(rot_Phi, rot_Phi) * wg
                            vec_dot = (Phi_g.T @ eps_tensor @ Phi_g) * wg
                            for a in range(6):
                                Ia = sel_local[a]
                                for b in range(6):
                                    Ib = sel_local[b]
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
    phys_vals = vals[vals > 1e-4]
    matched_vals, matched_errs = [], []
    for r in REF_LAMBDAS:
        idx = np.argmin(np.abs(phys_vals - r))
        v = float(phys_vals[idx])
        matched_vals.append(v)
        matched_errs.append(abs(v - r) / r * 100.0)
    return np.array(matched_vals), np.array(matched_errs), len(int_idx)


def main():
    print("=" * 92)
    print("  H-GUIDE LOCAL MESHLESS CORNER REFINEMENT (JITTER = 25%, RANDOM DIRS, SEED=1)")
    print("=" * 92)

    levels = [
        ("Base (Uniform)",        (11, 15, 21), None,            0, (24, 16)),
        ("Base + Corner Ref.",    (11, 15, 21), [0.065, 0.125],  2, (28, 18)),
        ("Med + Corner Ref.",     (15, 20, 29), [0.045, 0.090],  2, (36, 24)),
    ]

    for name, grid, radii, nang, cells in levels:
        t0 = time.time()
        cb, vb, pb = generate_H_cloud(*grid, jitter_frac=0.25, seed=1, random_dirs=True)
        if radii is not None:
            c, v, p = add_local_corner_nodes(cb, vb, pb, radii=radii, n_ang=nang, jitter_frac=0.25, seed=1)
        else:
            c, v, p = cb, vb, pb
        act = int(np.sum(~p))
        vals, errs, act = solve_H_local(c, v, p, Ncx=cells[0], Ncy=cells[1], gauss_pts=2, Tol_det=5e-4)
        print(f"{name:<21} | Nodes: {len(c):4d} (Act: {act:4d}) | Cells: {cells[0]}x{cells[1]} | "
              f"Vals: {np.round(vals, 6)} | Errs: {np.round(errs, 2)} | Mean: {np.mean(errs):.2f}% ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
