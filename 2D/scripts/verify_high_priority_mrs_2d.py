"""
Diagnostic verification script for High-Priority Major Revisions:
  - MR 14: H-guide uniform vs. localized corner refinement (eta = 25%, +-45 deg)
           + radial electric-field growth |E_h(r)| approaching the re-entrant corner (-1.0, 0.5).
  - MR 15: Two-cylinder PEC triply-connected waveguide full low-frequency spectrum near lambda = 0
           (harmonic topological modes vs. near-zero leakage vs. lambda_1).
  - MR 17: Quad-Junction sparse CSR vs. dense matrix memory footprint (MB) and timings.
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
from scripts.h_guide_jitter_refinement_2d import generate_H_cloud, is_inside_H, solve_H_guide, REF_LAMBDAS as H_REF
from scripts.h_guide_corner_refinement_2d import add_local_corner_nodes, solve_H_local
from scripts.circ_guide_jitter_refinement_2d import generate_circ_cloud, REF_LAMBDAS as C_REF
from scripts.anisotropic_waveguide_thesis_2d import is_inside_circ_guide
from scripts.quad_junction_jitter_study_2d import generate_quad_junction_cloud, EPS_MAP
from src.gauss_quadrature_2d import get_gauss_points_weights_1d


def csr_nbytes(mat: csr_matrix) -> int:
    return mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes


def check_mr14():
    print("=" * 88)
    print("  MR 14: H-GUIDE UNIFORM REFINEMENT (eta=25%, +-45 deg) + RADIAL FIELD NEAR CORNER")
    print("=" * 88)

    # 1. Uniform refinement with orthogonal +-45 deg directors at eta=25% (matching node range ~553-1082)
    configs = [
        ("Uniform Coarse", 11, 15, 21, 24, 16, 1e-5),
        ("Uniform Med",    14, 19, 27, 32, 22, 1e-5 * (0.111 / 0.15) ** 4),
        ("Uniform Fine",   16, 21, 31, 36, 24, 1e-5 * (0.097 / 0.15) ** 4),
    ]
    for name, nxs, nxm, nys, ncx, ncy, tol in configs:
        c, v, p = generate_H_cloud(nxs, nxm, nys, jitter_frac=0.25, seed=1, random_dirs=False)
        vals, errs, act = solve_H_guide(c, v, p, Ncx=ncx, Ncy=ncy, Tol_det=tol, s_div=0.0)
        print(f"{name:<15} | Nodes: {len(c):4d} (Act: {act:4d}) | Cells: {ncx}x{ncy} | "
              f"Errs: {np.round(errs, 2)} | Mean: {np.mean(errs):.2f}%")

    # 2. Radial field evaluation of dominant Mode 1 approaching corner (-1.0, 0.5) along 135 deg interior bisector
    # Using the fine localized corner cloud (1082 nodes) so local field is resolved near the corner
    c0, v0, p0 = generate_H_cloud(16, 22, 31, jitter_frac=0.0, seed=1, random_dirs=False)
    c_loc, v_loc, p_loc = add_local_corner_nodes(c0, v0, p0, radii=[0.07, 0.16, 0.28], n_ang=9, jitter_frac=0.0, seed=1)
    # Assemble Kc, M on the 36x24 grid with 2x2 subcells near corners
    total_nodes = len(c_loc)
    tree = KDTree(c_loc)
    x_edges = np.linspace(-2.5, 2.5, 37)
    y_edges = np.linspace(-1.5, 1.5, 25)
    eps_tensor = np.array([[1.0, -1j], [1j, 4.0]], dtype=complex)
    xi_1d, w_1d = get_gauss_points_weights_1d(2)
    xi_fine, w_fine = get_gauss_points_weights_1d(3)
    corners = [(-1.0, 0.5), (1.0, 0.5), (-1.0, -0.5), (1.0, -0.5)]
    rKc, cKc, dKc = [], [], []
    rM, cM, dM = [], [], []
    for j in range(24):
        y0, y1 = y_edges[j], y_edges[j + 1]; dy_c = y1 - y0; yc = 0.5 * (y0 + y1)
        for i in range(36):
            x0, x1 = x_edges[i], x_edges[i + 1]; dx_c = x1 - x0; xc = 0.5 * (x0 + x1)
            if not is_inside_H(xc, yc):
                continue
            d_min = min(np.hypot(xc - cx, yc - cy) for cx, cy in corners)
            near = d_min < 0.35
            n_sub = 2 if near else 1
            xlist, wlist = (xi_fine, w_fine) if near else (xi_1d, w_1d)
            tol_loc = 1e-6 if near else 1e-5
            sdx, sdy = dx_c / n_sub, dy_c / n_sub
            sdet = 0.25 * sdx * sdy
            for sy in range(n_sub):
                syc = y0 + (sy + 0.5) * sdy
                for sx in range(n_sub):
                    sxc = x0 + (sx + 0.5) * sdx
                    for wi, xi in zip(wlist, xlist):
                        xg = sxc + 0.5 * sdx * xi
                        for wj, eta in zip(wlist, xlist):
                            yg = syc + 0.5 * sdy * eta
                            if not is_inside_H(xg, yg):
                                continue
                            sel, _, A, _ = support_nodes_vnmm_2d_6_p1([xg, yg], c_loc, v_loc, tree, K=14, Tol_det=tol_loc, adaptive=True)
                            beta = np.linalg.inv(A)
                            Phi = beta[0:2, :]; rot = beta[4, :] - beta[3, :]
                            wg = wi * wj * sdet
                            ro = np.outer(rot, rot) * wg
                            vo = (Phi.T @ eps_tensor @ Phi) * wg
                            for a in range(6):
                                for b in range(6):
                                    rKc.append(sel[a]); cKc.append(sel[b]); dKc.append(ro[a, b])
                                    rM.append(sel[a]); cM.append(sel[b]); dM.append(vo[a, b])
    Kc = csr_matrix((dKc, (rKc, cKc)), shape=(total_nodes, total_nodes), dtype=complex)
    M = csr_matrix((dM, (rM, cM)), shape=(total_nodes, total_nodes), dtype=complex)
    act = np.where(~p_loc)[0]
    Kr = 0.5 * (Kc[act, :][:, act].toarray() + Kc[act, :][:, act].toarray().conj().T)
    Mr = 0.5 * (M[act, :][:, act].toarray() + M[act, :][:, act].toarray().conj().T)
    vals, vecs = la.eigh(Kr, Mr)
    pos = np.where(vals > 1e-4)[0]
    idx1 = pos[np.argmin(np.abs(vals[pos] - H_REF[0]))]
    e_full = np.zeros(total_nodes, dtype=complex)
    e_full[act] = vecs[:, idx1]
    e_full = e_full / np.max(np.abs(e_full))

    radii = [0.40, 0.25, 0.15, 0.08, 0.04]
    mags = []
    # Interior 135 deg ray from (-1.0, 0.5): (-1 - r/sqrt(2), 0.5 + r/sqrt(2)) goes deeper into left arm
    print(f"\nDominant Mode 1 (lambda={vals[idx1]:.6f}, ref={H_REF[0]:.6f}) |E_h(r)| along 135 deg bisector from (-1.0, 0.5):")
    for r in radii:
        P = np.array([-1.0 - r / np.sqrt(2.0), 0.5 + r / np.sqrt(2.0)])
        sel, _, A, _ = support_nodes_vnmm_2d_6_p1(P, c_loc, v_loc, tree, K=14, Tol_det=1e-6, adaptive=True)
        Eh = np.linalg.inv(A)[0:2, :] @ e_full[sel]
        mag = float(np.linalg.norm(Eh))
        mags.append(mag)
        print(f"  r = {r:.2f} m -> |E_h| = {mag:.4f}")
    slope = -np.polyfit(np.log(radii), np.log(mags), 1)[0]
    ratio = mags[-1] / mags[0]
    print(f"Field amplification (r=0.40 -> 0.04 m): {ratio:.2f}x | Fitted log-log decay exponent alpha ~ {slope:.3f}")


def check_mr15():
    print("\n" + "=" * 88)
    print("  MR 15: CIRCULAR 2-CYLINDER PEC WAVEGUIDE FULL LOW-FREQUENCY SPECTRUM (559 NODES)")
    print("=" * 88)
    c, v, p, m = generate_circ_cloud(17, 17, 17, 20, ring_offsets=None, jitter_frac=0.0, random_dirs=False)
    r_hole = 1.0 / 3.0
    total_nodes = len(c)
    subsets = {}
    for mid in [1, 2]:
        cand = np.where((m == mid) | (m == 0))[0]
        subsets[mid] = {"indices": cand, "coords": c[cand], "vectors": v[cand], "tree": KDTree(c[cand])}
    x_edges = np.linspace(-2.0, 2.0, 33)
    y_edges = np.linspace(-1.0, 1.0, 17)
    mu_map = {1: 1.0, 2: 3.0}
    eps_map = {1: np.array([[1.0, 0.0], [0.0, 2.0]], dtype=complex), 2: np.array([[3.0, -2j], [2j, 8.0]], dtype=complex)}
    xi_1d, w_1d = get_gauss_points_weights_1d(2)
    rKc, cKc, dKc = [], [], []
    rM, cM, dM = [], [], []
    for j in range(16):
        y0, y1 = y_edges[j], y_edges[j + 1]; dy_c = y1 - y0; yc = 0.5 * (y0 + y1)
        for i in range(32):
            x0, x1 = x_edges[i], x_edges[i + 1]; dx_c = x1 - x0; xc = 0.5 * (x0 + x1); dJ = 0.25 * dx_c * dy_c
            if not is_inside_circ_guide(xc, yc, r_hole=r_hole):
                continue
            tm = 1 if xc < 0 else 2; sub = subsets[tm]; mu_r = mu_map[tm]; eps_t = eps_map[tm]
            for wi, xi in zip(w_1d, xi_1d):
                xg = xc + 0.5 * dx_c * xi
                for wj, eta in zip(w_1d, xi_1d):
                    yg = yc + 0.5 * dy_c * eta
                    if not is_inside_circ_guide(xg, yg, r_hole=r_hole):
                        continue
                    wg = wi * wj * dJ
                    sel, _, A, _ = support_nodes_vnmm_2d_6_p1([xg, yg], sub["coords"], sub["vectors"], sub["tree"], K=14, Tol_det=5e-4, adaptive=True)
                    sg = sub["indices"][sel]; beta = np.linalg.inv(A)
                    Phi = beta[0:2, :]; rot = beta[4, :] - beta[3, :]
                    ro = (1.0 / mu_r) * np.outer(rot, rot) * wg
                    vo = (Phi.T @ eps_t @ Phi) * wg
                    for a in range(6):
                        for b in range(6):
                            rKc.append(sg[a]); cKc.append(sg[b]); dKc.append(ro[a, b])
                            rM.append(sg[a]); cM.append(sg[b]); dM.append(vo[a, b])
    Kc = csr_matrix((dKc, (rKc, cKc)), shape=(total_nodes, total_nodes), dtype=complex)
    M = csr_matrix((dM, (rM, cM)), shape=(total_nodes, total_nodes), dtype=complex)
    act = np.where(~p)[0]
    Kr = 0.5 * (Kc[act, :][:, act].toarray() + Kc[act, :][:, act].toarray().conj().T)
    Mr = 0.5 * (M[act, :][:, act].toarray() + M[act, :][:, act].toarray().conj().T)
    vals, _ = la.eigh(Kr, Mr)

    n_zero_abs = int(np.sum(np.abs(vals) < 1e-4))
    n_neg = int(np.sum(vals <= -1e-4))
    n_leak = int(np.sum((vals >= 1e-4) & (vals < 0.045)))
    n_band = int(np.sum((vals >= 1e-4) & (vals <= 0.70)))
    print(f"Active DOFs: {len(act)} | |lam| < 1e-4: {n_zero_abs} | lam <= -1e-4: {n_neg} | "
          f"1e-4 <= lam < 0.045: {n_leak} | 1e-4 <= lam <= 0.70: {n_band}")
    idx_first_pos = int(np.searchsorted(vals, 1e-4))
    start = max(0, idx_first_pos - 4)
    end = min(len(vals), idx_first_pos + 12)
    print("Eigenvalues around transition lambda=0 -> lambda>1e-4:")
    for k in range(start, end):
        print(f"  k={k:3d}: lambda = {vals[k]:.6e}")


def check_mr17():
    print("\n" + "=" * 88)
    print("  MR 17: QUAD-JUNCTION SPARSE CSR vs. DENSE MATRIX MEMORY FOOTPRINT (MB)")
    print("=" * 88)
    for Nq in [12, 16, 20]:
        h = 1.0 / Nq
        tol = 4e-5 * (h / (1.0 / 12.0)) ** 4
        c, v, p, tags = generate_quad_junction_cloud(Nq=Nq, jitter_frac=0.25, seed=1, random_dirs=False)
        tn = len(c)
        qvis = {1: ["Q1", "H_L", "V_T"], 2: ["Q2", "H_R", "V_T"], 3: ["Q3", "H_L", "V_B"], 4: ["Q4", "H_R", "V_B"]}
        subs = {}
        for q in [1, 2, 3, 4]:
            m = np.isin(tags, qvis[q])
            subs[q] = {"idx": np.where(m)[0], "c": c[m], "v": v[m], "t": KDTree(c[m])}
        Nc = 2 * Nq
        xe = np.linspace(-1, 1, Nc + 1)
        xi1, w1 = get_gauss_points_weights_1d(3)
        rK, cK, dKc, dKd, dM = [], [], [], [], []
        t0 = time.time()
        for j in range(Nc):
            y0, y1 = xe[j], xe[j + 1]; dy = y1 - y0; yc = 0.5 * (y0 + y1)
            for i in range(Nc):
                x0, x1 = xe[i], xe[i + 1]; dx = x1 - x0; xc = 0.5 * (x0 + x1); dJac = 0.25 * dx * dy
                q = 1 if (xc < 0 and yc > 0) else (2 if (xc > 0 and yc > 0) else (3 if (xc < 0 and yc < 0) else 4))
                er = EPS_MAP[q]; sub = subs[q]
                for wi, xi in zip(w1, xi1):
                    xg = xc + 0.5 * dx * xi
                    for wj, eta in zip(w1, xi1):
                        yg = yc + 0.5 * dy * eta; wg = wi * wj * dJac
                        sel, _, A, _ = support_nodes_vnmm_2d_6_p1([xg, yg], sub["c"], sub["v"], sub["t"], K=12, Tol_det=tol, adaptive=True)
                        sg = sub["idx"][sel]; beta = np.linalg.inv(A)
                        Phi = beta[0:2, :]; rot = beta[4, :] - beta[3, :]; div = beta[2, :] + beta[5, :]
                        ro = np.outer(rot, rot) * wg; do = np.outer(div, div) * wg; vo = (Phi.T @ Phi) * (er * wg)
                        for a in range(6):
                            for b in range(6):
                                rK.append(sg[a]); cK.append(sg[b])
                                dKc.append(ro[a, b]); dKd.append(do[a, b]); dM.append(vo[a, b])
        t_asm = time.time() - t0
        act = np.where(~p)[0]
        Kc = csr_matrix((dKc, (rK, cK)), shape=(tn, tn))[act, :][:, act].tocsr()
        Kd = csr_matrix((dKd, (rK, cK)), shape=(tn, tn))[act, :][:, act].tocsr()
        M = csr_matrix((dM, (rK, cK)), shape=(tn, tn))[act, :][:, act].tocsr()
        n_act = len(act)
        sparse_mb = (csr_nbytes(Kc) + csr_nbytes(Kd) + csr_nbytes(M)) / (1024 ** 2)
        dense_mb = (3 * (n_act ** 2) * 8) / (1024 ** 2)
        t1 = time.time()
        la.eigh(Kc.toarray() + 6.5 * Kd.toarray(), M.toarray())
        t_eig = time.time() - t1
        print(f"Nq={Nq:2d} | N={tn:4d} | Act={n_act:4d} | nnz/row={Kc.nnz/n_act:.2f} | "
              f"Sparse(3xCSR)={sparse_mb:.3f} MB | Dense(3x float64)={dense_mb:.2f} MB | "
              f"Asm={t_asm:.2f}s | eigh={t_eig:.2f}s")


if __name__ == "__main__":
    check_mr14()
    check_mr15()
    check_mr17()
