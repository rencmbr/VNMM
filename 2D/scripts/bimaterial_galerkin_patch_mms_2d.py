"""
Bimaterial Galerkin Patch Test and Method of Manufactured Solutions (MMS)
for the 2D Vector Nodal Meshless Method (VNMM).

Domain: Omega = [0, 2] x [0, 1] m, interface Gamma_int at x = 1.0 m.
- Subdomain 1 (x < 1.0): eps_r1 = 1.0, mu_r1 = 1.0
- Subdomain 2 (x > 1.0): eps_r2 = 4.0, mu_r2 = 1.0

Key Features:
1. Random interior director angles theta_i ~ U(0, 2*pi) (fixed seed for reproducibility).
2. Tangential directors on outer boundary dOmega (staggered, no corners) and interface Gamma_int.
3. True Galerkin weak formulation: (K_curl + s_div * K_div + M_eps) e = f.
   Dirichlet BC (tangential E_t = E*_t) is enforced ONLY on dOmega;
   all interior nodes and tangential interface nodes are FREE unknowns.
4. Patch Test: Piecewise-linear field satisfying E_1t = E_2t, eps_1*E_1n = eps_2*E_2n,
   div(E) = 0, and continuous curl(E)_z across x = 1.0.
5. MMS: Smooth non-polynomial field satisfying E_1t = E_2t, eps_1*E_1n = eps_2*E_2n,
   div(E) = 0, and continuous curl(E)_z across x = 1.0, solved on N in {9, 17, 33, 65}.
"""

import sys
from pathlib import Path
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import KDTree
import matplotlib.pyplot as plt

DIR_EXP = Path(__file__).resolve().parent
DIR_2D = DIR_EXP.parent
ROOT_DIR = DIR_2D.parent

for p in [str(DIR_2D), str(ROOT_DIR), str(DIR_EXP)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.support_nodes_vnmm_2d_6_p1 import support_nodes_vnmm_2d_6_p1
from src.gauss_quadrature_2d import get_gauss_points_weights_1d


# ==============================================================================
# 1. EXACT ANALYTICAL FIELDS (PATCH TEST & MMS) WITH 4:1 NORMAL JUMP
# ==============================================================================

def get_bimaterial_patch_field(eps1=1.0, eps2=4.0, x_int=1.0):
    """
    Piecewise-linear field in each subdomain satisfying:
      - E_1y(x_int, y) = E_2y(x_int, y)           (tangential continuity)
      - eps1 * E_1x(x_int-, y) = eps2 * E_2x(x_int+, y)  (4:1 normal jump)
      - div(E_m) = 0                              (divergence-free)
      - curl(E_1)_z = curl(E_2)_z = c             (no interface current jump)
    """
    b0, b1 = 1.2, 0.8
    a0, c = -0.5, 0.0

    def eval_E(x, y, mat_id):
        eps = eps1 if mat_id == 1 else eps2
        Ex = (b0 + b1 * y) / eps
        Ey = a0 + (c + b1 / eps) * (x - x_int)
        return np.array([Ex, Ey])

    def eval_curl(x, y, mat_id):
        return c

    def eval_J(x, y, mat_id):
        eps = eps1 if mat_id == 1 else eps2
        # curl(curl(E)) = 0 since curl(E)_z = c (constant)
        return eps * eval_E(x, y, mat_id)

    return {
        "name": "Bimaterial Galerkin Patch Test",
        "eval_E": eval_E,
        "eval_curl": eval_curl,
        "eval_J": eval_J,
    }


def get_bimaterial_mms_field(eps1=1.0, eps2=4.0, x_int=1.0):
    """
    Smooth non-polynomial divergence-free field via stream function
    psi_m(x, y) = (1 / eps_m) * f_m(x) * sin(pi * y), where:
      f_m(x) = cos(pi*(x-1)) + eps_m*sin(pi*(x-1)) + 0.5*(eps_m + 1)*(1 - cos(2*pi*(x-1)))
    Satisfies:
      - E_1y(1, y) = E_2y(1, y) = -pi * sin(pi*y)
      - eps1*E_1x(1-, y) = eps2*E_2x(1+, y) = pi * cos(pi*y)  (exact 4:1 normal jump)
      - div(E_m) = 0 identically in each subdomain
      - curl(E_1)_z(1-, y) = curl(E_2)_z(1+, y) = 2*pi^2 * sin(pi*y)  (continuous!)
    """
    pi = np.pi

    def f_and_derivs(x, eps):
        a = 0.5 * pi
        u = a * (x - x_int)
        c1, s1 = np.cos(u), np.sin(u)
        c2, s2 = np.cos(2.0 * u), np.sin(2.0 * u)
        # Setting d_coef = 1.25 => f''(1) = pi^2 * (-0.25 + 1.25) = pi^2,
        # so curl(E*)_z = (-f''(1) + pi^2 f(1))/eps * sin(pi y) = 0 on Gamma_int!
        d_coef = 1.25
        f = c1 + eps * s1 + d_coef * (1.0 - c2)
        fp = a * (-s1 + eps * c1 + 2.0 * d_coef * s2)
        fpp = (a ** 2) * (-c1 - eps * s1 + 4.0 * d_coef * c2)
        fppp = (a ** 3) * (s1 - eps * c1 - 8.0 * d_coef * s2)
        return f, fp, fpp, fppp

    def eval_E(x, y, mat_id):
        eps = eps1 if mat_id == 1 else eps2
        f, fp, _, _ = f_and_derivs(x, eps)
        Ex = (pi / eps) * f * np.cos(pi * y)
        Ey = -(1.0 / eps) * fp * np.sin(pi * y)
        return np.array([Ex, Ey])

    def eval_curl(x, y, mat_id):
        eps = eps1 if mat_id == 1 else eps2
        f, _, fpp, _ = f_and_derivs(x, eps)
        return (1.0 / eps) * (-fpp + (pi ** 2) * f) * np.sin(pi * y)

    def eval_J(x, y, mat_id):
        eps = eps1 if mat_id == 1 else eps2
        f, fp, fpp, fppp = f_and_derivs(x, eps)
        # H_z = (-f'' + pi^2 f)/eps * sin(pi y)
        # curl(H) = (dHz/dy, -dHz/dx)
        curl_H_x = (pi / eps) * (-fpp + (pi ** 2) * f) * np.cos(pi * y)
        curl_H_y = -(1.0 / eps) * (-fppp + (pi ** 2) * fp) * np.sin(pi * y)
        E_vec = eval_E(x, y, mat_id)
        return np.array([curl_H_x, curl_H_y]) + eps * E_vec

    return {
        "name": "Bimaterial MMS",
        "eval_E": eval_E,
        "eval_curl": eval_curl,
        "eval_J": eval_J,
    }


# ==============================================================================
# 2. POINT CLOUD GENERATION WITH RANDOM INTERIOR DIRECTORS
# ==============================================================================

def generate_bimaterial_cloud(Lx=2.0, Ly=1.0, x_int=1.0, Nx1=9, Ny=9, jitter_frac=0.05, seed=42):
    """
    Generates an unstructured point cloud on [0, Lx] x [0, Ly] with interface x = x_int.
    - Interior nodes: random unit director vectors theta_i ~ U(0, 2*pi).
    - Interface nodes (x = x_int, mat_id = 0): purely tangential directors (0, 1).
    - Outer boundary nodes (is_bc = True): staggered, purely tangential directors.
    """
    rng = np.random.default_rng(seed)
    Nx2 = Nx1  # Symmetric spacing dx1 = dx2 since Lx = 2*x_int
    dx1 = x_int / (Nx1 - 1)
    dx2 = (Lx - x_int) / (Nx2 - 1)
    dy = Ly / (Ny - 1)

    coords, vectors, is_bc, mat_ids = [], [], [], []

    # Interior Region 1
    for j in range(1, Ny - 1):
        for i in range(1, Nx1 - 1):
            jx = rng.uniform(-jitter_frac * dx1, jitter_frac * dx1) if jitter_frac > 0 else 0.0
            jy = rng.uniform(-jitter_frac * dy, jitter_frac * dy) if jitter_frac > 0 else 0.0
            coords.append([i * dx1 + jx, j * dy + jy])
            theta = rng.uniform(0.0, 2.0 * np.pi)
            vectors.append([np.cos(theta), np.sin(theta)])
            is_bc.append(False)
            mat_ids.append(1)

    # Interior Region 2
    for j in range(1, Ny - 1):
        for i in range(1, Nx2 - 1):
            jx = rng.uniform(-jitter_frac * dx2, jitter_frac * dx2) if jitter_frac > 0 else 0.0
            jy = rng.uniform(-jitter_frac * dy, jitter_frac * dy) if jitter_frac > 0 else 0.0
            coords.append([x_int + i * dx2 + jx, j * dy + jy])
            theta = rng.uniform(0.0, 2.0 * np.pi)
            vectors.append([np.cos(theta), np.sin(theta)])
            is_bc.append(False)
            mat_ids.append(2)

    # Interface Gamma_int (x = x_int), tangential vertical director
    for j in range(1, Ny - 1):
        coords.append([x_int, j * dy])
        vectors.append([0.0, 1.0])
        is_bc.append(False)
        mat_ids.append(0)

    # Staggered outer boundary dOmega (Dirichlet BC nodes)
    # y = 0 & y = Ly (horizontal tangents)
    for i in range(Nx1 - 1):
        coords.append([(i + 0.5) * dx1, 0.0])
        vectors.append([1.0, 0.0]); is_bc.append(True); mat_ids.append(1)
        coords.append([(i + 0.5) * dx1, Ly])
        vectors.append([1.0, 0.0]); is_bc.append(True); mat_ids.append(1)

    for i in range(Nx2 - 1):
        coords.append([x_int + (i + 0.5) * dx2, 0.0])
        vectors.append([1.0, 0.0]); is_bc.append(True); mat_ids.append(2)
        coords.append([x_int + (i + 0.5) * dx2, Ly])
        vectors.append([1.0, 0.0]); is_bc.append(True); mat_ids.append(2)

    # x = 0 & x = Lx (vertical tangents)
    for j in range(Ny - 1):
        coords.append([0.0, (j + 0.5) * dy])
        vectors.append([0.0, 1.0]); is_bc.append(True); mat_ids.append(1)
        coords.append([Lx, (j + 0.5) * dy])
        vectors.append([0.0, 1.0]); is_bc.append(True); mat_ids.append(2)

    return (
        np.array(coords, dtype=float),
        np.array(vectors, dtype=float),
        np.array(is_bc, dtype=bool),
        np.array(mat_ids, dtype=int),
    )


# ==============================================================================
# 3. GALERKIN VARIATIONAL SOLVER & L2 / H(curl) ERROR EVALUATION
# ==============================================================================

def solve_bimaterial_galerkin(
    coords, vectors, is_bc, mat_ids, field,
    Lx=2.0, Ly=1.0, x_int=1.0, eps1=1.0, eps2=4.0,
    Ncx=16, Ncy=8, gauss_pts=2, s_div=1.0, Tol_det=1e-5
):
    """
    Assembles and solves (K_curl + s_div * K_div + M_eps) e = f
    with Dirichlet BC imposed ONLY on dOmega (is_bc == True).
    Interior and tangential interface nodes remain completely free.
    """
    n_nodes = len(coords)
    subsets = {}
    for m in [1, 2]:
        idx = np.where((mat_ids == m) | (mat_ids == 0))[0]
        subsets[m] = {
            "indices": idx,
            "coords": coords[idx],
            "vectors": vectors[idx],
            "tree": KDTree(coords[idx]),
        }

    xi_1d, w_1d = get_gauss_points_weights_1d(gauss_pts)
    x_edges = np.linspace(0.0, Lx, Ncx + 1)
    y_edges = np.linspace(0.0, Ly, Ncy + 1)

    rows, cols, vals = [], [], []
    f_vec = np.zeros(n_nodes, dtype=float)
    gauss_cache = []

    for j in range(Ncy):
        y0, y1 = y_edges[j], y_edges[j + 1]
        dy_c = y1 - y0
        yc = 0.5 * (y0 + y1)
        for i in range(Ncx):
            x0, x1 = x_edges[i], x_edges[i + 1]
            dx_c = x1 - x0
            xc = 0.5 * (x0 + x1)
            det_J = 0.25 * dx_c * dy_c

            mat_id = 1 if xc < x_int else 2
            eps_r = eps1 if mat_id == 1 else eps2
            sub = subsets[mat_id]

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
                        K=12,
                        Tol_det=Tol_det,
                        adaptive=True,
                    )
                    sel_global = sub["indices"][sel_local]

                    beta = np.linalg.inv(matrix_A)
                    Phi_g = beta[0:2, :]
                    rot_Phi = beta[4, :] - beta[3, :]
                    div_Phi = beta[2, :] + beta[5, :]

                    gauss_cache.append((sel_global, Phi_g, rot_Phi, wg, xg, yg, mat_id))

                    K_loc = (
                        np.outer(rot_Phi, rot_Phi)
                        + s_div * eps_r * np.outer(div_Phi, div_Phi)
                        + eps_r * (Phi_g.T @ Phi_g)
                    ) * wg

                    J_g = field["eval_J"](xg, yg, mat_id)
                    f_loc = (Phi_g.T @ J_g) * wg

                    for a in range(6):
                        Ia = sel_global[a]
                        f_vec[Ia] += f_loc[a]
                        for b in range(6):
                            rows.append(Ia)
                            cols.append(sel_global[b])
                            vals.append(K_loc[a, b])

    A_mat = sp.csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))

    # Add natural boundary integral +oint_{dOmega} (Phi . tau) * curl(E*)_z dGamma
    # (CCW tangent tau = (-n_y, n_x); required because meshless shape functions do not
    # vanish identically between collocated Dirichlet boundary nodes)
    # 1. Bottom (y=0, tau=(1,0)) & Top (y=Ly, tau=(-1,0))
    for i in range(Ncx):
        x0, x1 = x_edges[i], x_edges[i + 1]
        dx_c = x1 - x0
        xc = 0.5 * (x0 + x1)
        mat_id = 1 if xc < x_int else 2
        sub = subsets[mat_id]
        for wi, xi in zip(w_1d, xi_1d):
            xg = xc + 0.5 * dx_c * xi
            wg = wi * 0.5 * dx_c
            for yg, tau in [(0.0, np.array([1.0, 0.0])), (Ly, np.array([-1.0, 0.0]))]:
                Pg = np.array([xg, yg])
                sel_local, _, matrix_A, _ = support_nodes_vnmm_2d_6_p1(
                    P=Pg, nodes_coords=sub["coords"], nodes_vectors=sub["vectors"],
                    search_tree=sub["tree"], K=12, Tol_det=Tol_det, adaptive=True,
                )
                sel_global = sub["indices"][sel_local]
                Phi_g = np.linalg.inv(matrix_A)[0:2, :]
                Hz = field["eval_curl"](xg, yg, mat_id)
                f_b = (Phi_g.T @ tau) * (Hz * wg)
                for a in range(6):
                    f_vec[sel_global[a]] += f_b[a]

    # 2. Left (x=0, mat=1, tau=(0,-1)) & Right (x=Lx, mat=2, tau=(0,1))
    for j in range(Ncy):
        y0, y1 = y_edges[j], y_edges[j + 1]
        dy_c = y1 - y0
        yc = 0.5 * (y0 + y1)
        for wi, eta in zip(w_1d, xi_1d):
            yg = yc + 0.5 * dy_c * eta
            wg = wi * 0.5 * dy_c
            for xg, mat_id, tau in [(0.0, 1, np.array([0.0, -1.0])), (Lx, 2, np.array([0.0, 1.0]))]:
                sub = subsets[mat_id]
                Pg = np.array([xg, yg])
                sel_local, _, matrix_A, _ = support_nodes_vnmm_2d_6_p1(
                    P=Pg, nodes_coords=sub["coords"], nodes_vectors=sub["vectors"],
                    search_tree=sub["tree"], K=12, Tol_det=Tol_det, adaptive=True,
                )
                sel_global = sub["indices"][sel_local]
                Phi_g = np.linalg.inv(matrix_A)[0:2, :]
                Hz = field["eval_curl"](xg, yg, mat_id)
                f_b = (Phi_g.T @ tau) * (Hz * wg)
                for a in range(6):
                    f_vec[sel_global[a]] += f_b[a]

    # Enforce Dirichlet BC ONLY on dOmega (outer boundary)
    bc_idx = np.where(is_bc)[0]
    free_idx = np.where(~is_bc)[0]

    e_bc = np.zeros(len(bc_idx), dtype=float)
    for k, node_i in enumerate(bc_idx):
        x, y = coords[node_i]
        m = mat_ids[node_i]
        E_ex = field["eval_E"](x, y, m)
        e_bc[k] = np.dot(E_ex, vectors[node_i])

    A_ff = A_mat[free_idx, :][:, free_idx]
    A_fb = A_mat[free_idx, :][:, bc_idx]
    rhs = f_vec[free_idx] - A_fb @ e_bc

    e_free = spla.spsolve(A_ff, rhs)
    e_sol = np.zeros(n_nodes, dtype=float)
    e_sol[bc_idx] = e_bc
    e_sol[free_idx] = e_free

    # Evaluate L2 and H(curl) errors via cached Gauss quadrature
    err_E_sq, norm_E_sq = 0.0, 0.0
    err_curl_sq, norm_curl_sq = 0.0, 0.0

    for sel_global, Phi_g, rot_Phi, wg, xg, yg, mat_id in gauss_cache:
        dofs = e_sol[sel_global]
        E_h = Phi_g @ dofs
        curl_h = float(rot_Phi @ dofs)

        E_ex = field["eval_E"](xg, yg, mat_id)
        curl_ex = field["eval_curl"](xg, yg, mat_id)

        err_E_sq += np.sum((E_h - E_ex) ** 2) * wg
        norm_E_sq += np.sum(E_ex ** 2) * wg
        err_curl_sq += ((curl_h - curl_ex) ** 2) * wg
        norm_curl_sq += (curl_ex ** 2) * wg

    rel_L2 = np.sqrt(err_E_sq / norm_E_sq)
    rel_curl = np.sqrt(err_curl_sq / norm_curl_sq) if norm_curl_sq > 1e-15 else np.sqrt(err_curl_sq)
    rel_Hcurl = np.sqrt((err_E_sq + err_curl_sq) / (norm_E_sq + norm_curl_sq))

    return {
        "e_sol": e_sol,
        "subsets": subsets,
        "rel_L2": rel_L2,
        "rel_curl": rel_curl,
        "rel_Hcurl": rel_Hcurl,
        "n_nodes": n_nodes,
        "n_free": len(free_idx),
        "n_bc": len(bc_idx),
    }


def evaluate_at_grid(coords, subsets, e_sol, field, Lx=2.0, Ly=1.0, x_int=1.0, nx=28, ny=14, Tol_det=1e-5):
    xs = np.linspace(0.04, Lx - 0.04, nx)
    ys = np.linspace(0.04, Ly - 0.04, ny)
    pts, E_h_list, E_ex_list, err_list, mats = [], [], [], [], []
    for y in ys:
        for x in xs:
            if abs(x - x_int) < 1e-3:
                continue
            mat_id = 1 if x < x_int else 2
            sub = subsets[mat_id]
            Pg = np.array([x, y])
            sel_local, _, matrix_A, _ = support_nodes_vnmm_2d_6_p1(
                P=Pg,
                nodes_coords=sub["coords"],
                nodes_vectors=sub["vectors"],
                search_tree=sub["tree"],
                K=12, Tol_det=Tol_det, adaptive=True,
            )
            sel_global = sub["indices"][sel_local]
            Phi_g = np.linalg.inv(matrix_A)[0:2, :]
            E_h = Phi_g @ e_sol[sel_global]
            E_ex = field["eval_E"](x, y, mat_id)
            pts.append(Pg)
            E_h_list.append(E_h)
            E_ex_list.append(E_ex)
            err_list.append(np.linalg.norm(E_h - E_ex))
            mats.append(mat_id)
    return np.array(pts), np.array(E_h_list), np.array(E_ex_list), np.array(err_list), np.array(mats)


def get_rotational_patch_field(eps1=1.0, eps2=4.0, x_int=1.0, c_val=1.5):
    """
    Piecewise-linear field with constant non-zero curl (curl(E)_z = c_val),
    div(E_m) = 0, E_1y = E_2y, and 4:1 normal jump across x = x_int.
    """
    b0, b1, a0 = 1.2, 0.8, -0.5

    def eval_E(x, y, mat_id):
        eps = eps1 if mat_id == 1 else eps2
        Ex = (b0 + b1 * y) / eps
        Ey = a0 + (c_val + b1 / eps) * (x - x_int)
        return np.array([Ex, Ey])

    def eval_curl(x, y, mat_id):
        return c_val

    def eval_J(x, y, mat_id):
        eps = eps1 if mat_id == 1 else eps2
        return eps * eval_E(x, y, mat_id)

    return {
        "name": "Bimaterial Rotational Patch Test",
        "eval_E": eval_E,
        "eval_curl": eval_curl,
        "eval_J": eval_J,
    }


def measure_interface_tangential_jump(res, mat_ids, y_pts=200, x_int=1.0, Tol_det=1e-5):
    """Evaluates residual tangential jump |E1y - E2y| between interface nodes along Gamma_int."""
    ys = np.linspace(0.03, 0.97, y_pts)
    jumps = []
    shared_ge2 = 0
    for y in ys:
        P = np.array([x_int, y])
        vals, int_sets = [], []
        for mat_id in [1, 2]:
            sub = res["subsets"][mat_id]
            sel, _, A, _ = support_nodes_vnmm_2d_6_p1(
                P=P, nodes_coords=sub["coords"], nodes_vectors=sub["vectors"],
                search_tree=sub["tree"], K=12, Tol_det=Tol_det, adaptive=True,
            )
            gids = sub["indices"][sel]
            int_sets.append(set(gids[mat_ids[gids] == 0]))
            Eh = np.linalg.inv(A)[0:2, :] @ res["e_sol"][gids]
            vals.append(Eh[1])
        jumps.append(abs(vals[0] - vals[1]))
        if len(int_sets[0] & int_sets[1]) >= 2:
            shared_ge2 += 1
    jumps = np.array(jumps)
    return float(np.sqrt(np.mean(jumps ** 2))), float(np.max(jumps)), shared_ge2, y_pts


def plot_results(
    coords_patch, subsets_patch, res_patch, patch_field,
    coords_mms, subsets_mms, res_mms, mms_field,
    mms_table, out_path, tol_mms_finest=1e-5
):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=220)
    Lx, Ly, x_int = 2.0, 1.0, 1.0

    # (a) Bimaterial Galerkin Patch Test Error Map
    ax = axes[0, 0]
    pts_p, _, _, err_p, _ = evaluate_at_grid(coords_patch, subsets_patch, res_patch["e_sol"], patch_field, Tol_det=1e-5)
    err_log = np.log10(np.clip(err_p, 1e-16, None))
    sc1 = ax.scatter(pts_p[:, 0], pts_p[:, 1], c=err_log, cmap="viridis", s=38, edgecolor="none", zorder=3)
    ax.axvline(x_int, color="#D32F2F", linestyle="--", linewidth=1.8, zorder=4)
    ax.axvspan(0, x_int, color="#E3F2FD", alpha=0.25, zorder=1)
    ax.axvspan(x_int, Lx, color="#FFF3E0", alpha=0.25, zorder=1)
    cbar1 = plt.colorbar(sc1, ax=ax, fraction=0.046, pad=0.04)
    cbar1.set_label(r"$\log_{10}(\|\mathbf{E}^h - \mathbf{E}_{\mathrm{ex}}\|_2)$")
    ax.set_title(
        f"(a) Bimaterial Galerkin Patch Test (4:1 Normal Jump)\n"
        f"Rel. $L_2$: {res_patch['rel_L2']:.2e} | Abs. Curl: {res_patch['rel_curl']:.2e}",
        fontweight="bold",
    )
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_xlim(0, Lx); ax.set_ylim(0, Ly); ax.set_aspect("equal")

    # (b) Bimaterial MMS Convergence Curve
    ax = axes[0, 1]
    hs = np.array([1.0 / (r["N"] - 1) for r in mms_table])
    l2_errs = np.array([r["rel_L2"] for r in mms_table])
    curl_errs = np.array([r["rel_curl"] for r in mms_table])
    hcurl_errs = np.array([r["rel_Hcurl"] for r in mms_table])
    global_rate_l2 = np.log(l2_errs[0] / l2_errs[-1]) / np.log(hs[0] / hs[-1])
    global_rate_curl = np.log(curl_errs[0] / curl_errs[-1]) / np.log(hs[0] / hs[-1])
    ax.loglog(hs, l2_errs, "o-", color="#1565C0", linewidth=2.2, markersize=7,
              label=rf"$L_2(\Omega)$ Error (global rate {global_rate_l2:.2f})")
    ax.loglog(hs, curl_errs, "s-", color="#C62828", linewidth=2.2, markersize=7,
              label=rf"$\nabla_h \times \mathbf{{E}}$ Error (global rate {global_rate_curl:.2f})")
    ax.loglog(hs, hcurl_errs, "^--", color="#2E7D32", linewidth=1.8, markersize=6,
              label=r"Broken $H_h(\mathbf{curl})$ Error")
    ax.loglog(hs, l2_errs[0] * (hs / hs[0]) ** 1.0, ":", color="#1565C0", alpha=0.55, label=r"$\mathcal{O}(h)$ reference")
    ax.invert_xaxis()
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.set_xlabel("Nominal Nodal Spacing $h$ (m)")
    ax.set_ylabel("Relative Error (3-Seed Mean)")
    ax.set_title(
        f"(b) Bimaterial MMS Convergence ($N_y = 9 \\to 33$)\n"
        f"Broken-Norm Decay and Non-Conforming Asymptotics",
        fontweight="bold",
    )
    ax.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    # (c) Reconstructed Discontinuous MMS Field
    ax = axes[1, 0]
    ny_finest = mms_table[-1]["N"]
    pts_m, E_h_m, _, _, mats_m = evaluate_at_grid(
        coords_mms, subsets_mms, res_mms["e_sol"], mms_field, nx=22, ny=11, Tol_det=tol_mms_finest
    )
    ax.axvspan(0, x_int, color="#E3F2FD", alpha=0.30, zorder=1)
    ax.axvspan(x_int, Lx, color="#FFF3E0", alpha=0.30, zorder=1)
    ax.axvline(x_int, color="#D32F2F", linestyle="--", linewidth=1.8, zorder=4)
    m1 = mats_m == 1
    m2 = mats_m == 2
    ax.quiver(pts_m[m1, 0], pts_m[m1, 1], E_h_m[m1, 0], E_h_m[m1, 1],
              color="#0D47A1", scale=40.0, width=0.004, zorder=3, label=r"$\Omega_1$ ($\varepsilon_{r1}=1.0$)")
    ax.quiver(pts_m[m2, 0], pts_m[m2, 1], E_h_m[m2, 0], E_h_m[m2, 1],
              color="#E65100", scale=40.0, width=0.004, zorder=3, label=r"$\Omega_2$ ($\varepsilon_{r2}=4.0$)")
    ax.set_title(
        f"(c) Galerkin MMS Vector Field $\\mathbf{{E}}^h$ ($N_y={ny_finest}$)\n"
        f"4:1 Normal Jump Preserved Across $\\Gamma_{{\\mathrm{{int}}}}$ ($x=1.0$)",
        fontweight="bold",
    )
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_xlim(0, Lx); ax.set_ylim(0, Ly); ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # (d) 1D Normal & Tangential Trace across Interface
    ax = axes[1, 1]
    y_cut = 0.25
    x_cut = np.linspace(0.05, Lx - 0.05, 80)
    x_cut = x_cut[np.abs(x_cut - x_int) > 0.02]
    Ex_num, Ey_num, Ex_ex, Ey_ex = [], [], [], []
    for xc in x_cut:
        m = 1 if xc < x_int else 2
        sub = subsets_mms[m]
        Pg = np.array([xc, y_cut])
        sel_l, _, mat_A, _ = support_nodes_vnmm_2d_6_p1(
            P=Pg, nodes_coords=sub["coords"], nodes_vectors=sub["vectors"],
            search_tree=sub["tree"], K=12, Tol_det=tol_mms_finest, adaptive=True,
        )
        sel_g = sub["indices"][sel_l]
        Phi_g = np.linalg.inv(mat_A)[0:2, :]
        Eh = Phi_g @ res_mms["e_sol"][sel_g]
        Eex = mms_field["eval_E"](xc, y_cut, m)
        Ex_num.append(Eh[0]); Ey_num.append(Eh[1])
        Ex_ex.append(Eex[0]); Ey_ex.append(Eex[1])

    ax.plot(x_cut[x_cut < x_int], np.array(Ex_ex)[x_cut < x_int], "k-", linewidth=1.8, label=r"Exact $E_x$ (Normal)")
    ax.plot(x_cut[x_cut > x_int], np.array(Ex_ex)[x_cut > x_int], "k-", linewidth=1.8)
    ax.plot(x_cut[::2], np.array(Ex_num)[::2], "o", color="#1565C0", markersize=4.5, label=r"VNMM $E_x^h$")
    ax.plot(x_cut, Ey_ex, "--", color="#2E7D32", linewidth=1.8, label=r"Exact $E_y$ (Tangential)")
    ax.plot(x_cut[::2], np.array(Ey_num)[::2], "s", color="#43A047", markersize=4.0, label=r"VNMM $E_y^h$")
    ax.axvline(x_int, color="#D32F2F", linestyle="--", linewidth=1.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_xlabel("Coordinate X (m)")
    ax.set_ylabel("Field Component (V/m)")
    ax.set_title(
        f"(d) MMS Interface Profile at $y = {y_cut:.2f}$ m\n"
        f"Sharp Normal Jump & Tangential Trace Compatibility",
        fontweight="bold",
    )
    ax.legend(loc="best", fontsize=8.0, framealpha=0.92, ncol=2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_patch_tests(coords_patch, res_patch, patch_field, res_rot_patch, rot_patch, out_path):
    """Generates a 1x2 figure comparing Irrotational Patch Test A and Rotational Patch Test B."""
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10.5})
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=220)
    Lx, Ly, x_int = 2.0, 1.0, 1.0

    panels = [
        (
            axes[0], res_patch, patch_field,
            f"(a) Patch Test A ($c_0 = 0$, Irrotational)\n"
            f"Rel. $L_2$: {res_patch['rel_L2']:.2e} | Abs. Curl: {res_patch['rel_curl']:.2e}",
        ),
        (
            axes[1], res_rot_patch, rot_patch,
            f"(b) Patch Test B ($c_0 = 1.5$, Constant Curl)\n"
            f"Rel. $L_2$: {res_rot_patch['rel_L2']*100:.2f}% | Rel. Curl: {res_rot_patch['rel_curl']*100:.2f}%",
        ),
    ]
    for ax, res_p, fld_p, title in panels:
        pts_p, _, _, err_p, _ = evaluate_at_grid(
            coords_patch, res_p["subsets"], res_p["e_sol"], fld_p, nx=30, ny=15, Tol_det=1e-5
        )
        err_log = np.log10(np.clip(err_p, 1e-16, None))
        sc = ax.scatter(pts_p[:, 0], pts_p[:, 1], c=err_log, cmap="viridis", s=38, edgecolor="none", zorder=3)
        ax.axvline(x_int, color="#D32F2F", linestyle="--", linewidth=1.8, zorder=4)
        ax.axvspan(0, x_int, color="#E3F2FD", alpha=0.25, zorder=1)
        ax.axvspan(x_int, Lx, color="#FFF3E0", alpha=0.25, zorder=1)
        cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(r"$\log_{10}(\|\mathbf{E}^h - \mathbf{E}_{\mathrm{ex}}\|_2)$")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
        ax.set_xlim(0, Lx); ax.set_ylim(0, Ly); ax.set_aspect("equal")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_mms_results(coords_mms, res_mms, mms_field, mms_table, out_path, tol_mms_finest=1e-5):
    """Generates a 1x3 figure dedicated to the bimaterial MMS study."""
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10.5})
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.7), dpi=220)
    Lx, Ly, x_int = 2.0, 1.0, 1.0

    # (a) MMS Convergence Curve
    ax = axes[0]
    hs = np.array([1.0 / (r["N"] - 1) for r in mms_table])
    l2_errs = np.array([r["rel_L2"] for r in mms_table])
    curl_errs = np.array([r["rel_curl"] for r in mms_table])
    hcurl_errs = np.array([r["rel_Hcurl"] for r in mms_table])
    global_rate_l2 = np.log(l2_errs[0] / l2_errs[-1]) / np.log(hs[0] / hs[-1])
    global_rate_curl = np.log(curl_errs[0] / curl_errs[-1]) / np.log(hs[0] / hs[-1])
    ax.loglog(hs, l2_errs, "o-", color="#1565C0", linewidth=2.2, markersize=6.5,
              label=rf"$L_2(\Omega)$ (global rate {global_rate_l2:.2f})")
    ax.loglog(hs, curl_errs, "s-", color="#C62828", linewidth=2.2, markersize=6.5,
              label=rf"$\nabla_h \times \mathbf{{E}}$ (global rate {global_rate_curl:.2f})")
    ax.loglog(hs, hcurl_errs, "^--", color="#2E7D32", linewidth=1.8, markersize=6,
              label=r"Broken $H_h(\mathbf{curl})$")
    ax.loglog(hs, l2_errs[0] * (hs / hs[0]) ** 1.0, ":", color="#1565C0", alpha=0.55, label=r"$\mathcal{O}(h)$ reference")
    ax.invert_xaxis()
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.set_xlabel("Nominal Nodal Spacing $h$ (m)")
    ax.set_ylabel("Relative Error (3-Seed Mean)")
    ax.set_title("(a) Bimaterial MMS Convergence\n($N_y = 9 \\to 33$, Uniform $x$ & $y$)", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.92)

    # (b) Reconstructed Discontinuous MMS Vector Field
    ax = axes[1]
    ny_finest = mms_table[-1]["N"]
    subsets_mms = res_mms["subsets"]
    pts_m, E_h_m, _, _, mats_m = evaluate_at_grid(
        coords_mms, subsets_mms, res_mms["e_sol"], mms_field, nx=22, ny=11, Tol_det=tol_mms_finest
    )
    ax.axvspan(0, x_int, color="#E3F2FD", alpha=0.30, zorder=1)
    ax.axvspan(x_int, Lx, color="#FFF3E0", alpha=0.30, zorder=1)
    ax.axvline(x_int, color="#D32F2F", linestyle="--", linewidth=1.8, zorder=4)
    m1 = mats_m == 1
    m2 = mats_m == 2
    ax.quiver(pts_m[m1, 0], pts_m[m1, 1], E_h_m[m1, 0], E_h_m[m1, 1],
              color="#0D47A1", scale=40.0, width=0.0045, zorder=3, label=r"$\Omega_1$ ($\varepsilon_{r1}=1.0$)")
    ax.quiver(pts_m[m2, 0], pts_m[m2, 1], E_h_m[m2, 0], E_h_m[m2, 1],
              color="#E65100", scale=40.0, width=0.0045, zorder=3, label=r"$\Omega_2$ ($\varepsilon_{r2}=4.0$)")
    ax.set_title(f"(b) MMS Vector Field $\\mathbf{{E}}^h$ ($N_y={ny_finest}$)\n4:1 Normal Jump Across $\\Gamma_{{\\mathrm{{int}}}}$", fontweight="bold")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_xlim(0, Lx); ax.set_ylim(0, Ly); ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # (c) 1D Normal & Tangential Profile across Interface
    ax = axes[2]
    y_cut = 0.25
    x_cut = np.linspace(0.05, Lx - 0.05, 80)
    x_cut = x_cut[np.abs(x_cut - x_int) > 0.02]
    Ex_num, Ey_num, Ex_ex, Ey_ex = [], [], [], []
    for xc in x_cut:
        m = 1 if xc < x_int else 2
        sub = subsets_mms[m]
        Pg = np.array([xc, y_cut])
        sel_l, _, mat_A, _ = support_nodes_vnmm_2d_6_p1(
            P=Pg, nodes_coords=sub["coords"], nodes_vectors=sub["vectors"],
            search_tree=sub["tree"], K=12, Tol_det=tol_mms_finest, adaptive=True,
        )
        sel_g = sub["indices"][sel_l]
        Phi_g = np.linalg.inv(mat_A)[0:2, :]
        Eh = Phi_g @ res_mms["e_sol"][sel_g]
        Eex = mms_field["eval_E"](xc, y_cut, m)
        Ex_num.append(Eh[0]); Ey_num.append(Eh[1])
        Ex_ex.append(Eex[0]); Ey_ex.append(Eex[1])

    ax.plot(x_cut[x_cut < x_int], np.array(Ex_ex)[x_cut < x_int], "k-", linewidth=1.8, label=r"Exact $E_x$")
    ax.plot(x_cut[x_cut > x_int], np.array(Ex_ex)[x_cut > x_int], "k-", linewidth=1.8)
    ax.plot(x_cut[::2], np.array(Ex_num)[::2], "o", color="#1565C0", markersize=4.5, label=r"VNMM $E_x^h$")
    ax.plot(x_cut, Ey_ex, "--", color="#2E7D32", linewidth=1.8, label=r"Exact $E_y$")
    ax.plot(x_cut[::2], np.array(Ey_num)[::2], "s", color="#43A047", markersize=4.0, label=r"VNMM $E_y^h$")
    ax.axvline(x_int, color="#D32F2F", linestyle="--", linewidth=1.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_xlabel("Coordinate X (m)")
    ax.set_ylabel("Field Component (V/m)")
    ax.set_title(f"(c) MMS Interface Profile ($y = {y_cut:.2f}$ m)\nNormal Jump & Tangential Trace", fontweight="bold")
    ax.legend(loc="best", fontsize=7.6, framealpha=0.92, ncol=2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    Lx, Ly, x_int = 2.0, 1.0, 1.0
    eps1, eps2 = 1.0, 4.0

    print("=" * 88)
    print("  TRUE BIMATERIAL GALERKIN PATCH TESTS & 5-LEVEL MMS (3 SEEDS, SCALE-INVARIANT TOL)")
    print("=" * 88)

    # 1A. Irrotational Patch Test (c = 0.0)
    patch_field = get_bimaterial_patch_field(eps1=eps1, eps2=eps2, x_int=x_int)
    coords_p, vecs_p, bc_p, mats_p = generate_bimaterial_cloud(
        Lx=Lx, Ly=Ly, x_int=x_int, Nx1=9, Ny=9, jitter_frac=0.05, seed=42
    )
    res_patch = solve_bimaterial_galerkin(
        coords_p, vecs_p, bc_p, mats_p, patch_field,
        Lx=Lx, Ly=Ly, x_int=x_int, eps1=eps1, eps2=eps2,
        Ncx=16, Ncy=8, gauss_pts=2, s_div=1.0, Tol_det=1e-5
    )
    print(f"\n[Patch Test A (c=0, irrotational)] Nodes: {res_patch['n_nodes']} (Free: {res_patch['n_free']}, BC: {res_patch['n_bc']})")
    print(f"  Rel L2(E)           = {res_patch['rel_L2']:.4e}")
    print(f"  Abs L2(curl E_h)    = {res_patch['rel_curl']:.4e}  (since curl E_ex = 0)")
    print(f"  Rel H_h(curl)       = {res_patch['rel_Hcurl']:.4e}")
    _, E_h_indA, E_ex_indA, err_indA, _ = evaluate_at_grid(
        coords_p, res_patch["subsets"], res_patch["e_sol"], patch_field,
        Lx=Lx, Ly=Ly, x_int=x_int, nx=30, ny=15, Tol_det=1e-5
    )
    ind_rel_A = np.linalg.norm(E_h_indA - E_ex_indA) / np.linalg.norm(E_ex_indA)
    print(f"  Indep Grid ({len(err_indA)} pts): Rel L2 = {ind_rel_A:.4e} | Max ptwise = {np.max(err_indA):.4e} V/m")

    # 1B. Rotational Patch Test (c = 1.5)
    rot_patch = get_rotational_patch_field(eps1=eps1, eps2=eps2, x_int=x_int, c_val=1.5)
    res_rot_patch = solve_bimaterial_galerkin(
        coords_p, vecs_p, bc_p, mats_p, rot_patch,
        Lx=Lx, Ly=Ly, x_int=x_int, eps1=eps1, eps2=eps2,
        Ncx=16, Ncy=8, gauss_pts=2, s_div=1.0, Tol_det=1e-5
    )
    print(f"\n[Patch Test B (c=1.5, constant curl)] Nodes: {res_rot_patch['n_nodes']} (Free: {res_rot_patch['n_free']}, BC: {res_rot_patch['n_bc']})")
    print(f"  Rel L2(E)           = {res_rot_patch['rel_L2']:.4e}")
    print(f"  Rel L2(curl E)      = {res_rot_patch['rel_curl']:.4e}")
    print(f"  Rel H_h(curl)       = {res_rot_patch['rel_Hcurl']:.4e}")
    _, E_h_indB, E_ex_indB, err_indB, _ = evaluate_at_grid(
        coords_p, res_rot_patch["subsets"], res_rot_patch["e_sol"], rot_patch,
        Lx=Lx, Ly=Ly, x_int=x_int, nx=30, ny=15, Tol_det=1e-5
    )
    ind_rel_B = np.linalg.norm(E_h_indB - E_ex_indB) / np.linalg.norm(E_ex_indB)
    print(f"  Indep Grid ({len(err_indB)} pts): Rel L2 = {ind_rel_B:.4e} | Max ptwise = {np.max(err_indB):.4e} V/m")

    # 2. Bimaterial MMS Convergence (Ny = 9, 13, 17, 25, 33; 3 seeds; h^4-scaled Tol_det)
    mms_field = get_bimaterial_mms_field(eps1=eps1, eps2=eps2, x_int=x_int)
    mms_table = []
    res_mms_last = None
    coords_mms_last = None
    tol_last = 1e-5
    seeds = [1, 42, 100]
    h0 = 1.0 / 8.0

    print("\n[MMS Convergence - 3-Seed Mean]")
    print(f"{'Ny':>4} | {'Nodes':>6} | {'Free':>6} | {'Cells':>7} | {'L2(E)':>8} | {'rL2':>5} | {'Curl':>8} | {'rC':>5} | {'Hh(curl)':>8} | {'rH':>5} | {'[[Et]]_rms':>10}")
    print("-" * 102)

    for idx, N in enumerate([9, 13, 17, 25, 33]):
        t0 = time.time()
        Ncx = 2 * (N - 1)
        Ncy = N - 1
        h = 1.0 / (N - 1)
        tol = 1e-5 * (h / h0) ** 4
        l2_s, c_s, h_s, jt_s = [], [], [], []
        last_r, last_c = None, None
        for s in seeds:
            coords, vecs, bc, mats = generate_bimaterial_cloud(
                Lx=Lx, Ly=Ly, x_int=x_int, Nx1=N, Ny=N, jitter_frac=0.05, seed=s
            )
            res = solve_bimaterial_galerkin(
                coords, vecs, bc, mats, mms_field,
                Lx=Lx, Ly=Ly, x_int=x_int, eps1=eps1, eps2=eps2,
                Ncx=Ncx, Ncy=Ncy, gauss_pts=2, s_div=1.0, Tol_det=tol
            )
            jt_rms, jt_max, sh, tot_y = measure_interface_tangential_jump(res, mats, y_pts=200, x_int=x_int, Tol_det=tol)
            l2_s.append(res["rel_L2"]); c_s.append(res["rel_curl"]); h_s.append(res["rel_Hcurl"]); jt_s.append(jt_rms)
            last_r, last_c = res, coords

        m_l2, m_c, m_h, m_jt = float(np.mean(l2_s)), float(np.mean(c_s)), float(np.mean(h_s)), float(np.mean(jt_s))
        if idx == 0:
            rL2_s = rC_s = rH_s = "---"
        else:
            prev = mms_table[-1]
            hr = np.log2((N - 1) / (prev["N"] - 1))
            rL2_s = f"{np.log2(prev['rel_L2'] / m_l2) / hr:5.2f}"
            rC_s = f"{np.log2(prev['rel_curl'] / m_c) / hr:5.2f}"
            rH_s = f"{np.log2(prev['rel_Hcurl'] / m_h) / hr:5.2f}"

        mms_table.append({
            "N": N,
            "n_nodes": last_r["n_nodes"],
            "n_free": last_r["n_free"],
            "cells": f"{Ncx}x{Ncy}",
            "rel_L2": m_l2,
            "rel_curl": m_c,
            "rel_Hcurl": m_h,
        })
        if N == 33:
            res_mms_last = last_r
            coords_mms_last = last_c
            tol_last = tol

        print(f"{N:4d} | {last_r['n_nodes']:6d} | {last_r['n_free']:6d} | {Ncx:2d}x{Ncy:<4d} | "
              f"{m_l2*100:7.2f}% | {rL2_s:>5} | "
              f"{m_c*100:7.2f}% | {rC_s:>5} | "
              f"{m_h*100:7.2f}% | {rH_s:>5} | {m_jt:10.2e} ({time.time()-t0:.1f}s)")

    hr_glob = np.log2((mms_table[-1]["N"] - 1) / (mms_table[0]["N"] - 1))
    g_l2 = np.log2(mms_table[0]["rel_L2"] / mms_table[-1]["rel_L2"]) / hr_glob
    g_c = np.log2(mms_table[0]["rel_curl"] / mms_table[-1]["rel_curl"]) / hr_glob
    g_h = np.log2(mms_table[0]["rel_Hcurl"] / mms_table[-1]["rel_Hcurl"]) / hr_glob
    print(f"\nGlobal Rates (Ny=9 -> 33): L2 = {g_l2:.2f} | Curl = {g_c:.2f} | H_h(curl) = {g_h:.2f}")

    fig_dir = ROOT_DIR / "paper" / "VNMM2D-Multimateriais" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_patch = fig_dir / "VNMM_Bimaterial_Patch_Tests.png"
    out_mms = fig_dir / "VNMM_Bimaterial_MMS_Results.png"
    plot_patch_tests(coords_p, res_patch, patch_field, res_rot_patch, rot_patch, out_patch)
    plot_mms_results(coords_mms_last, res_mms_last, mms_field, mms_table, out_mms, tol_mms_finest=tol_last)
    print(f"\nFigures saved to:\n  - {out_patch}\n  - {out_mms}")


if __name__ == "__main__":
    main()
