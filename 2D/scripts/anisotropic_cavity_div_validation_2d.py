"""
MR 02 Validation: Generalized Anisotropic Divergence Regularization
    a_div(E, v) = int_Omega w_m * div(eps_r * E) * conj(div(eps_r * v)) dOmega
with w_m = 1 / (mu_r * det(eps_r))
vs. naive scalar divergence div(E) on an anisotropic PEC cavity:
    Omega = [0, pi] x [0, 0.8*pi] m, mu_r = 1.0, eps_r = diag(1.0, 4.0).
Exact eigenvalues: lambda_{m,n} = (m/2)^2 + (n/0.8)^2.
"""

import sys
from pathlib import Path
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


def main():
    Lx, Ly = np.pi, 0.8 * np.pi
    Nx, Ny = 25, 21
    dx, dy = Lx / (Nx - 1), Ly / (Ny - 1)

    coords, vecs, is_pec = [], [], []
    for j in range(1, Ny - 1):
        for i in range(1, Nx - 1):
            coords.append([i * dx, j * dy])
            th = np.pi / 4.0 if (i + j) % 2 == 0 else 3.0 * np.pi / 4.0
            vecs.append([np.cos(th), np.sin(th)])
            is_pec.append(False)

    for i in range(Nx - 1):
        coords.append([(i + 0.5) * dx, 0.0]); vecs.append([1.0, 0.0]); is_pec.append(True)
        coords.append([(i + 0.5) * dx, Ly]);  vecs.append([1.0, 0.0]); is_pec.append(True)
    for j in range(Ny - 1):
        coords.append([0.0, (j + 0.5) * dy]); vecs.append([0.0, 1.0]); is_pec.append(True)
        coords.append([Lx, (j + 0.5) * dy]);  vecs.append([0.0, 1.0]); is_pec.append(True)

    coords = np.array(coords, dtype=float)
    vecs = np.array(vecs, dtype=float)
    is_pec = np.array(is_pec, dtype=bool)
    tree = KDTree(coords)
    tn = len(coords)

    eps_t = np.diag([1.0, 4.0])
    mu_r = 1.0
    w_m = 1.0 / (mu_r * np.linalg.det(eps_t))

    xi1, w1 = get_gauss_points_weights_1d(2)
    xe = np.linspace(0.0, Lx, Nx)
    ye = np.linspace(0.0, Ly, Ny)

    rK, cK, dKc, dKd_naive, dKd_gen, dM = [], [], [], [], [], []
    for j in range(Ny - 1):
        y0, y1 = ye[j], ye[j + 1]; dyc = y1 - y0; yc = 0.5 * (y0 + y1)
        for i in range(Nx - 1):
            x0, x1 = xe[i], xe[i + 1]; dxc = x1 - x0; xc = 0.5 * (x0 + x1)
            dj = 0.25 * dxc * dyc
            for wi, xi in zip(w1, xi1):
                xg = xc + 0.5 * dxc * xi
                for wj, eta in zip(w1, xi1):
                    yg = yc + 0.5 * dyc * eta
                    wg = wi * wj * dj
                    sel, _, A, _ = support_nodes_vnmm_2d_6_p1(
                        np.array([xg, yg]), coords, vecs, tree, K=12, Tol_det=5e-5, adaptive=True
                    )
                    B = np.linalg.inv(A)
                    Phi = B[0:2, :]
                    rot = B[4, :] - B[3, :]
                    div_E = B[2, :] + B[5, :]
                    div_D = eps_t[0, 0] * B[2, :] + eps_t[0, 1] * B[4, :] + eps_t[1, 0] * B[3, :] + eps_t[1, 1] * B[5, :]

                    ro = (1.0 / mu_r) * np.outer(rot, rot) * wg
                    do_n = (1.0 / mu_r) * np.outer(div_E, div_E) * wg
                    do_g = w_m * np.outer(div_D, div_D) * wg
                    vo = (Phi.T @ eps_t @ Phi) * wg
                    for a in range(6):
                        for b in range(6):
                            rK.append(sel[a]); cK.append(sel[b])
                            dKc.append(ro[a, b])
                            dKd_naive.append(do_n[a, b])
                            dKd_gen.append(do_g[a, b])
                            dM.append(vo[a, b])

    act = np.where(~is_pec)[0]
    def build(d):
        X = csr_matrix((d, (rK, cK)), shape=(tn, tn))[act, :][:, act].toarray()
        return 0.5 * (X + X.T)

    Kc, Kd_naive, Kd_gen, M = build(dKc), build(dKd_naive), build(dKd_gen), build(dM)
    exact = np.array([0.25, 1.0, 1.5625, 1.8125, 2.25, 2.5625])
    names = ["TE(1,0)", "TE(2,0)", "TE(0,1)", "TE(1,1)", "TE(3,0)", "TE(2,1)"]
    s_div = 2.0

    print(f"Anisotropic PEC Cavity [0, pi] x [0, 0.8*pi], eps_r = diag(1, 4), N={tn} (act={len(act)}), s_div={s_div}")
    for label, Kd in [("Naive div(E)", Kd_naive), ("Generalized div(eps_r E)", Kd_gen)]:
        vals, vecs_e = la.eigh(Kc + s_div * Kd, M)
        phys, rejected = [], []
        for k in range(len(vals)):
            if vals[k] < 1e-4:
                continue
            v = vecs_e[:, k]
            ec = float(v @ Kc @ v)
            ed = float(v @ Kd @ v)
            rd = ed / max(ec + ed, 1e-15) * 100.0
            if rd < 5.0:
                phys.append((vals[k], rd))
            else:
                if vals[k] <= 3.5:
                    rejected.append((vals[k], rd))
            if len(phys) >= 6 and vals[k] > 3.5:
                break
        print(f"\n--- {label} (rejected in [1e-4, 3.5]: {len(rejected)}) ---")
        errs = []
        for i in range(6):
            lam_num, rd = phys[i]
            err = abs(lam_num - exact[i]) / exact[i] * 100.0
            errs.append(err)
            print(f"  {names[i]}: exact={exact[i]:7.4f} | VNMM={lam_num:7.4f} | err={err:6.2f}% | Rdiv={rd:5.2f}%")
        print(f"  Mean 6-mode error: {np.mean(errs):.2f}% | max Rdiv: {max(x[1] for x in phys):.2f}%")


if __name__ == "__main__":
    main()
