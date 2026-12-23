"""
Quad-Junction cavity (Section 5.3) - single consistent configuration for:
  1. Regular validation (eta = 0%, Approach A)
  2. Jitter study (eta = 0%, 25%, 50%) at Nq = 12 (624 nodes)
  3. Refinement study (Nq = 12, 16, 20) at eta = 25%
Approaches: (A) orthogonal +-45 deg, (B) random theta ~ U(0, 2pi); 3 seeds.

Configuration: s_div = 5.5, normal-flux jump penalty c_jump = 1.0, background grid 2Nq x 2Nq,
Gauss 3x3, Tol_det = tb * (h / h12)^4. Reported eigenvalue = eigenvalue of the full
regularized system (Kc + s_div Kd) e = lambda M e; physical modes filtered by R_div = E_div/E_curl < 5%.
"""

import os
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
from scripts.quad_junction_jitter_study_2d import generate_quad_junction_cloud, EPS_MAP
from scripts.support_nodes_vnmm_2d_6_p1 import support_nodes_vnmm_2d_6_p1
from src.gauss_quadrature_2d import get_gauss_points_weights_1d

S_DIV = 6.5
C_JUMP = 1.0
TB = {"A": 4e-5, "B": 6e-5}
SEEDS = [1, 100, 2024]
BRAIN_FIG = Path(r"C:\Users\DELL\.gemini\antigravity\brain\a3134df3-a717-4de7-93da-9b58b1d1574f\figures")
PAPER_FIG = ROOT_DIR / "paper" / "VNMM2D-Multimateriais" / "figures"


def solve(coords, vectors, is_pec, tags, Nq, tb):
    h = 1.0 / Nq
    tol = tb * (h / (1.0 / 12.0)) ** 4
    tn = len(coords)
    qvis = {1: ["Q1", "H_L", "V_T"], 2: ["Q2", "H_R", "V_T"], 3: ["Q3", "H_L", "V_B"], 4: ["Q4", "H_R", "V_B"]}
    subs = {}
    for q in [1, 2, 3, 4]:
        m = np.isin(tags, qvis[q])
        subs[q] = {"idx": np.where(m)[0], "c": coords[m], "v": vectors[m], "t": KDTree(coords[m])}
    Nc = 2 * Nq
    xe = np.linspace(-1, 1, Nc + 1)
    xi1, w1 = get_gauss_points_weights_1d(3)
    rK, cK, dKc, dKd_v, dM = [], [], [], [], []
    rJ, cJ, dJ = [], [], []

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
                            dKc.append(ro[a, b]); dKd_v.append(do[a, b]); dM.append(vo[a, b])

    s_edges = np.linspace(0.0, 1.0, Nq + 1)
    specs = [("V", 1, 1, 2, np.array([1.0, 0.0])), ("V", -1, 3, 4, np.array([1.0, 0.0])),
             ("H", -1, 3, 1, np.array([0.0, 1.0])), ("H", 1, 4, 2, np.array([0.0, 1.0]))]
    for orient, sgn, qA, qB, nvec in specs:
        eA, eB = EPS_MAP[qA], EPS_MAP[qB]; e_avg2 = (0.5 * (eA + eB)) ** 2
        sA, sB = subs[qA], subs[qB]
        for ks in range(Nq):
            s0, s1 = s_edges[ks], s_edges[ks + 1]; ds = s1 - s0; sc = 0.5 * (s0 + s1)
            for wi, xi in zip(w1, xi1):
                sp = sc + 0.5 * ds * xi
                P = np.array([0.0, sgn * sp]) if orient == "V" else np.array([sgn * sp, 0.0])
                w1d = C_JUMP * (0.5 * ds * wi) / (h * e_avg2)
                selA, _, AA, _ = support_nodes_vnmm_2d_6_p1(P, sA["c"], sA["v"], sA["t"], K=12, Tol_det=tol, adaptive=True)
                selB, _, AB, _ = support_nodes_vnmm_2d_6_p1(P, sB["c"], sB["v"], sB["t"], K=12, Tol_det=tol, adaptive=True)
                ids = np.concatenate([sA["idx"][selA], sB["idx"][selB]])
                jv = np.concatenate([eA * (nvec @ np.linalg.inv(AA)[0:2, :]), -eB * (nvec @ np.linalg.inv(AB)[0:2, :])])
                jm = np.outer(jv, jv) * w1d
                for a in range(12):
                    for b in range(12):
                        rJ.append(ids[a]); cJ.append(ids[b]); dJ.append(jm[a, b])

    Kc = csr_matrix((dKc, (rK, cK)), shape=(tn, tn))
    Kd = csr_matrix((dKd_v + dJ, (rK + rJ, cK + cJ)), shape=(tn, tn))
    M = csr_matrix((dM, (rK, cK)), shape=(tn, tn))
    idx = np.where(~is_pec)[0]
    sym = lambda X: 0.5 * (X[idx, :][:, idx].toarray() + X[idx, :][:, idx].toarray().T)
    Kr, Kdr, Mr = sym(Kc), sym(Kd), sym(M)
    vals, vecs = la.eigh(Kr + S_DIV * Kdr, Mr)
    lams, rdivs = [], []
    for k in range(len(vals)):
        if vals[k] <= 0.05:
            continue
        v = vecs[:, k]
        ec = float(v @ Kr @ v); ed = float(v @ Kdr @ v)
        rd = ed / max(ec, 1e-15) * 100.0
        if rd < 5.0:
            lams.append(vals[k]); rdivs.append(rd)
        if len(lams) >= 6:
            break
    return np.array(lams), np.array(rdivs), tn, len(idx)


def run_case(Nq, jf, rdir, key, fem_vals):
    seeds = [1] if (key == "A" and jf == 0.0) else SEEDS
    L, E, R = [], [], []
    for s in seeds:
        c, v, p, tg = generate_quad_junction_cloud(Nq=Nq, jitter_frac=jf, seed=s, random_dirs=rdir)
        lams, rd, tn, na = solve(c, v, p, tg, Nq, TB[key])
        if len(lams) < 6:
            raise RuntimeError(f"Only {len(lams)} physical modes found (Nq={Nq}, eta={jf}, {key}, seed={s})")
        L.append(lams); E.append(np.abs(lams - fem_vals) / fem_vals * 100.0); R.append(rd)
    L, E, R = np.array(L), np.array(E), np.array(R)
    per_seed_mean = E.mean(axis=1)
    return {"lams": L.mean(0), "errs": E.mean(0), "rdiv": R.mean(0), "rdiv_max": float(R.max()),
            "mean": float(per_seed_mean.mean()), "std": float(per_seed_mean.std()), "N": tn, "act": na}


def plot_three(xvals, xlabel, xticks, title_a, res_A, res_B, fem_vals, fname, xlim):
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm"})
    x = np.asarray(xvals, dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.6))
    ax = axes[0]
    dodge = 0.012 * (xlim[1] - xlim[0])
    mA = [r["mean"] for r in res_A]; sA = [r["std"] for r in res_A]
    mB = [r["mean"] for r in res_B]; sB = [r["std"] for r in res_B]
    ax.errorbar(x - dodge, mA, yerr=sA, fmt="-o", color="#0D47A1", lw=2.2, ms=7, capsize=4,
                label=r"(A) Orthogonal $\pm 45^\circ$ (6-mode mean)")
    ax.errorbar(x + dodge, mB, yerr=sB, fmt="--s", color="#C62828", lw=2.2, ms=7, capsize=4,
                label=r"(B) Random $\theta_i \sim \mathcal{U}(0,2\pi)$ (6-mode mean)")
    bb = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85)
    for i in range(len(x)):
        xa = (-36, -15) if i == len(x) - 1 else (8, -14)
        xb = (-38, 8) if i == len(x) - 1 else (8, 6)
        ax.annotate(f"{mA[i]:.2f}%", (x[i] - dodge, mA[i]), textcoords="offset points", xytext=xa,
                    fontsize=8.6, fontweight="bold", color="#0D47A1", bbox=bb)
        ax.annotate(f"{mB[i]:.2f}%", (x[i] + dodge, mB[i]), textcoords="offset points", xytext=xb,
                    fontsize=8.6, fontweight="bold", color="#C62828", bbox=bb)
    ax.set_title(title_a, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel); ax.set_ylabel("Relative Eigenvalue Error (%)")
    ax.set_xticks(xticks); ax.set_xlim(*xlim); ax.set_ylim(0, max(max(np.array(mB) + np.array(sB)), max(mA)) * 1.30)
    ax.grid(True, ls=":", alpha=0.65); ax.legend(loc="upper right", fontsize=8.3, framealpha=0.92)

    cols = ["#D32F2F", "#1565C0", "#2E7D32", "#6A1B9A", "#EF6C00", "#00838F"]
    mks = ["o", "s", "^", "D", "v", "P"]
    ymax = max(max(r["errs"].max() for r in res_A), max(r["errs"].max() for r in res_B)) * 1.28
    for ax, res, lab in [(axes[1], res_A, r"Approach (A): Orthogonal $\pm 45^\circ$"),
                         (axes[2], res_B, r"Approach (B): Random Directors $\mathcal{U}(0,2\pi)$")]:
        E = np.array([r["errs"] for r in res])
        for m in range(6):
            ax.plot(x, E[:, m], marker=mks[m], color=cols[m], lw=1.7, ms=6,
                    label=f"Mode {m+1} ($\\lambda_{m+1}={fem_vals[m]:.3f}$)")
        ax.plot(x, [r["mean"] for r in res], "k--*", lw=2.2, ms=8, label="6-Mode Mean Error")
        ax.set_title(("(b) " if ax is axes[1] else "(c) ") + "Per-Mode Error\n" + lab, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel); ax.set_ylabel("Relative Eigenvalue Error (%)")
        ax.set_xticks(xticks); ax.set_xlim(*xlim); ax.set_ylim(0, ymax)
        ax.grid(True, ls=":", alpha=0.65); ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)
    plt.tight_layout()
    out_dirs = [PAPER_FIG] + ([BRAIN_FIG] if (os.name == "nt" and BRAIN_FIG.exists()) else [])
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / fname, dpi=250, bbox_inches="tight")
        print("Saved:", d / fname)
    plt.close(fig)


def fmt(r):
    return (f"N={r['N']} (Act {r['act']}) | lams={np.round(r['lams'], 6)} | errs={np.round(r['errs'], 2)} | "
            f"Rdiv={np.round(r['rdiv'], 2)} (max {r['rdiv_max']:.2f}%) | mean={r['mean']:.2f}+-{r['std']:.2f}%")


def main():
    fem_vals = solve_fem_hz_quad_junction(N=100, eps_map=EPS_MAP, num_modes=6)
    print("FEM Hz ref:", np.round(fem_vals, 6))
    jit = {"A": [], "B": []}
    ref = {"A": [], "B": []}
    for key, rdir in [("A", False), ("B", True)]:
        print(f"\n=== Approach {key}: JITTER (Nq=12) ===")
        for jf in [0.0, 0.25, 0.50]:
            t0 = time.time(); r = run_case(12, jf, rdir, key, fem_vals); jit[key].append(r)
            print(f"eta={int(jf*100):2d}% | {fmt(r)} ({time.time()-t0:.1f}s)")
        print(f"=== Approach {key}: REFINEMENT (eta=25%) ===")
        for Nq in [12, 16, 20]:
            t0 = time.time()
            r = jit[key][1] if Nq == 12 else run_case(Nq, 0.25, rdir, key, fem_vals)
            ref[key].append(r)
            print(f"Nq={Nq} | {fmt(r)} ({time.time()-t0:.1f}s)")

    plot_three([0, 25, 50], r"Nodal Jitter $\eta$ (%)", [0, 25, 50],
               "(a) Mean Eigenvalue Error vs. Jitter\n" + r"($N = 624$ Nodes, Mean $\pm$ Std, $R_{\mathrm{div}} < 5\%$)",
               jit["A"], jit["B"], fem_vals, "VNMM_Quad_Junction_Jitter_Error.png", (-5, 55))
    Ns = [r["N"] for r in ref["A"]]
    plot_three(Ns, r"Number of Nodes ($N$)", Ns,
               "(a) Mean Eigenvalue Error vs. Nodes\n" + r"(Jitter $\eta = 25\%$, Mean $\pm$ Std, 3 Seeds)",
               ref["A"], ref["B"], fem_vals, "VNMM_Quad_Junction_Refinement_Error.png", (500, 1800))


if __name__ == "__main__":
    main()
