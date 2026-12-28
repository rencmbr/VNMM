"""
Bimaterial Anisotropic Waveguide with Internal Circular PEC Cylinders (Section V-D):
Exact boundary-conforming polar integration (4 angular sectors per 2x2 square subdomain)
combined with cylinder-distance weighted divergence regularization:
    w_cyl(d_cyl) = min(1.0, (d_cyl / r_0)^(2 * gamma)),   d_cyl = rho - R_cyl

Demonstrates that:
  1. Eliminating Cartesian cut cells alone (exact polar integration with w_cyl == 1)
     still suffers from curved-boundary nodal locking of the linear P1 basis.
  2. Combining exact polar integration with cylinder-distance radial weighting
     recovers all 5 strictly positive TE cutoff modes autonomously under R_div < 8%
     (and R_div < 5% on M1 eta=0% and all 3 seeds of M2 eta=25%) with s_div = 6.0,
     cleanly rejecting both the 2 topological TEM harmonic modes and spurious
     gradient modes.
"""

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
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
from scripts.circ_guide_jitter_refinement_2d import generate_circ_cloud, REF_LAMBDAS
from src.gauss_quadrature_2d import get_gauss_points_weights_1d

R_CYL = 1.0 / 3.0
MU_MAP = {1: 1.0, 2: 3.0}
EPS_MAP = {
    1: np.array([[1.0, 0.0], [0.0, 2.0]], dtype=complex),
    2: np.array([[3.0, -2j], [2j, 8.0]], dtype=complex),
}
WM_MAP = {
    m: 1.0 / (MU_MAP[m] * float(np.real(np.linalg.det(EPS_MAP[m]))))
    for m in [1, 2]
}
BAND_MAX = 0.75
SEEDS = [1, 100, 2024]

FIG_OUT = ROOT_DIR / "paper" / "VNMM2D-Multimateriais" / "figures" / "VNMM_Circ_Guide_Polar_Weighted.png"


def assemble_polar(
    coords,
    vectors,
    is_pec,
    mat_ids,
    n_theta_sec=10,
    n_rho=10,
    gp=2,
    tol_hat=0.5,
    gamma=2.0,
    r0=0.55,
):
    """
    Assemble K_curl, K_div (with generalized div(eps_r E) * w_m * w_cyl), and M
    using exact boundary-conforming polar integration on each 2x2 square subdomain.
    """
    t0 = time.time()
    N = len(coords)
    subsets = {}
    for m in [1, 2]:
        cand = np.where((mat_ids == m) | (mat_ids == 0))[0]
        subsets[m] = {
            "idx": cand,
            "c": coords[cand],
            "v": vectors[cand],
            "tree": KDTree(coords[cand]),
        }

    xi1, w1 = get_gauss_points_weights_1d(gp)
    sectors = [
        (-0.25 * np.pi, 0.25 * np.pi),
        (0.25 * np.pi, 0.75 * np.pi),
        (0.75 * np.pi, 1.25 * np.pi),
        (1.25 * np.pi, 1.75 * np.pi),
    ]
    rho_frac = np.linspace(0.0, 1.0, n_rho + 1)

    rK, cK, dKc, dKd, dM = [], [], [], [], []
    area_tot = 0.0
    n_fallback = 0

    for m, x_center in [(1, -1.0), (2, 1.0)]:
        sub = subsets[m]
        mu_r = MU_MAP[m]
        eps = EPS_MAP[m]
        wm = WM_MAP[m]
        for th_a, th_b in sectors:
            th_edges = np.linspace(th_a, th_b, n_theta_sec + 1)
            for it in range(n_theta_sec):
                t_0, t_1 = th_edges[it], th_edges[it + 1]
                dt = t_1 - t_0
                tc = 0.5 * (t_0 + t_1)
                for ir in range(n_rho):
                    f0, f1 = rho_frac[ir], rho_frac[ir + 1]
                    df = f1 - f0
                    fc = 0.5 * (f0 + f1)
                    for wi, xi in zip(w1, xi1):
                        th = tc + 0.5 * dt * xi
                        ct, st = np.cos(th), np.sin(th)
                        rmax = 1.0 / max(abs(ct), abs(st))
                        dr_span = rmax - R_CYL
                        for wj, eta in zip(w1, xi1):
                            frac = fc + 0.5 * df * eta
                            rho = R_CYL + frac * dr_span
                            wg = wi * wj * rho * dr_span * (0.25 * dt * df)
                            area_tot += wg

                            Pg = np.array([x_center + rho * ct, rho * st])
                            dists, _ = sub["tree"].query(Pg, k=6)
                            h_loc = float(np.mean(dists))
                            sel, det_A, A, _ = support_nodes_vnmm_2d_6_p1(
                                Pg, sub["c"], sub["v"],
                                search_tree=sub["tree"],
                                K=14, Tol_det=tol_hat * (h_loc ** 4),
                                adaptive=True,
                            )
                            if sel is None or det_A < 1e-18:
                                n_fallback += 1
                                continue
                            sg = sub["idx"][sel]
                            B = np.linalg.inv(A)
                            Phi = B[0:2, :]
                            rot = B[4, :] - B[3, :]
                            divD = (
                                eps[0, 0] * B[2, :]
                                + eps[0, 1] * B[4, :]
                                + eps[1, 0] * B[3, :]
                                + eps[1, 1] * B[5, :]
                            )
                            d_cyl = rho - R_CYL
                            w_cyl = 1.0 if gamma is None else min(1.0, (d_cyl / r0) ** (2.0 * gamma))
                            ro = (1.0 / mu_r) * np.outer(rot, rot) * wg
                            do = wm * w_cyl * np.outer(divD.conj(), divD) * wg
                            mo = (Phi.T @ eps @ Phi) * wg

                            for a in range(6):
                                Ia = sg[a]
                                for b in range(6):
                                    Ib = sg[b]
                                    rK.append(Ia); cK.append(Ib)
                                    dKc.append(ro[a, b])
                                    dKd.append(do[a, b])
                                    dM.append(mo[a, b])

    act = np.where(~is_pec)[0]

    def bld(d):
        X = csr_matrix((d, (rK, cK)), shape=(N, N), dtype=complex)[act, :][:, act].toarray()
        return 0.5 * (X + X.conj().T)

    exact_area = 8.0 - 2.0 * np.pi * (R_CYL ** 2)
    meta = {
        "n_nodes": int(N),
        "n_active": int(len(act)),
        "area_computed": float(area_tot),
        "area_exact": float(exact_area),
        "area_err": float(abs(area_tot - exact_area)),
        "n_fallback": int(n_fallback),
        "assembly_s": float(time.time() - t0),
    }
    return bld(dKc), bld(dKd), bld(dM), meta


def eval_modes(Kc, Kd, M, s_div, rdiv_thresh=8.0, band_max=BAND_MAX):
    vals, vecs = la.eigh(Kc + s_div * Kd, M)
    pos = vals > 1e-4
    pv, pvec = vals[pos], vecs[:, pos]
    bm = pv <= band_max
    bv, bvec = pv[bm], pvec[:, bm]

    rds = np.empty(len(bv), dtype=float)
    for k in range(len(bv)):
        v = bvec[:, k]
        ec = float(np.real(v.conj() @ (Kc @ v)))
        ed = float(np.real(v.conj() @ (Kd @ v)))
        rds[k] = (ed / (ec + ed) * 100.0) if (ec + ed) > 0.0 else 100.0

    acc_m = rds < rdiv_thresh
    acc_v, acc_r = bv[acc_m], rds[acc_m]
    rej_v, rej_r = bv[~acc_m], rds[~acc_m]
    n_acc_5 = int(np.sum(rds < 5.0))

    if len(acc_v) == 5:
        errs = np.abs(acc_v - REF_LAMBDAS) / REF_LAMBDAS * 100.0
        vals_out = [float(x) for x in acc_v]
        errs_out = [float(x) for x in errs]
        mean_out = float(np.mean(errs))
    else:
        vals_out = [float(x) for x in acc_v]
        errs_out = None
        mean_out = None

    return {
        "s_div": float(s_div),
        "rdiv_thresh": float(rdiv_thresh),
        "n_raw": int(len(bv)),
        "n_acc": int(len(acc_v)),
        "n_rej": int(len(rej_v)),
        "n_acc_5": n_acc_5,
        "max_rdiv_acc": float(np.max(acc_r)) if len(acc_r) else None,
        "min_rdiv_rej": float(np.min(rej_r)) if len(rej_r) else None,
        "all_pairs": [(float(v), float(r)) for v, r in zip(bv, rds)],
        "acc_pairs": [(float(v), float(r)) for v, r in zip(acc_v, acc_r)],
        "rej_pairs": [(float(v), float(r)) for v, r in zip(rej_v, rej_r)],
        "vals": vals_out,
        "errs": errs_out,
        "mean_err": mean_out,
    }


def summarize_seeds(label, seed_runs):
    n_nodes = seed_runs[0]["meta"]["n_nodes"]
    n_act = seed_runs[0]["meta"]["n_active"]
    raws = [r["n_raw"] for r in seed_runs]
    accs = [r["n_acc"] for r in seed_runs]
    rejs = [r["n_rej"] for r in seed_runs]
    accs5 = [r["n_acc_5"] for r in seed_runs]
    max_a = max(r["max_rdiv_acc"] for r in seed_runs if r["max_rdiv_acc"] is not None)
    min_r = min(r["min_rdiv_rej"] for r in seed_runs if r["min_rdiv_rej"] is not None)
    vals_mat = np.array([r["vals"] for r in seed_runs], dtype=float)
    errs_mat = np.array([r["errs"] for r in seed_runs], dtype=float)
    means = np.array([r["mean_err"] for r in seed_runs], dtype=float)
    return {
        "label": label,
        "n_nodes": int(n_nodes),
        "n_active": int(n_act),
        "n_raw_min": int(min(raws)),
        "n_raw_max": int(max(raws)),
        "n_acc_list": accs,
        "n_acc_5_list": accs5,
        "n_rej_min": int(min(rejs)),
        "n_rej_max": int(max(rejs)),
        "max_rdiv_acc": float(max_a),
        "min_rdiv_rej": float(min_r),
        "vals_mean": [float(x) for x in np.mean(vals_mat, axis=0)],
        "vals_std": [float(x) for x in np.std(vals_mat, axis=0)],
        "errs_mean": [float(x) for x in np.mean(errs_mat, axis=0)],
        "errs_std": [float(x) for x in np.std(errs_mat, axis=0)],
        "mean_err": float(np.mean(means)),
        "mean_err_std": float(np.std(means)),
    }


def fmt(label, meta, res):
    ma = f"{res['max_rdiv_acc']:5.2f}%" if res["max_rdiv_acc"] is not None else "   —  "
    mr = f"{res['min_rdiv_rej']:5.2f}%" if res["min_rdiv_rej"] is not None else "   —  "
    if res["errs"] is not None:
        mstr = " ".join(f"{v:.4f}({e:4.1f}%)" for v, e in zip(res["vals"], res["errs"]))
        me = f"{res['mean_err']:5.2f}%"
    else:
        mstr = str([(round(v, 4), round(r, 1)) for v, r in res.get("rej_pairs", [])[:4]])
        me = "  N/A "
    return (
        f"{label:<30} | N={meta['n_nodes']:4d}({meta['n_active']:4d}) | "
        f"raw={res['n_raw']:2d} acc={res['n_acc']}(@5={res['n_acc_5']}) rej={res['n_rej']:2d} | "
        f"Rd={ma}/{mr} | {mstr} | mean={me}"
    )


def plot_polar_results(m2_unwt, m2_wt, eta0_pts, eta25_pts, gamma=2.0, r0=0.55, out_path=FIG_OUT):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.1,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.6), gridspec_kw={"width_ratios": [1.22, 1.08, 1.0]})

    # --- Panel (a): Boundary-conforming polar integration mesh shaded by w_cyl(d_cyl) ---
    ax = axes[0]
    sectors = [
        (-0.25 * np.pi, 0.25 * np.pi),
        (0.25 * np.pi, 0.75 * np.pi),
        (0.75 * np.pi, 1.25 * np.pi),
        (1.25 * np.pi, 1.75 * np.pi),
    ]
    n_theta_sec, n_rho = 10, 10
    rho_frac = np.linspace(0.0, 1.0, n_rho + 1)
    verts, wvals = [], []
    for x_center in (-1.0, 1.0):
        for th_a, th_b in sectors:
            th_edges = np.linspace(th_a, th_b, n_theta_sec + 1)
            for it in range(n_theta_sec):
                t0, t1 = th_edges[it], th_edges[it + 1]
                tc = 0.5 * (t0 + t1)
                rm0 = 1.0 / max(abs(np.cos(t0)), abs(np.sin(t0)))
                rm1 = 1.0 / max(abs(np.cos(t1)), abs(np.sin(t1)))
                rmc = 1.0 / max(abs(np.cos(tc)), abs(np.sin(tc)))
                for ir in range(n_rho):
                    f0, f1 = rho_frac[ir], rho_frac[ir + 1]
                    fc = 0.5 * (f0 + f1)
                    r00 = R_CYL + f0 * (rm0 - R_CYL)
                    r01 = R_CYL + f0 * (rm1 - R_CYL)
                    r11 = R_CYL + f1 * (rm1 - R_CYL)
                    r10 = R_CYL + f1 * (rm0 - R_CYL)
                    poly = [
                        (x_center + r00 * np.cos(t0), r00 * np.sin(t0)),
                        (x_center + r01 * np.cos(t1), r01 * np.sin(t1)),
                        (x_center + r11 * np.cos(t1), r11 * np.sin(t1)),
                        (x_center + r10 * np.cos(t0), r10 * np.sin(t0)),
                    ]
                    verts.append(poly)
                    d_c = fc * (rmc - R_CYL)
                    wvals.append(min(1.0, (d_c / r0) ** (2.0 * gamma)))

    pc = PolyCollection(
        verts, array=np.array(wvals), cmap="YlGnBu",
        edgecolors="#2f4f4f", linewidths=0.22, clim=(0.0, 1.0),
    )
    ax.add_collection(pc)

    # Outer PEC shield, internal PEC cylinders, and material interface
    ax.plot([-2, 2, 2, -2, -2], [-1, -1, 1, 1, -1], color="black", lw=1.8, zorder=5)
    ax.plot([0, 0], [-1, 1], color="#c62828", ls="--", lw=1.6, zorder=6, label="Interface $x=0$")
    th_c = np.linspace(0, 2 * np.pi, 200)
    for xc in (-1.0, 1.0):
        ax.fill(xc + R_CYL * np.cos(th_c), R_CYL * np.sin(th_c), facecolor="#d9d9d9", edgecolor="black", lw=1.3, zorder=6)
        ax.text(xc, 0.0, "PEC", ha="center", va="center", fontsize=7.6, fontweight="bold", zorder=7)

    # Sector boundaries (dashed thin white/dark lines)
    for xc in (-1.0, 1.0):
        for ang in (-0.25 * np.pi, 0.25 * np.pi, 0.75 * np.pi, 1.25 * np.pi):
            rm = 1.0 / max(abs(np.cos(ang)), abs(np.sin(ang)))
            ax.plot(
                [xc + R_CYL * np.cos(ang), xc + rm * np.cos(ang)],
                [R_CYL * np.sin(ang), rm * np.sin(ang)],
                color="#111111", ls=":", lw=0.75, alpha=0.8, zorder=5,
            )

    ax.text(-1.0, 0.78, r"$\Omega_1$", ha="center", va="center", fontsize=9.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.8), zorder=7)
    ax.text(1.0, 0.78, r"$\Omega_2$", ha="center", va="center", fontsize=9.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.8), zorder=7)

    ax.set_xlim(-2.12, 2.12)
    ax.set_ylim(-1.14, 1.14)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ [m]")
    ax.set_ylabel("$y$ [m]")
    ax.set_title("(a) Células Polares e Peso $w_{\\mathrm{cyl}}(d_{\\mathrm{cyl}})$")
    cbar = fig.colorbar(pc, ax=ax, orientation="horizontal", pad=0.18, fraction=0.055, aspect=28)
    cbar.set_label(r"$w_{\mathrm{cyl}}(d_{\mathrm{cyl}}) = \min(1,(d_{\mathrm{cyl}}/r_0)^4)$", fontsize=8.3)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])

    # --- Panel (b): Autonomous spectral separation on M2 (N=1367, eta=0%, s_div=6.0) ---
    ax = axes[1]
    ax.axhspan(0.0, 8.0, color="#c8e6c9", alpha=0.45, zorder=0, label=r"Banda aceita ($R_{\mathrm{div}} < 8\%$)")
    ax.axhline(8.0, color="#c62828", ls="--", lw=1.25, zorder=2)
    for k, lref in enumerate(REF_LAMBDAS):
        ax.axvline(lref, color="#777777", ls=":", lw=1.0, zorder=1,
                   label="FEM Ref." if k == 0 else None)

    uw_v = [p[0] for p in m2_unwt["all_pairs"]]
    uw_r = [p[1] for p in m2_unwt["all_pairs"]]
    ac_v = [p[0] for p in m2_wt["acc_pairs"]]
    ac_r = [p[1] for p in m2_wt["acc_pairs"]]
    rj_v = [p[0] for p in m2_wt["rej_pairs"]]
    rj_r = [p[1] for p in m2_wt["rej_pairs"]]

    ax.scatter(uw_v, uw_r, marker="s", s=38, color="#e65100", edgecolor="white", linewidths=0.5,
               zorder=4, label=r"Sem peso ($w_{\mathrm{cyl}}\equiv 1$)")
    ax.scatter(rj_v, rj_r, marker="^", s=40, facecolors="none", edgecolors="#555555", linewidths=1.1,
               zorder=4, label=r"Rejeitados ($w_{\mathrm{cyl}}$)")
    ax.scatter(ac_v, ac_r, marker="o", s=46, color="#1565c0", edgecolor="white", linewidths=0.6,
               zorder=5, label=r"TE aceitos ($w_{\mathrm{cyl}}$, 5/5)")

    ax.set_xlim(-0.018, BAND_MAX + 0.018)
    ax.set_ylim(0.0, 39.0)
    ax.set_xlabel(r"Autovalor $\lambda = k_c^2$")
    ax.set_ylabel(r"Razão de divergência $R_{\mathrm{div}}$ (%)")
    ax.set_title(r"(b) Separação Espectral ($M_2$, $N=1.367$, $\eta=0\%$)")
    ax.grid(True, ls="--", alpha=0.28)
    ax.legend(
        loc="upper center", ncol=2, frameon=True, facecolor="white",
        framealpha=0.94, borderpad=0.35, labelspacing=0.28, columnspacing=0.9,
        fontsize=7.6,
    )

    # --- Panel (c): Convergence vs node count N (s_div=6.0, R_div < 8%) ---
    ax = axes[2]
    n0 = [p["n"] for p in eta0_pts]
    e0 = [p["err"] for p in eta0_pts]
    n25 = [p["n"] for p in eta25_pts]
    e25 = [p["err"] for p in eta25_pts]
    s25 = [p["std"] for p in eta25_pts]

    ax.plot(n0, e0, "-o", color="#1565c0", lw=2.0, markersize=6.8,
            label=r"$\eta = 0\%$ (5/5 em $R_{\mathrm{div}}<8\%$)")
    ax.errorbar(n25, e25, yerr=s25, fmt="--s", color="#d84315", lw=1.8, markersize=6.2,
                capsize=4.2, elinewidth=1.4, label=r"$\eta = 25\%$ (3 sem., $\pm 1\sigma$)")

    for x, y in zip(n0, e0):
        dy = -1.05 if x == 1367 else -0.88
        ax.annotate(f"{y:.2f}%", (x, y), xytext=(0, dy * 12), textcoords="offset points",
                    ha="center", va="center", fontsize=8.1, color="#0d47a1", fontweight="bold")
    for x, y, s in zip(n25, e25, s25):
        ax.annotate(f"{y:.2f}±{s:.2f}%", (x, y + s), xytext=(0, 9), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.9, color="#bf360c", fontweight="bold")

    ax.set_xticks([987, 1169, 1367])
    ax.set_xticklabels(["987\n($M_1$)", "1.169\n($M_{1.5}$)", "1.367\n($M_2$)"])
    ax.set_xlim(925, 1435)
    ax.set_ylim(0.0, 11.4)
    ax.set_xlabel("Número de nós ($N$)")
    ax.set_ylabel(r"Erro médio relativo em $\lambda$ (%)")
    ax.set_title(r"(c) Convergência Autônoma ($s_{\mathrm{div}}=6.0$)")
    ax.grid(True, ls="--", alpha=0.32)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, borderpad=0.35)
    ax.text(
        1060, 1.55,
        "Modos $M_2$ ($\\eta=0\\%$):\n1.3%–2.6%",
        fontsize=7.7, ha="center", va="center", color="#333333",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f5f5f5", edgecolor="#bdbdbd", lw=0.75),
    )

    plt.tight_layout(w_pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to: {out_path}")


def main():
    results = {
        "ref_lambdas": [float(x) for x in REF_LAMBDAS],
        "band_max": BAND_MAX,
        "params": dict(gamma=2.0, r0=0.55, s_div=6.0, rdiv_thresh=8.0, tol_hat=0.5, n_theta_sec=10, n_rho=10, gp=2),
        "runs": [],
        "summaries": {},
    }

    cloud_defs = {
        "M1":   dict(Nx1=21, Nx2=21, Ny=21, N_circle=40, ring_offsets=[0.05, 0.11, 0.18], n_ring_ang=40),
        "M1.5": dict(Nx1=23, Nx2=23, Ny=23, N_circle=44, ring_offsets=[0.045, 0.10, 0.165], n_ring_ang=44),
        "M2":   dict(Nx1=25, Nx2=25, Ny=25, N_circle=48, ring_offsets=[0.04, 0.09, 0.15], n_ring_ang=48),
    }

    print("=" * 142)
    print("  CIRCULAR PEC WAVEGUIDE: EXACT POLAR INTEGRATION + CYLINDER-DISTANCE WEIGHTING (SPURIOUS-FREE, s_div = 6.0, R_div < 8%)")
    print("=" * 142)

    # 1. Unweighted controls (w_cyl == 1, s_div = 6.0, eta = 0%) on M1 and M2
    unwt_map = {}
    for cname in ("M1", "M2"):
        c, v, p, m = generate_circ_cloud(**cloud_defs[cname], jitter_frac=0.0, seed=1, random_dirs=False)
        Kc, Kd, M, meta = assemble_polar(c, v, p, m, gamma=None, r0=0.55)
        if cname == "M1":
            print(
                f"Area check (M1): computed={meta['area_computed']:.8f}, "
                f"exact={meta['area_exact']:.8f}, err={meta['area_err']:.2e}, fb={meta['n_fallback']}"
            )
        res = eval_modes(Kc, Kd, M, s_div=6.0, rdiv_thresh=8.0, band_max=BAND_MAX)
        res.update({"label": f"{cname} Polar Unwt (w=1) s=6", "meta": meta})
        results["runs"].append(res)
        unwt_map[cname] = res
        print(fmt(res["label"], meta, res))

    # 2. Weighted M1, M1.5, M2 (eta = 0%, gamma = 2.0, r0 = 0.55, s_div = 6.0)
    print("\n--- Weighted polar (gamma=2.0, r0=0.55, s_div=6.0, R_div < 8%) ---")
    wt0_map = {}
    for cname in ("M1", "M1.5", "M2"):
        c, v, p, m = generate_circ_cloud(**cloud_defs[cname], jitter_frac=0.0, seed=1, random_dirs=False)
        Kc, Kd, M, meta = assemble_polar(c, v, p, m, gamma=2.0, r0=0.55)
        res = eval_modes(Kc, Kd, M, s_div=6.0, rdiv_thresh=8.0, band_max=BAND_MAX)
        res.update({"label": f"{cname} Polar wtd eta=0%", "meta": meta})
        results["runs"].append(res)
        wt0_map[cname] = res
        print(fmt(res["label"], meta, res))

    # 3. Weighted M1 and M2 under eta = 25% jitter (3 seeds)
    print("\n--- Weighted polar jitter eta=25% (3 seeds, gamma=2.0, r0=0.55, s_div=6.0, R_div < 8%) ---")
    eta25_summaries = {}
    for cname in ("M1", "M2"):
        seed_runs = []
        for seed in SEEDS:
            cj, vj, pj, mj = generate_circ_cloud(**cloud_defs[cname], jitter_frac=0.25, seed=seed, random_dirs=False)
            Kcj, Kdj, Mj, metaj = assemble_polar(cj, vj, pj, mj, gamma=2.0, r0=0.55)
            resj = eval_modes(Kcj, Kdj, Mj, s_div=6.0, rdiv_thresh=8.0, band_max=BAND_MAX)
            resj.update({"label": f"{cname} eta=25% seed={seed}", "meta": metaj})
            seed_runs.append(resj)
            results["runs"].append(resj)
            print(fmt(resj["label"], metaj, resj))
        summ = summarize_seeds(f"{cname} eta=25% (3 seeds)", seed_runs)
        results["summaries"][f"{cname}_eta25"] = summ
        eta25_summaries[cname] = summ
        print(
            f"  >> {summ['label']}: raw={summ['n_raw_min']}-{summ['n_raw_max']} "
            f"acc@8={summ['n_acc_list']} (@5={summ['n_acc_5_list']}) "
            f"Rd<={summ['max_rdiv_acc']:.2f}%/>={summ['min_rdiv_rej']:.2f}% | "
            f"vals={[round(x, 4) for x in summ['vals_mean']]} "
            f"errs={[round(x, 1) for x in summ['errs_mean']]} | "
            f"mean={summ['mean_err']:.2f}+/-{summ['mean_err_std']:.2f}%"
        )

    out_path = DIR_EXP / "results" / "circ_guide_polar_weighted_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to: {out_path}")

    eta0_pts = [
        {"n": wt0_map[c]["meta"]["n_nodes"], "err": wt0_map[c]["mean_err"]}
        for c in ("M1", "M1.5", "M2")
    ]
    eta25_pts = [
        {"n": eta25_summaries[c]["n_nodes"], "err": eta25_summaries[c]["mean_err"], "std": eta25_summaries[c]["mean_err_std"]}
        for c in ("M1", "M2")
    ]
    plot_polar_results(unwt_map["M2"], wt0_map["M2"], eta0_pts, eta25_pts, gamma=2.0, r0=0.55, out_path=FIG_OUT)


if __name__ == "__main__":
    main()
