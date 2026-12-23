"""
Bimaterial Anisotropic Waveguide with Internal Circular PEC Cylinders (Section V-D):
Exact boundary-conforming polar integration (4 angular sectors per 2x2 square subdomain)
combined with cylinder-distance weighted divergence regularization:
    w_cyl(d_cyl) = min(1.0, (d_cyl / r_0)^(2 * gamma)),   d_cyl = rho - R_cyl

Demonstrates that:
  1. Eliminating Cartesian cut cells alone (exact polar integration with w_cyl == 1)
     still suffers from curved-boundary nodal locking of the linear P1 basis.
  2. Combining exact polar integration with cylinder-distance radial weighting
     recovers all 5 strictly positive TE cutoff modes autonomously under R_div < 5%
     while cleanly rejecting the 2 topological TEM harmonic modes and spurious modes.
"""

import json
import sys
import time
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
BAND_MAX = 0.78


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


def eval_modes(Kc, Kd, M, s_div, rdiv_thresh=5.0, band_max=BAND_MAX):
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

    if s_div == 0.0:
        matched = np.array([float(pv[np.argmin(np.abs(pv - r))]) for r in REF_LAMBDAS])
        errs = np.abs(matched - REF_LAMBDAS) / REF_LAMBDAS * 100.0
        return {
            "s_div": 0.0,
            "rdiv_thresh": None,
            "n_raw": int(len(bv)),
            "n_acc": 0,
            "n_rej": int(len(bv)),
            "max_rdiv_acc": None,
            "min_rdiv_rej": float(np.min(rds)) if len(rds) else None,
            "vals": [float(x) for x in matched],
            "errs": [float(x) for x in errs],
            "mean_err": float(np.mean(errs)),
        }

    acc_m = rds < rdiv_thresh
    acc_v, acc_r = bv[acc_m], rds[acc_m]
    rej_v, rej_r = bv[~acc_m], rds[~acc_m]
    if len(acc_v) >= 5:
        first5 = acc_v[:5]
        errs = np.abs(first5 - REF_LAMBDAS) / REF_LAMBDAS * 100.0
        vals_out = [float(x) for x in first5]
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
        "max_rdiv_acc": float(np.max(acc_r)) if len(acc_r) else None,
        "min_rdiv_rej": float(np.min(rej_r)) if len(rej_r) else None,
        "acc_pairs": [(float(v), float(r)) for v, r in zip(acc_v, acc_r)],
        "rej_pairs": [(float(v), float(r)) for v, r in zip(rej_v, rej_r)],
        "vals": vals_out,
        "errs": errs_out,
        "mean_err": mean_out,
    }


def fmt(label, meta, res):
    ma = f"{res['max_rdiv_acc']:.2f}%" if res["max_rdiv_acc"] is not None else "—"
    mr = f"{res['min_rdiv_rej']:.2f}%" if res["min_rdiv_rej"] is not None else "—"
    if res["errs"] is not None:
        mstr = " ".join(f"{v:.4f}({e:4.1f}%)" for v, e in zip(res["vals"], res["errs"]))
        me = f"{res['mean_err']:5.2f}%"
    else:
        mstr = str([(round(v, 4), round(r, 1)) for v, r in res.get("rej_pairs", [])[:4]])
        me = "  N/A "
    return (
        f"{label:<32} | N={meta['n_nodes']:4d} (act={meta['n_active']:4d}) | "
        f"raw={res['n_raw']:3d} acc={res['n_acc']} rej={res['n_rej']:3d} | "
        f"Rd={ma:>6}/{mr:>6} | {mstr} | mean={me}"
    )


def main():
    results = {"ref_lambdas": [float(x) for x in REF_LAMBDAS], "band_max": BAND_MAX, "runs": []}

    print("=" * 145)
    print("  CIRCULAR PEC WAVEGUIDE: EXACT POLAR INTEGRATION + CYLINDER-DISTANCE WEIGHTING")
    print("=" * 145)

    # Cloud M1 (N=987, eta=0%)
    c1, v1, p1, m1 = generate_circ_cloud(
        Nx1=21, Nx2=21, Ny=21, N_circle=40,
        ring_offsets=[0.05, 0.11, 0.18], n_ring_ang=40,
        jitter_frac=0.0, seed=1, random_dirs=False,
    )
    Kc1_u, Kd1_u, M1_u, meta1 = assemble_polar(c1, v1, p1, m1, gamma=None, r0=0.55)
    print(f"Area check (M1): computed={meta1['area_computed']:.8f}, exact={meta1['area_exact']:.8f}, err={meta1['area_err']:.2e}, fb={meta1['n_fallback']}")

    for lbl, sd, th, Kc, Kd, M in [
        ("M1 Polar s=0",                 0.0, 5.0,  Kc1_u, Kd1_u, M1_u),
        ("M1 Polar Unwt (w=1) s=6",      6.0, 5.0,  Kc1_u, Kd1_u, M1_u),
    ]:
        res = eval_modes(Kc, Kd, M, sd, rdiv_thresh=th)
        res.update({"label": lbl, "meta": meta1})
        results["runs"].append(res)
        print(fmt(lbl, meta1, res))

    Kc1_55, Kd1_55, M1_55, _ = assemble_polar(c1, v1, p1, m1, gamma=2.0, r0=0.55)
    res_55 = eval_modes(Kc1_55, Kd1_55, M1_55, 6.0, rdiv_thresh=5.0)
    res_55.update({"label": "M1 Polar g=2 r0=0.55 s=6 (<5%)", "meta": meta1})
    results["runs"].append(res_55)
    print(fmt(res_55["label"], meta1, res_55))

    Kc1_45, Kd1_45, M1_45, _ = assemble_polar(c1, v1, p1, m1, gamma=2.0, r0=0.45)
    res_45 = eval_modes(Kc1_45, Kd1_45, M1_45, 4.0, rdiv_thresh=10.0)
    res_45.update({"label": "M1 Polar g=2 r0=0.45 s=4 (<10%)", "meta": meta1})
    results["runs"].append(res_45)
    print(fmt(res_45["label"], meta1, res_45))

    # M1 with eta=25% jitter (3 seeds) for g=2.0, r0=0.55, s=6.0 under R_div < 5%
    print("\n--- M1 jitter eta=25% (3 seeds, g=2.0, r0=0.55, s=6.0, R_div < 5%) ---")
    jit_runs = []
    for seed in [1, 100, 2024]:
        cj, vj, pj, mj = generate_circ_cloud(
            Nx1=21, Nx2=21, Ny=21, N_circle=40,
            ring_offsets=[0.05, 0.11, 0.18], n_ring_ang=40,
            jitter_frac=0.25, seed=seed, random_dirs=False,
        )
        Kcj, Kdj, Mj, metaj = assemble_polar(cj, vj, pj, mj, gamma=2.0, r0=0.55)
        resj = eval_modes(Kcj, Kdj, Mj, 6.0, rdiv_thresh=5.0)
        resj.update({"label": f"M1 eta=25% seed={seed}", "meta": metaj})
        jit_runs.append(resj)
        results["runs"].append(resj)
        print(fmt(resj["label"], metaj, resj))
    if all(r["mean_err"] is not None for r in jit_runs):
        ms = [r["mean_err"] for r in jit_runs]
        print(f"  >> M1 eta=25% summary: acc={[r['n_acc'] for r in jit_runs]} mean={np.mean(ms):.2f}+/-{np.std(ms):.2f}%")

    # Cloud M2 (finer)
    print("\n--- Cloud M2 (finer, eta=0%) ---")
    c2, v2, p2, m2 = generate_circ_cloud(
        Nx1=25, Nx2=25, Ny=25, N_circle=48,
        ring_offsets=[0.04, 0.09, 0.15], n_ring_ang=48,
        jitter_frac=0.0, seed=1, random_dirs=False,
    )
    Kc2_55, Kd2_55, M2_55, meta2 = assemble_polar(c2, v2, p2, m2, gamma=2.0, r0=0.55)
    for lbl, sd, th, Kc, Kd, M in [
        ("M2 Polar s=0",                 0.0, 5.0,  Kc2_55, Kd2_55, M2_55),
        ("M2 Polar g=2 r0=0.55 s=6 (<5%)", 6.0, 5.0, Kc2_55, Kd2_55, M2_55),
    ]:
        res = eval_modes(Kc, Kd, M, sd, rdiv_thresh=th)
        res.update({"label": lbl, "meta": meta2})
        results["runs"].append(res)
        print(fmt(lbl, meta2, res))

    Kc2_45, Kd2_45, M2_45, _ = assemble_polar(c2, v2, p2, m2, gamma=2.0, r0=0.45)
    res2_45 = eval_modes(Kc2_45, Kd2_45, M2_45, 4.0, rdiv_thresh=10.0)
    res2_45.update({"label": "M2 Polar g=2 r0=0.45 s=4 (<10%)", "meta": meta2})
    results["runs"].append(res2_45)
    print(fmt(res2_45["label"], meta2, res2_45))

    out_path = DIR_EXP / "results" / "circ_guide_polar_weighted_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to: {out_path}")


if __name__ == "__main__":
    main()
