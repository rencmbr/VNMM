#!/usr/bin/env python3
"""
benchmark_lshape_graded_2d.py
=============================
Direct vector-E electrostatic benchmark on the non-convex canonical L-shaped
domain ``[-1, 1]^2 \\ [0, 1]^2`` (re-entrant corner at ``(0, 0)``, no node on
any vertex), comparing uniform vs. corner-graded spatial node clouds at matched
total node count N.

Formulation (no scalar potential, no penalty tuning parameter):
    curl E = 0,   div E = 0   in Omega,
    E . t  = g                on dOmega,

discretized via the unit-weight div-curl least-squares weak form:
    int_Omega [ (curl W)_z (curl E)_z + (div W) (div E) ] dOmega = 0,

with exact Dirichlet lifting of tangential electric-field boundary DOFs
``e_bnd[k] = E_exact(x_k) . t_k`` and direct sparse solve ``spsolve``.

Exact harmonic benchmark fields (u(r, theta) = r^alpha * sin(alpha*(theta - pi/2)),
E = -grad u, with E . t = 0 identically on both re-entrant walls):
- alpha = 2/3 : classical singular corner mode (|E| ~ r^(-1/3), outside H^1)
- alpha = 4/3 : H^1-regular corner mode (|E| ~ r^(1/3), |grad E| ~ r^(-2/3))
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
DIR_2D = os.path.dirname(SCRIPTS_DIR)
ROOT_DIR = os.path.dirname(DIR_2D)
RESULTS_DIR = os.path.join(SCRIPTS_DIR, "results")

for p in [DIR_2D, ROOT_DIR, SCRIPTS_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.gauss_quadrature_2d import get_gauss_points_weights_1d
from src.node_cloud_generators_2d import (
    LShapeDomain2D,
    compute_geometric_metrics,
    generate_cartesian_cloud,
    generate_cvt_lloyd_cloud,
    generate_pds_repulsion_cloud,
    generate_slak_kosec_pds_cloud,
    make_corner_spacing_func,
)
from scripts.eabe_revision.common_vnmm_eabe import (
    assemble_vnmm_dimensionless_fast,
    evaluate_discrete_field_at_gauss,
)


def generate_lshape_gauss_points(half_size: float = 1.0, n_sub: int = 12, points_per_dir: int = 3):
    """Build composite Gauss-Legendre rule over the 3 square quadrants of the L-shape."""
    L = float(half_size)
    quadrants = [
        (-L, 0.0, -L, 0.0),
        (0.0, L, -L, 0.0),
        (-L, 0.0, 0.0, L),
    ]
    xi_1d, w_1d = get_gauss_points_weights_1d(points_per_dir)
    pts, wts = [], []
    for x0, x1, y0, y1 in quadrants:
        xe = np.linspace(x0, x1, n_sub + 1)
        ye = np.linspace(y0, y1, n_sub + 1)
        for j in range(n_sub):
            ya, yb = ye[j], ye[j + 1]
            dy = yb - ya
            yc = 0.5 * (ya + yb)
            for i in range(n_sub):
                xa, xb = xe[i], xe[i + 1]
                dx = xb - xa
                xc = 0.5 * (xa + xb)
                det_j = 0.25 * dx * dy
                for wi, xi in zip(w_1d, xi_1d):
                    xg = xc + 0.5 * dx * xi
                    for wj, eta in zip(w_1d, xi_1d):
                        yg = yc + 0.5 * dy * eta
                        pts.append((xg, yg))
                        wts.append(wi * wj * det_j)
    return np.asarray(pts, dtype=float), np.asarray(wts, dtype=float)


def eval_lshape_electrostatic_field(pts: np.ndarray, alpha: float = 2.0 / 3.0) -> np.ndarray:
    """
    Exact charge-free electrostatic field E = -grad u on [-1,1]^2 \\ [0,1]^2
    for u(r, theta) = r^alpha * sin(alpha * (theta - pi/2)), theta in [pi/2, 2*pi].
    Satisfies curl E = 0, div E = 0 in Omega, and E . t = 0 on both re-entrant walls.
    """
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    x = p[:, 0]
    y = p[:, 1]
    r = np.maximum(np.hypot(x, y), 1e-14)
    theta = np.mod(np.arctan2(y, x), 2.0 * math.pi)
    # Keep the lower re-entrant wall (y=0, x>0) on the theta=2*pi sheet, not theta=0
    theta = np.where(theta < 0.25 * math.pi, theta + 2.0 * math.pi, theta)
    phi = theta - 0.5 * math.pi

    amp = alpha * (r ** (alpha - 1.0))
    u_x = amp * np.sin(alpha * phi - theta)
    u_y = amp * np.cos(alpha * phi - theta)
    E = np.column_stack([-u_x, -u_y])
    return E if np.ndim(pts) == 2 else E[0]


def _compute_stencil_det_cond(coords, vectors, gauss_pts, nodes_arr):
    tree = cKDTree(coords)
    d6, _ = tree.query(gauss_pts, k=6)
    h_eff = np.where(np.mean(d6, axis=1) > 1e-14, np.mean(d6, axis=1), 1.0)
    local_xy = coords[nodes_arr] - gauss_pts[:, None, :]
    dx = local_xy[:, :, 0] / h_eff[:, None]
    dy = local_xy[:, :, 1] / h_eff[:, None]
    vecs = vectors[nodes_arr]
    tx, ty = vecs[:, :, 0], vecs[:, :, 1]

    A_hat = np.empty((len(gauss_pts), 6, 6), dtype=float)
    A_hat[:, :, 0] = tx
    A_hat[:, :, 1] = ty
    A_hat[:, :, 2] = dx * tx
    A_hat[:, :, 3] = dy * tx
    A_hat[:, :, 4] = dx * ty
    A_hat[:, :, 5] = dy * ty
    return np.abs(np.linalg.det(A_hat)), np.linalg.cond(A_hat)


def solve_lshape_electrostatic_vnmm(
    K_curl,
    K_div,
    coords: np.ndarray,
    vectors: np.ndarray,
    is_boundary: np.ndarray,
    gauss_pts: np.ndarray,
    gauss_weights: np.ndarray,
    gd: Dict,
    field_fn,
) -> Dict[str, float]:
    """
    Solve the direct vector-E electrostatic BVP via unit-weight div-curl least
    squares with exact tangential Dirichlet lifting ``e_bnd = E_exact . t``.
    """
    K = (K_curl + K_div).tocsr()
    int_idx = np.where(~is_boundary)[0]
    bnd_idx = np.where(is_boundary)[0]

    E_bnd = field_fn(coords[bnd_idx])
    e_bnd = np.sum(E_bnd * vectors[bnd_idx], axis=1)

    K_ii = K[int_idx, :][:, int_idx].tocsc()
    K_ib = K[int_idx, :][:, bnd_idx]
    rhs = -(K_ib @ e_bnd)
    e_int = spsolve(K_ii, rhs)

    e_full = np.zeros(len(coords), dtype=float)
    e_full[int_idx] = e_int
    e_full[bnd_idx] = e_bnd

    E_h, curl_h, div_h = evaluate_discrete_field_at_gauss(e_full, gd)
    E_exact = field_fn(gauss_pts)

    diff2 = np.sum((E_h - E_exact) ** 2, axis=1)
    ex2 = np.sum(E_exact ** 2, axis=1)
    err_E_glob = float(np.sqrt(np.sum(gauss_weights * diff2)) / np.sqrt(np.sum(gauss_weights * ex2)))

    r_g = np.hypot(gauss_pts[:, 0], gauss_pts[:, 1])
    cm = r_g < 0.40
    err_E_cor = float(
        np.sqrt(np.sum(gauss_weights[cm] * diff2[cm])) / np.sqrt(np.sum(gauss_weights[cm] * ex2[cm]))
    )

    curl_l2 = float(np.sqrt(np.sum(gauss_weights * (curl_h ** 2))))
    div_l2 = float(np.sqrt(np.sum(gauss_weights * (div_h ** 2))))

    return {
        "err_E_global": err_E_glob,
        "err_E_corner": err_E_cor,
        "curl_l2_res": curl_l2,
        "div_l2_res": div_l2,
    }


def _evaluate_seed(
    gen_fn,
    seed: int,
    domain: LShapeDomain2D,
    h_ref: float,
    h_func,
    gauss_pts: np.ndarray,
    gauss_weights: np.ndarray,
    tol_hat: float = 0.80,
    max_k: int = 24,
) -> Dict:
    t0 = time.perf_counter()
    coords, vectors, is_boundary = gen_fn(seed)
    t_gen = time.perf_counter() - t0

    geom = compute_geometric_metrics(
        coords, is_boundary, domain, h_target=h_ref, h_func=h_func, eval_grid_n=200
    )
    r_all = np.hypot(coords[:, 0], coords[:, 1])
    n_corner = int(np.sum(r_all < 0.35))
    min_r_corner = float(np.min(r_all))

    # Unit-weight div-curl least squares: s_div = 1.0 (no penalty parameter)
    _, K_curl, K_div, _, stats, gd = assemble_vnmm_dimensionless_fast(
        coords=coords,
        vectors=vectors,
        basis="P1",
        tol_hat=tol_hat,
        s_div=1.0,
        lx=2.0,
        ly=2.0,
        gauss_pts=gauss_pts,
        gauss_weights=gauss_weights,
        max_k=max_k,
        return_gauss_data=True,
    )
    det_hats, conds_hat = _compute_stencil_det_cond(coords, vectors, gauss_pts, gd["nodes"])
    fb_pct = 100.0 * stats["n_fallback"] / max(stats["n_gauss"], 1)

    # Harmonic affine patch test: E = [x, -y]^T (exact machine precision)
    res_patch = solve_lshape_electrostatic_vnmm(
        K_curl, K_div, coords, vectors, is_boundary, gauss_pts, gauss_weights, gd,
        lambda p: np.column_stack([p[:, 0], -p[:, 1]]),
    )

    # Classical singular corner mode (alpha = 2/3, |E| ~ r^(-1/3))
    res_a23 = solve_lshape_electrostatic_vnmm(
        K_curl, K_div, coords, vectors, is_boundary, gauss_pts, gauss_weights, gd,
        lambda p: eval_lshape_electrostatic_field(p, alpha=2.0 / 3.0),
    )

    # Higher-order H^1-regular corner mode (alpha = 4/3, |E| ~ r^(1/3))
    res_a43 = solve_lshape_electrostatic_vnmm(
        K_curl, K_div, coords, vectors, is_boundary, gauss_pts, gauss_weights, gd,
        lambda p: eval_lshape_electrostatic_field(p, alpha=4.0 / 3.0),
    )

    return {
        "seed": int(seed),
        "time_gen_s": float(t_gen),
        "geom": {
            **geom,
            "n_corner_r035": n_corner,
            "min_r_corner": min_r_corner,
        },
        "conditioning": {
            "det_hat_p5": float(np.percentile(det_hats, 5)),
            "cond_hat_median": float(np.median(conds_hat)),
            "k_avg": float(stats["k_mean"]),
            "fallback_pct": float(fb_pct),
        },
        "patch_test_err": res_patch["err_E_global"],
        "es_alpha_2_3": res_a23,
        "es_alpha_4_3": res_a43,
        "_coords": coords,
        "_is_boundary": is_boundary,
    }


def _agg(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=0))} if len(arr) else {"mean": float("nan"), "std": float("nan")}


def _aggregate(name: str, is_graded: bool, runs: List[Dict]) -> Dict:
    return {
        "name": name,
        "graded": is_graded,
        "n_seeds": len(runs),
        "geom": {
            k: _agg([r["geom"][k] for r in runs])
            for k in ["n_total", "n_boundary", "n_corner_r035", "min_r_corner", "rho_mesh", "rho_local", "nn_cv", "min_int_to_bnd_over_h"]
        },
        "conditioning": {
            k: _agg([r["conditioning"][k] for r in runs])
            for k in ["det_hat_p5", "cond_hat_median", "k_avg", "fallback_pct"]
        },
        "patch_test_err": _agg([r["patch_test_err"] for r in runs]),
        "es_alpha_2_3": {
            k: _agg([r["es_alpha_2_3"][k] for r in runs])
            for k in ["err_E_global", "err_E_corner", "curl_l2_res", "div_l2_res"]
        },
        "es_alpha_4_3": {
            k: _agg([r["es_alpha_4_3"][k] for r in runs])
            for k in ["err_E_global", "err_E_corner", "curl_l2_res", "div_l2_res"]
        },
        "per_seed": [{k: v for k, v in r.items() if not k.startswith("_")} for r in runs],
        "_coords": runs[0]["_coords"],
        "_is_boundary": runs[0]["_is_boundary"],
    }


def _plot_lshape_results(results: List[Dict], domain: LShapeDomain2D, n_seeds: int, out_path: str):
    n = len(results)
    fig = plt.figure(figsize=(3.2 * n, 7.9), constrained_layout=True)
    gs = fig.add_gridspec(2, n, height_ratios=[1.15, 1.0])

    verts = np.vstack([domain.vertices, domain.vertices[0]])
    for col, res in enumerate(results):
        ax = fig.add_subplot(gs[0, col])
        c = res["_coords"]
        b = res["_is_boundary"]
        ax.scatter(c[~b, 0], c[~b, 1], s=9, color="#1f4e79", alpha=0.85)
        ax.scatter(c[b, 0], c[b, 1], s=11, color="#c0392b", marker="s")
        ax.plot(verts[:, 0], verts[:, 1], "k-", lw=0.9)
        ax.plot(0.0, 0.0, marker="x", color="#e67e22", markersize=7, mew=1.8)
        ax.set_aspect("equal")
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        n_tot = int(round(res["geom"]["n_total"]["mean"]))
        n_cor = int(round(res["geom"]["n_corner_r035"]["mean"]))
        ax.set_title(f"{res['name']}\nN={n_tot}, N(r<0.35)={n_cor}", fontsize=9.0)
        ax.set_xticks([])
        ax.set_yticks([])

    labels = [r["name"].replace(" (", "\n(") for r in results]
    x = np.arange(n)
    colors = ["#4c72b0", "#ccb974", "#64b5cd", "#d95f02", "#c0392b", "#2ca02c"]
    sub_gs = gs[1, :].subgridspec(1, 4, wspace=0.28)
    panels = [
        ("Nodes near Corner (r < 0.35)", [r["geom"]["n_corner_r035"] for r in results], ".0f"),
        ("Electrostatic $\\alpha=2/3$: Global $L^2$ Err.", [r["es_alpha_2_3"]["err_E_global"] for r in results], ".3f"),
        ("Electrostatic $\\alpha=2/3$: Corner $L^2$ Err.", [r["es_alpha_2_3"]["err_E_corner"] for r in results], ".3f"),
        ("Electrostatic $\\alpha=4/3$: Corner $L^2$ Err.", [r["es_alpha_4_3"]["err_E_corner"] for r in results], ".3f"),
    ]
    for p_idx, (title, stats_list, fmt) in enumerate(panels):
        ax = fig.add_subplot(sub_gs[0, p_idx])
        means = [d["mean"] for d in stats_list]
        stds = [d["std"] for d in stats_list] if n_seeds > 1 else None
        bars = ax.bar(
            x, means, yerr=stds,
            capsize=3 if n_seeds > 1 else 0,
            error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
            color=colors[:n], edgecolor="k", linewidth=0.5, alpha=0.9,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.2)
        ax.set_title(title, fontsize=9.1, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        tops = [m + (s if stds else 0.0) for m, s in zip(means, stds or [0.0] * n) if np.isfinite(m)]
        ymax = max(tops, default=1.0)
        ax.set_ylim(0, ymax * 1.24)
        for i_b, (bar, m) in enumerate(zip(bars, means)):
            if np.isfinite(m):
                off = stds[i_b] if (stds and np.isfinite(stds[i_b])) else 0.0
                ax.text(bar.get_x() + bar.get_width() / 2.0, m + off + 0.02 * ymax, format(m, fmt), ha="center", va="bottom", fontsize=7.2)

    fig.suptitle(
        f"Non-Convex L-Shape Direct Vector-$\\vec{{E}}$ Electrostatics (no $\\phi$, no penalty): Uniform vs. Corner-Graded ({n_seeds}-seed mean ± 1 SD)",
        fontsize=11.4, fontweight="bold",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def print_table(results: List[Dict]):
    header = (
        f"{'Configuration':<20} {'N':>4} {'Nb':>3} {'Nc':>3} {'minR':>6} {'rho_l':>5} {'bClr':>5} "
        f"{'cond_m':>6} {'fb%':>4} {'Patch':>8} "
        f"{'a23_glb':>11} {'a23_cor':>11} {'a43_glb':>11} {'a43_cor':>11}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        g, c = r["geom"], r["conditioning"]
        a23, a43 = r["es_alpha_2_3"], r["es_alpha_4_3"]
        print(
            f"{r['name']:<20} {g['n_total']['mean']:>4.0f} {g['n_boundary']['mean']:>3.0f} "
            f"{g['n_corner_r035']['mean']:>3.0f} {g['min_r_corner']['mean']:>6.3f} "
            f"{g['rho_local']['mean']:>5.2f} {g['min_int_to_bnd_over_h']['mean']:>5.2f} "
            f"{c['cond_hat_median']['mean']:>6.2f} {c['fallback_pct']['mean']:>4.1f} "
            f"{r['patch_test_err']['mean']:>8.1e} "
            f"{a23['err_E_global']['mean']:.3f}±{a23['err_E_global']['std']:.3f} "
            f"{a23['err_E_corner']['mean']:.3f}±{a23['err_E_corner']['std']:.3f} "
            f"{a43['err_E_global']['mean']:.3f}±{a43['err_E_global']['std']:.3f} "
            f"{a43['err_E_corner']['mean']:.3f}±{a43['err_E_corner']['std']:.3f}"
        )
    print("=" * len(header))
    print("\nMean ||curl E_h||_L2 and ||div E_h||_L2 residuals (alpha = 2/3 | alpha = 4/3):")
    for r in results:
        a23, a43 = r["es_alpha_2_3"], r["es_alpha_4_3"]
        print(
            f"  {r['name']:<20}: curl={a23['curl_l2_res']['mean']:.3f}, div={a23['div_l2_res']['mean']:.3f} | "
            f"curl={a43['curl_l2_res']['mean']:.3f}, div={a43['div_l2_res']['mean']:.3f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Direct vector-E electrostatic benchmark on L-shape.")
    parser.add_argument("--h-min", type=float, default=0.045)
    parser.add_argument("--h-max", type=float, default=0.145)
    parser.add_argument("--power", type=float, default=1.0)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--directors", choices=["random", "alternating", "crossed"], default="random")
    parser.add_argument("--tol-hat", type=float, default=0.80)
    parser.add_argument("--max-k", type=int, default=24)
    args = parser.parse_args()

    domain = LShapeDomain2D(half_size=1.0)
    h_func = make_corner_spacing_func(corner=(0.0, 0.0), h_min=args.h_min, h_max=args.h_max, r_grad=1.0, power=args.power)
    gauss_pts, gauss_weights = generate_lshape_gauss_points(half_size=1.0, n_sub=12, points_per_dir=3)

    # Probe graded PDS total node count so uniform baseline matches DOF budget
    c_probe, _, _ = generate_slak_kosec_pds_cloud(domain, h=args.h_max, h_func=h_func, director_mode=args.directors, seed=args.seed)
    n_target = len(c_probe)
    h_unif = 0.109
    best_diff = 10 ** 9
    for cand_h in np.linspace(0.065, 0.135, 36):
        c_try, _, _ = generate_slak_kosec_pds_cloud(domain, h=float(cand_h), director_mode=args.directors, seed=args.seed)
        if abs(len(c_try) - n_target) < best_diff:
            best_diff = abs(len(c_try) - n_target)
            h_unif = float(cand_h)

    h_unif_func = make_corner_spacing_func(corner=(0.0, 0.0), h_min=h_unif, h_max=h_unif, r_grad=1.0, power=1.0)
    seed_list = [args.seed + s for s in range(args.seeds)]

    configs = [
        ("Cartesian (Unif)", False, h_unif, h_unif_func, lambda sd: generate_cartesian_cloud(domain, h_unif, director_mode=args.directors, seed=sd)),
        ("PDS (Unif)", False, h_unif, h_unif_func, lambda sd: generate_slak_kosec_pds_cloud(domain, h_unif, director_mode=args.directors, seed=sd)),
        ("PDS+Rep (Unif)", False, h_unif, h_unif_func, lambda sd: generate_pds_repulsion_cloud(domain, h_unif, n_relax=12, director_mode=args.directors, seed=sd)),
        ("PDS (Graded)", True, args.h_max, h_func, lambda sd: generate_slak_kosec_pds_cloud(domain, args.h_max, h_func=h_func, director_mode=args.directors, seed=sd)),
        ("PDS+Rep (Graded)", True, args.h_max, h_func, lambda sd: generate_pds_repulsion_cloud(domain, args.h_max, h_func=h_func, n_relax=12, director_mode=args.directors, seed=sd)),
        ("CVT/Lloyd (Graded)", True, args.h_max, h_func, lambda sd: generate_cvt_lloyd_cloud(domain, args.h_max, h_func=h_func, n_iter=25, eval_grid_n=240, director_mode=args.directors, seed=sd)),
    ]

    print(
        f"Running L-shape direct vector-E electrostatic benchmark: h_min={args.h_min}, h_max={args.h_max}, "
        f"power={args.power}, h_unif={h_unif:.4f} (target N={n_target}), n_gauss={len(gauss_pts)}, seeds={seed_list}"
    )

    results = []
    for name, is_g, h_ref, hf, fn in configs:
        runs = [
            _evaluate_seed(
                gen_fn=fn,
                seed=sd,
                domain=domain,
                h_ref=h_ref,
                h_func=hf,
                gauss_pts=gauss_pts,
                gauss_weights=gauss_weights,
                tol_hat=args.tol_hat,
                max_k=args.max_k,
            )
            for sd in seed_list
        ]
        results.append(_aggregate(name, is_g, runs))

    print_table(results)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_DIR, "benchmark_lshape_graded_2d.json")
    fig_path = os.path.join(RESULTS_DIR, "fig_lshape_graded_comparison.png")

    payload = {
        "config": {
            "domain": "lshape",
            "formulation": "direct_vector_E_electrostatics_unit_weight_div_curl",
            "half_size": 1.0,
            "h_min": args.h_min,
            "h_max": args.h_max,
            "power": args.power,
            "h_unif": h_unif,
            "n_gauss": len(gauss_pts),
            "directors": args.directors,
            "tol_hat": args.tol_hat,
            "max_k": args.max_k,
            "seeds": seed_list,
        },
        "results": [{k: v for k, v in r.items() if not k.startswith("_")} for r in results],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    _plot_lshape_results(results, domain, args.seeds, fig_path)
    print(f"\nSaved JSON:   {json_path}")
    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
