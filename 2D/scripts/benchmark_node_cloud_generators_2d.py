#!/usr/bin/env python3
"""
benchmark_node_cloud_generators_2d.py
=====================================
Prototype benchmark comparing 7 spatial node-cloud generators for 2D VNMM (P1):
1. Cartesian regular lattice
2. Hexagonal / triangular close-packed lattice (equalized N by default)
3. Halton (Quasi-Monte Carlo, equalized N by default)
4. Sobol (Quasi-Monte Carlo, equalized N by default)
5. Slak--Kosec variable-density Poisson-Disk Sampling (PDS)
6. PDS + local meshless repulsion (cKDTree smoothing)
7. Discrete CVT / Lloyd relaxation (initialized from PDS)

Supports multi-seed averaging (mean +/- std) over random director/point-cloud
seeds on both rectangular (``--domain rect``) and circular disk (``--domain disk``)
PEC resonant cavities.

Outputs:
- Printed comparison table (mean +/- std when --seeds > 1)
- JSON file: ``2D/scripts/results/benchmark_node_cloud_generators_2d_{domain}.json``
- Comparison figure: ``2D/scripts/results/fig_node_cloud_generators_comparison_{domain}.png``
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
DIR_2D = os.path.dirname(SCRIPTS_DIR)
ROOT_DIR = os.path.dirname(DIR_2D)
RESULTS_DIR = os.path.join(SCRIPTS_DIR, "results")

for p in [DIR_2D, ROOT_DIR, SCRIPTS_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.node_cloud_generators_2d import (
    DiskDomain2D,
    RectDomain2D,
    compute_geometric_metrics,
    generate_cartesian_cloud,
    generate_cvt_lloyd_cloud,
    generate_hexagonal_cloud,
    generate_pds_repulsion_cloud,
    generate_qmc_cloud,
    generate_slak_kosec_pds_cloud,
)
from src.eigen_solver_cavity_2d import apply_pec_boundary_conditions
from scripts.eabe_revision.common_vnmm_eabe import (
    analytical_circular_modes,
    analytical_rect_modes,
    assemble_vnmm_dimensionless_fast,
    build_circular_analytical_basis,
    build_rect_analytical_basis,
    classify_cavity_modes,
    eval_circular_mode_field,
    eval_rect_mode_field,
    evaluate_discrete_field_at_gauss,
    generate_rect_gauss_points,
)


def _disk_gauss_points(radius: float = 1.0, n_r: int = 16, n_theta: int = 44) -> Tuple[np.ndarray, np.ndarray]:
    """Tensor-product Gauss-Legendre (radial) x midpoint (angular) rule on disk."""
    from numpy.polynomial.legendre import leggauss

    xi, wi = leggauss(n_r)
    r_pts = 0.5 * radius * (xi + 1.0)
    r_wts = 0.5 * radius * wi
    dtheta = 2.0 * math.pi / n_theta
    thetas = (np.arange(n_theta) + 0.5) * dtheta

    pts = []
    wts = []
    for r, wr in zip(r_pts, r_wts):
        for th in thetas:
            pts.append((r * math.cos(th), r * math.sin(th)))
            wts.append(wr * r * dtheta)
    return np.asarray(pts, dtype=float), np.asarray(wts, dtype=float)


def _compute_stencil_det_cond(
    coords: np.ndarray,
    vectors: np.ndarray,
    gauss_pts: np.ndarray,
    nodes_arr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute |det(A_hat)| and cond(A_hat) per Gauss point from selected 6-node stencils."""
    tree = cKDTree(coords)
    d6, _ = tree.query(gauss_pts, k=6)
    h_eff = np.mean(d6, axis=1)
    h_eff = np.where(h_eff > 1e-14, h_eff, 1.0)

    n_g = len(gauss_pts)
    local_xy = coords[nodes_arr] - gauss_pts[:, None, :]
    dx = local_xy[:, :, 0] / h_eff[:, None]
    dy = local_xy[:, :, 1] / h_eff[:, None]
    vecs = vectors[nodes_arr]
    tx = vecs[:, :, 0]
    ty = vecs[:, :, 1]

    A_hat = np.empty((n_g, 6, 6), dtype=float)
    A_hat[:, :, 0] = tx
    A_hat[:, :, 1] = ty
    A_hat[:, :, 2] = dx * tx
    A_hat[:, :, 3] = dy * tx
    A_hat[:, :, 4] = dx * ty
    A_hat[:, :, 5] = dy * ty

    det_hats = np.abs(np.linalg.det(A_hat))
    conds_hat = np.linalg.cond(A_hat)
    return det_hats, conds_hat


def _evaluate_single_seed(
    gen_fn: Callable,
    seed: int,
    domain,
    h: float,
    domain_kind: str,
    gauss_pts: np.ndarray,
    gauss_weights: np.ndarray,
    analytical_modes: list,
    analytical_groups: list,
    tol_hat: float = 0.80,
    max_k: int = 24,
    s_div: float = 6.0,
) -> Dict:
    t0 = time.perf_counter()
    coords, vectors, is_boundary = gen_fn(domain, h, seed)
    t_gen = time.perf_counter() - t0

    geom = compute_geometric_metrics(coords, is_boundary, domain, h_target=h, eval_grid_n=180)

    lx = domain.lx if domain_kind == "rect" else 2.0 * domain.radius
    ly = domain.ly if domain_kind == "rect" else 2.0 * domain.radius

    _, K_curl, K_div, M, stats, gauss_data = assemble_vnmm_dimensionless_fast(
        coords=coords,
        vectors=vectors,
        basis="P1",
        tol_hat=tol_hat,
        s_div=s_div,
        lx=lx,
        ly=ly,
        gauss_pts=gauss_pts,
        gauss_weights=gauss_weights,
        max_k=max_k,
        return_gauss_data=True,
    )

    det_hats, conds_hat = _compute_stencil_det_cond(
        coords, vectors, gauss_pts, gauss_data["nodes"]
    )
    fallback_pct = 100.0 * stats["n_fallback"] / max(stats["n_gauss"], 1)

    # Local P1 interpolation test on first doubly-varying physical mode
    if domain_kind == "rect":
        E_nodes, _ = eval_rect_mode_field(1, 1, domain.lx, domain.ly, coords)
        E_exact, curl_exact = eval_rect_mode_field(1, 1, domain.lx, domain.ly, gauss_pts)
    else:
        E_nodes, _ = eval_circular_mode_field(1, 1, "cos", domain.radius, coords)
        E_exact, curl_exact = eval_circular_mode_field(1, 1, "cos", domain.radius, gauss_pts)

    e_exact = np.sum(E_nodes * vectors, axis=1)
    E_h, curl_h, _ = evaluate_discrete_field_at_gauss(e_exact, gauss_data)

    err_E = float(
        np.sqrt(np.sum(gauss_weights * np.sum((E_h - E_exact) ** 2, axis=1)))
        / np.sqrt(np.sum(gauss_weights * np.sum(E_exact ** 2, axis=1)))
    )
    err_curl = float(
        np.sqrt(np.sum(gauss_weights * (curl_h - curl_exact) ** 2))
        / np.sqrt(np.sum(gauss_weights * curl_exact ** 2))
    )

    # PEC resonant cavity eigenvalue accuracy (first 8 physical modes)
    K_curl_red, M_red, int_idx = apply_pec_boundary_conditions(K_curl, M, is_boundary)
    K_div_red, _, _ = apply_pec_boundary_conditions(K_div, M, is_boundary)

    cls = classify_cavity_modes(
        K_curl_red=K_curl_red,
        K_div_red=K_div_red,
        M_red=M_red,
        interior_idx=int_idx,
        total_nodes=len(coords),
        s_div=s_div,
        analytical_modes=analytical_modes,
        gauss_data=gauss_data,
        analytical_groups=analytical_groups,
        lx=domain.lx if domain_kind == "rect" else np.pi,
        ly=domain.ly if domain_kind == "rect" else np.pi,
        R=domain.radius if domain_kind == "disk" else None,
        n_compute=28,
    )

    n_target_modes = 8
    first_8_kcs = {round(m["kc"], 8) for m in analytical_modes[:n_target_modes]}
    phys_errs = []
    used_mode_slots: Dict[int, int] = {}
    for j in range(len(cls["eigenvalues"])):
        if cls["is_spurious"][j]:
            continue
        grp_idx = int(cls["best_group"][j])
        mac_val = float(cls["best_mac"][j])
        if mac_val < 0.70:
            continue
        grp = analytical_groups[grp_idx]
        count = used_mode_slots.get(grp_idx, 0)
        if count >= len(grp["modes"]):
            continue
        used_mode_slots[grp_idx] = count + 1
        kc_num = math.sqrt(float(cls["eigenvalues"][j]))
        kc_ref = float(grp["kc"])
        if round(kc_ref, 8) in first_8_kcs:
            phys_errs.append(abs(kc_num - kc_ref) / kc_ref * 100.0)

    return {
        "seed": int(seed),
        "time_gen_s": float(t_gen),
        "time_asm_s": float(stats["time_total_asm"]),
        "geom": geom,
        "conditioning": {
            "det_hat_median": float(np.median(det_hats)),
            "det_hat_p5": float(np.percentile(det_hats, 5)),
            "det_hat_min": float(np.min(det_hats)),
            "cond_hat_median": float(np.median(conds_hat)),
            "cond_hat_p95": float(np.percentile(conds_hat, 95)),
            "cond_hat_max": float(np.max(conds_hat)),
            "k_avg": float(stats["k_mean"]),
            "k_max": int(stats["k_max"]),
            "fallback_pct": float(fallback_pct),
        },
        "interpolation": {
            "err_E_rel_rms": err_E,
            "err_curl_rel_rms": err_curl,
        },
        "cavity": {
            "n_matched": int(len(phys_errs)),
            "n_target": n_target_modes,
            "mean_kc_err_pct": float(np.mean(phys_errs)) if phys_errs else float("nan"),
            "max_kc_err_pct": float(np.max(phys_errs)) if phys_errs else float("nan"),
        },
        "_coords": coords,
        "_is_boundary": is_boundary,
    }


def _agg(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
    }


def _aggregate_generator(name: str, runs: List[Dict]) -> Dict:
    return {
        "name": name,
        "n_seeds": len(runs),
        "time_gen_s": _agg([r["time_gen_s"] for r in runs]),
        "time_asm_s": _agg([r["time_asm_s"] for r in runs]),
        "geom": {
            k: _agg([r["geom"][k] for r in runs])
            for k in ["n_total", "n_interior", "n_boundary", "h_fill", "q_sep", "rho_mesh", "nn_cv", "min_int_to_bnd_over_h"]
        },
        "conditioning": {
            k: _agg([r["conditioning"][k] for r in runs])
            for k in ["det_hat_median", "det_hat_p5", "det_hat_min", "cond_hat_median", "cond_hat_p95", "cond_hat_max", "k_avg", "fallback_pct"]
        },
        "interpolation": {
            k: _agg([r["interpolation"][k] for r in runs])
            for k in ["err_E_rel_rms", "err_curl_rel_rms"]
        },
        "cavity": {
            "n_matched_mean": float(np.mean([r["cavity"]["n_matched"] for r in runs])),
            "n_matched_min": int(np.min([r["cavity"]["n_matched"] for r in runs])),
            "n_target": int(runs[0]["cavity"]["n_target"]),
            "mean_kc_err_pct": _agg([r["cavity"]["mean_kc_err_pct"] for r in runs]),
            "max_kc_err_pct": _agg([r["cavity"]["max_kc_err_pct"] for r in runs]),
        },
        "per_seed": [{k: v for k, v in r.items() if not k.startswith("_")} for r in runs],
        "_coords": runs[0]["_coords"],
        "_is_boundary": runs[0]["_is_boundary"],
    }


def _plot_comparison(results: List[Dict], domain, domain_kind: str, n_seeds: int, equalize_n: bool, out_path: str):
    n = len(results)
    fig = plt.figure(figsize=(3.05 * n, 7.9), constrained_layout=True)
    gs = fig.add_gridspec(2, n, height_ratios=[1.12, 1.0])

    # Top row: scatter plots of the first-seed point clouds
    xmin, xmax, ymin, ymax = domain.bbox
    pad = 0.04 * (xmax - xmin)
    for col, res in enumerate(results):
        ax = fig.add_subplot(gs[0, col])
        c = res["_coords"]
        b = res["_is_boundary"]
        ax.scatter(c[~b, 0], c[~b, 1], s=10, color="#1f4e79", alpha=0.85)
        ax.scatter(c[b, 0], c[b, 1], s=12, color="#c0392b", marker="s")
        if domain_kind == "disk":
            th = np.linspace(0, 2 * np.pi, 250)
            ax.plot(domain.radius * np.cos(th), domain.radius * np.sin(th), "k-", lw=0.9)
        else:
            ax.plot([0, domain.lx, domain.lx, 0, 0], [0, 0, domain.ly, domain.ly, 0], "k-", lw=0.9)
        ax.set_aspect("equal")
        ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_ylim(ymin - pad, ymax + pad)
        n_tot = int(round(res["geom"]["n_total"]["mean"]))
        rho_m = res["geom"]["rho_mesh"]["mean"]
        ax.set_title(f"{res['name']}\nN={n_tot}, $\\rho_X$={rho_m:.2f}", fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])

    # Bottom row: 4 comparative bar charts with +/- 1 std error bars when n_seeds > 1
    labels = [r["name"].replace(" ", "\n") for r in results]
    x = np.arange(n)
    colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b3", "#ccb974", "#64b5cd", "#dd8452"]

    sub_gs = gs[1, :].subgridspec(1, 4, wspace=0.28)
    panels = [
        ("Mesh Ratio $\\rho_X = h_X / q_X$", [r["geom"]["rho_mesh"] for r in results], ".2f"),
        ("Median $\\kappa(\\widehat{\\mathbf{A}})$", [r["conditioning"]["cond_hat_median"] for r in results], ".1f"),
        ("Curl Interp. Rel. RMS", [r["interpolation"]["err_curl_rel_rms"] for r in results], ".3f"),
        ("Cavity Mean $k_c$ Err. (%)", [r["cavity"]["mean_kc_err_pct"] for r in results], ".2f"),
    ]
    for p_idx, (title, stats_list, fmt) in enumerate(panels):
        ax = fig.add_subplot(sub_gs[0, p_idx])
        means = [d["mean"] for d in stats_list]
        stds = [d["std"] for d in stats_list] if n_seeds > 1 else None
        bars = ax.bar(
            x,
            means,
            yerr=stds,
            capsize=3 if n_seeds > 1 else 0,
            error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
            color=colors[:n],
            edgecolor="k",
            linewidth=0.5,
            alpha=0.9,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        tops = [m + (s if stds else 0.0) for m, s in zip(means, stds or [0.0] * n) if np.isfinite(m)]
        ymax_b = max(tops, default=1.0)
        ax.set_ylim(0, ymax_b * 1.22)
        for idx_b, (bar, m) in enumerate(zip(bars, means)):
            if np.isfinite(m):
                err_off = stds[idx_b] if (stds and np.isfinite(stds[idx_b])) else 0.0
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    m + err_off + 0.02 * ymax_b,
                    format(m, fmt),
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                )

    eq_tag = "Equalized N" if equalize_n else "Native h"
    seed_tag = f"{n_seeds}-seed mean ± 1 SD" if n_seeds > 1 else "1 seed"
    fig.suptitle(
        f"VNMM 2D ($\\mathcal{{P}}^1$) Spatial Node-Cloud Generators — {domain_kind.upper()} Domain ({eq_tag}, {seed_tag})",
        fontsize=12,
        fontweight="bold",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def print_summary_table(results: List[Dict], n_seeds: int):
    if n_seeds == 1:
        header = (
            f"{'Generator':<18} {'N':>4} {'rho_X':>6} {'NN-CV':>6} {'bClr/h':>6} "
            f"{'det_p5':>7} {'cond_m':>7} {'K_avg':>6} {'fb%':>5} "
            f"{'E_rms':>9} {'curl_rms':>9} {'M/8':>4} {'kc_avg%':>7} {'kc_max%':>7}"
        )
        print("\n" + "=" * len(header))
        print(header)
        print("-" * len(header))
        for r in results:
            g, c, it, cv = r["geom"], r["conditioning"], r["interpolation"], r["cavity"]
            print(
                f"{r['name']:<18} {g['n_total']['mean']:>4.0f} {g['rho_mesh']['mean']:>6.2f} "
                f"{g['nn_cv']['mean']:>6.3f} {g['min_int_to_bnd_over_h']['mean']:>6.2f} "
                f"{c['det_hat_p5']['mean']:>7.3f} {c['cond_hat_median']['mean']:>7.2f} "
                f"{c['k_avg']['mean']:>6.2f} {c['fallback_pct']['mean']:>5.1f} "
                f"{it['err_E_rel_rms']['mean']:>9.4e} {it['err_curl_rel_rms']['mean']:>9.4e} "
                f"{cv['n_matched_min']:>2d}/8 {cv['mean_kc_err_pct']['mean']:>7.2f} "
                f"{cv['max_kc_err_pct']['mean']:>7.2f}"
            )
        print("=" * len(header))
        return

    header = (
        f"{'Generator':<16} {'N':>4} {'rho_X (m±sd)':>13} {'NN-CV':>6} {'bClr/h':>6} "
        f"{'det_p5':>6} {'cond_m':>6} {'K_avg':>6} {'fb%':>5} "
        f"{'E_rms':>8} {'curl_rms':>8} {'M/8':>4} {'kc_avg% (m±sd)':>15} {'kc_max%':>7}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        g, c, it, cv = r["geom"], r["conditioning"], r["interpolation"], r["cavity"]
        rho_str = f"{g['rho_mesh']['mean']:.2f}±{g['rho_mesh']['std']:.2f}"
        kc_str = f"{cv['mean_kc_err_pct']['mean']:.2f}±{cv['mean_kc_err_pct']['std']:.2f}"
        print(
            f"{r['name']:<16} {g['n_total']['mean']:>4.0f} {rho_str:>13} "
            f"{g['nn_cv']['mean']:>6.3f} {g['min_int_to_bnd_over_h']['mean']:>6.2f} "
            f"{c['det_hat_p5']['mean']:>6.3f} {c['cond_hat_median']['mean']:>6.2f} "
            f"{c['k_avg']['mean']:>6.2f} {c['fallback_pct']['mean']:>5.1f} "
            f"{it['err_E_rel_rms']['mean']:>8.2e} {it['err_curl_rel_rms']['mean']:>8.3f} "
            f"{cv['n_matched_min']:>2d}/8 {kc_str:>15} {cv['max_kc_err_pct']['mean']:>7.2f}"
        )
    print("=" * len(header))


def main():
    parser = argparse.ArgumentParser(description="Benchmark 2D spatial node-cloud generators for VNMM.")
    parser.add_argument("--domain", choices=["rect", "disk"], default="rect")
    parser.add_argument("--n-div", type=int, default=20, help="Subdivisions along domain side (rect).")
    parser.add_argument("--h", type=float, default=None, help="Override target spacing h.")
    parser.add_argument("--seeds", type=int, default=5, help="Number of random seeds to average.")
    parser.add_argument("--seed", type=int, default=42, help="Starting random seed.")
    parser.add_argument("--no-equalize-n", action="store_true", help="Disable equal-N adjustment for Hex/QMC.")
    parser.add_argument("--directors", choices=["random", "alternating", "crossed"], default="random")
    parser.add_argument("--tol-hat", type=float, default=0.80)
    parser.add_argument("--max-k", type=int, default=24)
    parser.add_argument("--s-div", type=float, default=6.0)
    args = parser.parse_args()

    equalize_n = not args.no_equalize_n

    if args.domain == "rect":
        domain = RectDomain2D(np.pi, np.pi)
        h = args.h if args.h is not None else (np.pi / args.n_div)
        gauss_pts, gauss_weights = generate_rect_gauss_points(
            lx=domain.lx, ly=domain.ly, ncx=args.n_div, ncy=args.n_div, points_per_dir=3
        )
        analytical_modes = analytical_rect_modes(domain.lx, domain.ly, n_modes=12)
        analytical_groups = build_rect_analytical_basis(
            analytical_modes, domain.lx, domain.ly, gauss_pts, gauss_weights
        )
    else:
        domain = DiskDomain2D(radius=1.0)
        h = args.h if args.h is not None else 0.095
        gauss_pts, gauss_weights = _disk_gauss_points(radius=domain.radius, n_r=16, n_theta=44)
        analytical_modes, _ = analytical_circular_modes(domain.radius, n_modes=12)
        analytical_groups = build_circular_analytical_basis(
            analytical_modes, domain.radius, gauss_pts, gauss_weights
        )

    # Equalize interior node density for Hexagonal and QMC to match Cartesian baseline
    if equalize_n:
        c_ref, _, b_ref = generate_cartesian_cloud(domain, h, director_mode=args.directors, seed=args.seed)
        n_int_target = int(np.sum(~b_ref))
        h_hex = h * math.sqrt(2.0 / math.sqrt(3.0))
    else:
        n_int_target = None
        h_hex = None

    seed_list = [args.seed + s for s in range(args.seeds)]
    generators = [
        ("Cartesian", lambda d, hh, sd: generate_cartesian_cloud(d, hh, director_mode=args.directors, seed=sd)),
        ("Hexagonal", lambda d, hh, sd: generate_hexagonal_cloud(d, hh, director_mode=args.directors, seed=sd, h_interior=h_hex)),
        ("Halton (QMC)", lambda d, hh, sd: generate_qmc_cloud(d, hh, sequence="halton", director_mode=args.directors, seed=sd, n_interior_target=n_int_target)),
        ("Sobol (QMC)", lambda d, hh, sd: generate_qmc_cloud(d, hh, sequence="sobol", director_mode=args.directors, seed=sd, n_interior_target=n_int_target)),
        ("Slak-Kosec PDS", lambda d, hh, sd: generate_slak_kosec_pds_cloud(d, hh, director_mode=args.directors, seed=sd)),
        ("PDS + Repulsion", lambda d, hh, sd: generate_pds_repulsion_cloud(d, hh, n_relax=12, director_mode=args.directors, seed=sd)),
        ("CVT / Lloyd", lambda d, hh, sd: generate_cvt_lloyd_cloud(d, hh, n_iter=25, eval_grid_n=180, director_mode=args.directors, seed=sd)),
    ]

    print(
        f"Running VNMM 2D node-cloud benchmark: domain={args.domain}, h={h:.4f}, "
        f"equalize_n={equalize_n} (h_hex={h_hex if h_hex else h:.4f}, n_int_qmc={n_int_target}), "
        f"n_gauss={len(gauss_pts)}, seeds={seed_list}, directors={args.directors}, "
        f"tol_hat={args.tol_hat}, s_div={args.s_div}"
    )

    results = []
    for name, fn in generators:
        runs = []
        for sd in seed_list:
            runs.append(
                _evaluate_single_seed(
                    gen_fn=fn,
                    seed=sd,
                    domain=domain,
                    h=h,
                    domain_kind=args.domain,
                    gauss_pts=gauss_pts,
                    gauss_weights=gauss_weights,
                    analytical_modes=analytical_modes,
                    analytical_groups=analytical_groups,
                    tol_hat=args.tol_hat,
                    max_k=args.max_k,
                    s_div=args.s_div,
                )
            )
        results.append(_aggregate_generator(name, runs))

    print_summary_table(results, n_seeds=args.seeds)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_DIR, f"benchmark_node_cloud_generators_2d_{args.domain}.json")
    fig_path = os.path.join(RESULTS_DIR, f"fig_node_cloud_generators_comparison_{args.domain}.png")

    serializable = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    payload = {
        "config": {
            "domain": args.domain,
            "h": float(h),
            "h_hex": float(h_hex) if h_hex is not None else float(h),
            "n_int_qmc_target": int(n_int_target) if n_int_target is not None else None,
            "equalize_n": equalize_n,
            "n_gauss": int(len(gauss_pts)),
            "directors": args.directors,
            "tol_hat": float(args.tol_hat),
            "max_k": int(args.max_k),
            "s_div": float(args.s_div),
            "seeds": seed_list,
        },
        "results": serializable,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    _plot_comparison(results, domain, args.domain, args.seeds, equalize_n, fig_path)
    print(f"\nSaved JSON:   {json_path}")
    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
