#!/usr/bin/env python3
"""
benchmark_director_strategies_2d.py
===================================
Controlled 5-seed benchmark comparing 7 interior vector-director assignment
strategies on the recommended ``PDS + Repulsion`` spatial backbone across
three 2D domains:
1. Square PEC resonant cavity (``[0, pi]^2``, h = pi/20, N ~ 441, s_div = 6.0)
2. Unit-disk PEC resonant cavity (R = 1, h = 0.095, N ~ 377, s_div = 6.0,
   evaluating the well-separated lowest 7 modes TE_11..TE_31)
3. Corner-graded non-convex L-shape direct vector-E electrostatics
   (``[-1,1]^2 \\ [0,1]^2``, h_min = 0.045, h_max = 0.145, N ~ 289,
   unit-weight div-curl least squares, alpha = 4/3)

Outputs:
- Printed comparison tables for all 3 domains
- JSON: ``2D/scripts/results/benchmark_director_strategies_2d.json``
- Figure: ``2D/scripts/results/fig_director_strategies_comparison.png``
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List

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

from src.director_generators_2d import (
    DIRECTOR_STRATEGIES,
    assign_directors,
    compute_director_metrics,
)
from src.eigen_solver_cavity_2d import apply_pec_boundary_conditions
from src.node_cloud_generators_2d import (
    DiskDomain2D,
    LShapeDomain2D,
    RectDomain2D,
    generate_pds_repulsion_cloud,
    make_corner_spacing_func,
)
from scripts.benchmark_lshape_graded_2d import (
    eval_lshape_electrostatic_field,
    generate_lshape_gauss_points,
    solve_lshape_electrostatic_vnmm,
)
from scripts.benchmark_node_cloud_generators_2d import _disk_gauss_points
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


LABELS = {
    "random": "Random",
    "binary_2color": "Binary\n2-color",
    "crossed_4color": "Crossed\n4-color",
    "golden_angle": "Golden\nAngle",
    "sdf_alternating": "SDF\nAlt.",
    "nematic_relax": "Nematic\nRelax",
    "det_greedy": "Det\nGreedy",
    "crossed4_nematic": "Crossed4+\nNematic",
    "crossed4_det_greedy": "Crossed4+\nDetGreedy",
}


def _compute_stencil_det_cond(coords, vectors, gauss_pts, nodes_arr):
    tree = cKDTree(coords)
    d6, _ = tree.query(gauss_pts, k=6)
    h_eff = np.where(np.mean(d6, axis=1) > 1e-14, np.mean(d6, axis=1), 1.0)
    loc = coords[nodes_arr] - gauss_pts[:, None, :]
    dx = loc[:, :, 0] / h_eff[:, None]
    dy = loc[:, :, 1] / h_eff[:, None]
    tx = vectors[nodes_arr, 0]
    ty = vectors[nodes_arr, 1]
    A = np.empty((len(gauss_pts), 6, 6), dtype=float)
    A[:, :, 0] = tx
    A[:, :, 1] = ty
    A[:, :, 2] = dx * tx
    A[:, :, 3] = dy * tx
    A[:, :, 4] = dx * ty
    A[:, :, 5] = dy * ty
    return np.abs(np.linalg.det(A)), np.linalg.cond(A)


def _agg(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=0))}


def _match_cavity_modes(cls, analytical_modes, analytical_groups, n_target_modes: int):
    target_kcs = {round(m["kc"], 8) for m in analytical_modes[:n_target_modes]}
    used: Dict[int, int] = {}
    errs = []
    for j in range(len(cls["eigenvalues"])):
        if cls["is_spurious"][j]:
            continue
        gi = int(cls["best_group"][j])
        if float(cls["best_mac"][j]) < 0.70:
            continue
        grp = analytical_groups[gi]
        cnt = used.get(gi, 0)
        if cnt >= len(grp["modes"]):
            continue
        used[gi] = cnt + 1
        kc_ref = float(grp["kc"])
        if round(kc_ref, 8) in target_kcs:
            kc_num = math.sqrt(float(cls["eigenvalues"][j]))
            errs.append(abs(kc_num - kc_ref) / kc_ref * 100.0)
    return len(errs), (float(np.mean(errs)) if errs else float("nan")), (float(np.max(errs)) if errs else float("nan"))


def run_cavity_domain(
    domain_kind: str,
    seeds: List[int],
    tol_hat: float = 0.80,
    max_k: int = 24,
    s_div: float = 6.0,
) -> Dict:
    if domain_kind == "rect":
        domain = RectDomain2D(np.pi, np.pi)
        h = np.pi / 20.0
        gp, gw = generate_rect_gauss_points(np.pi, np.pi, 20, 20, 3)
        modes = analytical_rect_modes(np.pi, np.pi, 12)
        groups = build_rect_analytical_basis(modes, np.pi, np.pi, gp, gw)
        n_target = 8
        lx, ly, R = np.pi, np.pi, None
    else:
        domain = DiskDomain2D(1.0)
        h = 0.095
        gp, gw = _disk_gauss_points(1.0, n_r=32, n_theta=96)
        modes, _ = analytical_circular_modes(1.0, n_modes=12)
        groups = build_circular_analytical_basis(modes, 1.0, gp, gw)
        # Lowest 7 well-separated modes TE_11(c/s), TE_21(c/s), TE_01, TE_31(c/s)
        n_target = 7
        lx, ly, R = 2.0, 2.0, 1.0

    # Pre-build spatial clouds once per seed so ALL 7 director strategies share
    # the exact same nodal coordinates for each seed!
    clouds = [
        generate_pds_repulsion_cloud(domain, h=h, n_relax=12, director_mode="random", seed=sd)
        for sd in seeds
    ]

    strat_results = []
    for strat in DIRECTOR_STRATEGIES:
        runs = []
        for sd, (coords, v_ref, is_b) in zip(seeds, clouds):
            t0 = time.perf_counter()
            vecs = assign_directors(coords, is_b, v_ref, strategy=strat, domain=domain, seed=sd)
            t_dir = time.perf_counter() - t0
            d_met = compute_director_metrics(coords, vecs, is_b)

            _, K_curl, K_div, M, stats, gd = assemble_vnmm_dimensionless_fast(
                coords=coords,
                vectors=vecs,
                basis="P1",
                tol_hat=tol_hat,
                s_div=s_div,
                lx=lx,
                ly=ly,
                gauss_pts=gp,
                gauss_weights=gw,
                max_k=max_k,
                return_gauss_data=True,
            )
            dets, conds = _compute_stencil_det_cond(coords, vecs, gp, gd["nodes"])
            fb_pct = 100.0 * stats["n_fallback"] / max(stats["n_gauss"], 1)

            if domain_kind == "rect":
                E_n, _ = eval_rect_mode_field(1, 1, np.pi, np.pi, coords)
                E_ex, curl_ex = eval_rect_mode_field(1, 1, np.pi, np.pi, gp)
            else:
                E_n, _ = eval_circular_mode_field(1, 1, "cos", 1.0, coords)
                E_ex, curl_ex = eval_circular_mode_field(1, 1, "cos", 1.0, gp)
            e_ex = np.sum(E_n * vecs, axis=1)
            E_h, curl_h, _ = evaluate_discrete_field_at_gauss(e_ex, gd)
            err_E = float(np.sqrt(np.sum(gw * np.sum((E_h - E_ex) ** 2, axis=1))) / np.sqrt(np.sum(gw * np.sum(E_ex ** 2, axis=1))))
            err_curl = float(np.sqrt(np.sum(gw * (curl_h - curl_ex) ** 2)) / np.sqrt(np.sum(gw * curl_ex ** 2)))

            kcr, mr, ii = apply_pec_boundary_conditions(K_curl, M, is_b)
            kdr, _, _ = apply_pec_boundary_conditions(K_div, M, is_b)
            cls = classify_cavity_modes(
                kcr, kdr, mr, ii, len(coords), s_div, modes, gd, groups,
                lx=np.pi, ly=np.pi, R=R, n_compute=28,
            )
            n_m, kc_avg, kc_max = _match_cavity_modes(cls, modes, groups, n_target)

            runs.append({
                "seed": sd,
                "time_dir_s": t_dir,
                "director": d_met,
                "det_hat_p5": float(np.percentile(dets, 5)),
                "det_hat_med": float(np.median(dets)),
                "cond_hat_med": float(np.median(conds)),
                "cond_hat_p95": float(np.percentile(conds, 95)),
                "k_avg": float(stats["k_mean"]),
                "fallback_pct": float(fb_pct),
                "err_E_rms": err_E,
                "err_curl_rms": err_curl,
                "n_matched": int(n_m),
                "kc_avg_err_pct": kc_avg,
                "kc_max_err_pct": kc_max,
            })

        strat_results.append({
            "strategy": strat,
            "time_dir_s": _agg([r["time_dir_s"] for r in runs]),
            "mean_nn_overlap": _agg([r["director"]["mean_nn_overlap"] for r in runs]),
            "p95_nn_overlap": _agg([r["director"]["p95_nn_overlap"] for r in runs]),
            "local_isotropy": _agg([r["director"]["local_isotropy"] for r in runs]),
            "det_hat_p5": _agg([r["det_hat_p5"] for r in runs]),
            "det_hat_med": _agg([r["det_hat_med"] for r in runs]),
            "cond_hat_med": _agg([r["cond_hat_med"] for r in runs]),
            "cond_hat_p95": _agg([r["cond_hat_p95"] for r in runs]),
            "k_avg": _agg([r["k_avg"] for r in runs]),
            "fallback_pct": _agg([r["fallback_pct"] for r in runs]),
            "err_E_rms": _agg([r["err_E_rms"] for r in runs]),
            "err_curl_rms": _agg([r["err_curl_rms"] for r in runs]),
            "n_matched_min": int(np.min([r["n_matched"] for r in runs])),
            "n_target": n_target,
            "kc_avg_err_pct": _agg([r["kc_avg_err_pct"] for r in runs]),
            "kc_max_err_pct": _agg([r["kc_max_err_pct"] for r in runs]),
        })

    return {
        "domain": domain_kind,
        "n_nodes": float(np.mean([len(c[0]) for c in clouds])),
        "n_nodes_seed42": len(clouds[0][0]),
        "n_target": n_target,
        "results": strat_results,
    }


def run_lshape_domain(
    seeds: List[int],
    tol_hat: float = 0.80,
    max_k: int = 24,
) -> Dict:
    domain = LShapeDomain2D(1.0)
    h_func = make_corner_spacing_func((0.0, 0.0), 0.045, 0.145, 1.0, 1.0)
    gp, gw = generate_lshape_gauss_points(1.0, n_sub=12, points_per_dir=3)
    clouds = [
        generate_pds_repulsion_cloud(domain, h=0.145, h_func=h_func, n_relax=12, director_mode="random", seed=sd)
        for sd in seeds
    ]

    strat_results = []
    for strat in DIRECTOR_STRATEGIES:
        runs = []
        for sd, (coords, v_ref, is_b) in zip(seeds, clouds):
            t0 = time.perf_counter()
            vecs = assign_directors(coords, is_b, v_ref, strategy=strat, domain=domain, seed=sd)
            t_dir = time.perf_counter() - t0
            d_met = compute_director_metrics(coords, vecs, is_b)

            _, K_curl, K_div, _, stats, gd = assemble_vnmm_dimensionless_fast(
                coords=coords,
                vectors=vecs,
                basis="P1",
                tol_hat=tol_hat,
                s_div=1.0,
                lx=2.0,
                ly=2.0,
                gauss_pts=gp,
                gauss_weights=gw,
                max_k=max_k,
                return_gauss_data=True,
            )
            dets, conds = _compute_stencil_det_cond(coords, vecs, gp, gd["nodes"])
            fb_pct = 100.0 * stats["n_fallback"] / max(stats["n_gauss"], 1)

            res_a43 = solve_lshape_electrostatic_vnmm(
                K_curl, K_div, coords, vecs, is_b, gp, gw, gd,
                lambda p: eval_lshape_electrostatic_field(p, alpha=4.0 / 3.0),
            )
            runs.append({
                "seed": sd,
                "time_dir_s": t_dir,
                "director": d_met,
                "det_hat_p5": float(np.percentile(dets, 5)),
                "det_hat_med": float(np.median(dets)),
                "cond_hat_med": float(np.median(conds)),
                "cond_hat_p95": float(np.percentile(conds, 95)),
                "k_avg": float(stats["k_mean"]),
                "fallback_pct": float(fb_pct),
                "a43_glb": res_a43["err_E_global"],
                "a43_cor": res_a43["err_E_corner"],
            })

        strat_results.append({
            "strategy": strat,
            "time_dir_s": _agg([r["time_dir_s"] for r in runs]),
            "mean_nn_overlap": _agg([r["director"]["mean_nn_overlap"] for r in runs]),
            "p95_nn_overlap": _agg([r["director"]["p95_nn_overlap"] for r in runs]),
            "local_isotropy": _agg([r["director"]["local_isotropy"] for r in runs]),
            "det_hat_p5": _agg([r["det_hat_p5"] for r in runs]),
            "det_hat_med": _agg([r["det_hat_med"] for r in runs]),
            "cond_hat_med": _agg([r["cond_hat_med"] for r in runs]),
            "cond_hat_p95": _agg([r["cond_hat_p95"] for r in runs]),
            "k_avg": _agg([r["k_avg"] for r in runs]),
            "fallback_pct": _agg([r["fallback_pct"] for r in runs]),
            "a43_glb": _agg([r["a43_glb"] for r in runs]),
            "a43_cor": _agg([r["a43_cor"] for r in runs]),
        })

    return {
        "domain": "lshape",
        "n_nodes": float(np.mean([len(c[0]) for c in clouds])),
        "n_nodes_seed42": len(clouds[0][0]),
        "results": strat_results,
    }


def print_cavity_table(block: Dict):
    nt = block["n_target"]
    print(f"\n=== {block['domain'].upper()} CAVITY (PDS+Rep, N={block['n_nodes']}, target M/{nt}) ===")
    hdr = (
        f"{'Strategy':<16} {'|ti.tj|':>7} {'iso':>6} {'det_p5':>6} {'cond_m':>6} {'c_p95':>6} "
        f"{'K_avg':>6} {'fb%':>5} {'E_rms':>8} {'c_rms':>7} {'M':>4} {'kc_avg% (m±sd)':>15} {'max%':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in block["results"]:
        kc = f"{r['kc_avg_err_pct']['mean']:.2f}±{r['kc_avg_err_pct']['std']:.2f}"
        print(
            f"{r['strategy']:<16} {r['mean_nn_overlap']['mean']:>7.3f} {r['local_isotropy']['mean']:>6.3f} "
            f"{r['det_hat_p5']['mean']:>6.3f} {r['cond_hat_med']['mean']:>6.2f} {r['cond_hat_p95']['mean']:>6.2f} "
            f"{r['k_avg']['mean']:>6.2f} {r['fallback_pct']['mean']:>5.1f} "
            f"{r['err_E_rms']['mean']:>8.2e} {r['err_curl_rms']['mean']:>7.3f} "
            f"{r['n_matched_min']:>2d}/{nt} {kc:>15} {r['kc_max_err_pct']['mean']:>6.2f}"
        )


def print_lshape_table(block: Dict):
    print(f"\n=== L-SHAPE GRADED ELECTROSTATICS (PDS+Rep, N={block['n_nodes']}, alpha=4/3) ===")
    hdr = (
        f"{'Strategy':<16} {'|ti.tj|':>7} {'iso':>6} {'det_p5':>6} {'cond_m':>6} {'c_p95':>6} "
        f"{'K_avg':>6} {'fb%':>5} {'a43_glb (m±sd)':>15} {'a43_cor (m±sd)':>15}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in block["results"]:
        g = f"{r['a43_glb']['mean']:.3f}±{r['a43_glb']['std']:.3f}"
        c = f"{r['a43_cor']['mean']:.3f}±{r['a43_cor']['std']:.3f}"
        print(
            f"{r['strategy']:<16} {r['mean_nn_overlap']['mean']:>7.3f} {r['local_isotropy']['mean']:>6.3f} "
            f"{r['det_hat_p5']['mean']:>6.3f} {r['cond_hat_med']['mean']:>6.2f} {r['cond_hat_p95']['mean']:>6.2f} "
            f"{r['k_avg']['mean']:>6.2f} {r['fallback_pct']['mean']:>5.1f} {g:>15} {c:>15}"
        )


def plot_comparison(rect_blk: Dict, disk_blk: Dict, ls_blk: Dict, n_seeds: int, out_path: str):
    strats = list(DIRECTOR_STRATEGIES)
    x = np.arange(len(strats))
    xlabels = [LABELS[s] for s in strats]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 7.8), constrained_layout=True)

    # Panel (a): Median cond(A_hat) across all 3 domains (grouped bars)
    ax = axes[0, 0]
    w = 0.25
    ax.bar(x - w, [r["cond_hat_med"]["mean"] for r in rect_blk["results"]], w, label="Square Cavity", color="#1f4e79", edgecolor="k", lw=0.4)
    ax.bar(x,     [r["cond_hat_med"]["mean"] for r in disk_blk["results"]], w, label="Unit Disk", color="#2e8b57", edgecolor="k", lw=0.4)
    ax.bar(x + w, [r["cond_hat_med"]["mean"] for r in ls_blk["results"]],   w, label="L-Shape (Graded)", color="#d95f02", edgecolor="k", lw=0.4)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=7.6)
    ax.set_ylabel(r"$\kappa_{\mathrm{med}}(\widehat{\mathbf{A}})$", fontsize=9.5)
    ax.set_title("(a)", fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.4); ax.legend(fontsize=8.2)

    # Panel (b): Mean effective neighbor count K_avg across all 3 domains
    ax = axes[0, 1]
    ax.bar(x - w, [r["k_avg"]["mean"] for r in rect_blk["results"]], w, label="Square Cavity", color="#1f4e79", edgecolor="k", lw=0.4)
    ax.bar(x,     [r["k_avg"]["mean"] for r in disk_blk["results"]], w, label="Unit Disk", color="#2e8b57", edgecolor="k", lw=0.4)
    ax.bar(x + w, [r["k_avg"]["mean"] for r in ls_blk["results"]],   w, label="L-Shape (Graded)", color="#d95f02", edgecolor="k", lw=0.4)
    ax.axhline(6.0, color="k", ls=":", lw=1.0, label="Minimum $M_{\\mathrm{supp}}=6$")
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=7.6)
    ax.set_ylabel(r"$K_{\mathrm{avg}}$", fontsize=9.5)
    ax.set_title("(b)", fontweight="bold")
    ax.set_ylim(5.5, max([r["k_avg"]["mean"] for blk in (rect_blk, disk_blk, ls_blk) for r in blk["results"]]) * 1.12)
    ax.grid(axis="y", ls="--", alpha=0.4); ax.legend(fontsize=8.0)

    # Panel (c): Cavity Mean k_c Error (%) on Square & Disk
    ax = axes[1, 0]
    w2 = 0.36
    rm = [r["kc_avg_err_pct"]["mean"] for r in rect_blk["results"]]
    rs = [r["kc_avg_err_pct"]["std"] for r in rect_blk["results"]]
    dm = [r["kc_avg_err_pct"]["mean"] for r in disk_blk["results"]]
    ds = [r["kc_avg_err_pct"]["std"] for r in disk_blk["results"]]
    ax.bar(x - w2 / 2, rm, w2, yerr=rs, capsize=3, label="Square (M=8)", color="#1f4e79", edgecolor="k", lw=0.4)
    ax.bar(x + w2 / 2, dm, w2, yerr=ds, capsize=3, label="Disk (M=7)", color="#2e8b57", edgecolor="k", lw=0.4)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=7.6)
    ax.set_ylabel(r"Mean $k_c$ error (%)", fontsize=9.5)
    ax.set_title("(c)", fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.4); ax.legend(fontsize=8.2)

    # Panel (d): L-shape alpha=4/3 global & corner L2 error
    ax = axes[1, 1]
    lm = [r["a43_cor"]["mean"] for r in ls_blk["results"]]
    ls = [r["a43_cor"]["std"] for r in ls_blk["results"]]
    gm = [r["a43_glb"]["mean"] for r in ls_blk["results"]]
    gs = [r["a43_glb"]["std"] for r in ls_blk["results"]]
    ax.bar(x - w2 / 2, gm, w2, yerr=gs, capsize=3, label="Global $L^2$", color="#64b5cd", edgecolor="k", lw=0.4)
    ax.bar(x + w2 / 2, lm, w2, yerr=ls, capsize=3, label="Corner ($r<0.40$)", color="#d95f02", edgecolor="k", lw=0.4)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=7.6)
    ax.set_ylabel(r"Relative $L^2$ error", fontsize=9.5)
    ax.set_title("(d)", fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.4); ax.legend(fontsize=8.2)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_director_fields_comparison(out_path: str, seed: int = 42) -> int:
    import colorsys
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap, Normalize

    domain = DiskDomain2D(1.0)
    h = 0.095
    coords, v_ref, is_b = generate_pds_repulsion_cloud(
        domain, h=h, n_relax=12, director_mode="random", seed=seed
    )
    strategies = ["random", "crossed_4color", "sdf_alternating", "nematic_relax"]
    panel_labels = ["(a)", "(b)", "(c)", "(d)"]

    n_colors = 256
    hsv_rgb = [colorsys.hsv_to_rgb(i / n_colors, 0.88, 0.76) for i in range(n_colors)]
    cmap = ListedColormap(hsv_rgb, name="nematic_cyclic_dark")
    norm = Normalize(vmin=0.0, vmax=1.0)

    half_len = 0.36 * h
    theta_bnd = np.linspace(0.0, 2.0 * np.pi, 361)
    cx_bnd, cy_bnd = np.cos(theta_bnd), np.sin(theta_bnd)

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 9.2))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.11, wspace=0.04, hspace=0.08)

    int_mask = ~is_b
    bnd_mask = is_b

    for ax, strat, label in zip(axes.flat, strategies, panel_labels):
        vecs = assign_directors(coords, is_b, v_ref, strategy=strat, domain=domain, seed=seed)

        ax.fill(cx_bnd, cy_bnd, facecolor="#FAFAFC", edgecolor="#333333", lw=0.9, zorder=0)

        # Interior bidirectional directors colored by angle mod pi
        p_int = coords[int_mask]
        v_int = vecs[int_mask]
        ang = np.mod(np.arctan2(v_int[:, 1], v_int[:, 0]), np.pi) / np.pi
        segs_int = np.stack([p_int - half_len * v_int, p_int + half_len * v_int], axis=1)
        lc_int = LineCollection(
            segs_int,
            colors=cmap(norm(ang)),
            linewidths=1.8,
            capstyle="round",
            zorder=2,
        )
        ax.add_collection(lc_int)
        ax.scatter(p_int[:, 0], p_int[:, 1], s=4.5, c="#222222", linewidths=0, zorder=3)

        # Boundary bidirectional tangential directors and red square markers
        p_bnd = coords[bnd_mask]
        v_bnd = vecs[bnd_mask]
        segs_bnd = np.stack([p_bnd - half_len * v_bnd, p_bnd + half_len * v_bnd], axis=1)
        lc_bnd = LineCollection(
            segs_bnd,
            colors="#111111",
            linewidths=1.9,
            capstyle="round",
            zorder=2,
        )
        ax.add_collection(lc_bnd)
        ax.scatter(p_bnd[:, 0], p_bnd[:, 1], s=12, marker="s", c="#C62828", linewidths=0, zorder=4)

        ax.set_title(label, fontsize=11, fontweight="bold", pad=4)
        ax.set_aspect("equal")
        ax.set_xlim(-1.10, 1.10)
        ax.set_ylim(-1.10, 1.10)
        ax.axis("off")

    cax = fig.add_axes([0.18, 0.055, 0.64, 0.022])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["0°", "45°", "90°", "135°", "180°"])
    cbar.ax.tick_params(labelsize=9.5)
    cbar.set_label(r"Director angle $\theta_i$ (mod $180^\circ$)", fontsize=10.5, labelpad=5)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return len(coords)


def main():
    parser = argparse.ArgumentParser(description="Benchmark 7 interior director strategies across 3 domains.")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tol-hat", type=float, default=0.80)
    parser.add_argument("--max-k", type=int, default=24)
    args = parser.parse_args()

    seeds = [args.seed + i for i in range(args.seeds)]
    print(f"Running {len(DIRECTOR_STRATEGIES)} director strategies on PDS+Repulsion across 3 domains (seeds={seeds})...")

    rect_blk = run_cavity_domain("rect", seeds, tol_hat=args.tol_hat, max_k=args.max_k)
    disk_blk = run_cavity_domain("disk", seeds, tol_hat=args.tol_hat, max_k=args.max_k)
    ls_blk = run_lshape_domain(seeds, tol_hat=args.tol_hat, max_k=args.max_k)

    print_cavity_table(rect_blk)
    print_cavity_table(disk_blk)
    print_lshape_table(ls_blk)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_DIR, "benchmark_director_strategies_2d.json")
    fig_path = os.path.join(RESULTS_DIR, "fig_director_strategies_comparison.png")

    payload = {
        "config": {"seeds": seeds, "tol_hat": args.tol_hat, "max_k": args.max_k, "spatial_backbone": "pds_repulsion"},
        "rect": rect_blk,
        "disk": disk_blk,
        "lshape": ls_blk,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    n_disk = plot_director_fields_comparison(fig_path, seed=args.seed)
    print(f"\nSaved JSON:   {json_path}")
    print(f"Saved figure: {fig_path} (unit-disk seed={args.seed}, N={n_disk})")


if __name__ == "__main__":
    main()
