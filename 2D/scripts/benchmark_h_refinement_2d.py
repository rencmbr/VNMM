#!/usr/bin/env python3
"""
benchmark_h_refinement_2d.py
============================
Multi-seed h-refinement convergence benchmark for the VNMM (P^1) pipeline on
the ``PDS + Repulsion`` spatial backbone across three 2D domains:

1. Square PEC cavity ([0, pi]^2, s_div = 12.0, lowest 8 modes):
   Comparing ``random``, ``crossed_4color``, ``crossed4_nematic``, and
   ``sobol_crossed_4color``. (2x the regular-grid penalty following the
   irregular-cloud safety margin in the stabilized VNMM 2D study.)
2. Unit-disk PEC cavity (R = 1, s_div = 6.0, lowest 7 well-separated modes):
   Comparing ``random``, ``crossed_4color``, and ``crossed4_nematic``.
3. Canonical non-convex L-shape direct vector-E electrostatics
   ([-1, 1]^2 \\ [0, 1]^2, s_div = 1.0, alpha = 4/3, r_grad = 0.65, p = 1.5):
   Comparing ``graded + random``, ``graded + crossed_4color``,
   ``graded + crossed4_nematic``, ``uniform + crossed_4color``, and
   ``uniform + crossed4_nematic``.

Outputs:
- Printed convergence tables and fitted log-log slopes p (with R^2)
- JSON: ``2D/scripts/results/benchmark_h_refinement_2d.json``
- Figure: ``2D/scripts/results/fig_h_refinement_convergence.png``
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

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
DIR_2D = os.path.dirname(SCRIPTS_DIR)
ROOT_DIR = os.path.dirname(DIR_2D)
RESULTS_DIR = os.path.join(SCRIPTS_DIR, "results")

for p in [DIR_2D, ROOT_DIR, SCRIPTS_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.director_generators_2d import assign_directors
from src.eigen_solver_cavity_2d import apply_pec_boundary_conditions
from src.node_cloud_generators_2d import (
    DiskDomain2D,
    LShapeDomain2D,
    RectDomain2D,
    generate_cartesian_cloud,
    generate_pds_repulsion_cloud,
    generate_qmc_cloud,
    make_corner_spacing_func,
)
from scripts.benchmark_director_strategies_2d import (
    _agg,
    _compute_stencil_det_cond,
    _match_cavity_modes,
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


def _fit_slope(h_vals: List[float], err_vals: List[float]) -> Dict[str, float]:
    h_arr = np.asarray(h_vals, dtype=float)
    e_arr = np.asarray(err_vals, dtype=float)
    mask = np.isfinite(h_arr) & np.isfinite(e_arr) & (h_arr > 0.0) & (e_arr > 0.0)
    if np.sum(mask) < 2:
        return {"p": float("nan"), "intercept": float("nan"), "r2": float("nan")}
    x = np.log(h_arr[mask])
    y = np.log(e_arr[mask])
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    return {"p": float(slope), "intercept": float(intercept), "r2": float(r2)}


def _add_ref_slope(ax, h_vals, y_anchor, order: float, label: str, style: str = "--"):
    h_arr = np.asarray(h_vals, dtype=float)
    h_min, h_max = float(np.min(h_arr)), float(np.max(h_arr))
    hs = np.array([h_min, h_max])
    ys = y_anchor * (hs / h_max) ** order
    ax.loglog(hs, ys, style, color="0.45", linewidth=1.1, label=label)


def run_cavity_refinement(
    domain_kind: str,
    levels: List[Tuple],
    strategies: List[str],
    seeds: List[int],
    tol_hat: float = 0.80,
    max_k: int = 24,
    s_div: float = 6.0,
) -> Dict:
    if domain_kind == "rect":
        domain = RectDomain2D(np.pi, np.pi)
        area = math.pi ** 2
        modes = analytical_rect_modes(np.pi, np.pi, 12)
        n_target = 8
        lx, ly, R = math.pi, math.pi, None
    else:
        domain = DiskDomain2D(1.0)
        area = math.pi
        modes, _ = analytical_circular_modes(1.0, n_modes=12)
        n_target = 7
        lx, ly, R = 2.0, 2.0, 1.0

    by_strategy: Dict[str, List[Dict]] = {s: [] for s in strategies}

    for lvl in levels:
        if domain_kind == "rect":
            h, n_sub = lvl
            gp, gw = generate_rect_gauss_points(np.pi, np.pi, n_sub, n_sub, 3)
            groups = build_rect_analytical_basis(modes, np.pi, np.pi, gp, gw)
            lvl_label = f"h={h:.4f} (n_sub={n_sub})"
        else:
            h, n_r, n_theta = lvl
            gp, gw = _disk_gauss_points(1.0, n_r=n_r, n_theta=n_theta)
            groups = build_circular_analytical_basis(modes, 1.0, gp, gw)
            lvl_label = f"h={h:.4f} ({n_r}x{n_theta})"

        print(f"  [{domain_kind}] Level {lvl_label}, n_gauss={len(gp)} ...")
        clouds_pds = []
        t_gen_pds = []
        for sd in seeds:
            tg0 = time.perf_counter()
            cl = generate_pds_repulsion_cloud(domain, h=h, n_relax=12, director_mode="random", seed=sd)
            t_gen_pds.append(time.perf_counter() - tg0)
            clouds_pds.append(cl)

        clouds_sobol = []
        t_gen_sobol = []
        if "sobol_crossed_4color" in strategies:
            c_ref, _, b_ref = generate_cartesian_cloud(domain, h, director_mode="random", seed=seeds[0])
            n_int_target = int(np.sum(~b_ref))
            for sd in seeds:
                tg0 = time.perf_counter()
                cl = generate_qmc_cloud(
                    domain, h, sequence="sobol", n_interior_target=n_int_target,
                    director_mode="random", seed=sd,
                )
                t_gen_sobol.append(time.perf_counter() - tg0)
                clouds_sobol.append(cl)

        for strat in strategies:
            use_sobol = strat == "sobol_crossed_4color"
            dir_strat = "crossed_4color" if use_sobol else strat
            clouds = clouds_sobol if use_sobol else clouds_pds
            t_gens = t_gen_sobol if use_sobol else t_gen_pds
            runs = []
            for sd, (coords, v_ref, is_b), t_gen in zip(seeds, clouds, t_gens):
                td0 = time.perf_counter()
                vecs = assign_directors(coords, is_b, v_ref, strategy=dir_strat, domain=domain, seed=sd)
                t_dir = time.perf_counter() - td0
                ta0 = time.perf_counter()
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
                t_asm = time.perf_counter() - ta0
                _, conds = _compute_stencil_det_cond(coords, vecs, gp, gd["nodes"])
                fb_pct = 100.0 * stats["n_fallback"] / max(stats["n_gauss"], 1)

                if domain_kind == "rect":
                    E_n, _ = eval_rect_mode_field(1, 1, np.pi, np.pi, coords)
                    E_ex, curl_ex = eval_rect_mode_field(1, 1, np.pi, np.pi, gp)
                else:
                    E_n, _ = eval_circular_mode_field(1, 1, "cos", 1.0, coords)
                    E_ex, curl_ex = eval_circular_mode_field(1, 1, "cos", 1.0, gp)
                e_ex = np.sum(E_n * vecs, axis=1)
                E_h, curl_h, _ = evaluate_discrete_field_at_gauss(e_ex, gd)
                rms_E = float(
                    np.sqrt(np.sum(gw * np.sum((E_h - E_ex) ** 2, axis=1)))
                    / np.sqrt(np.sum(gw * np.sum(E_ex ** 2, axis=1)))
                )
                rms_curl = float(
                    np.sqrt(np.sum(gw * (curl_h - curl_ex) ** 2))
                    / np.sqrt(np.sum(gw * curl_ex ** 2))
                )

                ts0 = time.perf_counter()
                kcr, mr, _ = apply_pec_boundary_conditions(K_curl, M, is_b)
                kdr, _, _ = apply_pec_boundary_conditions(K_div, M, is_b)
                cls = classify_cavity_modes(
                    kcr, kdr, mr, _, len(coords), s_div, modes, gd, groups,
                    lx=math.pi, ly=math.pi, R=R, n_compute=28,
                )
                t_solve = time.perf_counter() - ts0
                n_m, kc_avg, kc_max = _match_cavity_modes(cls, modes, groups, n_target)

                n_nodes = len(coords)
                runs.append({
                    "seed": sd,
                    "n_nodes": n_nodes,
                    "h_eff": math.sqrt(area / n_nodes),
                    "time_gen_s": t_gen,
                    "time_dir_s": t_dir,
                    "time_asm_s": t_asm,
                    "time_solve_s": t_solve,
                    "cond_med": float(np.median(conds)),
                    "k_avg": float(stats["k_mean"]),
                    "fallback_pct": float(fb_pct),
                    "rms_E": rms_E,
                    "rms_curl": rms_curl,
                    "n_matched": int(n_m),
                    "mean_kc_err": kc_avg,
                    "max_kc_err": kc_max,
                })

            by_strategy[strat].append({
                "h_param": float(h),
                "n_gauss": int(len(gp)),
                "n_nodes": _agg([r["n_nodes"] for r in runs]),
                "h_eff": _agg([r["h_eff"] for r in runs]),
                "time_gen_s": _agg([r["time_gen_s"] for r in runs]),
                "time_dir_s": _agg([r["time_dir_s"] for r in runs]),
                "time_asm_s": _agg([r["time_asm_s"] for r in runs]),
                "time_solve_s": _agg([r["time_solve_s"] for r in runs]),
                "cond_med": _agg([r["cond_med"] for r in runs]),
                "k_avg": _agg([r["k_avg"] for r in runs]),
                "fallback_pct": _agg([r["fallback_pct"] for r in runs]),
                "rms_E": _agg([r["rms_E"] for r in runs]),
                "rms_curl": _agg([r["rms_curl"] for r in runs]),
                "n_matched_min": int(np.min([r["n_matched"] for r in runs])),
                "n_target": n_target,
                "mean_kc_err": _agg([r["mean_kc_err"] for r in runs]),
                "max_kc_err": _agg([r["max_kc_err"] for r in runs]),
            })

    slopes: Dict[str, Dict[str, Dict[str, float]]] = {}
    for strat in strategies:
        rows = by_strategy[strat]
        hs = [r["h_eff"]["mean"] for r in rows]
        slopes[strat] = {
            "rms_E": _fit_slope(hs, [r["rms_E"]["mean"] for r in rows]),
            "rms_curl": _fit_slope(hs, [r["rms_curl"]["mean"] for r in rows]),
            "mean_kc_err": _fit_slope(hs, [r["mean_kc_err"]["mean"] for r in rows]),
        }

    return {
        "domain": domain_kind,
        "n_target": n_target,
        "s_div": s_div,
        "by_strategy": by_strategy,
        "slopes": slopes,
    }


def run_lshape_refinement(
    levels: List[Tuple[float, int]],
    seeds: List[int],
    tol_hat: float = 0.80,
    max_k: int = 24,
) -> Dict:
    domain = LShapeDomain2D(1.0)
    area = 3.0
    pipelines = [
        ("graded + random", True, "random"),
        ("graded + crossed_4color", True, "crossed_4color"),
        ("graded + crossed4_nematic", True, "crossed4_nematic"),
        ("uniform + crossed_4color", False, "crossed_4color"),
        ("uniform + crossed4_nematic", False, "crossed4_nematic"),
    ]
    by_pipeline: Dict[str, List[Dict]] = {name: [] for name, _, _ in pipelines}
    field_fn = lambda pts: eval_lshape_electrostatic_field(pts, alpha=4.0 / 3.0)

    for scale, n_sub in levels:
        h_min = 0.045 * scale
        h_max = 0.145 * scale
        h_unif = 0.105 * scale
        h_func = make_corner_spacing_func((0.0, 0.0), h_min, h_max, 0.65, 1.5)
        gp, gw = generate_lshape_gauss_points(1.0, n_sub=n_sub, points_per_dir=3)
        print(f"  [lshape] scale={scale:.2f}, n_sub={n_sub}, n_gauss={len(gp)} ...")

        clouds_graded = [
            generate_pds_repulsion_cloud(domain, h=h_max, h_func=h_func, n_relax=12, director_mode="random", seed=sd)
            for sd in seeds
        ]
        clouds_unif = [
            generate_pds_repulsion_cloud(domain, h=h_unif, n_relax=12, director_mode="random", seed=sd)
            for sd in seeds
        ]

        for name, is_graded, strat in pipelines:
            clouds = clouds_graded if is_graded else clouds_unif
            runs = []
            for sd, (coords, v_ref, is_b) in zip(seeds, clouds):
                vecs = assign_directors(coords, is_b, v_ref, strategy=strat, domain=domain, seed=sd)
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
                _, conds = _compute_stencil_det_cond(coords, vecs, gp, gd["nodes"])
                fb_pct = 100.0 * stats["n_fallback"] / max(stats["n_gauss"], 1)
                res = solve_lshape_electrostatic_vnmm(
                    K_curl, K_div, coords, vecs, is_b, gp, gw, gd, field_fn
                )
                n_nodes = len(coords)
                runs.append({
                    "seed": sd,
                    "n_nodes": n_nodes,
                    "h_eff": math.sqrt(area / n_nodes),
                    "cond_med": float(np.median(conds)),
                    "k_avg": float(stats["k_mean"]),
                    "fallback_pct": float(fb_pct),
                    "rel_L2_global": res["err_E_global"],
                    "rel_L2_corner": res["err_E_corner"],
                })

            by_pipeline[name].append({
                "scale": float(scale),
                "n_gauss": int(len(gp)),
                "n_nodes": _agg([r["n_nodes"] for r in runs]),
                "h_eff": _agg([r["h_eff"] for r in runs]),
                "cond_med": _agg([r["cond_med"] for r in runs]),
                "k_avg": _agg([r["k_avg"] for r in runs]),
                "fallback_pct": _agg([r["fallback_pct"] for r in runs]),
                "rel_L2_global": _agg([r["rel_L2_global"] for r in runs]),
                "rel_L2_corner": _agg([r["rel_L2_corner"] for r in runs]),
            })

    slopes: Dict[str, Dict[str, Dict[str, float]]] = {}
    for name, _, _ in pipelines:
        rows = by_pipeline[name]
        hs = [r["h_eff"]["mean"] for r in rows]
        slopes[name] = {
            "rel_L2_global": _fit_slope(hs, [r["rel_L2_global"]["mean"] for r in rows]),
            "rel_L2_corner": _fit_slope(hs, [r["rel_L2_corner"]["mean"] for r in rows]),
        }

    return {
        "domain": "lshape",
        "alpha": 4.0 / 3.0,
        "s_div": 1.0,
        "by_pipeline": by_pipeline,
        "slopes": slopes,
    }


def _print_cavity_table(data: Dict, title: str):
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)
    print(
        f"{'Strategy':18s} {'N':>6s} {'h_eff':>8s} {'cond':>6s} {'K_avg':>6s} {'fb%':>5s} "
        f"{'RMS_E':>9s} {'RMS_curl':>9s} {'M/T':>5s} {'kc_avg%':>9s} {'kc_max%':>9s}"
    )
    print("-" * 110)
    n_t = data["n_target"]
    for strat, rows in data["by_strategy"].items():
        for r in rows:
            print(
                f"{strat:18s} {r['n_nodes']['mean']:6.1f} {r['h_eff']['mean']:8.4f} "
                f"{r['cond_med']['mean']:6.2f} {r['k_avg']['mean']:6.2f} {r['fallback_pct']['mean']:5.2f} "
                f"{r['rms_E']['mean']:9.4e} {r['rms_curl']['mean']:9.4e} "
                f"{r['n_matched_min']:2d}/{n_t:<2d} "
                f"{r['mean_kc_err']['mean']:8.3f}% {r['max_kc_err']['mean']:8.3f}%"
            )
        sl = data["slopes"][strat]
        print(
            f"  -> Slopes ({strat}): "
            f"RMS_E p={sl['rms_E']['p']:.2f} (R2={sl['rms_E']['r2']:.3f}), "
            f"RMS_curl p={sl['rms_curl']['p']:.2f} (R2={sl['rms_curl']['r2']:.3f}), "
            f"kc_avg p={sl['mean_kc_err']['p']:.2f} (R2={sl['mean_kc_err']['r2']:.3f})"
        )
        print("-" * 110)


def _print_lshape_table(data: Dict):
    print("\n" + "=" * 110)
    print("L-SHAPE DIRECT VECTOR-E ELECTROSTATICS (alpha = 4/3, s_div = 1.0, r_grad = 0.65, p = 1.5)")
    print("=" * 110)
    print(
        f"{'Pipeline':28s} {'N':>6s} {'h_eff':>8s} {'cond':>6s} {'K_avg':>6s} {'fb%':>5s} "
        f"{'L2_global':>11s} {'L2_corner':>11s}"
    )
    print("-" * 110)
    for name, rows in data["by_pipeline"].items():
        for r in rows:
            print(
                f"{name:28s} {r['n_nodes']['mean']:6.1f} {r['h_eff']['mean']:8.4f} "
                f"{r['cond_med']['mean']:6.2f} {r['k_avg']['mean']:6.2f} {r['fallback_pct']['mean']:5.2f} "
                f"{r['rel_L2_global']['mean']:11.4e} {r['rel_L2_corner']['mean']:11.4e}"
            )
        sl = data["slopes"][name]
        print(
            f"  -> Slopes ({name}): "
            f"L2_global p={sl['rel_L2_global']['p']:.2f} (R2={sl['rel_L2_global']['r2']:.3f}), "
            f"L2_corner p={sl['rel_L2_corner']['p']:.2f} (R2={sl['rel_L2_corner']['r2']:.3f})"
        )
        print("-" * 110)


def plot_convergence(rect_data: Dict, disk_data: Dict, lshape_data: Dict, out_path: str):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=160)

    style_map = {
        "random": ("o-", "#7f8c8d", "PDS+Rep + Random"),
        "crossed_4color": ("s-", "#1f77b4", "PDS+Rep + Crossed 4-color"),
        "crossed4_nematic": ("^-", "#d62728", "PDS+Rep + Crossed4+Nematic"),
        "sobol_crossed_4color": ("D--", "#9467bd", "Sobol' QMC + Crossed 4-color"),
    }

    # Panel 1: Square cavity mean k_c error (%)
    ax = axes[0]
    all_h = []
    anchor_y = 0.0
    for strat in rect_data["by_strategy"].keys():
        rows = rect_data["by_strategy"][strat]
        hs = [r["h_eff"]["mean"] for r in rows]
        ys = [r["mean_kc_err"]["mean"] for r in rows]
        es = [r["mean_kc_err"]["std"] for r in rows]
        p_val = rect_data["slopes"][strat]["mean_kc_err"]["p"]
        fmt, col, lbl = style_map[strat]
        ax.errorbar(hs, ys, yerr=es, fmt=fmt, color=col, capsize=3, linewidth=1.6, markersize=5,
                    label=f"{lbl} (p={p_val:.2f})")
        all_h.extend(hs)
        if strat == "random":
            anchor_y = ys[0] * 1.35
    ax.set_xscale("log")
    ax.set_yscale("log")
    _add_ref_slope(ax, all_h, anchor_y, 1.0, r"$\mathcal{O}(h)$", "--")
    _add_ref_slope(ax, all_h, anchor_y * 0.45, 2.0, r"$\mathcal{O}(h^2)$", ":")
    ax.set_xticks([0.07, 0.09, 0.12, 0.15, 0.18, 0.24])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_title("(a)", fontweight="bold")
    ax.set_xlabel(r"$h_{\mathrm{eff}} = \sqrt{|\Omega|/N}$")
    ax.set_ylabel("Mean relative $k_c$ error (%)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.2, loc="lower right")

    # Panel 2: Disk cavity mean k_c error (%)
    ax = axes[1]
    all_h = []
    anchor_y = 0.0
    for strat in ["random", "crossed_4color", "crossed4_nematic"]:
        rows = disk_data["by_strategy"][strat]
        hs = [r["h_eff"]["mean"] for r in rows]
        ys = [r["mean_kc_err"]["mean"] for r in rows]
        es = [r["mean_kc_err"]["std"] for r in rows]
        p_val = disk_data["slopes"][strat]["mean_kc_err"]["p"]
        fmt, col, lbl = style_map[strat]
        ax.errorbar(hs, ys, yerr=es, fmt=fmt, color=col, capsize=3, linewidth=1.8, markersize=6,
                    label=f"{lbl} (p={p_val:.2f})")
        all_h.extend(hs)
        if strat == "random":
            anchor_y = ys[0] * 1.35
    ax.set_xscale("log")
    ax.set_yscale("log")
    _add_ref_slope(ax, all_h, anchor_y, 1.0, r"$\mathcal{O}(h)$", "--")
    _add_ref_slope(ax, all_h, anchor_y * 0.45, 2.0, r"$\mathcal{O}(h^2)$", ":")
    ax.set_xticks(sorted({round(v, 4) for v in all_h}))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_title("(b)", fontweight="bold")
    ax.set_xlabel(r"$h_{\mathrm{eff}} = \sqrt{|\Omega|/N}$")
    ax.set_ylabel("Mean relative $k_c$ error (%)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # Panel 3: L-shape global relative L^2 error (alpha = 4/3)
    ax = axes[2]
    ls_styles = {
        "graded + random": ("o-", "#7f8c8d", "Graded + Random"),
        "graded + crossed_4color": ("s-", "#1f77b4", "Graded + Crossed 4-color"),
        "graded + crossed4_nematic": ("^-", "#d62728", "Graded + Crossed4+Nematic"),
        "uniform + crossed_4color": ("s--", "#ff7f0e", "Uniform + Crossed 4-color"),
        "uniform + crossed4_nematic": ("D--", "#2ca02c", "Uniform + Crossed4+Nematic"),
    }
    all_h = []
    anchor_y = 0.0
    for name, (fmt, col, lbl) in ls_styles.items():
        if name not in lshape_data["by_pipeline"]:
            continue
        rows = lshape_data["by_pipeline"][name]
        hs = [r["h_eff"]["mean"] for r in rows]
        ys = [r["rel_L2_global"]["mean"] for r in rows]
        es = [r["rel_L2_global"]["std"] for r in rows]
        p_val = lshape_data["slopes"][name]["rel_L2_global"]["p"]
        ax.errorbar(hs, ys, yerr=es, fmt=fmt, color=col, capsize=3, linewidth=1.8, markersize=6,
                    label=f"{lbl} (p={p_val:.2f})")
        all_h.extend(hs)
        if name == "graded + random":
            anchor_y = ys[0] * 1.45
    ax.set_xscale("log")
    ax.set_yscale("log")
    _add_ref_slope(ax, all_h, anchor_y, 1.0, r"$\mathcal{O}(h)$", "--")
    _add_ref_slope(ax, all_h, anchor_y * 0.50, 2.0, r"$\mathcal{O}(h^2)$", ":")
    lshape_ticks = sorted({round(r["h_eff"]["mean"], 4) for r in lshape_data["by_pipeline"]["graded + random"]})
    ax.set_xticks(lshape_ticks)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_title("(c)", fontweight="bold")
    ax.set_xlabel(r"$h_{\mathrm{eff}} = \sqrt{|\Omega|/N}$")
    ax.set_ylabel(r"Relative $L^2$ error $\|\vec{E}^h - \vec{E}\|_{L^2} / \|\vec{E}\|_{L^2}$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.0, loc="lower right")

    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="2D VNMM h-refinement benchmark")
    parser.add_argument(
        "--disk-only",
        action="store_true",
        help="Re-run only the unit-disk refinement and reuse existing rect/lshape JSON data",
    )
    parser.add_argument(
        "--rect-only",
        action="store_true",
        help="Re-run only the extended square cavity refinement (including Sobol' + crossed_4color) and reuse disk/lshape JSON data",
    )
    parser.add_argument(
        "--lshape-only",
        action="store_true",
        help="Re-run only the L-shape refinement and reuse existing rect/disk JSON data",
    )
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_DIR, "benchmark_h_refinement_2d.json")
    fig_path = os.path.join(RESULTS_DIR, "fig_h_refinement_convergence.png")

    seeds = [42, 43, 44]
    strategies = ["random", "crossed_4color", "crossed4_nematic"]
    rect_strategies = ["random", "crossed_4color", "crossed4_nematic", "sobol_crossed_4color"]

    t0 = time.perf_counter()
    print("Running h-refinement benchmark (seeds =", seeds, ", disk_only =", args.disk_only, ", rect_only =", args.rect_only, ")...")

    rect_levels = [(math.pi / 12, 14), (math.pi / 16, 18), (math.pi / 20, 22), (math.pi / 26, 28), (math.pi / 36, 38), (math.pi / 46, 48)]
    disk_levels = [(0.16, 20, 56), (0.12, 26, 76), (0.095, 32, 96), (0.072, 44, 132)]
    s_div_rect = 12.0  # 2x regular-grid penalty for irregular-cloud safety margin

    if args.disk_only:
        with open(json_path, "r") as f:
            prev = json.load(f)
        rect_data = prev["rect"]
        lshape_data = prev["lshape"]
        disk_data = run_cavity_refinement("disk", disk_levels, strategies, seeds)
        elapsed = time.perf_counter() - t0
        _print_cavity_table(disk_data, "UNIT-DISK PEC CAVITY h-REFINEMENT (R = 1, s_div = 6.0, 7 modes, DENSE QUADRATURE)")
    elif args.rect_only:
        with open(json_path, "r") as f:
            prev = json.load(f)
        disk_data = prev["disk"]
        lshape_data = prev["lshape"]
        rect_data = run_cavity_refinement("rect", rect_levels, rect_strategies, seeds, s_div=s_div_rect)
        elapsed = time.perf_counter() - t0
        _print_cavity_table(rect_data, f"SQUARE PEC CAVITY EXTENDED h-REFINEMENT ([0, pi]^2, s_div = {s_div_rect:.1f}, 8 modes)")
    elif args.lshape_only:
        with open(json_path, "r") as f:
            prev = json.load(f)
        rect_data = prev["rect"]
        disk_data = prev["disk"]
        lshape_levels = [(1.40, 10), (1.05, 12), (0.80, 16), (0.60, 20)]
        lshape_data = run_lshape_refinement(lshape_levels, seeds)
        elapsed = time.perf_counter() - t0
        _print_lshape_table(lshape_data)
    else:
        rect_data = run_cavity_refinement("rect", rect_levels, rect_strategies, seeds, s_div=s_div_rect)

        disk_data = run_cavity_refinement("disk", disk_levels, strategies, seeds)

        lshape_levels = [(1.40, 10), (1.05, 12), (0.80, 16), (0.60, 20)]
        lshape_data = run_lshape_refinement(lshape_levels, seeds)

        elapsed = time.perf_counter() - t0
        _print_cavity_table(rect_data, f"SQUARE PEC CAVITY EXTENDED h-REFINEMENT ([0, pi]^2, s_div = {s_div_rect:.1f}, 8 modes)")
        _print_cavity_table(disk_data, "UNIT-DISK PEC CAVITY h-REFINEMENT (R = 1, s_div = 6.0, 7 modes)")
        _print_lshape_table(lshape_data)

    print(f"\nTotal runtime: {elapsed:.1f} s")

    payload = {
        "seeds": seeds,
        "elapsed_s": elapsed,
        "rect": rect_data,
        "disk": disk_data,
        "lshape": lshape_data,
    }
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    plot_convergence(rect_data, disk_data, lshape_data, fig_path)
    print(f"Saved JSON:   {json_path}")
    print(f"Saved Figure: {fig_path}")


if __name__ == "__main__":
    main()
