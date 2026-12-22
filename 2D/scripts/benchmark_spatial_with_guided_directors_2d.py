#!/usr/bin/env python3
"""
benchmark_spatial_with_guided_directors_2d.py
=============================================
Paired 5-seed (42--46) cross-validation evaluating ALL spatial node-cloud
generators from Phase 1 under BOTH ``random`` and ``crossed_4color`` interior
vector directors on the exact same nodal coordinates for each seed.

Domains:
1. Square PEC cavity ([0, pi]^2, h = pi/20, 20x20x3x3 GL, s_div = 6.0, M/8):
   7 generators at matched N ~ 441.
2. Unit-disk PEC cavity (R = 1, h = 0.095, dense 32x96 polar GP, s_div = 6.0,
   well-separated target M/7 TE_11..TE_31):
   7 generators at matched N ~ 377--383.
3. L-shape direct vector-E electrostatics ([-1, 1]^2 \\ [0, 1]^2, alpha = 4/3,
   s_div = 1.0, 12x12x3x3x3 GL, h_min = 0.045, h_max = 0.145, r_grad = 1.0,
   p = 1.0): 6 uniform & corner-graded generators at matched N ~ 289.

Outputs:
- Printed paired comparison tables (random vs. crossed_4color + delta%)
- JSON: ``2D/scripts/results/benchmark_spatial_guided_2d.json``
- Figure: ``2D/scripts/results/fig_spatial_guided_crossval.png``
"""

from __future__ import annotations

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
    generate_cvt_lloyd_cloud,
    generate_hexagonal_cloud,
    generate_pds_repulsion_cloud,
    generate_qmc_cloud,
    generate_slak_kosec_pds_cloud,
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
    generate_rect_gauss_points,
)


def _pct_delta(val_old: float, val_new: float) -> float:
    if not np.isfinite(val_old) or val_old == 0.0:
        return float("nan")
    return (val_new - val_old) / val_old * 100.0


def run_cavity_crossval(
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
        n_target = 7
        lx, ly, R = 2.0, 2.0, 1.0

    h_hex = h * math.sqrt(2.0 / math.sqrt(3.0))
    c_ref, _, b_ref = generate_cartesian_cloud(domain, h, director_mode="random", seed=seeds[0])
    n_int_target = int(np.sum(~b_ref))

    gen_defs = [
        ("Cartesian", lambda sd: generate_cartesian_cloud(domain, h, director_mode="random", seed=sd)),
        ("Hexagonal", lambda sd: generate_hexagonal_cloud(domain, h, h_interior=h_hex, director_mode="random", seed=sd)),
        ("Halton (QMC)", lambda sd: generate_qmc_cloud(domain, h, sequence="halton", n_interior_target=n_int_target, director_mode="random", seed=sd)),
        ("Sobol' (QMC)", lambda sd: generate_qmc_cloud(domain, h, sequence="sobol", n_interior_target=n_int_target, director_mode="random", seed=sd)),
        ("Slak-Kosec PDS", lambda sd: generate_slak_kosec_pds_cloud(domain, h, director_mode="random", seed=sd)),
        ("PDS + Repulsion", lambda sd: generate_pds_repulsion_cloud(domain, h, n_relax=12, director_mode="random", seed=sd)),
        ("CVT / Lloyd", lambda sd: generate_cvt_lloyd_cloud(domain, h, n_iter=25, eval_grid_n=180, director_mode="random", seed=sd)),
    ]

    rows = []
    for gen_name, gen_fn in gen_defs:
        print(f"  [{domain_kind}] {gen_name} ...")
        by_dir: Dict[str, List[Dict]] = {"random": [], "crossed_4color": []}
        for sd in seeds:
            coords, v_ref, is_b = gen_fn(sd)
            for strat in ("random", "crossed_4color"):
                vecs = assign_directors(coords, is_b, v_ref, strategy=strat, domain=domain, seed=sd)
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
                _, conds = _compute_stencil_det_cond(coords, vecs, gp, gd["nodes"])
                fb_pct = 100.0 * stats["n_fallback"] / max(stats["n_gauss"], 1)

                kcr, mr, _ = apply_pec_boundary_conditions(K_curl, M, is_b)
                kdr, _, _ = apply_pec_boundary_conditions(K_div, M, is_b)
                cls = classify_cavity_modes(
                    kcr, kdr, mr, _, len(coords), s_div, modes, gd, groups,
                    lx=np.pi, ly=np.pi, R=R, n_compute=28,
                )
                n_m, kc_avg, kc_max = _match_cavity_modes(cls, modes, groups, n_target)
                by_dir[strat].append({
                    "n_nodes": len(coords),
                    "cond_med": float(np.median(conds)),
                    "k_avg": float(stats["k_mean"]),
                    "fallback_pct": float(fb_pct),
                    "n_matched": int(n_m),
                    "kc_avg_err": kc_avg,
                    "kc_max_err": kc_max,
                })

        entry = {"generator": gen_name, "n_nodes": float(np.mean([r["n_nodes"] for r in by_dir["random"]]))}
        for strat in ("random", "crossed_4color"):
            runs = by_dir[strat]
            entry[strat] = {
                "cond_med": _agg([r["cond_med"] for r in runs]),
                "k_avg": _agg([r["k_avg"] for r in runs]),
                "fallback_pct": _agg([r["fallback_pct"] for r in runs]),
                "n_matched_min": int(np.min([r["n_matched"] for r in runs])),
                "n_target": n_target,
                "kc_avg_err": _agg([r["kc_avg_err"] for r in runs]),
                "kc_max_err": _agg([r["kc_max_err"] for r in runs]),
            }
        entry["delta_cond_pct"] = _pct_delta(entry["random"]["cond_med"]["mean"], entry["crossed_4color"]["cond_med"]["mean"])
        entry["delta_err_pct"] = _pct_delta(entry["random"]["kc_avg_err"]["mean"], entry["crossed_4color"]["kc_avg_err"]["mean"])
        rows.append(entry)

    return {"domain": domain_kind, "n_target": n_target, "n_gauss": int(len(gp)), "rows": rows}


def run_lshape_crossval(
    seeds: List[int],
    tol_hat: float = 0.80,
    max_k: int = 24,
) -> Dict:
    domain = LShapeDomain2D(1.0)
    h_min, h_max = 0.045, 0.145
    h_func = make_corner_spacing_func((0.0, 0.0), h_min, h_max, 1.0, 1.0)
    gp, gw = generate_lshape_gauss_points(1.0, n_sub=12, points_per_dir=3)
    field_fn = lambda p: eval_lshape_electrostatic_field(p, alpha=4.0 / 3.0)

    # Match total N of the graded PDS cloud, replicating benchmark_lshape_graded_2d.py
    c_probe, _, _ = generate_slak_kosec_pds_cloud(domain, h=h_max, h_func=h_func, director_mode="random", seed=seeds[0])
    n_target_nodes = len(c_probe)
    best_h, best_diff = 0.105, 10**9
    for cand_h in np.linspace(0.085, 0.130, 19):
        c_try, _, _ = generate_slak_kosec_pds_cloud(domain, h=float(cand_h), director_mode="random", seed=seeds[0])
        diff = abs(len(c_try) - n_target_nodes)
        if diff < best_diff:
            best_diff = diff
            best_h = float(cand_h)
    h_unif = best_h
    print(f"  [lshape] matched h_unif={h_unif:.4f} (target N={n_target_nodes})")

    gen_defs = [
        ("Cartesian (Unif)", lambda sd: generate_cartesian_cloud(domain, h_unif, director_mode="random", seed=sd)),
        ("PDS (Unif)", lambda sd: generate_slak_kosec_pds_cloud(domain, h_unif, director_mode="random", seed=sd)),
        ("PDS+Rep (Unif)", lambda sd: generate_pds_repulsion_cloud(domain, h_unif, n_relax=12, director_mode="random", seed=sd)),
        ("PDS (Graded)", lambda sd: generate_slak_kosec_pds_cloud(domain, h_max, h_func=h_func, director_mode="random", seed=sd)),
        ("PDS+Rep (Graded)", lambda sd: generate_pds_repulsion_cloud(domain, h_max, h_func=h_func, n_relax=12, director_mode="random", seed=sd)),
        ("CVT/Lloyd (Graded)", lambda sd: generate_cvt_lloyd_cloud(domain, h_max, h_func=h_func, n_iter=25, eval_grid_n=240, director_mode="random", seed=sd)),
    ]

    rows = []
    for gen_name, gen_fn in gen_defs:
        print(f"  [lshape] {gen_name} ...")
        by_dir: Dict[str, List[Dict]] = {"random": [], "crossed_4color": []}
        for sd in seeds:
            coords, v_ref, is_b = gen_fn(sd)
            for strat in ("random", "crossed_4color"):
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
                res = solve_lshape_electrostatic_vnmm(K_curl, K_div, coords, vecs, is_b, gp, gw, gd, field_fn)
                by_dir[strat].append({
                    "n_nodes": len(coords),
                    "cond_med": float(np.median(conds)),
                    "k_avg": float(stats["k_mean"]),
                    "fallback_pct": float(fb_pct),
                    "L2_global": res["err_E_global"],
                    "L2_corner": res["err_E_corner"],
                })

        entry = {"generator": gen_name, "n_nodes": float(np.mean([r["n_nodes"] for r in by_dir["random"]]))}
        for strat in ("random", "crossed_4color"):
            runs = by_dir[strat]
            entry[strat] = {
                "cond_med": _agg([r["cond_med"] for r in runs]),
                "k_avg": _agg([r["k_avg"] for r in runs]),
                "fallback_pct": _agg([r["fallback_pct"] for r in runs]),
                "L2_global": _agg([r["L2_global"] for r in runs]),
                "L2_corner": _agg([r["L2_corner"] for r in runs]),
            }
        entry["delta_cond_pct"] = _pct_delta(entry["random"]["cond_med"]["mean"], entry["crossed_4color"]["cond_med"]["mean"])
        entry["delta_glb_pct"] = _pct_delta(entry["random"]["L2_global"]["mean"], entry["crossed_4color"]["L2_global"]["mean"])
        entry["delta_cor_pct"] = _pct_delta(entry["random"]["L2_corner"]["mean"], entry["crossed_4color"]["L2_corner"]["mean"])
        rows.append(entry)

    return {"domain": "lshape", "alpha": 4.0 / 3.0, "n_gauss": int(len(gp)), "rows": rows}


def _print_cavity_table(data: Dict, title: str):
    n_t = data["n_target"]
    print("\n" + "=" * 120)
    print(title)
    print("=" * 120)
    print(
        f"{'Generator':18s} {'N':>5s} | {'rand cond':>9s} {'rand M':>6s} {'rand err% (m±sd)':>16s} | "
        f"{'c4 cond':>7s} {'c4 M':>5s} {'c4 err% (m±sd)':>14s} {'c4 max%':>7s} | {'dErr%':>7s} {'dCond%':>7s}"
    )
    print("-" * 120)
    for r in data["rows"]:
        rd, c4 = r["random"], r["crossed_4color"]
        print(
            f"{r['generator']:18s} {r['n_nodes']:5.0f} | "
            f"{rd['cond_med']['mean']:9.2f} {rd['n_matched_min']:2d}/{n_t:<2d}  "
            f"{rd['kc_avg_err']['mean']:6.2f}±{rd['kc_avg_err']['std']:<5.2f}    | "
            f"{c4['cond_med']['mean']:7.2f} {c4['n_matched_min']:2d}/{n_t:<2d} "
            f"{c4['kc_avg_err']['mean']:6.2f}±{c4['kc_avg_err']['std']:<5.2f}  "
            f"{c4['kc_max_err']['mean']:7.2f} | "
            f"{r['delta_err_pct']:+6.1f}% {r['delta_cond_pct']:+6.1f}%"
        )


def _print_lshape_table(data: Dict):
    print("\n" + "=" * 120)
    print("L-SHAPE DIRECT ELECTROSTATICS CROSS-VALIDATION (alpha = 4/3, s_div = 1.0): random vs. crossed_4color")
    print("=" * 120)
    print(
        f"{'Generator':20s} {'N':>5s} | {'rand cond':>9s} {'rand glb':>10s} {'rand cor':>10s} | "
        f"{'c4 cond':>7s} {'c4 glb':>10s} {'c4 cor':>10s} | {'dGlb%':>7s} {'dCor%':>7s}"
    )
    print("-" * 120)
    for r in data["rows"]:
        rd, c4 = r["random"], r["crossed_4color"]
        print(
            f"{r['generator']:20s} {r['n_nodes']:5.0f} | "
            f"{rd['cond_med']['mean']:9.2f} {rd['L2_global']['mean']:10.4f} {rd['L2_corner']['mean']:10.4f} | "
            f"{c4['cond_med']['mean']:7.2f} {c4['L2_global']['mean']:10.4f} {c4['L2_corner']['mean']:10.4f} | "
            f"{r['delta_glb_pct']:+6.1f}% {r['delta_cor_pct']:+6.1f}%"
        )


def plot_crossval(rect_data: Dict, disk_data: Dict, lshape_data: Dict, out_path: str):
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.8), dpi=160)
    w = 0.37

    for ax, data, title, ylabel in [
        (axes[0], rect_data, "(a)", "Mean relative $k_c$ error (%)"),
        (axes[1], disk_data, "(b)", "Mean relative $k_c$ error (%)"),
    ]:
        rows = data["rows"]
        labels = [r["generator"].replace(" (QMC)", "\n(QMC)").replace("Slak-Kosec ", "SK\n").replace(" + ", "\n+ ") for r in rows]
        x = np.arange(len(rows))
        y_rd = [r["random"]["kc_avg_err"]["mean"] for r in rows]
        e_rd = [r["random"]["kc_avg_err"]["std"] for r in rows]
        y_c4 = [r["crossed_4color"]["kc_avg_err"]["mean"] for r in rows]
        e_c4 = [r["crossed_4color"]["kc_avg_err"]["std"] for r in rows]
        ax.bar(x - w / 2, y_rd, width=w, yerr=e_rd, capsize=2.5, color="#95a5a6", label="random")
        ax.bar(x + w / 2, y_c4, width=w, yerr=e_c4, capsize=2.5, color="#1f77b4", label="crossed_4color")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.5)

    ax = axes[2]
    rows = lshape_data["rows"]
    labels = [r["generator"].replace(" (", "\n(") for r in rows]
    x = np.arange(len(rows))
    y_rd = [r["random"]["L2_global"]["mean"] for r in rows]
    e_rd = [r["random"]["L2_global"]["std"] for r in rows]
    y_c4 = [r["crossed_4color"]["L2_global"]["mean"] for r in rows]
    e_c4 = [r["crossed_4color"]["L2_global"]["std"] for r in rows]
    ax.bar(x - w / 2, y_rd, width=w, yerr=e_rd, capsize=2.5, color="#95a5a6", label="random")
    ax.bar(x + w / 2, y_c4, width=w, yerr=e_c4, capsize=2.5, color="#d62728", label="crossed_4color")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel(r"Global relative $L^2$ error")
    ax.set_title("(c)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_lshape_crossval_fields(out_path: str, seed: int = 42) -> Dict[str, int]:
    import colorsys
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap, Normalize
    from scipy.spatial import cKDTree

    domain = LShapeDomain2D(1.0)
    h_min, h_max = 0.045, 0.145
    h_func = make_corner_spacing_func((0.0, 0.0), h_min, h_max, 1.0, 1.0)

    c_probe, _, _ = generate_slak_kosec_pds_cloud(domain, h=h_max, h_func=h_func, director_mode="random", seed=seed)
    n_target_nodes = len(c_probe)
    best_h, best_diff = 0.105, 10**9
    for cand_h in np.linspace(0.085, 0.130, 19):
        c_try, _, _ = generate_slak_kosec_pds_cloud(domain, h=float(cand_h), director_mode="random", seed=seed)
        diff = abs(len(c_try) - n_target_nodes)
        if diff < best_diff:
            best_diff = diff
            best_h = float(cand_h)
    h_unif = best_h

    cloud_cart = generate_cartesian_cloud(domain, h_unif, director_mode="random", seed=seed)
    cloud_pdsr = generate_pds_repulsion_cloud(domain, h_max, h_func=h_func, n_relax=12, director_mode="random", seed=seed)
    cloud_cvt = generate_cvt_lloyd_cloud(domain, h_max, h_func=h_func, n_iter=25, eval_grid_n=240, director_mode="random", seed=seed)

    panels = [
        ("(a)", "Cartesian (Unif)", cloud_cart, "crossed_4color"),
        ("(b)", "PDS+Rep (Graded)", cloud_pdsr, "random"),
        ("(c)", "PDS+Rep (Graded)", cloud_pdsr, "crossed_4color"),
        ("(d)", "CVT/Lloyd (Graded)", cloud_cvt, "crossed_4color"),
    ]

    n_colors = 256
    hsv_rgb = [colorsys.hsv_to_rgb(i / n_colors, 0.88, 0.76) for i in range(n_colors)]
    cmap = ListedColormap(hsv_rgb, name="nematic_cyclic_dark")
    norm = Normalize(vmin=0.0, vmax=1.0)

    poly = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]])
    theta_arc = np.linspace(0.5 * np.pi, 2.0 * np.pi, 181)
    arc_x, arc_y = 0.40 * np.cos(theta_arc), 0.40 * np.sin(theta_arc)

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 9.2))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.11, wspace=0.04, hspace=0.08)

    node_counts: Dict[str, int] = {}
    for ax, (label, gen_name, (coords, v_ref, is_b), strat) in zip(axes.flat, panels):
        node_counts[gen_name] = len(coords)
        vecs = assign_directors(coords, is_b, v_ref, strategy=strat, domain=domain, seed=seed)

        tree = cKDTree(coords)
        d_nn = tree.query(coords, k=2)[0][:, 1]
        half_len = 0.34 * d_nn

        ax.fill(poly[:, 0], poly[:, 1], facecolor="#FAFAFC", edgecolor="#333333", lw=0.9, zorder=0)
        ax.plot(arc_x, arc_y, color="#777777", ls="--", lw=0.85, alpha=0.75, zorder=1)

        int_mask = ~is_b
        bnd_mask = is_b

        p_int = coords[int_mask]
        v_int = vecs[int_mask]
        hl_int = half_len[int_mask, None]
        ang = np.mod(np.arctan2(v_int[:, 1], v_int[:, 0]), np.pi) / np.pi
        segs_int = np.stack([p_int - hl_int * v_int, p_int + hl_int * v_int], axis=1)
        lc_int = LineCollection(segs_int, colors=cmap(norm(ang)), linewidths=1.7, capstyle="round", zorder=2)
        ax.add_collection(lc_int)
        ax.scatter(p_int[:, 0], p_int[:, 1], s=3.5, c="#222222", linewidths=0, zorder=3)

        p_bnd = coords[bnd_mask]
        v_bnd = vecs[bnd_mask]
        hl_bnd = half_len[bnd_mask, None]
        segs_bnd = np.stack([p_bnd - hl_bnd * v_bnd, p_bnd + hl_bnd * v_bnd], axis=1)
        lc_bnd = LineCollection(segs_bnd, colors="#111111", linewidths=1.8, capstyle="round", zorder=2)
        ax.add_collection(lc_bnd)
        ax.scatter(p_bnd[:, 0], p_bnd[:, 1], s=10, marker="s", c="#C62828", linewidths=0, zorder=4)

        ax.set_title(label, fontsize=11, fontweight="bold", pad=4)
        ax.set_aspect("equal")
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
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
    return node_counts


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    seeds = [42, 43, 44, 45, 46]
    t0 = time.perf_counter()
    print(f"Running spatial x directional cross-validation (seeds={seeds})...")

    rect_data = run_cavity_crossval("rect", seeds)
    disk_data = run_cavity_crossval("disk", seeds)
    lshape_data = run_lshape_crossval(seeds)

    elapsed = time.perf_counter() - t0
    _print_cavity_table(rect_data, "SQUARE PEC CAVITY CROSS-VALIDATION (s_div=6.0, M/8): random vs. crossed_4color")
    _print_cavity_table(disk_data, "UNIT-DISK PEC CAVITY CROSS-VALIDATION (32x96 GP, s_div=6.0, M/7): random vs. crossed_4color")
    _print_lshape_table(lshape_data)
    print(f"\nTotal runtime: {elapsed:.1f} s")

    json_path = os.path.join(RESULTS_DIR, "benchmark_spatial_guided_2d.json")
    fig_path = os.path.join(RESULTS_DIR, "fig_spatial_guided_crossval.png")
    with open(json_path, "w") as f:
        json.dump({"seeds": seeds, "elapsed_s": elapsed, "rect": rect_data, "disk": disk_data, "lshape": lshape_data}, f, indent=2)
    counts = plot_lshape_crossval_fields(fig_path, seed=seeds[0])
    print(f"Saved JSON:   {json_path}")
    print(f"Saved Figure: {fig_path} (L-shape seed={seeds[0]}, N={counts})")


if __name__ == "__main__":
    main()
