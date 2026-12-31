#!/usr/bin/env python3
"""
benchmark_revision_diagnostics_2d.py
==================================
Targeted diagnostic, runtime, sensitivity, and gap-refinement benchmarks
addressing the Engineering with Computers senior-reviewer comments:

- M1 (QMC Paradox):
  (a) s_div sweep on square PEC cavity (s_div in {1, 3, 6, 12}, N ~ 441):
      Sobol' (QMC) + crossed_4color vs. PDS + Repulsion + crossed_4color.
  (b) L-shape direct div-curl least-squares electrostatics (alpha = 4/3, s_div = 1.0,
      matched N ~ 289): Halton/Sobol' (QMC) vs. uniform and corner-graded
      PDS + Repulsion (all with crossed_4color).

- M2 (Wall-Clock Runtime Benchmark):
  Hardware/software metadata and warm-up-excluded mean +/- SD timings (ms)
  on the square PEC cavity (N ~ 441, seeds 42--46) for:
  - All 7 spatial generators (t_gen)
  - All 9 director strategies (t_dir)
  - Full recommended pipeline breakdown: t_gen, t_dir, t_asm, t_solve,
    and preprocessing share (t_gen + t_dir) / t_total.

- M3 (Eccentric Coaxial Cable Gap Refinement):
  3 resolution levels on EccentricCoaxDomain2D(R_out=1.0, R_in=0.35, d=0.40),
  gap width 0.25, seeds 42--46, across 5 director strategies on identical
  graded PDS + Repulsion clouds: random, binary_2color, crossed_4color,
  sdf_alternating, and crossed4_nematic.

- M4 (Hyperparameter Sensitivity Ablation):
  Square PEC cavity (N ~ 441, seeds 42--46, PDS + Repulsion + crossed_4color):
  - Neighbor count k in {4, 6, 8, 12}
  - Dimensionless tolerance Tol_hat in {0.40, 0.60, 0.80, 1.00, 1.20}
  - Repulsion steps n_relax in {0, 6, 12, 24}

Outputs:
- Printed summary tables
- JSON: ``2D/scripts/results/benchmark_revision_diagnostics_2d.json``
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from typing import Dict, List

import numpy as np
import scipy

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
DIR_2D = os.path.dirname(SCRIPTS_DIR)
ROOT_DIR = os.path.dirname(DIR_2D)
RESULTS_DIR = os.path.join(SCRIPTS_DIR, "results")

for p in [DIR_2D, ROOT_DIR, SCRIPTS_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.director_generators_2d import DIRECTOR_STRATEGIES, assign_directors
from src.eigen_solver_cavity_2d import apply_pec_boundary_conditions
from src.node_cloud_generators_2d import (
    EccentricCoaxDomain2D,
    LShapeDomain2D,
    RectDomain2D,
    compute_geometric_metrics,
    generate_cartesian_cloud,
    generate_cvt_lloyd_cloud,
    generate_hexagonal_cloud,
    generate_pds_repulsion_cloud,
    generate_qmc_cloud,
    generate_slak_kosec_pds_cloud,
    make_corner_spacing_func,
)
from scripts.benchmark_complex_domains_2d import (
    generate_eccentric_coax_gauss_points,
    solve_eccentric_coax_tem,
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
from scripts.eabe_revision.common_vnmm_eabe import (
    analytical_rect_modes,
    assemble_vnmm_dimensionless_fast,
    build_rect_analytical_basis,
    classify_cavity_modes,
    eval_rect_mode_field,
    evaluate_discrete_field_at_gauss,
    generate_rect_gauss_points,
)


def _get_cpu_model() -> str:
    try:
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if "Model name:" in line:
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def _eval_square_cavity(
    coords: np.ndarray,
    vecs: np.ndarray,
    is_b: np.ndarray,
    gp: np.ndarray,
    gw: np.ndarray,
    modes,
    groups,
    s_div: float = 6.0,
    tol_hat: float = 0.80,
    max_k: int = 24,
    n_target: int = 8,
) -> Dict:
    t_asm0 = time.perf_counter()
    _, K_curl, K_div, M, stats, gd = assemble_vnmm_dimensionless_fast(
        coords=coords,
        vectors=vecs,
        basis="P1",
        tol_hat=tol_hat,
        s_div=s_div,
        lx=math.pi,
        ly=math.pi,
        gauss_pts=gp,
        gauss_weights=gw,
        max_k=max_k,
        return_gauss_data=True,
    )
    t_asm = time.perf_counter() - t_asm0

    dets, conds = _compute_stencil_det_cond(coords, vecs, gp, gd["nodes"])
    fb_pct = 100.0 * stats["n_fallback"] / max(stats["n_gauss"], 1)

    E_n, _ = eval_rect_mode_field(1, 1, math.pi, math.pi, coords)
    E_ex, curl_ex = eval_rect_mode_field(1, 1, math.pi, math.pi, gp)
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

    t_sol0 = time.perf_counter()
    kcr, mr, ii = apply_pec_boundary_conditions(K_curl, M, is_b)
    kdr, _, _ = apply_pec_boundary_conditions(K_div, M, is_b)
    cls = classify_cavity_modes(
        kcr, kdr, mr, ii, len(coords), s_div, modes, gd, groups,
        lx=math.pi, ly=math.pi, R=None, n_compute=28,
    )
    t_solve = time.perf_counter() - t_sol0

    n_m, kc_avg, kc_max = _match_cavity_modes(cls, modes, groups, n_target)
    return {
        "n_nodes": len(coords),
        "time_asm_s": t_asm,
        "time_solve_s": t_solve,
        "det_hat_p5": float(np.percentile(dets, 5)),
        "cond_med": float(np.median(conds)),
        "k_avg": float(stats["k_mean"]),
        "fallback_pct": float(fb_pct),
        "rms_E": rms_E,
        "rms_curl": rms_curl,
        "n_matched": int(n_m),
        "kc_avg_err_pct": kc_avg,
        "kc_max_err_pct": kc_max,
    }


def run_m1_qmc_diagnostics(seeds: List[int]) -> Dict:
    print("\n=== M1: QMC Paradox Diagnostics ===")
    # M1a: s_div sweep on square PEC cavity (N ~ 441)
    rect_dom = RectDomain2D(math.pi, math.pi)
    h_sq = math.pi / 20.0
    gp, gw = generate_rect_gauss_points(math.pi, math.pi, 20, 20, 3)
    modes = analytical_rect_modes(math.pi, math.pi, 12)
    groups = build_rect_analytical_basis(modes, math.pi, math.pi, gp, gw)
    c_ref, _, b_ref = generate_cartesian_cloud(rect_dom, h_sq, director_mode="random", seed=seeds[0])
    n_int_sq = int(np.sum(~b_ref))

    s_div_vals = [1.0, 3.0, 6.0, 12.0]
    m1a_rows = []
    for gen_name, gen_fn in [
        ("PDS + Repulsion", lambda sd: generate_pds_repulsion_cloud(rect_dom, h_sq, n_relax=12, director_mode="random", seed=sd)),
        ("Sobol' (QMC)", lambda sd: generate_qmc_cloud(rect_dom, h_sq, sequence="sobol", n_interior_target=n_int_sq, director_mode="random", seed=sd)),
    ]:
        clouds = []
        for sd in seeds:
            c, v_ref, is_b = gen_fn(sd)
            v = assign_directors(c, is_b, v_ref, strategy="crossed_4color", domain=rect_dom, seed=sd)
            clouds.append((sd, c, v, is_b))
        for s_div in s_div_vals:
            runs = [
                _eval_square_cavity(c, v, is_b, gp, gw, modes, groups, s_div=s_div)
                for _, c, v, is_b in clouds
            ]
            row = {
                "generator": gen_name,
                "s_div": float(s_div),
                "n_nodes": float(np.mean([r["n_nodes"] for r in runs])),
                "cond_med": _agg([r["cond_med"] for r in runs]),
                "k_avg": _agg([r["k_avg"] for r in runs]),
                "fallback_pct": _agg([r["fallback_pct"] for r in runs]),
                "rms_E": _agg([r["rms_E"] for r in runs]),
                "rms_curl": _agg([r["rms_curl"] for r in runs]),
                "n_matched_min": int(np.min([r["n_matched"] for r in runs])),
                "kc_avg_err_pct": _agg([r["kc_avg_err_pct"] for r in runs]),
                "kc_max_err_pct": _agg([r["kc_max_err_pct"] for r in runs]),
            }
            m1a_rows.append(row)
            print(
                f"  [M1a] {gen_name:<16} s_div={s_div:4.1f}  cond={row['cond_med']['mean']:4.2f}  "
                f"M={row['n_matched_min']}/8  err={row['kc_avg_err_pct']['mean']:5.2f}+-{row['kc_avg_err_pct']['std']:.2f}%  "
                f"max={row['kc_max_err_pct']['mean']:5.2f}%  rms_curl={row['rms_curl']['mean']:.3f}"
            )

    # M1b: L-shape direct div-curl least-squares electrostatics (alpha = 4/3, s_div = 1.0, matched N ~ 289)
    ls_dom = LShapeDomain2D(1.0)
    h_min, h_max = 0.045, 0.145
    h_func = make_corner_spacing_func((0.0, 0.0), h_min, h_max, 1.0, 1.0)
    gp_ls, gw_ls = generate_lshape_gauss_points(1.0, n_sub=12, points_per_dir=3)
    field_fn = lambda p: eval_lshape_electrostatic_field(p, alpha=4.0 / 3.0)

    c_probe, _, _ = generate_slak_kosec_pds_cloud(ls_dom, h=h_max, h_func=h_func, director_mode="random", seed=seeds[0])
    n_target_ls = len(c_probe)
    best_h, best_diff = 0.105, 10**9
    for cand_h in np.linspace(0.085, 0.130, 19):
        c_try, _, _ = generate_slak_kosec_pds_cloud(ls_dom, h=float(cand_h), director_mode="random", seed=seeds[0])
        if abs(len(c_try) - n_target_ls) < best_diff:
            best_diff = abs(len(c_try) - n_target_ls)
            best_h = float(cand_h)
    h_unif = best_h
    _, _, b_unif = generate_slak_kosec_pds_cloud(ls_dom, h=h_unif, director_mode="random", seed=seeds[0])
    n_int_ls = int(np.sum(~b_unif))

    m1b_defs = [
        ("Halton (QMC)", None, h_unif, lambda sd: generate_qmc_cloud(ls_dom, h_unif, sequence="halton", n_interior_target=n_int_ls, director_mode="random", seed=sd)),
        ("Sobol' (QMC)", None, h_unif, lambda sd: generate_qmc_cloud(ls_dom, h_unif, sequence="sobol", n_interior_target=n_int_ls, director_mode="random", seed=sd)),
        ("PDS+Rep (Unif)", None, h_unif, lambda sd: generate_pds_repulsion_cloud(ls_dom, h_unif, n_relax=12, director_mode="random", seed=sd)),
        ("PDS+Rep (Graded)", h_func, h_max, lambda sd: generate_pds_repulsion_cloud(ls_dom, h_max, h_func=h_func, n_relax=12, director_mode="random", seed=sd)),
    ]
    m1b_rows = []
    for name, hf, href, gen_fn in m1b_defs:
        runs = []
        for sd in seeds:
            c, v_ref, is_b = gen_fn(sd)
            v = assign_directors(c, is_b, v_ref, strategy="crossed_4color", domain=ls_dom, seed=sd)
            gm = compute_geometric_metrics(c, is_b, ls_dom, h_target=href, h_func=hf, eval_grid_n=200)
            _, K_curl, K_div, _, stats, gd = assemble_vnmm_dimensionless_fast(
                coords=c, vectors=v, basis="P1", tol_hat=0.80, s_div=1.0,
                lx=2.0, ly=2.0, gauss_pts=gp_ls, gauss_weights=gw_ls, max_k=24, return_gauss_data=True,
            )
            _, conds = _compute_stencil_det_cond(c, v, gp_ls, gd["nodes"])
            fb_pct = 100.0 * stats["n_fallback"] / max(stats["n_gauss"], 1)
            res = solve_lshape_electrostatic_vnmm(K_curl, K_div, c, v, is_b, gp_ls, gw_ls, gd, field_fn)
            runs.append({
                "n_nodes": len(c),
                "rho_X": gm["rho_local"] if hf else gm["rho_mesh"],
                "bclr_h": gm["min_int_to_bnd_over_h"],
                "cond_med": float(np.median(conds)),
                "k_avg": float(stats["k_mean"]),
                "fallback_pct": float(fb_pct),
                "L2_global": res["err_E_global"],
                "L2_corner": res["err_E_corner"],
            })
        row = {
            "generator": name,
            "n_nodes": float(np.mean([r["n_nodes"] for r in runs])),
            "rho": _agg([r["rho_X"] for r in runs]),
            "bclr_h": _agg([r["bclr_h"] for r in runs]),
            "cond_med": _agg([r["cond_med"] for r in runs]),
            "k_avg": _agg([r["k_avg"] for r in runs]),
            "fallback_pct": _agg([r["fallback_pct"] for r in runs]),
            "L2_global": _agg([r["L2_global"] for r in runs]),
            "L2_corner": _agg([r["L2_corner"] for r in runs]),
        }
        m1b_rows.append(row)
        print(
            f"  [M1b] {name:<18} N={row['n_nodes']:5.1f}  rho={row['rho']['mean']:5.2f}  "
            f"bClr={row['bclr_h']['mean']:.2f}  cond={row['cond_med']['mean']:4.2f}  "
            f"glb={row['L2_global']['mean']:.4f}+-{row['L2_global']['std']:.4f}  "
            f"cor={row['L2_corner']['mean']:.4f}+-{row['L2_corner']['std']:.4f}"
        )

    return {"m1a_s_div_sweep": m1a_rows, "m1b_lshape_qmc": m1b_rows}


def run_m2_runtime_benchmark(seeds: List[int]) -> Dict:
    print("\n=== M2: Wall-Clock Runtime Benchmark (Square PEC Cavity, N ~ 441) ===")
    meta = {
        "cpu_model": _get_cpu_model(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "os": platform.platform(),
    }
    print(f"  System: {meta['cpu_model']} | Python {meta['python_version']} | NumPy {meta['numpy_version']} | SciPy {meta['scipy_version']}")

    dom = RectDomain2D(math.pi, math.pi)
    h = math.pi / 20.0
    h_hex = h * math.sqrt(2.0 / math.sqrt(3.0))
    gp, gw = generate_rect_gauss_points(math.pi, math.pi, 20, 20, 3)
    modes = analytical_rect_modes(math.pi, math.pi, 12)
    groups = build_rect_analytical_basis(modes, math.pi, math.pi, gp, gw)
    c_ref, _, b_ref = generate_cartesian_cloud(dom, h, director_mode="random", seed=seeds[0])
    n_int_target = int(np.sum(~b_ref))

    spatial_gens = [
        ("Cartesian", lambda sd: generate_cartesian_cloud(dom, h, director_mode="random", seed=sd)),
        ("Hexagonal", lambda sd: generate_hexagonal_cloud(dom, h, h_interior=h_hex, director_mode="random", seed=sd)),
        ("Halton (QMC)", lambda sd: generate_qmc_cloud(dom, h, sequence="halton", n_interior_target=n_int_target, director_mode="random", seed=sd)),
        ("Sobol' (QMC)", lambda sd: generate_qmc_cloud(dom, h, sequence="sobol", n_interior_target=n_int_target, director_mode="random", seed=sd)),
        ("Slak--Kosec PDS", lambda sd: generate_slak_kosec_pds_cloud(dom, h, director_mode="random", seed=sd)),
        ("PDS + Repulsion", lambda sd: generate_pds_repulsion_cloud(dom, h, n_relax=12, director_mode="random", seed=sd)),
        ("CVT / Lloyd", lambda sd: generate_cvt_lloyd_cloud(dom, h, n_iter=25, eval_grid_n=180, director_mode="random", seed=sd)),
    ]

    # Warm-up
    _ = generate_pds_repulsion_cloud(dom, h, n_relax=12, director_mode="random", seed=99)
    spatial_timings = []
    pds_rep_clouds = []
    for name, gen_fn in spatial_gens:
        ts = []
        ns = []
        for sd in seeds:
            t0 = time.perf_counter()
            c, v_ref, is_b = gen_fn(sd)
            ts.append((time.perf_counter() - t0) * 1e3)
            ns.append(len(c))
            if name == "PDS + Repulsion":
                pds_rep_clouds.append((sd, c, v_ref, is_b))
        row = {"generator": name, "n_nodes": float(np.mean(ns)), "t_gen_ms": _agg(ts)}
        spatial_timings.append(row)
        print(f"  [Spatial]  {name:<16} N={row['n_nodes']:5.1f}  t_gen={row['t_gen_ms']['mean']:7.2f} +- {row['t_gen_ms']['std']:5.2f} ms")

    # Warm-up director
    _, cw, vw, bw = pds_rep_clouds[0]
    _ = assign_directors(cw, bw, vw, strategy="crossed_4color", domain=dom, seed=99)
    director_timings = []
    for strat in DIRECTOR_STRATEGIES:
        ts = []
        for sd, c, v_ref, is_b in pds_rep_clouds:
            t0 = time.perf_counter()
            _ = assign_directors(c, is_b, v_ref, strategy=strat, domain=dom, seed=sd)
            ts.append((time.perf_counter() - t0) * 1e3)
        row = {"strategy": strat, "t_dir_ms": _agg(ts)}
        director_timings.append(row)
        print(f"  [Director] {strat:<20} t_dir={row['t_dir_ms']['mean']:7.2f} +- {row['t_dir_ms']['std']:5.2f} ms")

    # Full pipeline breakdown for PDS + Repulsion + crossed_4color (after warm-up)
    _ = _eval_square_cavity(cw, vw, bw, gp, gw, modes, groups)
    t_gen_l, t_dir_l, t_asm_l, t_sol_l = [], [], [], []
    for sd in seeds:
        t0 = time.perf_counter()
        c, v_ref, is_b = generate_pds_repulsion_cloud(dom, h, n_relax=12, director_mode="random", seed=sd)
        t_g = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        v = assign_directors(c, is_b, v_ref, strategy="crossed_4color", domain=dom, seed=sd)
        t_d = (time.perf_counter() - t1) * 1e3
        res = _eval_square_cavity(c, v, is_b, gp, gw, modes, groups)
        t_gen_l.append(t_g)
        t_dir_l.append(t_d)
        t_asm_l.append(res["time_asm_s"] * 1e3)
        t_sol_l.append(res["time_solve_s"] * 1e3)

    t_tot_l = [g + d + a + s for g, d, a, s in zip(t_gen_l, t_dir_l, t_asm_l, t_sol_l)]
    pre_share = [(g + d) / t * 100.0 for g, d, t in zip(t_gen_l, t_dir_l, t_tot_l)]
    breakdown = {
        "pipeline": "PDS + Repulsion + crossed_4color",
        "t_gen_ms": _agg(t_gen_l),
        "t_dir_ms": _agg(t_dir_l),
        "t_asm_ms": _agg(t_asm_l),
        "t_solve_ms": _agg(t_sol_l),
        "t_total_ms": _agg(t_tot_l),
        "preprocessing_share_pct": _agg(pre_share),
    }
    print(
        f"  [Breakdown] gen={breakdown['t_gen_ms']['mean']:.1f}ms, dir={breakdown['t_dir_ms']['mean']:.1f}ms, "
        f"asm={breakdown['t_asm_ms']['mean']:.1f}ms, solve={breakdown['t_solve_ms']['mean']:.1f}ms, "
        f"total={breakdown['t_total_ms']['mean']:.1f}ms (preproc={breakdown['preprocessing_share_pct']['mean']:.1f}%)"
    )

    return {"system": meta, "spatial_timings": spatial_timings, "director_timings": director_timings, "pipeline_breakdown": breakdown}


def run_m3_coax_refinement(seeds: List[int]) -> Dict:
    print("\n=== M3: Eccentric Coaxial Cable Gap-Refinement Study ===")
    dom = EccentricCoaxDomain2D(r_outer=1.0, r_inner=0.35, offset=0.40)
    levels = [
        ("Level 1 (baseline)", 0.048, 0.118, 24, 120),
        ("Level 2 (medium)",   0.032, 0.082, 32, 160),
        ("Level 3 (fine)",     0.022, 0.058, 40, 200),
    ]
    strategies = [
        "random",
        "binary_2color",
        "crossed_4color",
        "palette_6color",
        "palette_8color",
        "sdf_alternating",
        "nematic_relax",
        "crossed4_nematic",
    ]
    level_results = []

    for lbl, h_min, h_max, n_r, n_th in levels:
        t_lvl = time.perf_counter()
        gp, gw = generate_eccentric_coax_gauss_points(dom, n_r=n_r, n_theta=n_th)
        h_func = make_corner_spacing_func((0.875, 0.0), h_min=h_min, h_max=h_max, r_grad=0.90, power=1.2)
        clouds = [
            generate_pds_repulsion_cloud(dom, h=h_max, h_func=h_func, n_relax=12, director_mode="random", seed=sd)
            for sd in seeds
        ]
        n_nodes_mean = float(np.mean([len(c[0]) for c in clouds]))
        n_gap_mean = float(np.mean([np.sum((c[0][:, 0] > 0.55) & (np.abs(c[0][:, 1]) < 0.40)) for c in clouds]))
        est_layers = 0.25 / h_min - 1.0  # approximate interior nodal layers across 0.25 gap
        print(f"\n  [{lbl}] h_min={h_min}, h_max={h_max}, quad={n_r}x{n_th}, N~{n_nodes_mean:.1f}, N_gap~{n_gap_mean:.1f}, est_int_layers~{est_layers:.1f}")

        strat_rows = []
        for strat in strategies:
            runs = []
            for sd, (coords, v_ref, is_b) in zip(seeds, clouds):
                vecs = assign_directors(coords, is_b, v_ref, strategy=strat, domain=dom, seed=sd)
                res = solve_eccentric_coax_tem(coords, vecs, is_b, gp, gw, dom)
                runs.append(res)
            row = {
                "strategy": strat,
                "cond_med": _agg([r["cond_med"] for r in runs]),
                "k_avg": _agg([r["k_avg"] for r in runs]),
                "fallback_pct": _agg([r["fallback_pct"] for r in runs]),
                "lam_tem": _agg([r["lam_tem"] for r in runs]),
                "err_global": _agg([r["err_global"] for r in runs]),
                "err_gap": _agg([r["err_gap"] for r in runs]),
            }
            strat_rows.append(row)
            print(
                f"    {strat:<18} cond={row['cond_med']['mean']:4.2f}  K={row['k_avg']['mean']:4.2f}  "
                f"fb={row['fallback_pct']['mean']:4.1f}%  lam={row['lam_tem']['mean']:5.2f}  "
                f"glob={row['err_global']['mean']:.4f}+-{row['err_global']['std']:.4f}  "
                f"gap={row['err_gap']['mean']:.4f}+-{row['err_gap']['std']:.4f}"
            )
        level_results.append({
            "label": lbl,
            "h_min": h_min,
            "h_max": h_max,
            "n_r": n_r,
            "n_theta": n_th,
            "n_gauss": len(gp),
            "n_nodes_mean": n_nodes_mean,
            "n_gap_mean": n_gap_mean,
            "est_int_layers": est_layers,
            "elapsed_s": time.perf_counter() - t_lvl,
            "results": strat_rows,
        })

    return {"domain": "eccentric_coax", "gap_width": 0.25, "levels": level_results}


def run_m4_sensitivity(seeds: List[int]) -> Dict:
    print("\n=== M4: Hyperparameter Sensitivity Ablation (Square PEC Cavity, N ~ 441) ===")
    dom = RectDomain2D(math.pi, math.pi)
    h = math.pi / 20.0
    gp, gw = generate_rect_gauss_points(math.pi, math.pi, 20, 20, 3)
    modes = analytical_rect_modes(math.pi, math.pi, 12)
    groups = build_rect_analytical_basis(modes, math.pi, math.pi, gp, gw)

    base_clouds = [
        generate_pds_repulsion_cloud(dom, h, n_relax=12, director_mode="random", seed=sd)
        for sd in seeds
    ]

    # 1. Neighbor count k for crossed_4color
    k_rows = []
    for k_nn in [4, 6, 8, 12]:
        runs = []
        for sd, (c, v_ref, is_b) in zip(seeds, base_clouds):
            v = assign_directors(c, is_b, v_ref, strategy="crossed_4color", domain=dom, seed=sd, k_nn=k_nn)
            runs.append(_eval_square_cavity(c, v, is_b, gp, gw, modes, groups, s_div=6.0, tol_hat=0.80))
        row = {
            "k_nn": k_nn,
            "cond_med": _agg([r["cond_med"] for r in runs]),
            "k_avg": _agg([r["k_avg"] for r in runs]),
            "fallback_pct": _agg([r["fallback_pct"] for r in runs]),
            "n_matched_min": int(np.min([r["n_matched"] for r in runs])),
            "kc_avg_err_pct": _agg([r["kc_avg_err_pct"] for r in runs]),
        }
        k_rows.append(row)
        print(f"  [k_nn]   k={k_nn:2d}     cond={row['cond_med']['mean']:4.2f}  K={row['k_avg']['mean']:4.2f}  fb={row['fallback_pct']['mean']:4.1f}%  M={row['n_matched_min']}/8  err={row['kc_avg_err_pct']['mean']:.2f}+-{row['kc_avg_err_pct']['std']:.2f}%")

    # 2. Dimensionless tolerance Tol_hat
    tol_rows = []
    base_vecs = [
        assign_directors(c, is_b, v_ref, strategy="crossed_4color", domain=dom, seed=sd, k_nn=6)
        for sd, (c, v_ref, is_b) in zip(seeds, base_clouds)
    ]
    for tol in [0.40, 0.60, 0.80, 1.00, 1.20]:
        runs = [
            _eval_square_cavity(c, v, is_b, gp, gw, modes, groups, s_div=6.0, tol_hat=tol)
            for (c, _, is_b), v in zip(base_clouds, base_vecs)
        ]
        row = {
            "tol_hat": tol,
            "cond_med": _agg([r["cond_med"] for r in runs]),
            "k_avg": _agg([r["k_avg"] for r in runs]),
            "fallback_pct": _agg([r["fallback_pct"] for r in runs]),
            "n_matched_min": int(np.min([r["n_matched"] for r in runs])),
            "kc_avg_err_pct": _agg([r["kc_avg_err_pct"] for r in runs]),
        }
        tol_rows.append(row)
        print(f"  [Tol]    Tol={tol:4.2f} cond={row['cond_med']['mean']:4.2f}  K={row['k_avg']['mean']:4.2f}  fb={row['fallback_pct']['mean']:4.1f}%  M={row['n_matched_min']}/8  err={row['kc_avg_err_pct']['mean']:.2f}+-{row['kc_avg_err_pct']['std']:.2f}%")

    # 3. Repulsion steps n_relax
    relax_rows = []
    for n_rel in [0, 6, 12, 24]:
        runs = []
        rhos, cvs = [], []
        for sd in seeds:
            if n_rel == 0:
                c, v_ref, is_b = generate_slak_kosec_pds_cloud(dom, h, director_mode="random", seed=sd)
            else:
                c, v_ref, is_b = generate_pds_repulsion_cloud(dom, h, n_relax=n_rel, director_mode="random", seed=sd)
            gm = compute_geometric_metrics(c, is_b, dom, h_target=h, eval_grid_n=180)
            rhos.append(gm["rho_mesh"])
            cvs.append(gm["nn_cv"])
            v = assign_directors(c, is_b, v_ref, strategy="crossed_4color", domain=dom, seed=sd, k_nn=6)
            runs.append(_eval_square_cavity(c, v, is_b, gp, gw, modes, groups, s_div=6.0, tol_hat=0.80))
        row = {
            "n_relax": n_rel,
            "rho_X": _agg(rhos),
            "nn_cv": _agg(cvs),
            "cond_med": _agg([r["cond_med"] for r in runs]),
            "k_avg": _agg([r["k_avg"] for r in runs]),
            "fallback_pct": _agg([r["fallback_pct"] for r in runs]),
            "n_matched_min": int(np.min([r["n_matched"] for r in runs])),
            "kc_avg_err_pct": _agg([r["kc_avg_err_pct"] for r in runs]),
        }
        relax_rows.append(row)
        print(f"  [relax]  n={n_rel:2d}     rho={row['rho_X']['mean']:.2f}  NN-CV={row['nn_cv']['mean']:.3f}  cond={row['cond_med']['mean']:4.2f}  M={row['n_matched_min']}/8  err={row['kc_avg_err_pct']['mean']:.2f}+-{row['kc_avg_err_pct']['std']:.2f}%")

    return {"k_nn_sweep": k_rows, "tol_hat_sweep": tol_rows, "n_relax_sweep": relax_rows}


def main():
    parser = argparse.ArgumentParser(description="Revision diagnostics (M1, M2, M3, M4)")
    parser.add_argument("--part", choices=["m1", "m2", "m3", "m4", "all"], default="all")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_DIR, "benchmark_revision_diagnostics_2d.json")
    payload = {}
    if os.path.exists(json_path) and args.part != "all":
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

    seeds = [42, 43, 44, 45, 46]
    payload["seeds"] = seeds

    t0 = time.perf_counter()
    if args.part in ("m1", "all"):
        payload["m1_qmc"] = run_m1_qmc_diagnostics(seeds)
    if args.part in ("m2", "all"):
        payload["m2_runtime"] = run_m2_runtime_benchmark(seeds)
    if args.part in ("m4", "all"):
        payload["m4_sensitivity"] = run_m4_sensitivity(seeds)
    if args.part in ("m3", "all"):
        payload["m3_coax_refinement"] = run_m3_coax_refinement(seeds)

    payload["last_run_elapsed_s"] = time.perf_counter() - t0
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved diagnostics JSON: {json_path} ({payload['last_run_elapsed_s']:.1f} s)")


if __name__ == "__main__":
    main()
