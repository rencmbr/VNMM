#!/usr/bin/env python3
"""
validate_adaptive_incremental_2d.py
===================================
Benchmarks local incremental adaptive node-cloud insertion (preserving old
node coordinates and old unit director vectors) against:
  - Uniform ``PDS + Repulsion``
  - Adaptive Global Regeneration (``Residual_Jump``, ``ZZ_grad``)
across the same three 2D VNMM (P1) benchmarks as ``validate_adaptive_loop_2d.py``:
  1. L-shape (alpha = 4/3, singular gradient at re-entrant corner)
  2. Eccentric Coaxial Cable (bipolar TEM eigenmode)
  3. Non-harmonic MMS localized Gaussian interior peak on [0, 1]^2

Outputs:
- Printed side-by-side convergence, conditioning, preservation & timing tables
- JSON: ``2D/scripts/results/validate_adaptive_incremental_2d.json``
- Figures:
  - ``2D/scripts/results/fig_incremental_lshape_a43.png``
  - ``2D/scripts/results/fig_incremental_coax_tem.png``
  - ``2D/scripts/results/fig_incremental_mms_peak.png``
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import numpy as np
from scipy.sparse.linalg import eigsh, spsolve

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
DIR_2D = os.path.dirname(SCRIPTS_DIR)
ROOT_DIR = os.path.dirname(DIR_2D)
RESULTS_DIR = os.path.join(SCRIPTS_DIR, "results")

for p in [DIR_2D, ROOT_DIR, SCRIPTS_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.adaptive_cloud_2d import (
    generate_adaptive_lshape_quadrature,
    generate_adaptive_rect_quadrature,
    run_adaptive_loop,
)
from src.director_generators_2d import assign_directors
from src.eigen_solver_cavity_2d import apply_pec_boundary_conditions
from src.error_estimators_2d import reconstruct_p1_stencil_fields
from src.node_cloud_generators_2d import (
    EccentricCoaxDomain2D,
    LShapeDomain2D,
    RectDomain2D,
    generate_pds_repulsion_cloud,
    make_corner_spacing_func,
)
from scripts.benchmark_complex_domains_2d import (
    eval_eccentric_coax_tem_field,
    generate_eccentric_coax_gauss_points,
)
from scripts.benchmark_lshape_graded_2d import eval_lshape_electrostatic_field
from scripts.eabe_revision.common_vnmm_eabe import (
    assemble_vnmm_dimensionless_fast,
    evaluate_discrete_field_at_gauss,
)
from scripts.validate_adaptive_loop_2d import (
    MMS_SIGMA,
    MMS_X0,
    MMS_Y0,
    _draw_coax,
    _draw_lshape,
    _draw_unit_sq,
    _fit_loglog_slope,
    _interp_err_at_n,
    eval_mms_curl,
    eval_mms_field,
    eval_mms_grad,
    eval_mms_rhs,
)
from scripts.validate_error_estimators_2d import eval_coax_grad, eval_lshape_grad


def _summarize_series(
    title: str,
    unif_hist: List[Dict],
    runs: Dict[str, Dict],
    region_key: str,
) -> Dict:
    print(f"\n=== {title} ===")
    hdr = (
        f"  {'Strategy':<24s} {'Nfin':>5s} {'L2%':>6s} {'grad%':>6s} {region_key:>8s} "
        f"{'s_L2':>6s} {'s_gr':>6s} {'cond':>5s} {'fb%':>5s} {'pres%':>6s} {'t_gen':>6s}"
    )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    summary_rows: Dict[str, Dict] = {}
    series = [("Uniform PDS+Rep", unif_hist)] + [(k, v["history"]) for k, v in runs.items()]
    for label, hist in series:
        last = hist[-1]
        s_l2 = _fit_loglog_slope([r["n_nodes"] for r in hist], [r["rel_L2"] for r in hist])
        s_gr = _fit_loglog_slope([r["n_nodes"] for r in hist], [r["rel_grad"] for r in hist])
        cond_med = float(np.median([r.get("cond_median", float("nan")) for r in hist]))
        fb_max = float(np.max([r.get("fallback_pct", 0.0) for r in hist]))
        t_gen_tot = float(np.sum([r.get("t_cloud_gen_s", 0.0) for r in hist]))
        pres_vals = [r["preserved_frac"] for r in hist[1:] if r.get("preserved_frac", 0.0) > 0.0]
        pres_mean = float(np.mean(pres_vals)) if pres_vals else 0.0

        print(
            f"  {label:<24s} {last['n_nodes']:>5d} {100*last['rel_L2']:>5.2f}% {100*last['rel_grad']:>5.2f}% "
            f"{100*last[region_key]:>7.2f}% {s_l2:>6.2f} {s_gr:>6.2f} {cond_med:>5.1f} {fb_max:>4.1f}% "
            f"{100*pres_mean:>5.1f}% {t_gen_tot:>5.2f}s"
        )
        summary_rows[label] = {
            "n_final": int(last["n_nodes"]),
            "rel_L2_final": float(last["rel_L2"]),
            "rel_grad_final": float(last["rel_grad"]),
            "rel_region_final": float(last[region_key]),
            "slope_L2": s_l2,
            "slope_grad": s_gr,
            "cond_median": cond_med,
            "fallback_max_pct": fb_max,
            "preserved_mean_frac": pres_mean,
            "t_cloud_gen_total_s": t_gen_tot,
        }

    # Matched-N gains against uniform baseline
    all_hists = [unif_hist] + [v["history"] for v in runs.values()]
    n_lo = max(h[0]["n_nodes"] for h in all_hists)
    n_hi = min(h[-1]["n_nodes"] for h in all_hists)
    gains = {"matched_N": None}
    if n_hi > n_lo:
        n_m = float(n_hi)
        u_l2 = _interp_err_at_n([r["n_nodes"] for r in unif_hist], [r["rel_L2"] for r in unif_hist], n_m)
        u_gr = _interp_err_at_n([r["n_nodes"] for r in unif_hist], [r["rel_grad"] for r in unif_hist], n_m)
        gains["matched_N"] = n_m
        gains["uniform_rel_L2"] = u_l2
        gains["uniform_rel_grad"] = u_gr
        parts = []
        for k, v in runs.items():
            h = v["history"]
            e_l2 = _interp_err_at_n([r["n_nodes"] for r in h], [r["rel_L2"] for r in h], n_m)
            e_gr = _interp_err_at_n([r["n_nodes"] for r in h], [r["rel_grad"] for r in h], n_m)
            gains[k] = {
                "rel_L2": e_l2,
                "rel_grad": e_gr,
                "L2_gain": u_l2 / e_l2,
                "grad_gain": u_gr / e_gr,
            }
            parts.append(f"{k}: L2 {u_l2/e_l2:.2f}x, grad {u_gr/e_gr:.2f}x")
        print(f"  >> Matched N={n_m:.0f} | " + " | ".join(parts))

    return {"summary": summary_rows, "gains": gains}


def _plot_incremental_figure(
    out_path: str,
    title: str,
    unif_hist: List[Dict],
    runs: Dict[str, Dict],
    domain_draw_fn: Callable[[plt.Axes], None],
    feature_pt: Tuple[float, float],
    feature_label: str,
    ref_slope_l2: float,
    ref_slope_grad: float,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.2), dpi=160)

    style_map = {
        "Global Residual_Jump": ("s--", "#d62728", "Global Residual+Jumps"),
        "Global ZZ_grad":       ("^--", "#1f77b4", "Global ZZ_grad"),
        "Incr. Residual_Jump":  ("s-",  "#8c1515", "Incr. Residual+Jumps"),
        "Incr. ZZ_grad":        ("^-",  "#0b3c70", "Incr. ZZ_grad"),
    }

    def _curve(ax, key, ylabel, ptitle, ref_s):
        un = np.array([r["n_nodes"] for r in unif_hist], dtype=float)
        ue = np.array([r[key] for r in unif_hist], dtype=float)
        ax.loglog(un, ue, "o:", color="#555555", lw=1.8, ms=6, label="Uniform PDS+Rep")

        n_max = float(un[-1])
        for k, out in runs.items():
            h = out["history"]
            nv = np.array([r["n_nodes"] for r in h], dtype=float)
            ev = np.array([r[key] for r in h], dtype=float)
            n_max = max(n_max, float(nv[-1]))
            fmt, col, lbl = style_map[k]
            ax.loglog(nv, ev, fmt, color=col, lw=1.9, ms=5.5, label=lbl)

        n_ref = np.array([un[0], n_max], dtype=float)
        e_ref = ue[0] * (n_ref / un[0]) ** ref_s
        ax.loglog(n_ref, e_ref, "-", color="#bbbbbb", lw=1.2, zorder=0, label=f"Ref $N^{{{ref_s:.2f}}}$")

        ax.set_xlabel("Total Node Count $N$")
        ax.set_ylabel(ylabel)
        ax.set_title(ptitle, fontsize=11, fontweight="bold")
        ax.grid(True, which="both", alpha=0.32)
        ax.legend(loc="best", fontsize=8.0, frameon=True)

    _curve(axes[0, 0], "rel_L2", "Relative $L^2$ Error", "(a) Field $L^2$ Convergence vs. $N$", ref_slope_l2)
    _curve(axes[0, 1], "rel_grad", "Relative Gradient Error", "(b) Gradient Energy Convergence vs. $N$", ref_slope_grad)

    def _birth_cloud(ax, out, ptitle):
        coords, _, _ = out["final_cloud"]
        birth = np.asarray(out["final_birth_iter"], dtype=int)
        max_b = int(np.max(birth))
        cmap = plt.get_cmap("turbo", max_b + 1)
        norm = BoundaryNorm(np.arange(-0.5, max_b + 1.5, 1.0), cmap.N)

        sc = ax.scatter(
            coords[:, 0], coords[:, 1], c=birth, cmap=cmap, norm=norm,
            s=22, edgecolors="k", linewidths=0.25,
        )
        domain_draw_fn(ax)
        ax.plot(feature_pt[0], feature_pt[1], "k*", ms=13, mec="w", mew=0.8, label=feature_label)
        ax.set_aspect("equal")
        n0 = int(np.sum(birth == 0))
        ax.set_title(f"{ptitle} ($N={len(coords)}$, $N_0={n0}$ preserved)", fontsize=10.0, fontweight="bold")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend(loc="best", fontsize=8.0, frameon=True)
        cb = fig.colorbar(sc, ax=ax, ticks=np.arange(0, max_b + 1), fraction=0.046, pad=0.04)
        cb.set_label("Birth iteration $m$", fontsize=8.5)

    _birth_cloud(axes[1, 0], runs["Incr. ZZ_grad"], "(c) Incremental Cloud — ZZ_grad")
    _birth_cloud(axes[1, 1], runs["Incr. Residual_Jump"], "(d) Incremental Cloud — Residual+Jumps")

    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"  [Saved Figure] {out_path}")


def _run_all_modes(domain, solve_eval_fn, unif_hs, unif_hfn_builder, kw_base):
    unif_hist = []
    for idx, h in enumerate(unif_hs):
        t0 = time.perf_counter()
        t_gen0 = time.perf_counter()
        c, vr, ib = generate_pds_repulsion_cloud(domain, h=h, n_relax=12, director_mode="random", seed=42 + idx)
        v = assign_directors(c, ib, vr, strategy="crossed_4color", domain=domain, seed=42 + idx)
        t_gen = time.perf_counter() - t_gen0
        sol = solve_eval_fn(c, v, ib, unif_hfn_builder(h), idx)
        stats = sol.get("stats", {})
        n_g = len(sol["gp"])
        fb_pct = 100.0 * float(stats.get("n_fallback", 0)) / max(int(stats.get("n_gauss", n_g)), 1)
        fd = reconstruct_p1_stencil_fields(c, v, sol["e_full"], sol["gd"])
        unif_hist.append({
            "iter": idx, "n_nodes": int(len(c)), "n_gauss": int(n_g),
            "h_min": float(h), "h_max": float(h),
            "cond_median": float(np.median(fd["cond_hat"])),
            "fallback_pct": fb_pct,
            "preserved_frac": 0.0,
            "t_cloud_gen_s": float(t_gen),
            "time_s": float(time.perf_counter() - t0),
            **sol["eval_metrics"],
        })

    runs = {
        "Global Residual_Jump": run_adaptive_loop(estimator="Residual_Jump", refinement_mode="global_regen", **kw_base),
        "Global ZZ_grad":       run_adaptive_loop(estimator="ZZ_grad",       refinement_mode="global_regen", **kw_base),
        "Incr. Residual_Jump":  run_adaptive_loop(estimator="Residual_Jump", refinement_mode="incremental",  **kw_base),
        "Incr. ZZ_grad":        run_adaptive_loop(estimator="ZZ_grad",       refinement_mode="incremental",  **kw_base),
    }
    return unif_hist, runs


def run_benchmark_1_lshape() -> Dict:
    dom = LShapeDomain2D()
    alpha = 4.0 / 3.0
    field_fn = lambda p: eval_lshape_electrostatic_field(p, alpha=alpha)

    ref_hf = make_corner_spacing_func((0.0, 0.0), h_min=0.025, h_max=0.12, r_grad=0.8, power=1.1)
    ref_gp, ref_gw = generate_adaptive_lshape_quadrature(
        ref_hf, half_size=1.0, min_sub=6, max_depth=4, cell_h_ratio=1.3, points_per_dir=3
    )
    E_ref = field_fn(ref_gp)
    grad_ref = eval_lshape_grad(ref_gp, alpha=alpha)
    ref_E_norm = math.sqrt(float(np.sum(ref_gw * np.sum(E_ref ** 2, axis=1))))
    ref_g_norm = math.sqrt(float(np.sum(ref_gw * np.sum(grad_ref ** 2, axis=1))))
    corner_mask = np.hypot(ref_gp[:, 0], ref_gp[:, 1]) < 0.35
    ref_c_norm = math.sqrt(float(np.sum(ref_gw[corner_mask] * np.sum(E_ref[corner_mask] ** 2, axis=1))))

    def _solve_eval(coords, vecs, is_b, h_func, _it):
        gp, gw = generate_adaptive_lshape_quadrature(
            h_func, half_size=1.0, min_sub=6, max_depth=4, cell_h_ratio=1.3, points_per_dir=3
        )
        _, Kc, Kd, _, stats, gd = assemble_vnmm_dimensionless_fast(
            coords=coords, vectors=vecs, basis="P1", tol_hat=0.80, s_div=1.0,
            lx=2.0, ly=2.0, gauss_pts=gp, gauss_weights=gw, max_k=24, return_gauss_data=True,
        )
        K = (Kc + Kd).tocsr()
        int_idx = np.where(~is_b)[0]
        bnd_idx = np.where(is_b)[0]
        e_bnd = np.sum(field_fn(coords[bnd_idx]) * vecs[bnd_idx], axis=1)
        e_int = spsolve(K[int_idx, :][:, int_idx].tocsc(), -(K[int_idx, :][:, bnd_idx] @ e_bnd))
        e_full = np.zeros(len(coords), dtype=float)
        e_full[int_idx] = e_int
        e_full[bnd_idx] = e_bnd

        ref_gd = assemble_vnmm_dimensionless_fast(
            coords=coords, vectors=vecs, basis="P1", tol_hat=0.80, s_div=1.0,
            lx=2.0, ly=2.0, gauss_pts=ref_gp, gauss_weights=ref_gw, max_k=24, return_stencils_only=True,
        )
        rfd = reconstruct_p1_stencil_fields(coords, vecs, e_full, ref_gd)
        diff_e2 = np.sum((rfd["E_h"] - E_ref) ** 2, axis=1)
        diff_g2 = np.sum((rfd["grad_E"] - grad_ref) ** 2, axis=1)
        return {
            "e_full": e_full, "gd": gd, "gp": gp, "gw": gw, "s_div": 1.0, "lam": 0.0, "stats": stats,
            "eval_metrics": {
                "rel_L2": math.sqrt(float(np.sum(ref_gw * diff_e2))) / ref_E_norm,
                "rel_grad": math.sqrt(float(np.sum(ref_gw * diff_g2))) / ref_g_norm,
                "rel_corner": math.sqrt(float(np.sum(ref_gw[corner_mask] * diff_e2[corner_mask]))) / ref_c_norm,
            },
        }

    kw = dict(domain=dom, solve_and_eval_fn=_solve_eval, h_init=0.22, n_iters=6, n_max_nodes=850,
              theta=0.50, refine_factor=0.72, r_min=0.52, grad_limit=0.28, h_min_floor=0.025,
              n_relax=12, seed=42)
    unif_hist, runs = _run_all_modes(
        dom, _solve_eval, [0.22, 0.16, 0.12, 0.095, 0.075],
        lambda h: make_corner_spacing_func((0, 0), h, h), kw,
    )
    meta = _summarize_series("Benchmark 1: L-shape (alpha = 4/3) — Global vs. Incremental", unif_hist, runs, "rel_corner")
    _plot_incremental_figure(
        os.path.join(RESULTS_DIR, "fig_incremental_lshape_a43.png"),
        "Incremental vs. Global Adaptive 2D VNMM — L-shape ($\\alpha = 4/3$)",
        unif_hist, runs, _draw_lshape, (0.0, 0.0), "Re-entrant corner", -0.67, -0.17,
    )
    return {
        "name": "lshape_a43",
        "uniform": unif_hist,
        "runs": {k: v["history"] for k, v in runs.items()},
        **meta,
    }


def run_benchmark_2_coax() -> Dict:
    dom = EccentricCoaxDomain2D(r_outer=1.0, r_inner=0.35, offset=0.40)
    gp, gw = generate_eccentric_coax_gauss_points(dom, n_r=28, n_theta=140)
    E_ex = eval_eccentric_coax_tem_field(gp, dom)
    grad_ex = eval_coax_grad(gp, dom)
    norm_E = math.sqrt(float(np.sum(gw * np.sum(E_ex ** 2, axis=1))))
    norm_g = math.sqrt(float(np.sum(gw * np.sum(grad_ex ** 2, axis=1))))
    gap_mask = (gp[:, 0] > 0.55) & (np.abs(gp[:, 1]) < 0.40)
    norm_gap = math.sqrt(float(np.sum(gw[gap_mask] * np.sum(E_ex[gap_mask] ** 2, axis=1))))

    def _solve_eval(coords, vecs, is_b, _h_func, _it):
        _, Kc, Kd, M, stats, gd = assemble_vnmm_dimensionless_fast(
            coords=coords, vectors=vecs, basis="P1", tol_hat=0.80, s_div=1.0,
            lx=2.0, ly=2.0, gauss_pts=gp, gauss_weights=gw, max_k=24, return_gauss_data=True,
        )
        Kr, Mr, int_idx = apply_pec_boundary_conditions((Kc + Kd).tocsr(), M, is_b)
        evals, evecs = eigsh(Kr.tocsc(), k=2, M=Mr.tocsc(), sigma=0.0, which="LM")
        order = np.argsort(np.real(evals))
        lam_tem = float(np.real(evals[order[0]]))
        e_full = np.zeros(len(coords), dtype=float)
        e_full[int_idx] = np.real(evecs[:, order[0]])

        E_h_raw, _, _ = evaluate_discrete_field_at_gauss(e_full, gd)
        norm_h = math.sqrt(float(np.sum(gw * np.sum(E_h_raw ** 2, axis=1))))
        sgn = 1.0 if float(np.sum(gw * np.sum(E_h_raw * E_ex, axis=1))) >= 0.0 else -1.0
        e_full *= sgn * norm_E / max(norm_h, 1e-30)

        fd = reconstruct_p1_stencil_fields(coords, vecs, e_full, gd)
        diff_e2 = np.sum((fd["E_h"] - E_ex) ** 2, axis=1)
        diff_g2 = np.sum((fd["grad_E"] - grad_ex) ** 2, axis=1)
        return {
            "e_full": e_full, "gd": gd, "gp": gp, "gw": gw, "s_div": 1.0, "lam": lam_tem, "stats": stats,
            "eval_metrics": {
                "rel_L2": math.sqrt(float(np.sum(gw * diff_e2))) / norm_E,
                "rel_grad": math.sqrt(float(np.sum(gw * diff_g2))) / norm_g,
                "rel_gap": math.sqrt(float(np.sum(gw[gap_mask] * diff_e2[gap_mask]))) / norm_gap,
                "lam_tem": lam_tem,
            },
        }

    kw = dict(domain=dom, solve_and_eval_fn=_solve_eval, h_init=0.14, n_iters=6, n_max_nodes=850,
              theta=0.50, refine_factor=0.74, r_min=0.52, grad_limit=0.28, h_min_floor=0.025,
              n_relax=12, seed=42)
    unif_hist, runs = _run_all_modes(
        dom, _solve_eval, [0.14, 0.115, 0.092, 0.075, 0.062], lambda _h: None, kw,
    )
    meta = _summarize_series("Benchmark 2: Eccentric Coax TEM — Global vs. Incremental", unif_hist, runs, "rel_gap")
    _plot_incremental_figure(
        os.path.join(RESULTS_DIR, "fig_incremental_coax_tem.png"),
        "Incremental vs. Global Adaptive 2D VNMM — Eccentric Coaxial Cable (TEM)",
        unif_hist, runs, lambda ax: _draw_coax(ax, dom), (0.875, 0.0), "Narrow gap", -1.0, -0.5,
    )
    return {
        "name": "eccentric_coax_tem",
        "uniform": unif_hist,
        "runs": {k: v["history"] for k, v in runs.items()},
        **meta,
    }


def run_benchmark_3_mms() -> Dict:
    dom = RectDomain2D(lx=1.0, ly=1.0)
    ref_hf = make_corner_spacing_func((MMS_X0, MMS_Y0), h_min=0.018, h_max=0.09, r_grad=0.5, power=1.2)
    ref_gp, ref_gw = generate_adaptive_rect_quadrature(
        ref_hf, lx=1.0, ly=1.0, min_sub=6, max_depth=4, cell_h_ratio=1.3, points_per_dir=3
    )
    E_ref = eval_mms_field(ref_gp)
    grad_ref = eval_mms_grad(ref_gp)
    norm_E = math.sqrt(float(np.sum(ref_gw * np.sum(E_ref ** 2, axis=1))))
    norm_g = math.sqrt(float(np.sum(ref_gw * np.sum(grad_ref ** 2, axis=1))))
    peak_mask = np.hypot(ref_gp[:, 0] - MMS_X0, ref_gp[:, 1] - MMS_Y0) < 2.2 * MMS_SIGMA
    norm_peak = math.sqrt(float(np.sum(ref_gw[peak_mask] * np.sum(E_ref[peak_mask] ** 2, axis=1))))

    def _solve_eval(coords, vecs, is_b, h_func, _it):
        gp, gw = generate_adaptive_rect_quadrature(
            h_func, lx=1.0, ly=1.0, min_sub=6, max_depth=4, cell_h_ratio=1.3, points_per_dir=3
        )
        _, Kc, Kd, M, stats, gd = assemble_vnmm_dimensionless_fast(
            coords=coords, vectors=vecs, basis="P1", tol_hat=0.80, s_div=1.0,
            lx=1.0, ly=1.0, gauss_pts=gp, gauss_weights=gw, max_k=24, return_gauss_data=True,
        )
        A = (Kc + Kd + M).tocsr()

        curl_ex_g = eval_mms_curl(gp)
        E_ex_g = eval_mms_field(gp)
        contrib = gw[:, None] * (
            gd["rot"] * curl_ex_g[:, None]
            + np.einsum("mci,mc->mi", gd["phi"], E_ex_g)
        )
        b_full = np.zeros(len(coords), dtype=float)
        np.add.at(b_full, gd["nodes"], contrib)

        int_idx = np.where(~is_b)[0]
        bnd_idx = np.where(is_b)[0]
        e_bnd = np.sum(eval_mms_field(coords[bnd_idx]) * vecs[bnd_idx], axis=1)
        e_int = spsolve(A[int_idx, :][:, int_idx].tocsc(), b_full[int_idx] - A[int_idx, :][:, bnd_idx] @ e_bnd)
        e_full = np.zeros(len(coords), dtype=float)
        e_full[int_idx] = e_int
        e_full[bnd_idx] = e_bnd

        ref_gd = assemble_vnmm_dimensionless_fast(
            coords=coords, vectors=vecs, basis="P1", tol_hat=0.80, s_div=1.0,
            lx=1.0, ly=1.0, gauss_pts=ref_gp, gauss_weights=ref_gw, max_k=24, return_stencils_only=True,
        )
        rfd = reconstruct_p1_stencil_fields(coords, vecs, e_full, ref_gd)
        diff_e2 = np.sum((rfd["E_h"] - E_ref) ** 2, axis=1)
        diff_g2 = np.sum((rfd["grad_E"] - grad_ref) ** 2, axis=1)
        return {
            "e_full": e_full, "gd": gd, "gp": gp, "gw": gw,
            "s_div": 1.0, "lam": -1.0, "rhs_fn": eval_mms_rhs, "stats": stats,
            "eval_metrics": {
                "rel_L2": math.sqrt(float(np.sum(ref_gw * diff_e2))) / norm_E,
                "rel_grad": math.sqrt(float(np.sum(ref_gw * diff_g2))) / norm_g,
                "rel_peak": math.sqrt(float(np.sum(ref_gw[peak_mask] * diff_e2[peak_mask]))) / norm_peak,
            },
        }

    kw = dict(domain=dom, solve_and_eval_fn=_solve_eval, h_init=0.12, n_iters=6, n_max_nodes=850,
              theta=0.50, refine_factor=0.72, r_min=0.50, grad_limit=0.25, h_min_floor=0.018,
              n_relax=12, seed=42)
    unif_hist, runs = _run_all_modes(
        dom, _solve_eval, [0.12, 0.095, 0.075, 0.058, 0.045],
        lambda h: make_corner_spacing_func((0.5, 0.5), h, h), kw,
    )
    meta = _summarize_series("Benchmark 3: Non-harmonic MMS Peak — Global vs. Incremental", unif_hist, runs, "rel_peak")
    _plot_incremental_figure(
        os.path.join(RESULTS_DIR, "fig_incremental_mms_peak.png"),
        "Incremental vs. Global Adaptive 2D VNMM — Non-harmonic MMS Peak ($\\sigma = 0.09$)",
        unif_hist, runs, _draw_unit_sq, (MMS_X0, MMS_Y0), "Gaussian peak center", -1.0, -0.5,
    )
    return {
        "name": "mms_localized_peak",
        "uniform": unif_hist,
        "runs": {k: v["history"] for k, v in runs.items()},
        **meta,
    }


def main() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    b1 = run_benchmark_1_lshape()
    b2 = run_benchmark_2_coax()
    b3 = run_benchmark_3_mms()

    out_json = os.path.join(RESULTS_DIR, "validate_adaptive_incremental_2d.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {"total_runtime_s": float(time.perf_counter() - t0), "benchmarks": [b1, b2, b3]},
            f, indent=2,
        )
    print(f"\n=== ALL INCREMENTAL BENCHMARKS COMPLETED in {time.perf_counter() - t0:.1f}s | JSON: {out_json} ===")


if __name__ == "__main__":
    main()
