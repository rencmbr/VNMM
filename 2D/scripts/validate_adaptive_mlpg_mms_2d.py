#!/usr/bin/env python3
"""
validate_adaptive_mlpg_mms_2d.py
================================
Prototypes and benchmarks adaptive symmetric 2D VNMM-MLPG (``subdomain_galerkin``
6x6 PSD block assembly) on the localized Gaussian-peak MMS on [0, 1]^2
(sigma = 0.09, center (0.35, 0.65)):

1. Uniform MLPG (Voronoi weighting, h in [0.12, 0.095, 0.075, 0.058, 0.045])
2. Adaptive MLPG Global (ZZ_grad, Voronoi weighting)
3. Adaptive MLPG Global (ZZ_grad, raw disk area weighting — overlap ablation)
4. Adaptive MLPG Incremental (ZZ_grad, Voronoi weighting + 6x6 block cache)
5. Adaptive MLPG Incremental (Residual_Jump, Voronoi weighting + 6x6 block cache)

Overlays VNMM-Gauss reference curves from ``validate_adaptive_incremental_2d.json``
when available for direct apples-to-apples comparison.

Outputs:
- Printed comparison table
- JSON: ``2D/scripts/results/validate_adaptive_mlpg_mms_2d.json``
- Figure: ``2D/scripts/results/fig_adaptive_mlpg_mms_peak.png``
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
from matplotlib.colors import BoundaryNorm
from matplotlib.patches import Circle
import numpy as np
from scipy.sparse.linalg import spsolve

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
DIR_2D = os.path.dirname(SCRIPTS_DIR)
ROOT_DIR = os.path.dirname(DIR_2D)
RESULTS_DIR = os.path.join(SCRIPTS_DIR, "results")

for p in [DIR_2D, ROOT_DIR, SCRIPTS_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.adaptive_cloud_2d import generate_adaptive_rect_quadrature
from src.adaptive_mlpg_2d import (
    MLPGIncrementalBlockCache,
    compute_nodal_voronoi_areas,
    evaluate_mlpg_on_reference_grid,
    reconstruct_mlpg_nodal_fields,
    run_adaptive_mlpg_loop,
)
from src.director_generators_2d import assign_directors
from src.node_cloud_generators_2d import (
    RectDomain2D,
    generate_pds_repulsion_cloud,
    make_corner_spacing_func,
)
from scripts.validate_adaptive_loop_2d import (
    MMS_SIGMA,
    MMS_X0,
    MMS_Y0,
    _draw_unit_sq,
    _fit_loglog_slope,
    _interp_err_at_n,
    eval_mms_curl,
    eval_mms_field,
    eval_mms_grad,
    eval_mms_rhs,
)


def _plot_mlpg_figure(
    out_path: str,
    unif_hist: List[Dict],
    runs: Dict[str, Dict],
    gauss_ref: Dict,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.2), dpi=160)

    style_map = {
        "Global ZZ_grad (Voronoi)":     ("^--", "#1f77b4", "MLPG Global ZZ (Voronoi)"),
        "Global ZZ_grad (Raw disk)":    ("v:",  "#ff7f0e", "MLPG Global ZZ (Raw disk)"),
        "Incr. ZZ_grad (Voronoi)":      ("^-",  "#0b3c70", "MLPG Incr. ZZ (Voronoi)"),
        "Incr. Residual_Jump (Voronoi)":("s-",  "#8c1515", "MLPG Incr. Res+Jump (Voronoi)"),
    }

    def _curve(ax, key, ylabel, ptitle, ref_s):
        un = np.array([r["n_nodes"] for r in unif_hist], dtype=float)
        ue = np.array([r[key] for r in unif_hist], dtype=float)
        ax.loglog(un, ue, "o:", color="#444444", lw=1.8, ms=6, label="MLPG Uniform (Voronoi)")

        for k, out in runs.items():
            h = out["history"]
            nv = np.array([r["n_nodes"] for r in h], dtype=float)
            ev = np.array([r[key] for r in h], dtype=float)
            fmt, col, lbl = style_map[k]
            ax.loglog(nv, ev, fmt, color=col, lw=1.9, ms=5.5, label=lbl)

        if gauss_ref:
            gu = gauss_ref.get("uniform", [])
            gi = gauss_ref.get("runs", {}).get("Incr. ZZ_grad", [])
            if gu:
                ax.loglog([r["n_nodes"] for r in gu], [r[key] for r in gu],
                          "d:", color="#999999", lw=1.3, ms=4.5, alpha=0.85, label="Gauss Uniform (ref)")
            if gi:
                ax.loglog([r["n_nodes"] for r in gi], [r[key] for r in gi],
                          "d--", color="#2ca02c", lw=1.5, ms=4.5, alpha=0.90, label="Gauss Incr. ZZ (ref)")

        n_ref = np.array([un[0], un[-1]], dtype=float)
        ax.loglog(n_ref, ue[0] * (n_ref / un[0]) ** ref_s, "-", color="#cccccc", lw=1.1, zorder=0, label=f"Ref $N^{{{ref_s:.2f}}}$")

        ax.set_xlabel("Total Node Count $N$")
        ax.set_ylabel(ylabel)
        ax.set_title(ptitle, fontsize=11, fontweight="bold")
        ax.grid(True, which="both", alpha=0.32)
        ax.legend(loc="best", fontsize=7.4, frameon=True)

    _curve(axes[0, 0], "rel_L2", "Relative $L^2$ Error", "(a) Field $L^2$ Convergence vs. $N$", -1.0)
    _curve(axes[0, 1], "rel_grad", "Relative Gradient Error", "(b) Gradient Energy Convergence vs. $N$", -0.5)

    # Panel (c): Final incremental MLPG cloud (ZZ_grad) with birth iterations + sample disks
    ax_c = axes[1, 0]
    zz_inc = runs["Incr. ZZ_grad (Voronoi)"]
    coords, _, _ = zz_inc["final_cloud"]
    subs = zz_inc["final_subdomains"]
    birth = np.asarray(zz_inc["final_birth_iter"], dtype=int)
    max_b = int(np.max(birth))
    cmap = plt.get_cmap("turbo", max_b + 1)
    norm = BoundaryNorm(np.arange(-0.5, max_b + 1.5, 1.0), cmap.N)

    # Overlay a few representative local integration disks (far + transition + peak)
    d_peak = np.hypot(coords[:, 0] - MMS_X0, coords[:, 1] - MMS_Y0)
    sample_ids = [
        int(np.argmin(d_peak)),
        int(np.argmin(np.abs(d_peak - 0.14))),
        int(np.argmin(np.abs(d_peak - 0.30))),
        int(np.argmax(d_peak)),
    ]
    for sid in sample_ids:
        circ = Circle((subs[sid].center[0], subs[sid].center[1]), subs[sid].radius_s,
                      fill=True, facecolor="#1f77b4", alpha=0.10, edgecolor="#1f77b4", lw=1.0, ls="--")
        ax_c.add_patch(circ)

    sc = ax_c.scatter(coords[:, 0], coords[:, 1], c=birth, cmap=cmap, norm=norm,
                      s=22, edgecolors="k", linewidths=0.25, zorder=3)
    _draw_unit_sq(ax_c)
    ax_c.plot(MMS_X0, MMS_Y0, "k*", ms=13, mec="w", mew=0.8, zorder=4, label="Gaussian peak")
    ax_c.set_aspect("equal")
    n0 = int(np.sum(birth == 0))
    ax_c.set_title(f"(c) MLPG Incr. ZZ Cloud ($N={len(coords)}$, $N_0={n0}$) + Sample $\\Omega_s^I$",
                   fontsize=9.8, fontweight="bold")
    ax_c.set_xlabel("x")
    ax_c.set_ylabel("y")
    ax_c.legend(loc="lower right", fontsize=8.0, frameon=True)
    cb = fig.colorbar(sc, ax=ax_c, ticks=np.arange(0, max_b + 1), fraction=0.046, pad=0.04)
    cb.set_label("Birth iteration $m$", fontsize=8.5)

    # Panel (d): Preserved nodes % and reused 6x6 blocks % per refinement step
    ax_d = axes[1, 1]
    h_zz = zz_inc["history"]
    h_rj = runs["Incr. Residual_Jump (Voronoi)"]["history"]
    iters = np.array([r["iter"] for r in h_zz[1:]], dtype=int)
    w = 0.20

    ax_d.bar(iters - 1.5 * w, [100 * r["preserved_frac"] for r in h_zz[1:]], width=w,
             color="#1f77b4", label="ZZ: Preserved nodes %")
    ax_d.bar(iters - 0.5 * w, [100 * r["reused_subdomains_frac"] for r in h_zz[1:]], width=w,
             color="#0b3c70", label="ZZ: Reused $6\\times 6$ blocks %")
    ax_d.bar(iters + 0.5 * w, [100 * r["preserved_frac"] for r in h_rj[1:]], width=w,
             color="#d62728", label="Res+Jump: Preserved nodes %")
    ax_d.bar(iters + 1.5 * w, [100 * r["reused_subdomains_frac"] for r in h_rj[1:]], width=w,
             color="#8c1515", label="Res+Jump: Reused $6\\times 6$ blocks %")

    ax_d.set_xticks(iters)
    ax_d.set_ylim(0.0, 105.0)
    ax_d.set_xlabel("Adaptive Refinement Step $m$")
    ax_d.set_ylabel("Percentage of Current Cloud (%)")
    ax_d.set_title("(d) Incremental Node Preservation & $6\\times 6$ Block Reuse", fontsize=10.2, fontweight="bold")
    ax_d.grid(True, axis="y", alpha=0.35)
    ax_d.legend(loc="best", fontsize=7.6, frameon=True)

    fig.suptitle("Adaptive Symmetric 2D VNMM-MLPG (Subdomain Galerkin) — MMS Peak ($\\sigma=0.09$)",
                 fontsize=13.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"  [Saved Figure] {out_path}")


def main() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    dom = RectDomain2D(lx=1.0, ly=1.0)

    # Identical fixed reference evaluation grid as validate_adaptive_loop_2d.py
    ref_hf = make_corner_spacing_func((MMS_X0, MMS_Y0), h_min=0.018, h_max=0.09, r_grad=0.5, power=1.2)
    ref_gp, ref_gw = generate_adaptive_rect_quadrature(
        ref_hf, lx=1.0, ly=1.0, min_sub=6, max_depth=4, cell_h_ratio=1.3, points_per_dir=3
    )
    E_ref = eval_mms_field(ref_gp)
    grad_ref = eval_mms_grad(ref_gp)
    peak_mask = np.hypot(ref_gp[:, 0] - MMS_X0, ref_gp[:, 1] - MMS_Y0) < 2.2 * MMS_SIGMA

    eval_fn = lambda c, v, e: evaluate_mlpg_on_reference_grid(
        c, v, e, ref_gp, ref_gw, E_ref, grad_ref, region_mask=peak_mask, lx=1.0, ly=1.0
    )

    # 1. Uniform MLPG sweep (Voronoi weighted subdomain_galerkin)
    unif_hist: List[Dict] = []
    for idx, h in enumerate([0.12, 0.095, 0.075, 0.058, 0.045]):
        ti = time.perf_counter()
        c, vr, ib = generate_pds_repulsion_cloud(dom, h=h, n_relax=12, director_mode="random", seed=42 + idx)
        v = assign_directors(c, ib, vr, strategy="crossed_4color", domain=dom, seed=42 + idx)
        lh = np.full(len(c), h, dtype=float)
        vor = compute_nodal_voronoi_areas(dom, c, grid_n=180)
        cache = MLPGIncrementalBlockCache()
        A, F, subs, asm_stats = cache.assemble(
            coords=c, vectors=v, is_boundary=ib, local_h=lh, domain_bounds=dom.bbox,
            voronoi_areas=vor, weight_mode="voronoi", alpha_s=0.80, s_div=1.0, kappa=1.0,
            alpha_stab=0.0, tol_hat=0.80, curl_ex_fn=eval_mms_curl, E_ex_fn=eval_mms_field,
            n_r=4, n_theta=12, use_cache=False,
        )
        int_idx = np.where(~ib)[0]
        bnd_idx = np.where(ib)[0]
        e_bnd = np.sum(eval_mms_field(c[bnd_idx]) * v[bnd_idx], axis=1)
        e_int = spsolve(A[int_idx, :][:, int_idx].tocsc(), F[int_idx] - A[int_idx, :][:, bnd_idx] @ e_bnd)
        e_full = np.zeros(len(c), dtype=float)
        e_full[int_idx] = e_int
        e_full[bnd_idx] = e_bnd
        fd = reconstruct_mlpg_nodal_fields(subs, c, v, e_full)
        em = eval_fn(c, v, e_full)
        unif_hist.append({
            "iter": idx, "n_nodes": int(len(c)), "h_min": float(h), "h_max": float(h),
            "cond_median": float(np.median(fd["cond_hat"])),
            "preserved_frac": 0.0, "reused_subdomains_frac": 0.0,
            "t_asm_s": asm_stats["t_asm_s"], "time_s": float(time.perf_counter() - ti),
            **em,
        })

    # 2–5. Adaptive symmetric MLPG runs
    kw = dict(
        domain=dom, field_fn=eval_mms_field, curl_fn=eval_mms_curl, rhs_fn=eval_mms_rhs,
        eval_fn=eval_fn, h_init=0.12, n_iters=6, n_max_nodes=850,
        theta=0.50, refine_factor=0.72, r_min=0.50, grad_limit=0.20, h_min_floor=0.018,
        alpha_s=0.80, s_div=1.0, kappa=1.0, alpha_stab=0.0, tol_hat=0.80,
        n_relax=12, seed=42,
    )
    runs = {
        "Global ZZ_grad (Voronoi)":      run_adaptive_mlpg_loop(estimator="ZZ_grad",       refinement_mode="global_regen", weight_mode="voronoi", **kw),
        "Global ZZ_grad (Raw disk)":     run_adaptive_mlpg_loop(estimator="ZZ_grad",       refinement_mode="global_regen", weight_mode="raw",     **kw),
        "Incr. ZZ_grad (Voronoi)":       run_adaptive_mlpg_loop(estimator="ZZ_grad",       refinement_mode="incremental",  weight_mode="voronoi", **kw),
        "Incr. Residual_Jump (Voronoi)": run_adaptive_mlpg_loop(estimator="Residual_Jump", refinement_mode="incremental",  weight_mode="voronoi", **kw),
    }

    # Print comparison table
    print("\n=== Adaptive Symmetric 2D VNMM-MLPG Prototype — MMS Peak (sigma = 0.09) ===")
    hdr = (
        f"  {'Strategy':<30s} {'Nfin':>5s} {'L2%':>6s} {'grad%':>6s} {'peak%':>6s} "
        f"{'s_L2':>6s} {'s_gr':>6s} {'cond':>5s} {'pres%':>6s} {'reus%':>6s} {'t_asm':>6s}"
    )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    summary = {}
    for label, hist in [("MLPG Uniform (Voronoi)", unif_hist)] + [(k, v["history"]) for k, v in runs.items()]:
        last = hist[-1]
        s_l2 = _fit_loglog_slope([r["n_nodes"] for r in hist], [r["rel_L2"] for r in hist])
        s_gr = _fit_loglog_slope([r["n_nodes"] for r in hist], [r["rel_grad"] for r in hist])
        cond_m = float(np.median([r["cond_median"] for r in hist]))
        pv = [r["preserved_frac"] for r in hist[1:] if r["preserved_frac"] > 0.0]
        rv = [r["reused_subdomains_frac"] for r in hist[1:] if r["reused_subdomains_frac"] > 0.0]
        pm = float(np.mean(pv)) if pv else 0.0
        rm = float(np.mean(rv)) if rv else 0.0
        ta = float(np.sum([r["t_asm_s"] for r in hist]))
        print(
            f"  {label:<30s} {last['n_nodes']:>5d} {100*last['rel_L2']:>5.2f}% {100*last['rel_grad']:>5.2f}% "
            f"{100*last['rel_peak']:>5.2f}% {s_l2:>6.2f} {s_gr:>6.2f} {cond_m:>5.1f} "
            f"{100*pm:>5.1f}% {100*rm:>5.1f}% {ta:>5.2f}s"
        )
        summary[label] = {
            "n_final": int(last["n_nodes"]), "rel_L2": float(last["rel_L2"]),
            "rel_grad": float(last["rel_grad"]), "rel_peak": float(last["rel_peak"]),
            "slope_L2": s_l2, "slope_grad": s_gr, "cond_median": cond_m,
            "preserved_mean_frac": pm, "reused_mean_frac": rm, "t_asm_total_s": ta,
        }

    # Matched-N gains vs Uniform MLPG
    all_h = [unif_hist] + [v["history"] for v in runs.values()]
    n_lo = max(h[0]["n_nodes"] for h in all_h)
    n_hi = min(h[-1]["n_nodes"] for h in all_h)
    gains = {"matched_N": None}
    if n_hi > n_lo:
        nm = float(n_hi)
        u_l2 = _interp_err_at_n([r["n_nodes"] for r in unif_hist], [r["rel_L2"] for r in unif_hist], nm)
        u_gr = _interp_err_at_n([r["n_nodes"] for r in unif_hist], [r["rel_grad"] for r in unif_hist], nm)
        gains["matched_N"] = nm
        parts = []
        for k, v in runs.items():
            h = v["history"]
            el2 = _interp_err_at_n([r["n_nodes"] for r in h], [r["rel_L2"] for r in h], nm)
            egr = _interp_err_at_n([r["n_nodes"] for r in h], [r["rel_grad"] for r in h], nm)
            gains[k] = {"rel_L2": el2, "rel_grad": egr, "L2_gain": u_l2 / el2, "grad_gain": u_gr / egr}
            parts.append(f"{k}: L2 {u_l2/el2:.2f}x, grad {u_gr/egr:.2f}x")
        print(f"  >> Matched N={nm:.0f} | " + " | ".join(parts))

    # Load VNMM-Gauss reference curve from previous JSON if available
    gauss_ref = {}
    gauss_json = os.path.join(RESULTS_DIR, "validate_adaptive_incremental_2d.json")
    if os.path.exists(gauss_json):
        gd = json.load(open(gauss_json))
        for b in gd.get("benchmarks", []):
            if b.get("name") == "mms_localized_peak":
                gauss_ref = b
                break

    fig_path = os.path.join(RESULTS_DIR, "fig_adaptive_mlpg_mms_peak.png")
    _plot_mlpg_figure(fig_path, unif_hist, runs, gauss_ref)

    out_json = os.path.join(RESULTS_DIR, "validate_adaptive_mlpg_mms_2d.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "total_runtime_s": float(time.perf_counter() - t0),
            "uniform": unif_hist,
            "runs": {k: v["history"] for k, v in runs.items()},
            "summary": summary,
            "gains": gains,
        }, f, indent=2)
    print(f"\n=== MLPG ADAPTIVE PROTOTYPE COMPLETED in {time.perf_counter() - t0:.1f}s | JSON: {out_json} ===")


if __name__ == "__main__":
    main()
