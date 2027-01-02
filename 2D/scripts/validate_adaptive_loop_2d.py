#!/usr/bin/env python3
"""
validate_adaptive_loop_2d.py
============================
Benchmarks adaptive 2D VNMM (P1) node-cloud refinement driven by:
  - ``Residual_Jump`` (explicit residual + div + stencil-switching jumps)
  - ``ZZ_grad`` (physical nodal-radius ZZ/MLS gradient recovery)
against uniform ``PDS + Repulsion`` refinement (error vs. node count N).

Three benchmarks:
1. L-shape (alpha = 4/3, H^1-regular field with singular gradient at (0,0)).
2. Eccentric Coaxial Cable (bipolar TEM eigenmode, sharp gradient in narrow gap).
3. Non-harmonic MMS with localized Gaussian interior peak on [0, 1]^2
   (curl(curl E) + E = f, exact divergence-free solution).

Outputs:
- Printed convergence tables + error reduction at matched N
- JSON: ``2D/scripts/results/validate_adaptive_loop_2d.json``
- Figures:
  - ``2D/scripts/results/fig_adaptive_lshape_a43.png``
  - ``2D/scripts/results/fig_adaptive_coax_tem.png``
  - ``2D/scripts/results/fig_adaptive_mms_peak.png``
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from scripts.validate_error_estimators_2d import eval_coax_grad, eval_lshape_grad


# ---------------------------------------------------------------------------
# Benchmark 3: Non-harmonic localized Gaussian interior peak MMS on [0, 1]^2
# ---------------------------------------------------------------------------

MMS_X0 = 0.35
MMS_Y0 = 0.65
MMS_SIGMA = 0.09


def eval_mms_field(pts: np.ndarray) -> np.ndarray:
    """E = [dpsi/dy, -dpsi/dx] for Gaussian stream function psi."""
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    u = p[:, 0] - MMS_X0
    v = p[:, 1] - MMS_Y0
    s2 = MMS_SIGMA ** 2
    psi = np.exp(-0.5 * (u ** 2 + v ** 2) / s2)
    Ex = -(v / s2) * psi
    Ey = (u / s2) * psi
    return np.column_stack([Ex, Ey])


def eval_mms_grad(pts: np.ndarray) -> np.ndarray:
    """Exact [dEx/dx, dEx/dy, dEy/dx, dEy/dy] for MMS Gaussian field."""
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    u = p[:, 0] - MMS_X0
    v = p[:, 1] - MMS_Y0
    s2 = MMS_SIGMA ** 2
    s4 = s2 * s2
    psi = np.exp(-0.5 * (u ** 2 + v ** 2) / s2)
    dEx_dx = (u * v / s4) * psi
    dEx_dy = ((v ** 2 - s2) / s4) * psi
    dEy_dx = ((s2 - u ** 2) / s4) * psi
    dEy_dy = -(u * v / s4) * psi
    return np.column_stack([dEx_dx, dEx_dy, dEy_dx, dEy_dy])


def eval_mms_curl(pts: np.ndarray) -> np.ndarray:
    """Exact (curl E)_z = -Laplacian(psi) for MMS Gaussian field."""
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    u = p[:, 0] - MMS_X0
    v = p[:, 1] - MMS_Y0
    r2 = u ** 2 + v ** 2
    s2 = MMS_SIGMA ** 2
    psi = np.exp(-0.5 * r2 / s2)
    return ((2.0 * s2 - r2) / (s2 * s2)) * psi


def eval_mms_rhs(pts: np.ndarray) -> np.ndarray:
    """Exact f = curl(curl E) + E for SPD Maxwell problem."""
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    u = p[:, 0] - MMS_X0
    v = p[:, 1] - MMS_Y0
    r2 = u ** 2 + v ** 2
    s2 = MMS_SIGMA ** 2
    s6 = s2 ** 3
    psi = np.exp(-0.5 * r2 / s2)
    dc_dx = (u * (r2 - 4.0 * s2) / s6) * psi
    dc_dy = (v * (r2 - 4.0 * s2) / s6) * psi
    E = eval_mms_field(p)
    return np.column_stack([dc_dy + E[:, 0], -dc_dx + E[:, 1]])


def verify_mms_exact_derivatives() -> None:
    pts = np.array([
        [0.35, 0.65],
        [0.41, 0.70],
        [0.27, 0.58],
        [0.48, 0.59],
    ], dtype=float)
    eps = 1e-6
    dx_v = np.array([eps, 0.0])
    dy_v = np.array([0.0, eps])

    dfdx = (eval_mms_field(pts + dx_v) - eval_mms_field(pts - dx_v)) / (2.0 * eps)
    dfdy = (eval_mms_field(pts + dy_v) - eval_mms_field(pts - dy_v)) / (2.0 * eps)
    fd_grad = np.column_stack([dfdx[:, 0], dfdy[:, 0], dfdx[:, 1], dfdy[:, 1]])
    err_grad = float(np.max(np.abs(eval_mms_grad(pts) - fd_grad)))

    fd_curl = dfdx[:, 1] - dfdy[:, 0]
    err_curl = float(np.max(np.abs(eval_mms_curl(pts) - fd_curl)))

    dcdx = (eval_mms_curl(pts + dx_v) - eval_mms_curl(pts - dx_v)) / (2.0 * eps)
    dcdy = (eval_mms_curl(pts + dy_v) - eval_mms_curl(pts - dy_v)) / (2.0 * eps)
    fd_rhs = np.column_stack([dcdy, -dcdx]) + eval_mms_field(pts)
    err_rhs = float(np.max(np.abs(eval_mms_rhs(pts) - fd_rhs)))

    print(f"  [MMS FD check] max|grad_err|={err_grad:.2e}, max|curl_err|={err_curl:.2e}, max|rhs_err|={err_rhs:.2e}")
    assert max(err_grad, err_curl, err_rhs) < 1e-4, "MMS exact derivatives failed FD verification!"


# ---------------------------------------------------------------------------
# Diagnostics & plotting helpers
# ---------------------------------------------------------------------------


def _fit_loglog_slope(n_vals: Sequence[float], err_vals: Sequence[float]) -> float:
    x = np.log(np.asarray(n_vals, dtype=float))
    y = np.log(np.maximum(np.asarray(err_vals, dtype=float), 1e-30))
    if len(x) < 2:
        return float("nan")
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


def _interp_err_at_n(n_vals: Sequence[float], err_vals: Sequence[float], n_target: float) -> float:
    order = np.argsort(n_vals)
    lx = np.log(np.asarray(n_vals, dtype=float)[order])
    ly = np.log(np.maximum(np.asarray(err_vals, dtype=float)[order], 1e-30))
    return float(np.exp(np.interp(math.log(n_target), lx, ly)))


def _print_comparison_table(
    title: str,
    unif_hist: List[Dict],
    res_hist: List[Dict],
    zz_hist: List[Dict],
    region_key: Optional[str],
) -> Dict:
    print(f"\n=== {title} ===")
    r_hdr = f" {region_key:>9s}" if region_key else ""
    for lbl, hist in [("Uniform PDS+Rep", unif_hist), ("Adaptive Residual_Jump", res_hist), ("Adaptive ZZ_grad", zz_hist)]:
        print(f"  -- {lbl} --")
        print(f"    {'Step':>4s} {'N':>5s} {'Ng':>5s} {'h_min':>6s} {'rel_L2':>8s} {'rel_grad':>9s}{r_hdr} {'t(s)':>6s}")
        for idx, rec in enumerate(hist):
            r_str = f" {100*rec[region_key]:>8.2f}%" if region_key else ""
            print(
                f"    {idx:>4d} {rec['n_nodes']:>5d} {rec['n_gauss']:>5d} {rec['h_min']:>6.3f} "
                f"{100*rec['rel_L2']:>7.2f}% {100*rec['rel_grad']:>8.2f}%{r_str} {rec['time_s']:>6.2f}"
            )
        s_l2 = _fit_loglog_slope([r["n_nodes"] for r in hist], [r["rel_L2"] for r in hist])
        s_gr = _fit_loglog_slope([r["n_nodes"] for r in hist], [r["rel_grad"] for r in hist])
        print(f"    Fitted slopes vs N: L2={s_l2:.2f} (equiv h^{{-2*s}}={-2*s_l2:.2f}), grad={s_gr:.2f} (equiv h^{{-2*s}}={-2*s_gr:.2f})")

    # Error reduction ratio at matched N (largest common N inside all 3 ranges)
    n_lo = max(unif_hist[0]["n_nodes"], res_hist[0]["n_nodes"], zz_hist[0]["n_nodes"])
    n_hi = min(unif_hist[-1]["n_nodes"], res_hist[-1]["n_nodes"], zz_hist[-1]["n_nodes"])
    gain_summary = {"matched_N": None}
    if n_hi > n_lo:
        n_m = float(n_hi)
        u_l2 = _interp_err_at_n([r["n_nodes"] for r in unif_hist], [r["rel_L2"] for r in unif_hist], n_m)
        u_gr = _interp_err_at_n([r["n_nodes"] for r in unif_hist], [r["rel_grad"] for r in unif_hist], n_m)
        r_l2 = _interp_err_at_n([r["n_nodes"] for r in res_hist], [r["rel_L2"] for r in res_hist], n_m)
        r_gr = _interp_err_at_n([r["n_nodes"] for r in res_hist], [r["rel_grad"] for r in res_hist], n_m)
        z_l2 = _interp_err_at_n([r["n_nodes"] for r in zz_hist], [r["rel_L2"] for r in zz_hist], n_m)
        z_gr = _interp_err_at_n([r["n_nodes"] for r in zz_hist], [r["rel_grad"] for r in zz_hist], n_m)
        print(
            f"  >> Matched N={n_m:.0f}: "
            f"Res+Jump L2 gain={u_l2/r_l2:.2f}x, grad gain={u_gr/r_gr:.2f}x | "
            f"ZZ_grad L2 gain={u_l2/z_l2:.2f}x, grad gain={u_gr/z_gr:.2f}x"
        )
        gain_summary = {
            "matched_N": n_m,
            "uniform_rel_L2": u_l2,
            "uniform_rel_grad": u_gr,
            "res_rel_L2": r_l2,
            "res_rel_grad": r_gr,
            "res_L2_gain": u_l2 / r_l2,
            "res_grad_gain": u_gr / r_gr,
            "zz_rel_L2": z_l2,
            "zz_rel_grad": z_gr,
            "zz_L2_gain": u_l2 / z_l2,
            "zz_grad_gain": u_gr / z_gr,
        }
    return gain_summary


def _plot_adaptive_figure(
    out_path: str,
    title: str,
    unif_hist: List[Dict],
    res_out: Dict,
    zz_out: Dict,
    domain_draw_fn: Callable[[plt.Axes], None],
    feature_pt: Tuple[float, float],
    feature_label: str,
    ref_slope_l2: float = -1.0,
    ref_slope_grad: float = -0.5,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 10.0), dpi=160)

    def _curve(ax, key, ylabel, ptitle, ref_s):
        un = np.array([r["n_nodes"] for r in unif_hist], dtype=float)
        ue = np.array([r[key] for r in unif_hist], dtype=float)
        rn = np.array([r["n_nodes"] for r in res_out["history"]], dtype=float)
        re = np.array([r[key] for r in res_out["history"]], dtype=float)
        zn = np.array([r["n_nodes"] for r in zz_out["history"]], dtype=float)
        ze = np.array([r[key] for r in zz_out["history"]], dtype=float)

        ax.loglog(un, ue, "o--", color="#444444", lw=1.8, ms=6, label="Uniform PDS+Rep")
        ax.loglog(rn, re, "s-", color="#d62728", lw=2.0, ms=6, label="Adaptive Residual+Jumps")
        ax.loglog(zn, ze, "^-", color="#1f77b4", lw=2.0, ms=6, label="Adaptive ZZ_grad")

        n_ref = np.array([un[0], max(un[-1], rn[-1], zn[-1])], dtype=float)
        e_ref = ue[0] * (n_ref / un[0]) ** ref_s
        ax.loglog(n_ref, e_ref, ":", color="#888888", lw=1.3, label=f"Ref $N^{{{ref_s:.2f}}}$")

        ax.set_xlabel("Total Node Count $N$")
        ax.set_ylabel(ylabel)
        ax.set_title(ptitle, fontsize=11, fontweight="bold")
        ax.grid(True, which="both", alpha=0.35)
        ax.legend(loc="best", fontsize=8.5, frameon=True)

    _curve(axes[0, 0], "rel_L2", "Relative $L^2$ Error $\\|\\mathbf{E}_h - \\mathbf{E}\\|_{L^2}/\\|\\mathbf{E}\\|_{L^2}$", "(a) Field $L^2$ Convergence vs. $N$", ref_slope_l2)
    _curve(axes[0, 1], "rel_grad", "Relative Gradient Error $\\|\\nabla(\\mathbf{E}_h - \\mathbf{E})\\|_{L^2}/\\|\\nabla\\mathbf{E}\\|_{L^2}$", "(b) Gradient Energy Convergence vs. $N$", ref_slope_grad)

    def _cloud(ax, out, ptitle):
        coords, _, is_b = out["final_cloud"]
        h_vals = out["final_h_func"].eval_batch(coords)
        sc = ax.scatter(
            coords[:, 0], coords[:, 1], c=h_vals, s=22,
            cmap="viridis", edgecolors="k", linewidths=0.25,
        )
        domain_draw_fn(ax)
        ax.plot(feature_pt[0], feature_pt[1], "r*", ms=12, mec="w", mew=0.6, label=feature_label)
        ax.set_aspect("equal")
        ax.set_title(f"{ptitle} ($N={len(coords)}$, $h\\in[{h_vals.min():.3f},{h_vals.max():.3f}]$)", fontsize=10.2, fontweight="bold")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend(loc="best", fontsize=8.0, frameon=True)
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Target spacing $h(x,y)$", fontsize=8.5)

    _cloud(axes[1, 0], res_out, "(c) Final Cloud — Residual+Jumps")
    _cloud(axes[1, 1], zz_out, "(d) Final Cloud — ZZ_grad")

    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"  [Saved Figure] {out_path}")


def _draw_lshape(ax: plt.Axes) -> None:
    poly = np.array([[-1, -1], [1, -1], [1, 0], [0, 0], [0, 1], [-1, 1], [-1, -1]], dtype=float)
    ax.plot(poly[:, 0], poly[:, 1], color="#111111", lw=1.2)
    ax.set_xlim(-1.06, 1.06)
    ax.set_ylim(-1.06, 1.06)


def _draw_coax(ax: plt.Axes, dom: EccentricCoaxDomain2D) -> None:
    th = np.linspace(0.0, 2.0 * math.pi, 240)
    ax.plot(dom.r_outer * np.cos(th), dom.r_outer * np.sin(th), color="#111111", lw=1.2)
    ax.plot(dom.offset + dom.r_inner * np.cos(th), dom.r_inner * np.sin(th), color="#111111", lw=1.2)
    ax.set_xlim(-1.06, 1.06)
    ax.set_ylim(-1.06, 1.06)


def _draw_unit_sq(ax: plt.Axes) -> None:
    poly = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=float)
    ax.plot(poly[:, 0], poly[:, 1], color="#111111", lw=1.2)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)


# ---------------------------------------------------------------------------
# Benchmark runners
# ---------------------------------------------------------------------------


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
        rel_L2 = math.sqrt(float(np.sum(ref_gw * diff_e2))) / ref_E_norm
        rel_grad = math.sqrt(float(np.sum(ref_gw * diff_g2))) / ref_g_norm
        rel_corner = math.sqrt(float(np.sum(ref_gw[corner_mask] * diff_e2[corner_mask]))) / ref_c_norm
        return {
            "e_full": e_full, "gd": gd, "gp": gp, "gw": gw, "s_div": 1.0, "lam": 0.0, "stats": stats,
            "eval_metrics": {"rel_L2": rel_L2, "rel_grad": rel_grad, "rel_corner": rel_corner},
        }

    # Uniform sweep
    unif_hist = []
    for idx, h in enumerate([0.22, 0.16, 0.12, 0.095, 0.075]):
        t0 = time.perf_counter()
        c, vr, ib = generate_pds_repulsion_cloud(dom, h=h, n_relax=12, director_mode="random", seed=42 + idx)
        v = assign_directors(c, ib, vr, strategy="crossed_4color", domain=dom, seed=42 + idx)
        sol = _solve_eval(c, v, ib, make_corner_spacing_func((0, 0), h, h), idx)
        unif_hist.append({
            "iter": idx, "n_nodes": int(len(c)), "n_gauss": int(len(sol["gp"])),
            "h_min": float(h), "h_max": float(h), "time_s": float(time.perf_counter() - t0),
            **sol["eval_metrics"],
        })

    # Adaptive loops
    kw = dict(domain=dom, solve_and_eval_fn=_solve_eval, h_init=0.22, n_iters=6, n_max_nodes=850,
              theta=0.50, refine_factor=0.72, r_min=0.52, grad_limit=0.28, h_min_floor=0.025,
              n_relax=12, seed=42)
    res_out = run_adaptive_loop(estimator="Residual_Jump", **kw)
    zz_out = run_adaptive_loop(estimator="ZZ_grad", **kw)

    gains = _print_comparison_table(
        "Benchmark 1: L-shape (alpha = 4/3, singular gradient)",
        unif_hist, res_out["history"], zz_out["history"], region_key="rel_corner",
    )
    _plot_adaptive_figure(
        out_path=os.path.join(RESULTS_DIR, "fig_adaptive_lshape_a43.png"),
        title="Adaptive 2D VNMM (P1) — L-shape ($\\alpha = 4/3$, Singular Gradient)",
        unif_hist=unif_hist, res_out=res_out, zz_out=zz_out,
        domain_draw_fn=_draw_lshape, feature_pt=(0.0, 0.0), feature_label="Re-entrant corner",
        ref_slope_l2=-0.67, ref_slope_grad=-0.17,
    )
    return {"name": "lshape_a43", "uniform": unif_hist, "residual_jump": res_out["history"], "zz_grad": zz_out["history"], "gains": gains}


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
        rel_L2 = math.sqrt(float(np.sum(gw * diff_e2))) / norm_E
        rel_grad = math.sqrt(float(np.sum(gw * diff_g2))) / norm_g
        rel_gap = math.sqrt(float(np.sum(gw[gap_mask] * diff_e2[gap_mask]))) / norm_gap
        return {
            "e_full": e_full, "gd": gd, "gp": gp, "gw": gw, "s_div": 1.0, "lam": lam_tem, "stats": stats,
            "eval_metrics": {"rel_L2": rel_L2, "rel_grad": rel_grad, "rel_gap": rel_gap, "lam_tem": lam_tem},
        }

    unif_hist = []
    for idx, h in enumerate([0.14, 0.115, 0.092, 0.075, 0.062]):
        t0 = time.perf_counter()
        c, vr, ib = generate_pds_repulsion_cloud(dom, h=h, n_relax=12, director_mode="random", seed=42 + idx)
        v = assign_directors(c, ib, vr, strategy="crossed_4color", domain=dom, seed=42 + idx)
        sol = _solve_eval(c, v, ib, None, idx)
        unif_hist.append({
            "iter": idx, "n_nodes": int(len(c)), "n_gauss": int(len(gp)),
            "h_min": float(h), "h_max": float(h), "time_s": float(time.perf_counter() - t0),
            **sol["eval_metrics"],
        })

    kw = dict(domain=dom, solve_and_eval_fn=_solve_eval, h_init=0.14, n_iters=6, n_max_nodes=850,
              theta=0.50, refine_factor=0.74, r_min=0.52, grad_limit=0.28, h_min_floor=0.025,
              n_relax=12, seed=42)
    res_out = run_adaptive_loop(estimator="Residual_Jump", **kw)
    zz_out = run_adaptive_loop(estimator="ZZ_grad", **kw)

    gains = _print_comparison_table(
        "Benchmark 2: Eccentric Coaxial Cable (bipolar TEM eigenmode)",
        unif_hist, res_out["history"], zz_out["history"], region_key="rel_gap",
    )
    _plot_adaptive_figure(
        out_path=os.path.join(RESULTS_DIR, "fig_adaptive_coax_tem.png"),
        title="Adaptive 2D VNMM (P1) — Eccentric Coaxial Cable (Bipolar TEM)",
        unif_hist=unif_hist, res_out=res_out, zz_out=zz_out,
        domain_draw_fn=lambda ax: _draw_coax(ax, dom), feature_pt=(0.875, 0.0), feature_label="Narrow gap",
        ref_slope_l2=-1.0, ref_slope_grad=-0.5,
    )
    return {"name": "eccentric_coax_tem", "uniform": unif_hist, "residual_jump": res_out["history"], "zz_grad": zz_out["history"], "gains": gains}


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

        # Weak-form RHS: int (curl W * curl_ex + W . E_ex) dOmega
        curl_ex_g = eval_mms_curl(gp)
        E_ex_g = eval_mms_field(gp)
        rot = gd["rot"]    # (M, 6)
        phi = gd["phi"]    # (M, 2, 6)
        nodes = gd["nodes"]
        contrib = gw[:, None] * (
            rot * curl_ex_g[:, None]
            + np.einsum("mci,mc->mi", phi, E_ex_g)
        )
        b_full = np.zeros(len(coords), dtype=float)
        np.add.at(b_full, nodes, contrib)

        int_idx = np.where(~is_b)[0]
        bnd_idx = np.where(is_b)[0]
        e_bnd = np.sum(eval_mms_field(coords[bnd_idx]) * vecs[bnd_idx], axis=1)
        rhs = b_full[int_idx] - A[int_idx, :][:, bnd_idx] @ e_bnd
        e_int = spsolve(A[int_idx, :][:, int_idx].tocsc(), rhs)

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
        rel_L2 = math.sqrt(float(np.sum(ref_gw * diff_e2))) / norm_E
        rel_grad = math.sqrt(float(np.sum(ref_gw * diff_g2))) / norm_g
        rel_peak = math.sqrt(float(np.sum(ref_gw[peak_mask] * diff_e2[peak_mask]))) / norm_peak
        return {
            "e_full": e_full, "gd": gd, "gp": gp, "gw": gw,
            "s_div": 1.0, "lam": -1.0, "rhs_fn": eval_mms_rhs, "stats": stats,
            "eval_metrics": {"rel_L2": rel_L2, "rel_grad": rel_grad, "rel_peak": rel_peak},
        }

    unif_hist = []
    for idx, h in enumerate([0.12, 0.095, 0.075, 0.058, 0.045]):
        t0 = time.perf_counter()
        c, vr, ib = generate_pds_repulsion_cloud(dom, h=h, n_relax=12, director_mode="random", seed=42 + idx)
        v = assign_directors(c, ib, vr, strategy="crossed_4color", domain=dom, seed=42 + idx)
        sol = _solve_eval(c, v, ib, make_corner_spacing_func((0.5, 0.5), h, h), idx)
        unif_hist.append({
            "iter": idx, "n_nodes": int(len(c)), "n_gauss": int(len(sol["gp"])),
            "h_min": float(h), "h_max": float(h), "time_s": float(time.perf_counter() - t0),
            **sol["eval_metrics"],
        })

    kw = dict(domain=dom, solve_and_eval_fn=_solve_eval, h_init=0.12, n_iters=6, n_max_nodes=850,
              theta=0.50, refine_factor=0.72, r_min=0.50, grad_limit=0.25, h_min_floor=0.018,
              n_relax=12, seed=42)
    res_out = run_adaptive_loop(estimator="Residual_Jump", **kw)
    zz_out = run_adaptive_loop(estimator="ZZ_grad", **kw)

    gains = _print_comparison_table(
        "Benchmark 3: Non-harmonic MMS Peak on [0, 1]^2 (curl curl E + E = f)",
        unif_hist, res_out["history"], zz_out["history"], region_key="rel_peak",
    )
    _plot_adaptive_figure(
        out_path=os.path.join(RESULTS_DIR, "fig_adaptive_mms_peak.png"),
        title="Adaptive 2D VNMM (P1) — Non-harmonic MMS Localized Peak ($\\sigma = 0.09$)",
        unif_hist=unif_hist, res_out=res_out, zz_out=zz_out,
        domain_draw_fn=_draw_unit_sq, feature_pt=(MMS_X0, MMS_Y0), feature_label="Gaussian peak center",
        ref_slope_l2=-1.0, ref_slope_grad=-0.5,
    )
    return {"name": "mms_localized_peak", "uniform": unif_hist, "residual_jump": res_out["history"], "zz_grad": zz_out["history"], "gains": gains}


def main() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("=== Verifying MMS Analytical Derivatives via Central Finite Differences ===")
    verify_mms_exact_derivatives()

    b1 = run_benchmark_1_lshape()
    b2 = run_benchmark_2_coax()
    b3 = run_benchmark_3_mms()

    out_json = os.path.join(RESULTS_DIR, "validate_adaptive_loop_2d.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {"total_runtime_s": float(time.perf_counter() - t0), "benchmarks": [b1, b2, b3]},
            f, indent=2,
        )
    print(f"\n=== ALL ADAPTIVE BENCHMARKS COMPLETED in {time.perf_counter() - t0:.1f}s | JSON: {out_json} ===")


if __name__ == "__main__":
    main()
