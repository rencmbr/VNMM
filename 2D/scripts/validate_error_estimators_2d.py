#!/usr/bin/env python3
"""
validate_error_estimators_2d.py
===============================
Validates a posteriori local error estimators for 2D VNMM (P1) side by side
against exact analytical solutions (field L2 error, full gradient energy error,
and div-curl error):

1. L-shape [-1,1]^2 \\ [0,1]^2, alpha = 2/3 (singular corner mode)
   - Uniform PDS + Repulsion (h = 0.14)
   - Corner-graded PDS + Repulsion (h_min = 0.055, h_max = 0.185)
2. L-shape, alpha = 4/3 (H^1-regular corner mode)
   - Uniform PDS + Repulsion (h = 0.14)
3. Eccentric Coaxial Cable (R_out=1.0, R_in=0.35, offset=0.40, bipolar TEM)
   - Uniform PDS + Repulsion (h = 0.092)
   - Gap-graded PDS + Repulsion (h_min = 0.048, h_max = 0.118)
4. Rectangular PEC Cavity [0, pi]^2, TE_11 (non-harmonic control, lambda = 2.0)
   - Uniform PDS + Repulsion (h = pi / 12)

Outputs:
- Printed comparison tables
- JSON: ``2D/scripts/results/validate_error_estimators_2d.json``
- Figures:
  - ``2D/scripts/results/fig_error_estimators_lshape.png``
  - ``2D/scripts/results/fig_error_estimators_coax.png``
  - ``2D/scripts/results/fig_error_estimators_rect_te11.png``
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
from matplotlib.colors import LogNorm
import numpy as np
from scipy.sparse.linalg import eigsh, spsolve

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
DIR_2D = os.path.dirname(SCRIPTS_DIR)
ROOT_DIR = os.path.dirname(DIR_2D)
RESULTS_DIR = os.path.join(SCRIPTS_DIR, "results")

for p in [DIR_2D, ROOT_DIR, SCRIPTS_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.director_generators_2d import assign_directors
from src.eigen_solver_cavity_2d import apply_pec_boundary_conditions
from src.error_estimators_2d import (
    compute_estimator_metrics,
    estimate_hybrid_error,
    estimate_p2_hierarchy_error,
    estimate_residual_jump_error,
    estimate_zz_recovery_error,
    reconstruct_p1_stencil_fields,
)
from src.node_cloud_generators_2d import (
    EccentricCoaxDomain2D,
    LShapeDomain2D,
    RectDomain2D,
    generate_pds_repulsion_cloud,
    make_corner_spacing_func,
)
from scripts.benchmark_complex_domains_2d import (
    eccentric_coax_bipolar_poles,
    eval_eccentric_coax_tem_field,
    generate_eccentric_coax_gauss_points,
)
from scripts.benchmark_lshape_graded_2d import (
    eval_lshape_electrostatic_field,
    generate_lshape_gauss_points,
)
from scripts.eabe_revision.common_vnmm_eabe import (
    assemble_vnmm_dimensionless_fast,
    eval_rect_mode_field,
    evaluate_discrete_field_at_gauss,
    generate_rect_gauss_points,
)


# ---------------------------------------------------------------------------
# Exact analytical gradients & finite-difference self-check
# ---------------------------------------------------------------------------


def eval_lshape_grad(pts: np.ndarray, alpha: float = 2.0 / 3.0) -> np.ndarray:
    """Exact [dEx/dx, dEx/dy, dEy/dx, dEy/dy] for L-shape harmonic mode."""
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    x, y = p[:, 0], p[:, 1]
    r = np.maximum(np.hypot(x, y), 1e-14)
    theta = np.mod(np.arctan2(y, x), 2.0 * math.pi)
    theta = np.where(theta < 0.25 * math.pi, theta + 2.0 * math.pi, theta)
    phi = theta - 0.5 * math.pi
    # Explicit polar form avoids complex branch-cut wrap for phi in (pi, 3*pi/2]
    gp_c = -1j * alpha * (alpha - 1.0) * (r ** (alpha - 2.0)) * np.exp(1j * (alpha - 2.0) * phi)
    dEx_dx = np.real(gp_c)
    dEy_dx = -np.imag(gp_c)
    return np.column_stack([dEx_dx, dEy_dx, dEy_dx, -dEx_dx])


def eval_coax_grad(pts: np.ndarray, dom: EccentricCoaxDomain2D) -> np.ndarray:
    """Exact [dEx/dx, dEx/dy, dEy/dx, dEy/dy] for eccentric coax bipolar TEM."""
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    x_a, x_b = eccentric_coax_bipolar_poles(dom)

    def _pole_grad(px, py):
        r2 = np.maximum(px ** 2 + py ** 2, 1e-24)
        r4 = r2 ** 2
        return (py ** 2 - px ** 2) / r4, (-2.0 * px * py) / r4

    ga_xx, ga_xy = _pole_grad(p[:, 0] - x_a, p[:, 1])
    gb_xx, gb_xy = _pole_grad(p[:, 0] - x_b, p[:, 1])
    inv_2pi = 1.0 / (2.0 * math.pi)
    dEx_dx = inv_2pi * (ga_xx - gb_xx)
    dEx_dy = inv_2pi * (ga_xy - gb_xy)
    return np.column_stack([dEx_dx, dEx_dy, dEx_dy, -dEx_dx])


def eval_rect_te11_grad(pts: np.ndarray, lx: float = math.pi, ly: float = math.pi) -> np.ndarray:
    """Exact [dEx/dx, dEx/dy, dEy/dx, dEy/dy] for TE_11 on [0, lx] x [0, ly]."""
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    kx = math.pi / lx
    ky = math.pi / ly
    sx, cx = np.sin(kx * p[:, 0]), np.cos(kx * p[:, 0])
    sy, cy = np.sin(ky * p[:, 1]), np.cos(ky * p[:, 1])
    dEx_dx = kx * ky * sx * sy
    dEx_dy = -(ky ** 2) * cx * cy
    dEy_dx = (kx ** 2) * cx * cy
    dEy_dy = -kx * ky * sx * sy
    return np.column_stack([dEx_dx, dEx_dy, dEy_dx, dEy_dy])


def _verify_gradient_fd(
    name: str,
    field_fn: Callable[[np.ndarray], np.ndarray],
    grad_fn: Callable[[np.ndarray], np.ndarray],
    test_pts: np.ndarray,
    eps: float = 1e-6,
) -> None:
    ex_grad = grad_fn(test_pts)
    fd_grad = np.empty_like(ex_grad)
    dx_v = np.array([eps, 0.0])
    dy_v = np.array([0.0, eps])
    dfdx = (field_fn(test_pts + dx_v) - field_fn(test_pts - dx_v)) / (2.0 * eps)
    dfdy = (field_fn(test_pts + dy_v) - field_fn(test_pts - dy_v)) / (2.0 * eps)
    fd_grad[:, 0] = dfdx[:, 0]
    fd_grad[:, 1] = dfdy[:, 0]
    fd_grad[:, 2] = dfdx[:, 1]
    fd_grad[:, 3] = dfdy[:, 1]
    max_err = float(np.max(np.abs(ex_grad - fd_grad)))
    print(f"  [FD check] {name:24s}: max |grad - FD| = {max_err:.3e}")
    assert max_err < 1e-6, f"Analytical gradient mismatch on {name}: {max_err:.3e}"


def verify_all_exact_gradients() -> None:
    coax = EccentricCoaxDomain2D(r_outer=1.0, r_inner=0.35, offset=0.40)
    l_pts = np.array([[-0.35, -0.25], [-0.4, 0.5], [0.45, -0.35], [-0.15, -0.7]])
    c_pts = np.array([[0.86, 0.05], [-0.5, 0.3], [0.2, -0.65], [0.55, 0.45]])
    r_pts = np.array([[0.6, 0.9], [1.7, 2.2], [2.4, 0.7], [1.1, 1.5]])

    _verify_gradient_fd(
        "L-shape alpha=2/3",
        lambda p: eval_lshape_electrostatic_field(p, 2.0 / 3.0),
        lambda p: eval_lshape_grad(p, 2.0 / 3.0),
        l_pts,
    )
    _verify_gradient_fd(
        "L-shape alpha=4/3",
        lambda p: eval_lshape_electrostatic_field(p, 4.0 / 3.0),
        lambda p: eval_lshape_grad(p, 4.0 / 3.0),
        l_pts,
    )
    _verify_gradient_fd(
        "Eccentric Coax TEM",
        lambda p: eval_eccentric_coax_tem_field(p, coax),
        lambda p: eval_coax_grad(p, coax),
        c_pts,
    )
    _verify_gradient_fd(
        "Rect TE11",
        lambda p: eval_rect_mode_field(1, 1, math.pi, math.pi, p)[0],
        lambda p: eval_rect_te11_grad(p, math.pi, math.pi),
        r_pts,
    )


# ---------------------------------------------------------------------------
# Case evaluator
# ---------------------------------------------------------------------------


def _evaluate_estimators_on_case(
    case_name: str,
    domain,
    coords: np.ndarray,
    vectors: np.ndarray,
    gp: np.ndarray,
    gw: np.ndarray,
    e_full: np.ndarray,
    gd: Dict,
    E_exact: np.ndarray,
    grad_exact: np.ndarray,
    curl_exact: np.ndarray,
    div_exact: np.ndarray,
    s_div: float,
    lam: float,
    region_mask: Optional[np.ndarray],
    region_label: str,
) -> Tuple[Dict, Dict[str, np.ndarray], Dict[str, Dict]]:
    fd = reconstruct_p1_stencil_fields(coords, vectors, e_full, gd)
    sqrt_w = np.sqrt(gw)

    true_L2 = sqrt_w * np.linalg.norm(fd["E_h"] - E_exact, axis=1)
    true_grad = sqrt_w * np.linalg.norm(fd["grad_E"] - grad_exact, axis=1)
    true_dc = sqrt_w * np.sqrt(
        (fd["curl_h"] - curl_exact) ** 2 + s_div * (fd["div_h"] - div_exact) ** 2
    )

    zz = estimate_zz_recovery_error(gp, gw, fd, domain=domain, s_div=s_div)
    res = estimate_residual_jump_error(gp, gw, fd, domain=domain, lam=lam, s_div=s_div)
    p2 = estimate_p2_hierarchy_error(coords, vectors, e_full, gp, gw, fd, domain=domain)
    hyb = estimate_hybrid_error(zz["eta_energy"], fd["cond_hat"], gamma_cond=0.10, cond_warn=50.0)

    estimators = [
        ("ZZ_grad", zz["eta_energy"], true_grad, "grad"),
        ("ZZ_curldiv", zz["eta_curldiv"], true_dc, "divcurl"),
        ("Residual_Jump", res["eta_energy"], true_grad, "grad"),
        ("P2_Hierarchy_grad", p2["eta_energy"], true_grad, "grad"),
        ("P2_Hierarchy_L2", p2["eta_L2"], true_L2, "L2"),
        ("P2_Hessian", p2["eta_hessian_energy"], true_grad, "grad"),
        ("Hybrid_ZZ", hyb["eta_hybrid"], true_grad, "grad"),
    ]

    rel_L2 = float(np.sqrt(np.sum(true_L2 ** 2)) / np.sqrt(np.sum(gw * np.sum(E_exact ** 2, axis=1))))
    rel_grad = float(np.sqrt(np.sum(true_grad ** 2)) / np.sqrt(np.sum(gw * np.sum(grad_exact ** 2, axis=1))))

    print(f"\n=== {case_name} (N={len(coords)}, M_gauss={len(gp)}, rel_L2={rel_L2:.3%}, rel_grad={rel_grad:.3%}) ===")
    print(f"    cond(A_hat): med={hyb['cond_median']:.1f}, p95={hyb['cond_p95']:.1f}, max={hyb['cond_max']:.1f}, >50: {100*hyb['frac_high_cond']:.1f}%")
    print(f"    {'Estimator':18s} {'Ref':7s} {'I_eff':>7s} {'Spear':>7s} {'logR':>7s} {'Area50':>7s} {'Cap50':>7s} {'IoU50':>7s} {'Contrast':>9s}")
    print("    " + "-" * 86)

    if region_mask is not None and np.any(region_mask) and np.any(~region_mask):
        true_dens = true_grad / sqrt_w
        true_contrast = float(np.mean(true_dens[region_mask]) / np.mean(true_dens[~region_mask]))
        print(f"    {'TRUE_grad':18s} {'grad':7s} {'1.000':>7s} {'1.000':>7s} {'1.000':>7s} "
              f"{compute_estimator_metrics(true_grad, true_grad, gw)['doerfler']['0.50']['area_fraction']:>7.3f} "
              f"{'0.500':>7s} {'1.000':>7s} {true_contrast:>9.2f}")
    else:
        true_contrast = None

    summary_rows = {}
    metrics_full = {}
    arrays_for_plot = {
        "true_grad": true_grad,
        "true_L2": true_L2,
        "ZZ_grad": zz["eta_energy"],
        "Residual_Jump": res["eta_energy"],
        "P2_Hierarchy_grad": p2["eta_energy"],
        "P2_Hessian": p2["eta_hessian_energy"],
        "Hybrid_ZZ": hyb["eta_hybrid"],
        "cond_hat": fd["cond_hat"],
    }

    for est_name, eta, ref_err, ref_tag in estimators:
        m = compute_estimator_metrics(eta, ref_err, gw, thetas=(0.5, 0.7))
        metrics_full[est_name] = m
        d50 = m["doerfler"]["0.50"]
        d70 = m["doerfler"]["0.70"]

        if region_mask is not None and np.any(region_mask) and np.any(~region_mask):
            dens = eta / sqrt_w
            contrast = float(np.mean(dens[region_mask]) / np.mean(dens[~region_mask]))
            c_str = f"{contrast:9.2f}"
        else:
            contrast = None
            c_str = "      n/a"

        print(
            f"    {est_name:18s} {ref_tag:7s} {m['effectivity_index']:>7.3f} {m['spearman_rho']:>7.3f} "
            f"{m['pearson_log_r']:>7.3f} {d50['area_fraction']:>7.3f} {d50['true_err_sq_captured']:>7.3f} "
            f"{d50['doerfler_iou']:>7.3f} {c_str}"
        )

        summary_rows[est_name] = {
            "reference": ref_tag,
            "effectivity_index": m["effectivity_index"],
            "spearman_rho": m["spearman_rho"],
            "pearson_log_r": m["pearson_log_r"],
            "doerfler_50": d50,
            "doerfler_70": d70,
            "contrast_ratio": contrast,
        }

    # Component breakdown of Residual_Jump
    comp_shares = {}
    tot_res2 = max(float(np.sum(res["eta_energy"] ** 2)), 1e-30)
    for k, v in res["components"].items():
        comp_shares[k] = float(np.sum(v ** 2) / tot_res2)
    print(f"    Residual_Jump energy shares: " + ", ".join(f"{k}={100*v:.1f}%" for k, v in comp_shares.items()))

    payload = {
        "name": case_name,
        "n_nodes": int(len(coords)),
        "n_gauss": int(len(gp)),
        "rel_L2": rel_L2,
        "rel_grad": rel_grad,
        "s_div": float(s_div),
        "lambda": float(lam),
        "region_label": region_label,
        "true_grad_contrast": true_contrast,
        "cond_stats": {
            "median": hyb["cond_median"],
            "p95": hyb["cond_p95"],
            "max": hyb["cond_max"],
            "frac_high_cond": hyb["frac_high_cond"],
            "spearman_cond_vs_zz": hyb["spearman_cond_vs_phys"],
        },
        "residual_component_shares": comp_shares,
        "estimators": summary_rows,
    }
    return payload, arrays_for_plot, metrics_full


# ---------------------------------------------------------------------------
# Plotting helper
# ---------------------------------------------------------------------------


def _plot_case_figure(
    out_path: str,
    title: str,
    gp: np.ndarray,
    gw: np.ndarray,
    coords: np.ndarray,
    is_b: np.ndarray,
    arrays: Dict[str, np.ndarray],
    metrics_full: Dict[str, Dict],
    domain_draw_fn: Callable[[plt.Axes], None],
    marker_size: float = 10.0,
) -> None:
    sqrt_w = np.sqrt(gw)
    panels = [
        ("True Gradient Error $|\\nabla(\\mathbf{E}_h - \\mathbf{E})|$", arrays["true_grad"] / sqrt_w),
        ("ZZ Gradient Recovery $\\eta^{\\mathrm{ZZ}}$", arrays["ZZ_grad"] / sqrt_w),
        ("Residual + Stencil Jumps $\\eta^{\\mathrm{res}}$", arrays["Residual_Jump"] / sqrt_w),
        ("P2-P1 Hierarchy $\\eta^{\\mathrm{P2}}$", arrays["P2_Hierarchy_grad"] / sqrt_w),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=160)
    flat = axes.ravel()

    # Panels 0..3: log-scale error density maps
    for idx, (ptitle, dens) in enumerate(panels):
        ax = flat[idx]
        d_pos = np.maximum(dens, np.percentile(dens[dens > 0], 1.0) if np.any(dens > 0) else 1e-6)
        vmin = float(np.percentile(d_pos, 5))
        vmax = float(np.percentile(d_pos, 99.5))
        if vmax <= vmin:
            vmax = vmin * 10.0
        sc = ax.scatter(
            gp[:, 0], gp[:, 1], c=d_pos, s=marker_size,
            cmap="inferno", norm=LogNorm(vmin=vmin, vmax=vmax),
            edgecolors="none", rasterized=True,
        )
        domain_draw_fn(ax)
        ax.set_aspect("equal")
        ax.set_title(ptitle, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=8)

    # Panel 4: Error-capture efficiency curve (Lorenz / ROC)
    ax_c = flat[4]
    oracle = compute_estimator_metrics(arrays["true_grad"], arrays["true_grad"], gw)
    ax_c.plot(oracle["curve_area"], oracle["curve_capture"], "k-", lw=2.0, label="Oracle (true grad err)")
    curve_specs = [
        ("ZZ_grad", "ZZ grad", "#1f77b4", "-"),
        ("Residual_Jump", "Residual + jumps", "#d62728", "--"),
        ("P2_Hierarchy_grad", "P2-P1 grad", "#2ca02c", "-."),
        ("P2_Hessian", "P2 Hessian", "#9467bd", ":"),
        ("Hybrid_ZZ", "Hybrid ZZ", "#ff7f0e", "-"),
    ]
    for key, lbl, col, ls in curve_specs:
        m = metrics_full[key]
        ax_c.plot(
            m["curve_area"], m["curve_capture"], color=col, linestyle=ls, lw=1.7,
            label=f"{lbl} ($\\rho$={m['spearman_rho']:.2f})",
        )
    ax_c.plot([0, 1], [0, 1], color="gray", lw=1.0, ls=":", label="Uniform random")
    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(0.0, 1.02)
    ax_c.set_xlabel("Marked Area Fraction")
    ax_c.set_ylabel("Fraction of True Error$^2$ Captured")
    ax_c.set_title("Dörfler Error-Capture Efficiency", fontsize=10.5, fontweight="bold")
    ax_c.grid(True, alpha=0.35)
    ax_c.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Panel 5: Cloud nodes + high conditioning points
    ax_n = flat[5]
    ax_n.scatter(coords[~is_b, 0], coords[~is_b, 1], s=14, c="#2b5c8f", alpha=0.75, label="Interior nodes")
    ax_n.scatter(coords[is_b, 0], coords[is_b, 1], s=14, c="#111111", label="Boundary nodes")
    hi = arrays["cond_hat"] > 50.0
    if np.any(hi):
        ax_n.scatter(gp[hi, 0], gp[hi, 1], s=12, c="#e74c3c", alpha=0.55, marker="x", label="$\\kappa(\\hat{A}) > 50$")
    domain_draw_fn(ax_n)
    ax_n.set_aspect("equal")
    ax_n.set_title(f"Node Cloud ($N={len(coords)}$) & Conditioning", fontsize=10.5, fontweight="bold")
    ax_n.set_xlabel("x")
    ax_n.set_ylabel("y")
    ax_n.legend(loc="best", fontsize=8.0, frameon=True)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"  [Saved Figure] {out_path}")


def _draw_lshape(ax: plt.Axes) -> None:
    poly = np.array([[-1, -1], [1, -1], [1, 0], [0, 0], [0, 1], [-1, 1], [-1, -1]], dtype=float)
    ax.plot(poly[:, 0], poly[:, 1], color="#111111", lw=1.2)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)


def _draw_coax(ax: plt.Axes, dom: EccentricCoaxDomain2D) -> None:
    th = np.linspace(0.0, 2.0 * math.pi, 240)
    ax.plot(dom.r_outer * np.cos(th), dom.r_outer * np.sin(th), color="#111111", lw=1.2)
    ax.plot(dom.offset + dom.r_inner * np.cos(th), dom.r_inner * np.sin(th), color="#111111", lw=1.2)
    ax.set_xlim(-1.06, 1.06)
    ax.set_ylim(-1.06, 1.06)


def _draw_rect(ax: plt.Axes, lx: float, ly: float) -> None:
    poly = np.array([[0, 0], [lx, 0], [lx, ly], [0, ly], [0, 0]], dtype=float)
    ax.plot(poly[:, 0], poly[:, 1], color="#111111", lw=1.2)
    ax.set_xlim(-0.08, lx + 0.08)
    ax.set_ylim(-0.08, ly + 0.08)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def main() -> None:
    t0 = time.perf_counter()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    seed = 42

    print("=== Verifying Analytical Exact Gradients via Central Finite Differences ===")
    verify_all_exact_gradients()

    results = []

    # 1. L-shape (alpha = 2/3): Uniform and Corner-Graded
    l_dom = LShapeDomain2D()
    l_gp, l_gw = generate_lshape_gauss_points(half_size=1.0, n_sub=12, points_per_dir=3)
    l_r = np.hypot(l_gp[:, 0], l_gp[:, 1])
    l_corner_mask = l_r < 0.35

    l_hfunc = make_corner_spacing_func((0.0, 0.0), h_min=0.055, h_max=0.185, r_grad=1.1, power=1.25)
    l_cases = [
        ("L-shape (alpha=2/3) Uniform PDS+Rep", 2.0 / 3.0, 0.14, None, True),
        ("L-shape (alpha=2/3) Graded PDS+Rep", 2.0 / 3.0, 0.185, l_hfunc, False),
        ("L-shape (alpha=4/3) Uniform PDS+Rep", 4.0 / 3.0, 0.14, None, False),
    ]
    for label, alpha, h_base, h_fn, make_plot in l_cases:
        coords, v_ref, is_b = generate_pds_repulsion_cloud(
            l_dom, h=h_base, h_func=h_fn, n_relax=12, director_mode="random", seed=seed
        )
        vecs = assign_directors(coords, is_b, v_ref, strategy="crossed_4color", domain=l_dom, seed=seed)
        _, K_curl, K_div, _, _, gd = assemble_vnmm_dimensionless_fast(
            coords=coords, vectors=vecs, basis="P1", tol_hat=0.80, s_div=1.0,
            lx=2.0, ly=2.0, gauss_pts=l_gp, gauss_weights=l_gw, max_k=24, return_gauss_data=True,
        )
        K = (K_curl + K_div).tocsr()
        int_idx = np.where(~is_b)[0]
        bnd_idx = np.where(is_b)[0]
        field_fn = lambda p, a=alpha: eval_lshape_electrostatic_field(p, alpha=a)
        e_bnd = np.sum(field_fn(coords[bnd_idx]) * vecs[bnd_idx], axis=1)
        e_int = spsolve(K[int_idx, :][:, int_idx].tocsc(), -(K[int_idx, :][:, bnd_idx] @ e_bnd))
        e_full = np.zeros(len(coords), dtype=float)
        e_full[int_idx] = e_int
        e_full[bnd_idx] = e_bnd

        E_ex = field_fn(l_gp)
        grad_ex = eval_lshape_grad(l_gp, alpha=alpha)
        zeros = np.zeros(len(l_gp), dtype=float)

        payload, arrays, mfull = _evaluate_estimators_on_case(
            case_name=label, domain=l_dom, coords=coords, vectors=vecs, gp=l_gp, gw=l_gw,
            e_full=e_full, gd=gd, E_exact=E_ex, grad_exact=grad_ex, curl_exact=zeros, div_exact=zeros,
            s_div=1.0, lam=0.0, region_mask=l_corner_mask, region_label="corner(r<0.35)/bulk",
        )
        results.append(payload)

        if make_plot:
            _plot_case_figure(
                out_path=os.path.join(RESULTS_DIR, "fig_error_estimators_lshape.png"),
                title=f"2D VNMM (P1) A Posteriori Error Estimators — {label}",
                gp=l_gp, gw=l_gw, coords=coords, is_b=is_b,
                arrays=arrays, metrics_full=mfull,
                domain_draw_fn=_draw_lshape, marker_size=9.0,
            )

    # 2. Eccentric Coaxial Cable (bipolar TEM): Uniform and Gap-Graded
    c_dom = EccentricCoaxDomain2D(r_outer=1.0, r_inner=0.35, offset=0.40)
    c_gp, c_gw = generate_eccentric_coax_gauss_points(c_dom, n_r=22, n_theta=110)
    c_gap_mask = (c_gp[:, 0] > 0.55) & (np.abs(c_gp[:, 1]) < 0.40)
    c_hfunc = make_corner_spacing_func((0.875, 0.0), h_min=0.048, h_max=0.118, r_grad=0.90, power=1.2)
    c_cases = [
        ("Eccentric Coax TEM Uniform PDS+Rep", 0.092, None, True),
        ("Eccentric Coax TEM Graded PDS+Rep", 0.118, c_hfunc, False),
    ]
    for label, h_base, h_fn, make_plot in c_cases:
        coords, v_ref, is_b = generate_pds_repulsion_cloud(
            c_dom, h=h_base, h_func=h_fn, n_relax=12, director_mode="random", seed=seed
        )
        vecs = assign_directors(coords, is_b, v_ref, strategy="crossed_4color", domain=c_dom, seed=seed)
        _, K_curl, K_div, M, _, gd = assemble_vnmm_dimensionless_fast(
            coords=coords, vectors=vecs, basis="P1", tol_hat=0.80, s_div=1.0,
            lx=2.0, ly=2.0, gauss_pts=c_gp, gauss_weights=c_gw, max_k=24, return_gauss_data=True,
        )
        Kr, Mr, int_idx = apply_pec_boundary_conditions((K_curl + K_div).tocsr(), M, is_b)
        evals, evecs = eigsh(Kr.tocsc(), k=2, M=Mr.tocsc(), sigma=0.0, which="LM")
        order = np.argsort(np.real(evals))
        lam_tem = float(np.real(evals[order[0]]))
        e_full = np.zeros(len(coords), dtype=float)
        e_full[int_idx] = np.real(evecs[:, order[0]])

        E_h_raw, _, _ = evaluate_discrete_field_at_gauss(e_full, gd)
        E_ex = eval_eccentric_coax_tem_field(c_gp, c_dom)
        norm_ex = math.sqrt(float(np.sum(c_gw * np.sum(E_ex ** 2, axis=1))))
        norm_h = math.sqrt(float(np.sum(c_gw * np.sum(E_h_raw ** 2, axis=1))))
        sgn = 1.0 if float(np.sum(c_gw * np.sum(E_h_raw * E_ex, axis=1))) >= 0.0 else -1.0
        e_full *= sgn * norm_ex / max(norm_h, 1e-30)

        grad_ex = eval_coax_grad(c_gp, c_dom)
        zeros = np.zeros(len(c_gp), dtype=float)

        payload, arrays, mfull = _evaluate_estimators_on_case(
            case_name=label, domain=c_dom, coords=coords, vectors=vecs, gp=c_gp, gw=c_gw,
            e_full=e_full, gd=gd, E_exact=E_ex, grad_exact=grad_ex, curl_exact=zeros, div_exact=zeros,
            s_div=1.0, lam=lam_tem, region_mask=c_gap_mask, region_label="gap(x>0.55,|y|<0.4)/bulk",
        )
        results.append(payload)

        if make_plot:
            _plot_case_figure(
                out_path=os.path.join(RESULTS_DIR, "fig_error_estimators_coax.png"),
                title=f"2D VNMM (P1) A Posteriori Error Estimators — {label}",
                gp=c_gp, gw=c_gw, coords=coords, is_b=is_b,
                arrays=arrays, metrics_full=mfull,
                domain_draw_fn=lambda ax: _draw_coax(ax, c_dom), marker_size=11.0,
            )

    # 3. Rectangular PEC Cavity TE_11 (non-harmonic control, curl E != 0)
    lx, ly = math.pi, math.pi
    r_dom = RectDomain2D(lx=lx, ly=ly)
    r_gp, r_gw = generate_rect_gauss_points(lx=lx, ly=ly, ncx=20, ncy=20, points_per_dir=3)
    coords, v_ref, is_b = generate_pds_repulsion_cloud(
        r_dom, h=math.pi / 12.0, n_relax=12, director_mode="random", seed=seed
    )
    vecs = assign_directors(coords, is_b, v_ref, strategy="crossed_4color", domain=r_dom, seed=seed)
    _, K_curl, K_div, M, _, gd = assemble_vnmm_dimensionless_fast(
        coords=coords, vectors=vecs, basis="P1", tol_hat=0.80, s_div=6.0,
        lx=lx, ly=ly, gauss_pts=r_gp, gauss_weights=r_gw, max_k=24, return_gauss_data=True,
    )
    Kr, Mr, int_idx = apply_pec_boundary_conditions((K_curl + 6.0 * K_div).tocsr(), M, is_b)
    evals, evecs = eigsh(Kr.tocsc(), k=4, M=Mr.tocsc(), sigma=1.9, which="LM")
    idx_te11 = int(np.argmin(np.abs(np.real(evals) - 2.0)))
    lam_h = float(np.real(evals[idx_te11]))
    e_full = np.zeros(len(coords), dtype=float)
    e_full[int_idx] = np.real(evecs[:, idx_te11])

    E_h_raw, _, _ = evaluate_discrete_field_at_gauss(e_full, gd)
    E_ex, curl_ex = eval_rect_mode_field(1, 1, lx, ly, r_gp)
    norm_ex = math.sqrt(float(np.sum(r_gw * np.sum(E_ex ** 2, axis=1))))
    norm_h = math.sqrt(float(np.sum(r_gw * np.sum(E_h_raw ** 2, axis=1))))
    sgn = 1.0 if float(np.sum(r_gw * np.sum(E_h_raw * E_ex, axis=1))) >= 0.0 else -1.0
    e_full *= sgn * norm_ex / max(norm_h, 1e-30)

    grad_ex = eval_rect_te11_grad(r_gp, lx, ly)
    div_ex = np.zeros(len(r_gp), dtype=float)

    payload, arrays, mfull = _evaluate_estimators_on_case(
        case_name="Rect Cavity TE11 Uniform PDS+Rep", domain=r_dom, coords=coords, vectors=vecs,
        gp=r_gp, gw=r_gw, e_full=e_full, gd=gd, E_exact=E_ex, grad_exact=grad_ex,
        curl_exact=curl_ex, div_exact=div_ex, s_div=6.0, lam=lam_h,
        region_mask=None, region_label="none",
    )
    results.append(payload)

    _plot_case_figure(
        out_path=os.path.join(RESULTS_DIR, "fig_error_estimators_rect_te11.png"),
        title=f"2D VNMM (P1) A Posteriori Error Estimators — Rect Cavity TE11 (lam_h={lam_h:.4f})",
        gp=r_gp, gw=r_gw, coords=coords, is_b=is_b,
        arrays=arrays, metrics_full=mfull,
        domain_draw_fn=lambda ax: _draw_rect(ax, lx, ly), marker_size=9.0,
    )

    out_json = os.path.join(RESULTS_DIR, "validate_error_estimators_2d.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {"total_runtime_s": float(time.perf_counter() - t0), "cases": results},
            f, indent=2,
        )
    print(f"\n=== DONE in {time.perf_counter() - t0:.1f}s | JSON saved to {out_json} ===")


if __name__ == "__main__":
    main()
