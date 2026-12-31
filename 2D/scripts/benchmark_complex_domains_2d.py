#!/usr/bin/env python3
"""
benchmark_complex_domains_2d.py
===============================
5-seed (42--46) VNMM (P^1) benchmarks on two complex 2D benchmark geometries
from the node-generation literature:

1. **Starfish** (concave--convex parametric boundary, Shankar et al. 2018 /
   Fornberg & Flyer 2015):
       r_b(theta) = 1.0 * (1 + 0.25 * cos(5 * theta))
   Direct vector-E electrostatic BVP (unit-weight div-curl least squares,
   s_div = 1.0, exact tangential Dirichlet lifting) with exact holomorphic
   field f(z) = z^2 + 0.35*z^3 + 0.15*exp(1.5*z), E = [-Re f'(z), Im f'(z)].
   Also verifies the affine harmonic patch test E = [x, -y].

2. **Eccentric Coaxial Cable** (multiply connected with narrow gap,
   Persson & Strang 2004 / Slak & Kosec 2019):
       R_out = 1.0 centered at (0, 0), R_in = 0.35 centered at (0.40, 0).
   Exact bipolar TEM field (E . t = 0 identically on both PEC circles),
   solved via the lowest eigenmode of (K_curl + K_div) e = lambda M e with
   homogeneous PEC boundary conditions (``eigsh``, sigma=0.0, k=2).

Outputs:
- Printed comparison tables for both domains (spatial + director axes)
- JSON: ``2D/scripts/results/benchmark_complex_domains_2d.json``
- Figure: ``2D/scripts/results/fig_complex_domains_comparison.png``
"""

from __future__ import annotations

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
from numpy.polynomial.legendre import leggauss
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
from src.node_cloud_generators_2d import (
    EccentricCoaxDomain2D,
    StarfishDomain2D,
    compute_geometric_metrics,
    generate_cartesian_cloud,
    generate_cvt_lloyd_cloud,
    generate_hexagonal_cloud,
    generate_pds_repulsion_cloud,
    generate_slak_kosec_pds_cloud,
    make_corner_spacing_func,
)
from scripts.benchmark_director_strategies_2d import _agg, _compute_stencil_det_cond
from scripts.eabe_revision.common_vnmm_eabe import (
    assemble_vnmm_dimensionless_fast,
    evaluate_discrete_field_at_gauss,
)


# ---------------------------------------------------------------------------
# Exact quadrature rules
# ---------------------------------------------------------------------------


def generate_starfish_gauss_points(
    domain: StarfishDomain2D, n_r: int = 28, n_theta: int = 120
) -> Tuple[np.ndarray, np.ndarray]:
    """Polar GL(radial) x midpoint(angular) rule mapped to starfish domain."""
    xi, wi = leggauss(n_r)
    rho = 0.5 * (xi + 1.0)
    w_rho = 0.5 * wi

    thetas = (np.arange(n_theta, dtype=float) + 0.5) * (2.0 * math.pi / n_theta)
    dtheta = 2.0 * math.pi / n_theta
    rb = domain.boundary_radius(thetas)

    rr, tt = np.meshgrid(rho, thetas, indexing="ij")
    wr, _ = np.meshgrid(w_rho, thetas, indexing="ij")
    r_b = np.broadcast_to(rb[None, :], rr.shape)
    r_phys = rr * r_b

    pts = np.column_stack([(r_phys * np.cos(tt)).ravel(), (r_phys * np.sin(tt)).ravel()])
    wts = (wr * dtheta * rr * (r_b ** 2)).ravel()
    return pts, wts


def generate_eccentric_coax_gauss_points(
    domain: EccentricCoaxDomain2D, n_r: int = 24, n_theta: int = 120
) -> Tuple[np.ndarray, np.ndarray]:
    """Ray-mapped GL(radial) x midpoint(angular) rule centered at inner conductor."""
    xi, wi = leggauss(n_r)
    u = 0.5 * (xi + 1.0)
    w_u = 0.5 * wi

    thetas = (np.arange(n_theta, dtype=float) + 0.5) * (2.0 * math.pi / n_theta)
    dtheta = 2.0 * math.pi / n_theta
    d = domain.offset
    R_out = domain.r_outer
    R_in = domain.r_inner

    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    s_max = -d * cos_t + np.sqrt(np.maximum(R_out ** 2 - (d * sin_t) ** 2, 0.0))

    uu, tt = np.meshgrid(u, thetas, indexing="ij")
    wu, _ = np.meshgrid(w_u, thetas, indexing="ij")
    sm = np.broadcast_to(s_max[None, :], uu.shape)
    span = sm - R_in
    s = R_in + uu * span

    xs = d + s * np.cos(tt)
    ys = s * np.sin(tt)
    pts = np.column_stack([xs.ravel(), ys.ravel()])
    wts = (wu * dtheta * s * span).ravel()
    return pts, wts


# ---------------------------------------------------------------------------
# Exact analytical fields
# ---------------------------------------------------------------------------


def eval_starfish_holomorphic_field(pts: np.ndarray) -> np.ndarray:
    """
    Exact curl-free and div-free field derived from
        f(z) = z^2 + 0.35 z^3 + 0.15 exp(1.5 z),
        E(x, y) = [-Re f'(z), +Im f'(z)]^T.
    """
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    z = p[:, 0] + 1j * p[:, 1]
    fp = 2.0 * z + 1.05 * (z ** 2) + 0.225 * np.exp(1.5 * z)
    E = np.column_stack([-np.real(fp), np.imag(fp)])
    return E if np.ndim(pts) == 2 else E[0]


def eccentric_coax_bipolar_poles(domain: EccentricCoaxDomain2D) -> Tuple[float, float]:
    """Return image line-charge locations (x_a, x_b) for exact bipolar TEM field."""
    R_out = domain.r_outer
    R_in = domain.r_inner
    d = domain.offset
    beta = (R_out ** 2 - R_in ** 2 + d ** 2) / (2.0 * d)
    root = math.sqrt(max(beta ** 2 - R_out ** 2, 0.0))
    return beta - root, beta + root


def eval_eccentric_coax_tem_field(pts: np.ndarray, domain: EccentricCoaxDomain2D) -> np.ndarray:
    """
    Exact bipolar TEM electric field satisfying curl E = 0, div E = 0 in Omega
    and E . t = 0 identically on both eccentric PEC circles.
    """
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    x_a, x_b = eccentric_coax_bipolar_poles(domain)
    da_x = p[:, 0] - x_a
    da_y = p[:, 1]
    ra2 = np.maximum(da_x ** 2 + da_y ** 2, 1e-24)

    db_x = p[:, 0] - x_b
    db_y = p[:, 1]
    rb2 = np.maximum(db_x ** 2 + db_y ** 2, 1e-24)

    inv_2pi = 1.0 / (2.0 * math.pi)
    Ex = inv_2pi * (da_x / ra2 - db_x / rb2)
    Ey = inv_2pi * (da_y / ra2 - db_y / rb2)
    E = np.column_stack([Ex, Ey])
    return E if np.ndim(pts) == 2 else E[0]


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------


def solve_starfish_electrostatic(
    coords: np.ndarray,
    vectors: np.ndarray,
    is_b: np.ndarray,
    gp: np.ndarray,
    gw: np.ndarray,
    field_fn,
    tol_hat: float = 0.80,
    max_k: int = 24,
) -> Dict:
    _, K_curl, K_div, _, stats, gd = assemble_vnmm_dimensionless_fast(
        coords=coords,
        vectors=vectors,
        basis="P1",
        tol_hat=tol_hat,
        s_div=1.0,
        lx=2.5,
        ly=2.5,
        gauss_pts=gp,
        gauss_weights=gw,
        max_k=max_k,
        return_gauss_data=True,
    )
    _, conds = _compute_stencil_det_cond(coords, vectors, gp, gd["nodes"])
    fb_pct = 100.0 * stats["n_fallback"] / max(stats["n_gauss"], 1)

    K = (K_curl + K_div).tocsr()
    int_idx = np.where(~is_b)[0]
    bnd_idx = np.where(is_b)[0]
    e_bnd = np.sum(field_fn(coords[bnd_idx]) * vectors[bnd_idx], axis=1)
    K_ii = K[int_idx, :][:, int_idx].tocsc()
    e_int = spsolve(K_ii, -(K[int_idx, :][:, bnd_idx] @ e_bnd))

    e_full = np.zeros(len(coords), dtype=float)
    e_full[int_idx] = e_int
    e_full[bnd_idx] = e_bnd
    E_h, curl_h, div_h = evaluate_discrete_field_at_gauss(e_full, gd)
    E_ex = field_fn(gp)
    err_L2 = float(
        np.sqrt(np.sum(gw * np.sum((E_h - E_ex) ** 2, axis=1)))
        / np.sqrt(np.sum(gw * np.sum(E_ex ** 2, axis=1)))
    )
    return {
        "cond_med": float(np.median(conds)),
        "k_avg": float(stats["k_mean"]),
        "fallback_pct": float(fb_pct),
        "err_L2": err_L2,
        "curl_res": float(np.sqrt(np.sum(gw * curl_h ** 2))),
        "div_res": float(np.sqrt(np.sum(gw * div_h ** 2))),
    }


def solve_eccentric_coax_tem(
    coords: np.ndarray,
    vectors: np.ndarray,
    is_b: np.ndarray,
    gp: np.ndarray,
    gw: np.ndarray,
    domain: EccentricCoaxDomain2D,
    tol_hat: float = 0.80,
    max_k: int = 24,
) -> Dict:
    _, K_curl, K_div, M, stats, gd = assemble_vnmm_dimensionless_fast(
        coords=coords,
        vectors=vectors,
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
    _, conds = _compute_stencil_det_cond(coords, vectors, gp, gd["nodes"])
    fb_pct = 100.0 * stats["n_fallback"] / max(stats["n_gauss"], 1)

    K_tot = (K_curl + K_div).tocsr()
    Kr, Mr, int_idx = apply_pec_boundary_conditions(K_tot, M, is_b)
    evals, evecs = eigsh(Kr.tocsc(), k=2, M=Mr.tocsc(), sigma=0.0, which="LM")
    order = np.argsort(np.real(evals))
    lam_tem = float(np.real(evals[order[0]]))
    e_int = np.real(evecs[:, order[0]])

    e_full = np.zeros(len(coords), dtype=float)
    e_full[int_idx] = e_int
    E_h, _, _ = evaluate_discrete_field_at_gauss(e_full, gd)
    E_ex = eval_eccentric_coax_tem_field(gp, domain)

    norm_ex = math.sqrt(float(np.sum(gw * np.sum(E_ex ** 2, axis=1))))
    norm_h = math.sqrt(float(np.sum(gw * np.sum(E_h ** 2, axis=1))))
    inner = float(np.sum(gw * np.sum(E_h * E_ex, axis=1)))
    sgn = 1.0 if inner >= 0.0 else -1.0
    E_h_n = E_h * (sgn * norm_ex / max(norm_h, 1e-30))

    diff2 = np.sum((E_h_n - E_ex) ** 2, axis=1)
    ex2 = np.sum(E_ex ** 2, axis=1)
    err_global = float(math.sqrt(np.sum(gw * diff2)) / math.sqrt(np.sum(gw * ex2)))

    gap_mask = (gp[:, 0] > 0.55) & (np.abs(gp[:, 1]) < 0.40)
    err_gap = float(math.sqrt(np.sum(gw[gap_mask] * diff2[gap_mask])) / math.sqrt(np.sum(gw[gap_mask] * ex2[gap_mask])))

    return {
        "cond_med": float(np.median(conds)),
        "k_avg": float(stats["k_mean"]),
        "fallback_pct": float(fb_pct),
        "lam_tem": lam_tem,
        "err_global": err_global,
        "err_gap": err_gap,
    }


# ---------------------------------------------------------------------------
# Benchmark runners
# ---------------------------------------------------------------------------


def run_starfish_benchmark(seeds: List[int]) -> Dict:
    dom = StarfishDomain2D(r0=1.0, amplitude=0.25, n_lobes=5)
    h = 0.115
    gp, gw = generate_starfish_gauss_points(dom, n_r=28, n_theta=120)
    print(f"[Starfish] area={dom.area:.4f}, quad_pts={len(gp)}, integral_area_err={abs(np.sum(gw)-dom.area):.2e}")

    # Affine harmonic patch test on a sample cloud
    c0, v0, b0 = generate_pds_repulsion_cloud(dom, h=h, n_relax=12, director_mode="random", seed=42)
    v0 = assign_directors(c0, b0, v0, strategy="crossed_4color", domain=dom, seed=42)
    patch = solve_starfish_electrostatic(c0, v0, b0, gp, gw, lambda p: np.column_stack([p[:, 0], -p[:, 1]]))
    print(f"[Starfish] Affine harmonic patch test L2 error = {patch['err_L2']:.3e}")

    spatial_defs = [
        ("Cartesian", lambda sd: generate_cartesian_cloud(dom, h=h, director_mode="random", seed=sd)),
        ("Hexagonal", lambda sd: generate_hexagonal_cloud(dom, h=h, h_interior=h * math.sqrt(2.0 / math.sqrt(3.0)), director_mode="random", seed=sd)),
        ("Slak-Kosec PDS", lambda sd: generate_slak_kosec_pds_cloud(dom, h=h, director_mode="random", seed=sd)),
        ("PDS + Repulsion", lambda sd: generate_pds_repulsion_cloud(dom, h=h, n_relax=12, director_mode="random", seed=sd)),
        ("CVT / Lloyd", lambda sd: generate_cvt_lloyd_cloud(dom, h=h, n_iter=25, eval_grid_n=180, director_mode="random", seed=sd)),
    ]

    spatial_results = []
    pds_rep_clouds = []
    sample_layout = None
    for name, gen_fn in spatial_defs:
        runs = []
        for sd in seeds:
            coords, v_ref, is_b = gen_fn(sd)
            if name == "PDS + Repulsion":
                pds_rep_clouds.append((sd, coords, v_ref, is_b))
            vecs = assign_directors(coords, is_b, v_ref, strategy="crossed_4color", domain=dom, seed=sd)
            gm = compute_geometric_metrics(coords, is_b, dom, h_target=h, eval_grid_n=160)
            res = solve_starfish_electrostatic(coords, vecs, is_b, gp, gw, eval_starfish_holomorphic_field)
            runs.append({"n": len(coords), "rho_X": gm["rho_mesh"], "nn_cv": gm["nn_cv"], "bclr_h": gm["min_int_to_bnd_over_h"], **res})
            if name == "PDS + Repulsion" and sd == seeds[0]:
                sample_layout = (coords.copy(), vecs.copy(), is_b.copy())
        spatial_results.append({
            "generator": name,
            "n": _agg([r["n"] for r in runs]),
            "rho_X": _agg([r["rho_X"] for r in runs]),
            "nn_cv": _agg([r["nn_cv"] for r in runs]),
            "bclr_h": _agg([r["bclr_h"] for r in runs]),
            "cond_med": _agg([r["cond_med"] for r in runs]),
            "k_avg": _agg([r["k_avg"] for r in runs]),
            "fallback_pct": _agg([r["fallback_pct"] for r in runs]),
            "err_L2": _agg([r["err_L2"] for r in runs]),
        })

    dir_strategies = ["random", "binary_2color", "crossed_4color", "crossed4_nematic"]
    director_results = []
    for strat in dir_strategies:
        runs = []
        for sd, coords, v_ref, is_b in pds_rep_clouds:
            vecs = assign_directors(coords, is_b, v_ref, strategy=strat, domain=dom, seed=sd)
            res = solve_starfish_electrostatic(coords, vecs, is_b, gp, gw, eval_starfish_holomorphic_field)
            runs.append(res)
        director_results.append({
            "strategy": strat,
            "cond_med": _agg([r["cond_med"] for r in runs]),
            "k_avg": _agg([r["k_avg"] for r in runs]),
            "fallback_pct": _agg([r["fallback_pct"] for r in runs]),
            "err_L2": _agg([r["err_L2"] for r in runs]),
        })

    return {
        "domain": "starfish",
        "patch_test_L2": patch["err_L2"],
        "spatial": spatial_results,
        "directors": director_results,
        "sample_layout": sample_layout,
        "dom_obj": dom,
    }


def run_coax_benchmark(seeds: List[int]) -> Dict:
    dom = EccentricCoaxDomain2D(r_outer=1.0, r_inner=0.35, offset=0.40)
    gp, gw = generate_eccentric_coax_gauss_points(dom, n_r=24, n_theta=120)
    bc_c, bc_t = dom.boundary_nodes(h=0.05)
    bc_res = float(np.max(np.abs(np.sum(eval_eccentric_coax_tem_field(bc_c, dom) * bc_t, axis=1))))
    print(f"[EccentricCoax] area={dom.area:.4f}, quad_pts={len(gp)}, integral_area_err={abs(np.sum(gw)-dom.area):.2e}, max|E.t|={bc_res:.3e}")

    h_unif = 0.092
    h_min, h_max = 0.048, 0.118
    h_func = make_corner_spacing_func((0.875, 0.0), h_min=h_min, h_max=h_max, r_grad=0.90, power=1.2)

    spatial_defs = [
        ("Uniform Cartesian", None, h_unif, lambda sd: generate_cartesian_cloud(dom, h=h_unif, director_mode="random", seed=sd)),
        ("Uniform PDS+Rep", None, h_unif, lambda sd: generate_pds_repulsion_cloud(dom, h=h_unif, n_relax=12, director_mode="random", seed=sd)),
        ("Graded PDS", h_func, h_max, lambda sd: generate_slak_kosec_pds_cloud(dom, h=h_max, h_func=h_func, director_mode="random", seed=sd)),
        ("Graded PDS+Rep", h_func, h_max, lambda sd: generate_pds_repulsion_cloud(dom, h=h_max, h_func=h_func, n_relax=12, director_mode="random", seed=sd)),
        ("Graded CVT/Lloyd", h_func, h_max, lambda sd: generate_cvt_lloyd_cloud(dom, h=h_max, h_func=h_func, n_iter=25, eval_grid_n=180, director_mode="random", seed=sd)),
    ]

    spatial_results = []
    graded_pds_rep_clouds = []
    sample_layout = None
    for name, hf, href, gen_fn in spatial_defs:
        runs = []
        for sd in seeds:
            coords, v_ref, is_b = gen_fn(sd)
            if name == "Graded PDS+Rep":
                graded_pds_rep_clouds.append((sd, coords, v_ref, is_b))
            vecs = assign_directors(coords, is_b, v_ref, strategy="crossed_4color", domain=dom, seed=sd)
            gm = compute_geometric_metrics(coords, is_b, dom, h_target=href, h_func=hf, eval_grid_n=160)
            res = solve_eccentric_coax_tem(coords, vecs, is_b, gp, gw, dom)
            n_gap = int(np.sum((coords[:, 0] > 0.55) & (np.abs(coords[:, 1]) < 0.40)))
            runs.append({"n": len(coords), "n_gap": n_gap, "rho_X": gm["rho_local"] if hf else gm["rho_mesh"], "bclr": gm["min_int_to_bnd_over_h"], **res})
            if name == "Graded PDS+Rep" and sd == seeds[0]:
                sample_layout = (coords.copy(), vecs.copy(), is_b.copy())
        spatial_results.append({
            "generator": name,
            "n": _agg([r["n"] for r in runs]),
            "n_gap": _agg([r["n_gap"] for r in runs]),
            "rho": _agg([r["rho_X"] for r in runs]),
            "bclr": _agg([r["bclr"] for r in runs]),
            "cond_med": _agg([r["cond_med"] for r in runs]),
            "k_avg": _agg([r["k_avg"] for r in runs]),
            "fallback_pct": _agg([r["fallback_pct"] for r in runs]),
            "lam_tem": _agg([r["lam_tem"] for r in runs]),
            "err_global": _agg([r["err_global"] for r in runs]),
            "err_gap": _agg([r["err_gap"] for r in runs]),
        })

    dir_strategies = ["random", "binary_2color", "crossed_4color", "crossed4_nematic"]
    director_results = []
    for strat in dir_strategies:
        runs = []
        for sd, coords, v_ref, is_b in graded_pds_rep_clouds:
            vecs = assign_directors(coords, is_b, v_ref, strategy=strat, domain=dom, seed=sd)
            res = solve_eccentric_coax_tem(coords, vecs, is_b, gp, gw, dom)
            runs.append(res)
        director_results.append({
            "strategy": strat,
            "cond_med": _agg([r["cond_med"] for r in runs]),
            "k_avg": _agg([r["k_avg"] for r in runs]),
            "fallback_pct": _agg([r["fallback_pct"] for r in runs]),
            "lam_tem": _agg([r["lam_tem"] for r in runs]),
            "err_global": _agg([r["err_global"] for r in runs]),
            "err_gap": _agg([r["err_gap"] for r in runs]),
        })

    return {
        "domain": "eccentric_coax",
        "bc_max_res": bc_res,
        "spatial": spatial_results,
        "directors": director_results,
        "sample_layout": sample_layout,
        "dom_obj": dom,
    }


def _print_tables(sf: Dict, cx: Dict):
    print("\n" + "=" * 105)
    print(f"STARFISH (r = 1 + 0.25 cos(5 theta), s_div = 1.0, affine patch = {sf['patch_test_L2']:.2e})")
    print("=" * 105)
    print(f"{'Generator (crossed_4color)':28s} {'N':>6s} {'rho_X':>7s} {'NN-CV':>7s} {'bClr/h':>7s} {'cond':>6s} {'K_avg':>6s} {'fb%':>5s} {'L2_err (m±sd)':>17s}")
    print("-" * 105)
    for r in sf["spatial"]:
        print(f"{r['generator']:28s} {r['n']['mean']:6.1f} {r['rho_X']['mean']:7.2f} {r['nn_cv']['mean']:7.3f} {r['bclr_h']['mean']:7.2f} {r['cond_med']['mean']:6.2f} {r['k_avg']['mean']:6.2f} {r['fallback_pct']['mean']:5.2f} {r['err_L2']['mean']:7.4e}±{r['err_L2']['std']:.1e}")
    print("-" * 105)
    print(f"{'Director (PDS+Rep)':28s} {'cond':>6s} {'K_avg':>6s} {'fb%':>5s} {'L2_err (m±sd)':>17s}")
    for r in sf["directors"]:
        print(f"{r['strategy']:28s} {r['cond_med']['mean']:6.2f} {r['k_avg']['mean']:6.2f} {r['fallback_pct']['mean']:5.2f} {r['err_L2']['mean']:7.4e}±{r['err_L2']['std']:.1e}")

    print("\n" + "=" * 115)
    print(f"ECCENTRIC COAX TEM (R_out=1.0, R_in=0.35, d=0.40, max|E.t|={cx['bc_max_res']:.2e})")
    print("=" * 115)
    print(f"{'Generator (crossed_4color)':28s} {'N':>6s} {'N_gap':>6s} {'rho':>6s} {'cond':>6s} {'K_avg':>6s} {'fb%':>5s} {'lam_TEM':>10s} {'L2_glob':>10s} {'L2_gap':>10s}")
    print("-" * 115)
    for r in cx["spatial"]:
        print(f"{r['generator']:28s} {r['n']['mean']:6.1f} {r['n_gap']['mean']:6.1f} {r['rho']['mean']:6.2f} {r['cond_med']['mean']:6.2f} {r['k_avg']['mean']:6.2f} {r['fallback_pct']['mean']:5.2f} {r['lam_tem']['mean']:10.2e} {r['err_global']['mean']:10.4e} {r['err_gap']['mean']:10.4e}")
    print("-" * 115)
    print(f"{'Director (Graded PDS+Rep)':28s} {'cond':>6s} {'K_avg':>6s} {'fb%':>5s} {'lam_TEM':>10s} {'L2_glob':>10s} {'L2_gap':>10s}")
    for r in cx["directors"]:
        print(f"{r['strategy']:28s} {r['cond_med']['mean']:6.2f} {r['k_avg']['mean']:6.2f} {r['fallback_pct']['mean']:5.2f} {r['lam_tem']['mean']:10.2e} {r['err_global']['mean']:10.4e} {r['err_gap']['mean']:10.4e}")


def plot_results(sf: Dict, cx: Dict, out_path: str):
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0), dpi=160)

    # --- Row 1: Starfish ---
    ax = axes[0, 0]
    coords, vecs, is_b = sf["sample_layout"]
    dom_sf = sf["dom_obj"]
    th = np.linspace(0, 2 * math.pi, 400)
    rb = dom_sf.boundary_radius(th)
    ax.plot(rb * np.cos(th), rb * np.sin(th), "k-", lw=1.2)
    ax.scatter(coords[~is_b, 0], coords[~is_b, 1], s=14, c="#1f77b4")
    ax.scatter(coords[is_b, 0], coords[is_b, 1], s=16, c="#d62728")
    ax.set_aspect("equal")
    ax.set_title("(a)", fontweight="bold")
    ax.grid(alpha=0.2)

    ax = axes[0, 1]
    labels = [r["generator"].replace(" ", "\n") for r in sf["spatial"]]
    ys = [r["err_L2"]["mean"] for r in sf["spatial"]]
    es = [r["err_L2"]["std"] for r in sf["spatial"]]
    ax.bar(range(len(labels)), ys, yerr=es, capsize=3, color=["#7f8c8d", "#95a5a6", "#1f77b4", "#d62728", "#2ca02c"])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(r"Relative $L^2$ error")
    ax.set_title("(b)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[0, 2]
    d_lbls = [r["strategy"] for r in sf["directors"]]
    ys = [r["err_L2"]["mean"] for r in sf["directors"]]
    es = [r["err_L2"]["std"] for r in sf["directors"]]
    ax.bar(range(len(d_lbls)), ys, yerr=es, capsize=3, color=["#7f8c8d", "#ff7f0e", "#1f77b4", "#9467bd"])
    ax.set_xticks(range(len(d_lbls)))
    ax.set_xticklabels(d_lbls, fontsize=8, rotation=12)
    ax.set_ylabel(r"Relative $L^2$ error")
    ax.set_title("(c)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # --- Row 2: Eccentric Coax ---
    ax = axes[1, 0]
    coords, vecs, is_b = cx["sample_layout"]
    dom_cx = cx["dom_obj"]
    ax.plot(dom_cx.r_outer * np.cos(th), dom_cx.r_outer * np.sin(th), "k-", lw=1.2)
    ax.plot(dom_cx.offset + dom_cx.r_inner * np.cos(th), dom_cx.r_inner * np.sin(th), "k-", lw=1.2)
    ax.scatter(coords[~is_b, 0], coords[~is_b, 1], s=12, c="#1f77b4")
    ax.scatter(coords[is_b, 0], coords[is_b, 1], s=14, c="#d62728")
    ax.set_aspect("equal")
    ax.set_title("(d)", fontweight="bold")
    ax.grid(alpha=0.2)

    ax = axes[1, 1]
    labels = [r["generator"].replace(" ", "\n") for r in cx["spatial"]]
    x = np.arange(len(labels))
    w = 0.36
    y_g = [r["err_global"]["mean"] for r in cx["spatial"]]
    e_g = [r["err_global"]["std"] for r in cx["spatial"]]
    y_gap = [r["err_gap"]["mean"] for r in cx["spatial"]]
    e_gap = [r["err_gap"]["std"] for r in cx["spatial"]]
    ax.bar(x - w / 2, y_g, width=w, yerr=e_g, capsize=2.5, color="#1f77b4", label="Global $L^2$")
    ax.bar(x + w / 2, y_gap, width=w, yerr=e_gap, capsize=2.5, color="#d62728", label="Narrow Gap $L^2$")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel(r"Relative $L^2$ error")
    ax.set_title("(e)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 2]
    d_lbls = [r["strategy"] for r in cx["directors"]]
    x = np.arange(len(d_lbls))
    y_g = [r["err_global"]["mean"] for r in cx["directors"]]
    e_g = [r["err_global"]["std"] for r in cx["directors"]]
    y_gap = [r["err_gap"]["mean"] for r in cx["directors"]]
    e_gap = [r["err_gap"]["std"] for r in cx["directors"]]
    ax.bar(x - w / 2, y_g, width=w, yerr=e_g, capsize=2.5, color="#1f77b4", label="Global $L^2$")
    ax.bar(x + w / 2, y_gap, width=w, yerr=e_gap, capsize=2.5, color="#d62728", label="Narrow Gap $L^2$")
    ax.set_xticks(x)
    ax.set_xticklabels(d_lbls, fontsize=8, rotation=12)
    ax.set_ylabel(r"Relative $L^2$ error")
    ax.set_title("(f)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _select_quiver_points(pts: np.ndarray, min_dist: float) -> np.ndarray:
    """Greedy physical-space thinning so quiver arrows remain evenly spaced."""
    chosen: List[int] = []
    min_d2 = min_dist * min_dist
    chosen_xy: List[np.ndarray] = []
    # Deterministic scan from outer/high-index points or uniform stride first
    for idx in range(len(pts)):
        p = pts[idx]
        ok = True
        for q in chosen_xy:
            dx = p[0] - q[0]
            dy = p[1] - q[1]
            if dx * dx + dy * dy < min_d2:
                ok = False
                break
        if ok:
            chosen.append(idx)
            chosen_xy.append(p)
    return np.asarray(chosen, dtype=int)


def _render_1x3_field_figure(
    coords: np.ndarray,
    vecs: np.ndarray,
    is_b: np.ndarray,
    bnd_curves: List[Tuple[np.ndarray, np.ndarray]],
    X_w: np.ndarray,
    Y_w: np.ndarray,
    mag_ex_w: np.ndarray,
    mag_h_w: np.ndarray,
    gp_q: np.ndarray,
    E_ex_q: np.ndarray,
    E_h_q: np.ndarray,
    quiver_min_dist: float,
    quiver_scale: float,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    mag_label: str,
    out_path: str,
) -> None:
    import colorsys
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap, Normalize
    from scipy.spatial import cKDTree

    n_colors = 256
    hsv_rgb = [colorsys.hsv_to_rgb(i / n_colors, 0.88, 0.76) for i in range(n_colors)]
    cmap_dir = ListedColormap(hsv_rgb, name="nematic_cyclic_dark")
    norm_dir = Normalize(vmin=0.0, vmax=1.0)

    vmin = 0.0
    vmax = float(np.percentile(mag_ex_w, 99.5))

    tree = cKDTree(coords)
    d_nn = tree.query(coords, k=2)[0][:, 1]
    half_len = 0.34 * d_nn

    q_idx = _select_quiver_points(gp_q, quiver_min_dist)
    qp = gp_q[q_idx]
    ue_ex = E_ex_q[q_idx] / np.maximum(np.linalg.norm(E_ex_q[q_idx], axis=1, keepdims=True), 1e-12)
    ue_h = E_h_q[q_idx] / np.maximum(np.linalg.norm(E_h_q[q_idx], axis=1, keepdims=True), 1e-12)

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.7))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.19, wspace=0.06)

    # Panel (a): node cloud + bidirectional vector directors
    ax = axes[0]
    for bx, by in bnd_curves:
        ax.plot(bx, by, color="#333333", lw=0.95, zorder=1)
    # Faint fill for starfish (single curve) or outer/inner ring (two curves)
    if len(bnd_curves) == 1:
        ax.fill(bnd_curves[0][0], bnd_curves[0][1], facecolor="#FAFAFC", zorder=0)
    else:
        ax.fill(bnd_curves[0][0], bnd_curves[0][1], facecolor="#FAFAFC", zorder=0)
        ax.fill(bnd_curves[1][0], bnd_curves[1][1], facecolor="#FFFFFF", zorder=0)

    int_mask = ~is_b
    bnd_mask = is_b
    p_int, v_int, hl_int = coords[int_mask], vecs[int_mask], half_len[int_mask, None]
    ang = np.mod(np.arctan2(v_int[:, 1], v_int[:, 0]), np.pi) / np.pi
    segs_int = np.stack([p_int - hl_int * v_int, p_int + hl_int * v_int], axis=1)
    ax.add_collection(LineCollection(segs_int, colors=cmap_dir(norm_dir(ang)), linewidths=1.6, capstyle="round", zorder=2))
    ax.scatter(p_int[:, 0], p_int[:, 1], s=3.5, c="#222222", linewidths=0, zorder=3)

    p_bnd, v_bnd, hl_bnd = coords[bnd_mask], vecs[bnd_mask], half_len[bnd_mask, None]
    segs_bnd = np.stack([p_bnd - hl_bnd * v_bnd, p_bnd + hl_bnd * v_bnd], axis=1)
    ax.add_collection(LineCollection(segs_bnd, colors="#111111", linewidths=1.7, capstyle="round", zorder=2))
    ax.scatter(p_bnd[:, 0], p_bnd[:, 1], s=9, marker="s", c="#C62828", linewidths=0, zorder=4)

    ax.set_title("(a)", fontsize=11, fontweight="bold", pad=6)
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")

    # Panels (b) and (c): analytical vs. VNMM |E| + unit direction arrows
    for ax, mag_w, ue, label in (
        (axes[1], mag_ex_w, ue_ex, "(b)"),
        (axes[2], mag_h_w, ue_h, "(c)"),
    ):
        pcm = ax.pcolormesh(X_w, Y_w, mag_w, shading="gouraud", cmap="viridis", vmin=vmin, vmax=vmax, zorder=0)
        for bx, by in bnd_curves:
            ax.plot(bx, by, color="#111111", lw=1.0, zorder=2)
        if len(bnd_curves) == 2:
            ax.fill(bnd_curves[1][0], bnd_curves[1][1], facecolor="#FFFFFF", zorder=1)
        ax.quiver(
            qp[:, 0], qp[:, 1], ue[:, 0], ue[:, 1],
            color="#FFFFFF", alpha=0.90, pivot="mid",
            scale=quiver_scale, width=0.0052, headwidth=3.6, headlength=4.2, headaxislength=3.6,
            edgecolor="#222222", linewidth=0.35, zorder=3,
        )
        ax.set_title(label, fontsize=11, fontweight="bold", pad=6)
        ax.set_aspect("equal")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.axis("off")

    # Colorbar under panel (a)
    cax_dir = fig.add_axes([0.04, 0.105, 0.26, 0.036])
    sm_dir = ScalarMappable(norm=norm_dir, cmap=cmap_dir)
    sm_dir.set_array([])
    cb_dir = fig.colorbar(sm_dir, cax=cax_dir, orientation="horizontal")
    cb_dir.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cb_dir.set_ticklabels(["0°", "45°", "90°", "135°", "180°"])
    cb_dir.ax.tick_params(labelsize=8.8)
    cb_dir.set_label(r"Director angle $\theta_i$ (mod $180^\circ$)", fontsize=9.8, labelpad=4)

    # Shared magnitude colorbar under panels (b) and (c)
    cax_mag = fig.add_axes([0.42, 0.105, 0.48, 0.036])
    cb_mag = fig.colorbar(pcm, cax=cax_mag, orientation="horizontal")
    cb_mag.ax.tick_params(labelsize=8.8)
    cb_mag.set_label(mag_label, fontsize=9.8, labelpad=4)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _render_2x2_coax_field_figure(
    coords: np.ndarray,
    vecs: np.ndarray,
    is_b: np.ndarray,
    bnd_curves: List[Tuple[np.ndarray, np.ndarray]],
    X_ex_w: np.ndarray,
    Y_ex_w: np.ndarray,
    mag_ex_w: np.ndarray,
    X_l1_w: np.ndarray,
    Y_l1_w: np.ndarray,
    mag_l1_w: np.ndarray,
    X_l3_w: np.ndarray,
    Y_l3_w: np.ndarray,
    mag_l3_w: np.ndarray,
    gp_q_ex: np.ndarray,
    E_ex_q: np.ndarray,
    gp_q_l1: np.ndarray,
    E_l1_q: np.ndarray,
    gp_q_l3: np.ndarray,
    E_l3_q: np.ndarray,
    quiver_min_dist: float,
    quiver_scale: float,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    mag_label: str,
    out_path: str,
) -> None:
    import colorsys
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap, Normalize
    from scipy.spatial import cKDTree

    n_colors = 256
    hsv_rgb = [colorsys.hsv_to_rgb(i / n_colors, 0.88, 0.76) for i in range(n_colors)]
    cmap_dir = ListedColormap(hsv_rgb, name="nematic_cyclic_dark")
    norm_dir = Normalize(vmin=0.0, vmax=1.0)

    vmin = 0.0
    vmax = float(np.percentile(mag_ex_w, 99.5))

    tree = cKDTree(coords)
    d_nn = tree.query(coords, k=2)[0][:, 1]
    half_len = 0.34 * d_nn

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.9))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.95, bottom=0.12, wspace=0.08, hspace=0.14)

    # Panel (a): Level-1 graded cloud + bidirectional vector directors
    ax = axes[0, 0]
    for bx, by in bnd_curves:
        ax.plot(bx, by, color="#333333", lw=0.95, zorder=1)
    ax.fill(bnd_curves[0][0], bnd_curves[0][1], facecolor="#FAFAFC", zorder=0)
    ax.fill(bnd_curves[1][0], bnd_curves[1][1], facecolor="#FFFFFF", zorder=0)

    int_mask = ~is_b
    bnd_mask = is_b
    p_int, v_int, hl_int = coords[int_mask], vecs[int_mask], half_len[int_mask, None]
    ang = np.mod(np.arctan2(v_int[:, 1], v_int[:, 0]), np.pi) / np.pi
    segs_int = np.stack([p_int - hl_int * v_int, p_int + hl_int * v_int], axis=1)
    ax.add_collection(LineCollection(segs_int, colors=cmap_dir(norm_dir(ang)), linewidths=1.6, capstyle="round", zorder=2))
    ax.scatter(p_int[:, 0], p_int[:, 1], s=3.5, c="#222222", linewidths=0, zorder=3)

    p_bnd, v_bnd, hl_bnd = coords[bnd_mask], vecs[bnd_mask], half_len[bnd_mask, None]
    segs_bnd = np.stack([p_bnd - hl_bnd * v_bnd, p_bnd + hl_bnd * v_bnd], axis=1)
    ax.add_collection(LineCollection(segs_bnd, colors="#111111", linewidths=1.7, capstyle="round", zorder=2))
    ax.scatter(p_bnd[:, 0], p_bnd[:, 1], s=9, marker="s", c="#C62828", linewidths=0, zorder=4)

    ax.set_title("(a) Level-1 graded cloud + crossed_4color", fontsize=10.5, fontweight="bold", pad=6)
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")

    field_panels = [
        (axes[0, 1], X_ex_w, Y_ex_w, mag_ex_w, gp_q_ex, E_ex_q, "(b) Analytical TEM field"),
        (axes[1, 0], X_l1_w, Y_l1_w, mag_l1_w, gp_q_l1, E_l1_q, "(c) VNMM Level 1 (crossed_4color)"),
        (axes[1, 1], X_l3_w, Y_l3_w, mag_l3_w, gp_q_l3, E_l3_q, "(d) VNMM Level 3 (nematic_relax)"),
    ]
    pcm = None
    for ax_f, Xw, Yw, mag_w, gpq, Eq, title in field_panels:
        q_idx = _select_quiver_points(gpq, quiver_min_dist)
        qp = gpq[q_idx]
        ue = Eq[q_idx] / np.maximum(np.linalg.norm(Eq[q_idx], axis=1, keepdims=True), 1e-12)
        pcm = ax_f.pcolormesh(Xw, Yw, mag_w, shading="gouraud", cmap="viridis", vmin=vmin, vmax=vmax, zorder=0)
        for bx, by in bnd_curves:
            ax_f.plot(bx, by, color="#111111", lw=1.0, zorder=2)
        ax_f.fill(bnd_curves[1][0], bnd_curves[1][1], facecolor="#FFFFFF", zorder=1)
        ax_f.quiver(
            qp[:, 0], qp[:, 1], ue[:, 0], ue[:, 1],
            color="#FFFFFF", alpha=0.90, pivot="mid",
            scale=quiver_scale, width=0.0052, headwidth=3.6, headlength=4.2, headaxislength=3.6,
            edgecolor="#222222", linewidth=0.35, zorder=3,
        )
        ax_f.set_title(title, fontsize=10.5, fontweight="bold", pad=6)
        ax_f.set_aspect("equal")
        ax_f.set_xlim(*xlim)
        ax_f.set_ylim(*ylim)
        ax_f.axis("off")

    # Two side-by-side colorbars at the bottom
    cax_dir = fig.add_axes([0.07, 0.055, 0.36, 0.022])
    sm_dir = ScalarMappable(norm=norm_dir, cmap=cmap_dir)
    sm_dir.set_array([])
    cb_dir = fig.colorbar(sm_dir, cax=cax_dir, orientation="horizontal")
    cb_dir.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cb_dir.set_ticklabels(["0°", "45°", "90°", "135°", "180°"])
    cb_dir.ax.tick_params(labelsize=8.8)
    cb_dir.set_label(r"Director angle $\theta_i$ (mod $180^\circ$)", fontsize=9.8, labelpad=4)

    cax_mag = fig.add_axes([0.55, 0.055, 0.38, 0.022])
    cb_mag = fig.colorbar(pcm, cax=cax_mag, orientation="horizontal")
    cb_mag.ax.tick_params(labelsize=8.8)
    cb_mag.set_label(mag_label, fontsize=9.8, labelpad=4)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_complex_domain_fields(
    out_starfish: str,
    out_coax: str,
    seed: int = 42,
    tol_hat: float = 0.80,
    max_k: int = 24,
) -> Dict:
    th = np.linspace(0.0, 2.0 * math.pi, 401)

    # --- 1. Starfish (holomorphic electrostatics) ---
    dom_sf = StarfishDomain2D(r0=1.0, amplitude=0.25, n_lobes=5)
    h_sf = 0.115
    n_r_sf, n_th_sf = 28, 120
    gp_sf, gw_sf = generate_starfish_gauss_points(dom_sf, n_r=n_r_sf, n_theta=n_th_sf)
    c_sf, v_sf, b_sf = generate_pds_repulsion_cloud(dom_sf, h=h_sf, n_relax=12, director_mode="random", seed=seed)
    v_sf = assign_directors(c_sf, b_sf, v_sf, strategy="crossed_4color", domain=dom_sf, seed=seed)

    _, Kc_sf, Kd_sf, _, _, gd_sf = assemble_vnmm_dimensionless_fast(
        coords=c_sf, vectors=v_sf, basis="P1", tol_hat=tol_hat, s_div=1.0,
        lx=2.5, ly=2.5, gauss_pts=gp_sf, gauss_weights=gw_sf, max_k=max_k, return_gauss_data=True,
    )
    K_sf = (Kc_sf + Kd_sf).tocsr()
    ii_sf = np.where(~b_sf)[0]
    bi_sf = np.where(b_sf)[0]
    e_bnd_sf = np.sum(eval_starfish_holomorphic_field(c_sf[bi_sf]) * v_sf[bi_sf], axis=1)
    e_int_sf = spsolve(K_sf[ii_sf, :][:, ii_sf].tocsc(), -(K_sf[ii_sf, :][:, bi_sf] @ e_bnd_sf))
    e_full_sf = np.zeros(len(c_sf), dtype=float)
    e_full_sf[ii_sf] = e_int_sf
    e_full_sf[bi_sf] = e_bnd_sf
    E_h_sf, _, _ = evaluate_discrete_field_at_gauss(e_full_sf, gd_sf)
    E_ex_sf = eval_starfish_holomorphic_field(gp_sf)
    err_sf = float(
        np.sqrt(np.sum(gw_sf * np.sum((E_h_sf - E_ex_sf) ** 2, axis=1)))
        / np.sqrt(np.sum(gw_sf * np.sum(E_ex_sf ** 2, axis=1)))
    )

    def _wrap(arr_2d: np.ndarray) -> np.ndarray:
        return np.hstack([arr_2d, arr_2d[:, :1]])

    X_sf = _wrap(gp_sf[:, 0].reshape(n_r_sf, n_th_sf))
    Y_sf = _wrap(gp_sf[:, 1].reshape(n_r_sf, n_th_sf))
    mag_ex_sf = _wrap(np.linalg.norm(E_ex_sf, axis=1).reshape(n_r_sf, n_th_sf))
    mag_h_sf = _wrap(np.linalg.norm(E_h_sf, axis=1).reshape(n_r_sf, n_th_sf))
    rb_sf = dom_sf.boundary_radius(th)
    qmask_sf = dom_sf.signed_distance(gp_sf) < -0.085
    _render_1x3_field_figure(
        c_sf, v_sf, b_sf,
        [(rb_sf * np.cos(th), rb_sf * np.sin(th))],
        X_sf, Y_sf, mag_ex_sf, mag_h_sf, gp_sf[qmask_sf], E_ex_sf[qmask_sf], E_h_sf[qmask_sf],
        quiver_min_dist=0.22, quiver_scale=15.0,
        xlim=(-1.20, 1.32), ylim=(-1.28, 1.28),
        mag_label=r"$|\vec{E}|$",
        out_path=out_starfish,
    )

    # --- 2. Eccentric Coaxial Cable (bipolar TEM eigenmode: Level 1 + Level 3) ---
    dom_cx = EccentricCoaxDomain2D(r_outer=1.0, r_inner=0.35, offset=0.40)

    def _solve_coax_level(h_min_l, h_max_l, n_r_l, n_th_l, strat_l):
        hf = make_corner_spacing_func((0.875, 0.0), h_min=h_min_l, h_max=h_max_l, r_grad=0.90, power=1.2)
        gp_l, gw_l = generate_eccentric_coax_gauss_points(dom_cx, n_r=n_r_l, n_theta=n_th_l)
        c_l, v_l, b_l = generate_pds_repulsion_cloud(dom_cx, h=h_max_l, h_func=hf, n_relax=12, director_mode="random", seed=seed)
        v_l = assign_directors(c_l, b_l, v_l, strategy=strat_l, domain=dom_cx, seed=seed)
        _, Kc_l, Kd_l, M_l, _, gd_l = assemble_vnmm_dimensionless_fast(
            coords=c_l, vectors=v_l, basis="P1", tol_hat=tol_hat, s_div=1.0,
            lx=2.0, ly=2.0, gauss_pts=gp_l, gauss_weights=gw_l, max_k=max_k, return_gauss_data=True,
        )
        Kr_l, Mr_l, ii_l = apply_pec_boundary_conditions((Kc_l + Kd_l).tocsr(), M_l, b_l)
        ev_l, ec_l = eigsh(Kr_l.tocsc(), k=2, M=Mr_l.tocsc(), sigma=0.0, which="LM")
        ord_l = np.argsort(np.real(ev_l))
        e_full_l = np.zeros(len(c_l), dtype=float)
        e_full_l[ii_l] = np.real(ec_l[:, ord_l[0]])
        E_raw_l, _, _ = evaluate_discrete_field_at_gauss(e_full_l, gd_l)
        E_ex_l = eval_eccentric_coax_tem_field(gp_l, dom_cx)
        n_ex = math.sqrt(float(np.sum(gw_l * np.sum(E_ex_l ** 2, axis=1))))
        n_h = math.sqrt(float(np.sum(gw_l * np.sum(E_raw_l ** 2, axis=1))))
        inn = float(np.sum(gw_l * np.sum(E_raw_l * E_ex_l, axis=1)))
        sgn = 1.0 if inn >= 0.0 else -1.0
        E_h_l = E_raw_l * (sgn * n_ex / max(n_h, 1e-30))
        d2 = np.sum((E_h_l - E_ex_l) ** 2, axis=1)
        e2 = np.sum(E_ex_l ** 2, axis=1)
        err_g = float(math.sqrt(np.sum(gw_l * d2)) / math.sqrt(np.sum(gw_l * e2)))
        gm = (gp_l[:, 0] > 0.55) & (np.abs(gp_l[:, 1]) < 0.40)
        err_gp = float(math.sqrt(np.sum(gw_l[gm] * d2[gm])) / math.sqrt(np.sum(gw_l[gm] * e2[gm])))
        Xw = _wrap(gp_l[:, 0].reshape(n_r_l, n_th_l))
        Yw = _wrap(gp_l[:, 1].reshape(n_r_l, n_th_l))
        mag_ex_w = _wrap(np.linalg.norm(E_ex_l, axis=1).reshape(n_r_l, n_th_l))
        mag_h_w = _wrap(np.linalg.norm(E_h_l, axis=1).reshape(n_r_l, n_th_l))
        qmask = dom_cx.signed_distance(gp_l) < -0.075
        return {
            "coords": c_l, "vecs": v_l, "is_b": b_l, "N": len(c_l),
            "err_global": err_g, "err_gap": err_gp,
            "Xw": Xw, "Yw": Yw, "mag_ex_w": mag_ex_w, "mag_h_w": mag_h_w,
            "gp_q": gp_l[qmask], "E_ex_q": E_ex_l[qmask], "E_h_q": E_h_l[qmask],
        }

    cx_l1 = _solve_coax_level(0.048, 0.118, 24, 120, "crossed_4color")
    cx_l3 = _solve_coax_level(0.022, 0.058, 40, 200, "nematic_relax")
    _render_2x2_coax_field_figure(
        cx_l1["coords"], cx_l1["vecs"], cx_l1["is_b"],
        [
            (dom_cx.r_outer * np.cos(th), dom_cx.r_outer * np.sin(th)),
            (dom_cx.offset + dom_cx.r_inner * np.cos(th), dom_cx.r_inner * np.sin(th)),
        ],
        cx_l3["Xw"], cx_l3["Yw"], cx_l3["mag_ex_w"],
        cx_l1["Xw"], cx_l1["Yw"], cx_l1["mag_h_w"],
        cx_l3["Xw"], cx_l3["Yw"], cx_l3["mag_h_w"],
        cx_l3["gp_q"], cx_l3["E_ex_q"],
        cx_l1["gp_q"], cx_l1["E_h_q"],
        cx_l3["gp_q"], cx_l3["E_h_q"],
        quiver_min_dist=0.19, quiver_scale=15.0,
        xlim=(-1.08, 1.08), ylim=(-1.08, 1.08),
        mag_label=r"$|\vec{E}_{\mathrm{TEM}}|$",
        out_path=out_coax,
    )

    return {
        "starfish": {"N": len(c_sf), "err_L2": err_sf},
        "eccentric_coax": {
            "N_l1": cx_l1["N"], "err_global_l1": cx_l1["err_global"], "err_gap_l1": cx_l1["err_gap"],
            "N_l3": cx_l3["N"], "err_global_l3": cx_l3["err_global"], "err_gap_l3": cx_l3["err_gap"],
        },
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    seeds = [42, 43, 44, 45, 46]
    t0 = time.perf_counter()
    sf = run_starfish_benchmark(seeds)
    cx = run_coax_benchmark(seeds)
    elapsed = time.perf_counter() - t0
    _print_tables(sf, cx)
    print(f"\nTotal runtime: {elapsed:.1f} s")

    json_path = os.path.join(RESULTS_DIR, "benchmark_complex_domains_2d.json")
    fig_path = os.path.join(RESULTS_DIR, "fig_complex_domains_comparison.png")
    payload = {
        "seeds": seeds,
        "elapsed_s": elapsed,
        "starfish": {k: v for k, v in sf.items() if k not in ("sample_layout", "dom_obj")},
        "eccentric_coax": {k: v for k, v in cx.items() if k not in ("sample_layout", "dom_obj")},
    }
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    sf_fig = os.path.join(RESULTS_DIR, "fig_starfish_fields.png")
    cx_fig = os.path.join(RESULTS_DIR, "fig_eccentric_coax_fields.png")
    info = plot_complex_domain_fields(sf_fig, cx_fig, seed=seeds[0])
    print(f"Saved JSON:   {json_path}")
    print(f"Saved Starfish figure: {sf_fig} ({info['starfish']})")
    print(f"Saved Coax figure:     {cx_fig} ({info['eccentric_coax']})")


if __name__ == "__main__":
    main()
