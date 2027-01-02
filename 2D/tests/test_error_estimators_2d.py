#!/usr/bin/env python3
"""Unit tests for 2D VNMM (P1) a posteriori local error estimators."""

import math
import os
import sys
import unittest

import numpy as np
from scipy.sparse.linalg import eigsh, spsolve

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
DIR_2D = os.path.dirname(TEST_DIR)
ROOT_DIR = os.path.dirname(DIR_2D)
SCRIPTS_DIR = os.path.join(DIR_2D, "scripts")
for p in [DIR_2D, ROOT_DIR, SCRIPTS_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.director_generators_2d import assign_directors
from src.eigen_solver_cavity_2d import apply_pec_boundary_conditions
from src.error_estimators_2d import (
    compute_estimator_metrics,
    doerfler_marking,
    estimate_hybrid_error,
    estimate_p2_hierarchy_error,
    estimate_residual_jump_error,
    estimate_zz_recovery_error,
    project_gauss_indicator_to_nodes,
    reconstruct_p1_stencil_fields,
)
from src.node_cloud_generators_2d import (
    EccentricCoaxDomain2D,
    LShapeDomain2D,
    RectDomain2D,
    generate_pds_repulsion_cloud,
)
from scripts.benchmark_complex_domains_2d import (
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


def _solve_lshape(coords, vectors, is_b, gp, gw, field_fn):
    _, K_curl, K_div, _, _, gd = assemble_vnmm_dimensionless_fast(
        coords=coords,
        vectors=vectors,
        basis="P1",
        tol_hat=0.80,
        s_div=1.0,
        lx=2.0,
        ly=2.0,
        gauss_pts=gp,
        gauss_weights=gw,
        max_k=24,
        return_gauss_data=True,
    )
    K = (K_curl + K_div).tocsr()
    int_idx = np.where(~is_b)[0]
    bnd_idx = np.where(is_b)[0]
    e_bnd = np.sum(field_fn(coords[bnd_idx]) * vectors[bnd_idx], axis=1)
    e_int = spsolve(K[int_idx, :][:, int_idx].tocsc(), -(K[int_idx, :][:, bnd_idx] @ e_bnd))
    e_full = np.zeros(len(coords), dtype=float)
    e_full[int_idx] = e_int
    e_full[bnd_idx] = e_bnd
    return e_full, gd


def _eval_lshape_grad(pts: np.ndarray, alpha: float = 2.0 / 3.0) -> np.ndarray:
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    x, y = p[:, 0], p[:, 1]
    r = np.maximum(np.hypot(x, y), 1e-14)
    theta = np.mod(np.arctan2(y, x), 2.0 * math.pi)
    theta = np.where(theta < 0.25 * math.pi, theta + 2.0 * math.pi, theta)
    phi = theta - 0.5 * math.pi
    w_dummy = r  # polar branch-safe power over phi in [0, 3*pi/2]
    gp_c = -1j * alpha * (alpha - 1.0) * (w_dummy ** (alpha - 2.0)) * np.exp(1j * (alpha - 2.0) * phi)
    dEx_dx = np.real(gp_c)
    dEy_dx = -np.imag(gp_c)
    return np.column_stack([dEx_dx, dEy_dx, dEy_dx, -dEx_dx])


def _eval_coax_grad(pts: np.ndarray, dom: EccentricCoaxDomain2D) -> np.ndarray:
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    R_out, R_in, d = dom.r_outer, dom.r_inner, dom.offset
    beta = (R_out ** 2 - R_in ** 2 + d ** 2) / (2.0 * d)
    root = math.sqrt(max(beta ** 2 - R_out ** 2, 0.0))
    x_a, x_b = beta - root, beta + root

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


class TestErrorEstimators2D(unittest.TestCase):
    def test_affine_patch_zero_error(self):
        dom = LShapeDomain2D()
        coords, v_ref, is_b = generate_pds_repulsion_cloud(
            dom, h=0.22, n_relax=8, director_mode="random", seed=42
        )
        vecs = assign_directors(coords, is_b, v_ref, strategy="crossed_4color", domain=dom, seed=42)
        gp, gw = generate_lshape_gauss_points(half_size=1.0, n_sub=8, points_per_dir=2)

        field_fn = lambda p: np.column_stack([p[:, 0], -p[:, 1]])
        e_full, gd = _solve_lshape(coords, vecs, is_b, gp, gw, field_fn)

        fd = reconstruct_p1_stencil_fields(coords, vecs, e_full, gd)
        E_ref, curl_ref, div_ref = evaluate_discrete_field_at_gauss(e_full, gd)
        self.assertLess(np.max(np.abs(fd["E_h"] - E_ref)), 1e-11)
        self.assertLess(np.max(np.abs(fd["curl_h"] - curl_ref)), 1e-11)
        self.assertLess(np.max(np.abs(fd["div_h"] - div_ref)), 1e-11)

        zz = estimate_zz_recovery_error(gp, gw, fd, domain=dom, s_div=1.0)
        res = estimate_residual_jump_error(gp, gw, fd, domain=dom, lam=0.0, s_div=1.0)
        p2 = estimate_p2_hierarchy_error(coords, vecs, e_full, gp, gw, fd, domain=dom)

        for name, arr in [
            ("zz_energy", zz["eta_energy"]),
            ("zz_curldiv", zz["eta_curldiv"]),
            ("zz_L2", zz["eta_L2"]),
            ("res_energy", res["eta_energy"]),
            ("res_L2", res["eta_L2"]),
            ("p2_energy", p2["eta_energy"]),
            ("p2_L2", p2["eta_L2"]),
            ("p2_hessian", p2["eta_hessian_energy"]),
        ]:
            self.assertLess(float(np.max(arr)), 1e-10, msg=f"{name} failed affine patch test")

    def test_lshape_corner_localization(self):
        dom = LShapeDomain2D()
        coords, v_ref, is_b = generate_pds_repulsion_cloud(
            dom, h=0.16, n_relax=10, director_mode="random", seed=42
        )
        vecs = assign_directors(coords, is_b, v_ref, strategy="crossed_4color", domain=dom, seed=42)
        gp, gw = generate_lshape_gauss_points(half_size=1.0, n_sub=10, points_per_dir=3)

        field_fn = lambda p: eval_lshape_electrostatic_field(p, alpha=2.0 / 3.0)
        e_full, gd = _solve_lshape(coords, vecs, is_b, gp, gw, field_fn)
        fd = reconstruct_p1_stencil_fields(coords, vecs, e_full, gd)

        grad_ex = _eval_lshape_grad(gp, alpha=2.0 / 3.0)
        true_grad_err = np.sqrt(gw) * np.linalg.norm(fd["grad_E"] - grad_ex, axis=1)

        zz = estimate_zz_recovery_error(gp, gw, fd, domain=dom, s_div=1.0)
        res = estimate_residual_jump_error(gp, gw, fd, domain=dom, lam=0.0, s_div=1.0)
        p2 = estimate_p2_hierarchy_error(coords, vecs, e_full, gp, gw, fd, domain=dom)

        r_g = np.hypot(gp[:, 0], gp[:, 1])
        corner = r_g < 0.35
        sqrt_w = np.sqrt(gw)

        for name, eta in [
            ("ZZ_grad", zz["eta_energy"]),
            ("Residual_Jump", res["eta_energy"]),
            ("P2_grad", p2["eta_energy"]),
            ("P2_hessian", p2["eta_hessian_energy"]),
        ]:
            dens = eta / sqrt_w
            ratio = float(np.mean(dens[corner]) / np.mean(dens[~corner]))
            metrics = compute_estimator_metrics(eta, true_grad_err, gw)
            self.assertGreater(ratio, 2.5, msg=f"{name} corner/bulk ratio too low: {ratio:.2f}")
            self.assertGreater(
                metrics["spearman_rho"], 0.42, msg=f"{name} Spearman rho too low: {metrics['spearman_rho']:.3f}"
            )
            if name == "ZZ_grad":
                self.assertGreater(
                    metrics["pearson_log_r"], 0.40,
                    msg=f"{name} logR too low (possible single-stencil collapse): {metrics['pearson_log_r']:.3f}",
                )

    def test_eccentric_coax_gap_localization(self):
        dom = EccentricCoaxDomain2D(r_outer=1.0, r_inner=0.35, offset=0.40)
        coords, v_ref, is_b = generate_pds_repulsion_cloud(
            dom, h=0.105, n_relax=10, director_mode="random", seed=42
        )
        vecs = assign_directors(coords, is_b, v_ref, strategy="crossed_4color", domain=dom, seed=42)
        gp, gw = generate_eccentric_coax_gauss_points(dom, n_r=18, n_theta=90)

        _, K_curl, K_div, M, _, gd = assemble_vnmm_dimensionless_fast(
            coords=coords,
            vectors=vecs,
            basis="P1",
            tol_hat=0.80,
            s_div=1.0,
            lx=2.0,
            ly=2.0,
            gauss_pts=gp,
            gauss_weights=gw,
            max_k=24,
            return_gauss_data=True,
        )
        Kr, Mr, int_idx = apply_pec_boundary_conditions((K_curl + K_div).tocsr(), M, is_b)
        evals, evecs = eigsh(Kr.tocsc(), k=2, M=Mr.tocsc(), sigma=0.0, which="LM")
        order = np.argsort(np.real(evals))
        lam_tem = float(np.real(evals[order[0]]))
        e_full = np.zeros(len(coords), dtype=float)
        e_full[int_idx] = np.real(evecs[:, order[0]])

        E_h_raw, _, _ = evaluate_discrete_field_at_gauss(e_full, gd)
        E_ex = eval_eccentric_coax_tem_field(gp, dom)
        norm_ex = math.sqrt(float(np.sum(gw * np.sum(E_ex ** 2, axis=1))))
        norm_h = math.sqrt(float(np.sum(gw * np.sum(E_h_raw ** 2, axis=1))))
        sgn = 1.0 if float(np.sum(gw * np.sum(E_h_raw * E_ex, axis=1))) >= 0.0 else -1.0
        e_full *= sgn * norm_ex / max(norm_h, 1e-30)

        fd = reconstruct_p1_stencil_fields(coords, vecs, e_full, gd)
        grad_ex = _eval_coax_grad(gp, dom)
        true_grad_err = np.sqrt(gw) * np.linalg.norm(fd["grad_E"] - grad_ex, axis=1)

        zz = estimate_zz_recovery_error(gp, gw, fd, domain=dom, s_div=1.0)
        res = estimate_residual_jump_error(gp, gw, fd, domain=dom, lam=lam_tem, s_div=1.0)
        p2 = estimate_p2_hierarchy_error(coords, vecs, e_full, gp, gw, fd, domain=dom)

        gap = (gp[:, 0] > 0.55) & (np.abs(gp[:, 1]) < 0.40)
        sqrt_w = np.sqrt(gw)

        for name, eta in [
            ("ZZ_grad", zz["eta_energy"]),
            ("Residual_Jump", res["eta_energy"]),
            ("P2_grad", p2["eta_energy"]),
        ]:
            dens = eta / sqrt_w
            ratio = float(np.mean(dens[gap]) / np.mean(dens[~gap]))
            metrics = compute_estimator_metrics(eta, true_grad_err, gw)
            self.assertGreater(ratio, 1.5, msg=f"{name} gap/bulk ratio too low: {ratio:.2f}")
            self.assertGreater(
                metrics["spearman_rho"], 0.55, msg=f"{name} Spearman rho too low: {metrics['spearman_rho']:.3f}"
            )
            if name == "ZZ_grad":
                self.assertGreater(
                    metrics["pearson_log_r"], 0.40,
                    msg=f"{name} logR too low (possible single-stencil collapse): {metrics['pearson_log_r']:.3f}",
                )

    def test_nonharmonic_rect_te11_localization(self):
        lx, ly = math.pi, math.pi
        dom = RectDomain2D(lx=lx, ly=ly)
        coords, v_ref, is_b = generate_pds_repulsion_cloud(
            dom, h=math.pi / 11.0, n_relax=10, director_mode="random", seed=42
        )
        vecs = assign_directors(coords, is_b, v_ref, strategy="crossed_4color", domain=dom, seed=42)
        gp, gw = generate_rect_gauss_points(lx=lx, ly=ly, ncx=16, ncy=16, points_per_dir=2)

        _, K_curl, K_div, M, _, gd = assemble_vnmm_dimensionless_fast(
            coords=coords,
            vectors=vecs,
            basis="P1",
            tol_hat=0.80,
            s_div=6.0,
            lx=lx,
            ly=ly,
            gauss_pts=gp,
            gauss_weights=gw,
            max_k=24,
            return_gauss_data=True,
        )
        Kr, Mr, int_idx = apply_pec_boundary_conditions((K_curl + 6.0 * K_div).tocsr(), M, is_b)
        evals, evecs = eigsh(Kr.tocsc(), k=4, M=Mr.tocsc(), sigma=1.9, which="LM")
        # Pick the eigenvalue closest to TE11 (lambda = 2.0)
        idx_te11 = int(np.argmin(np.abs(np.real(evals) - 2.0)))
        lam_h = float(np.real(evals[idx_te11]))
        e_full = np.zeros(len(coords), dtype=float)
        e_full[int_idx] = np.real(evecs[:, idx_te11])

        E_h_raw, _, _ = evaluate_discrete_field_at_gauss(e_full, gd)
        E_ex, _ = eval_rect_mode_field(1, 1, lx, ly, gp)
        norm_ex = math.sqrt(float(np.sum(gw * np.sum(E_ex ** 2, axis=1))))
        norm_h = math.sqrt(float(np.sum(gw * np.sum(E_h_raw ** 2, axis=1))))
        sgn = 1.0 if float(np.sum(gw * np.sum(E_h_raw * E_ex, axis=1))) >= 0.0 else -1.0
        e_full *= sgn * norm_ex / max(norm_h, 1e-30)

        fd = reconstruct_p1_stencil_fields(coords, vecs, e_full, gd)
        x, y = gp[:, 0], gp[:, 1]
        grad_ex = np.column_stack([
            np.sin(x) * np.sin(y),
            -np.cos(x) * np.cos(y),
            np.cos(x) * np.cos(y),
            -np.sin(x) * np.sin(y),
        ])
        true_grad_err = np.sqrt(gw) * np.linalg.norm(fd["grad_E"] - grad_ex, axis=1)

        zz = estimate_zz_recovery_error(gp, gw, fd, domain=dom, s_div=6.0)
        res = estimate_residual_jump_error(gp, gw, fd, domain=dom, lam=lam_h, s_div=6.0)
        p2 = estimate_p2_hierarchy_error(coords, vecs, e_full, gp, gw, fd, domain=dom)

        for name, eta in [
            ("ZZ_grad", zz["eta_energy"]),
            ("Residual_Jump", res["eta_energy"]),
            ("P2_grad", p2["eta_energy"]),
        ]:
            self.assertTrue(np.all(np.isfinite(eta)), msg=f"{name} produced non-finite values")
            self.assertGreater(float(np.sum(eta ** 2)), 0.0, msg=f"{name} is identically zero")
            metrics = compute_estimator_metrics(eta, true_grad_err, gw)
            self.assertGreater(
                metrics["spearman_rho"], 0.30, msg=f"{name} TE11 Spearman rho too low: {metrics['spearman_rho']:.3f}"
            )

    def test_doerfler_projection_and_hybrid(self):
        rng = np.random.default_rng(7)
        pts = rng.random((40, 2))
        coords = rng.random((12, 2))
        eta = rng.uniform(0.1, 2.0, size=40)

        eta_nodes = project_gauss_indicator_to_nodes(pts, eta, coords)
        self.assertAlmostEqual(float(np.sum(eta_nodes ** 2)), float(np.sum(eta ** 2)), places=12)

        for theta in (0.5, 0.7):
            mask = doerfler_marking(eta, theta=theta)
            total_sq = float(np.sum(eta ** 2))
            marked_sq = float(np.sum(eta[mask] ** 2))
            self.assertGreaterEqual(marked_sq, theta * total_sq)
            # Minimality: removing the smallest marked entry drops strictly below threshold
            min_marked = float(np.min(eta[mask] ** 2))
            self.assertLess(marked_sq - min_marked, theta * total_sq)

        cond = np.array([5.0, 10.0, 20.0, 60.0])
        eta_p = np.ones_like(cond)
        hyb = estimate_hybrid_error(eta_p, cond, gamma_cond=0.2, cond_ref=10.0, cond_warn=50.0)
        self.assertEqual(float(hyb["eta_hybrid"][0]), 1.0)
        self.assertEqual(float(hyb["eta_hybrid"][1]), 1.0)
        self.assertGreater(float(hyb["eta_hybrid"][2]), 1.0)
        self.assertGreater(float(hyb["eta_hybrid"][3]), float(hyb["eta_hybrid"][2]))
        self.assertEqual(int(np.sum(hyb["high_cond_mask"])), 1)
        self.assertAlmostEqual(hyb["frac_high_cond"], 0.25, places=12)


if __name__ == "__main__":
    unittest.main()
