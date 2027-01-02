#!/usr/bin/env python3
"""Unit tests for 2D VNMM adaptive node-cloud spacing, quadrature, and loop."""

import math
import os
import sys
import unittest

import numpy as np
from scipy.sparse.linalg import spsolve

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
DIR_2D = os.path.dirname(TEST_DIR)
ROOT_DIR = os.path.dirname(DIR_2D)
SCRIPTS_DIR = os.path.join(DIR_2D, "scripts")
for p in [DIR_2D, ROOT_DIR, SCRIPTS_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.adaptive_cloud_2d import (
    AdaptiveSpacingField2D,
    enforce_lipschitz_gradation,
    generate_adaptive_lshape_quadrature,
    refine_cloud_incremental,
    run_adaptive_loop,
    update_spacing_field,
)
from src.director_generators_2d import assign_directors
from src.error_estimators_2d import reconstruct_p1_stencil_fields
from src.node_cloud_generators_2d import (
    EccentricCoaxDomain2D,
    LShapeDomain2D,
    generate_pds_repulsion_cloud,
    make_corner_spacing_func,
)
from scripts.benchmark_lshape_graded_2d import eval_lshape_electrostatic_field
from scripts.eabe_revision.common_vnmm_eabe import assemble_vnmm_dimensionless_fast
from scripts.validate_error_estimators_2d import eval_lshape_grad


class TestAdaptiveCloud2D(unittest.TestCase):
    def test_lipschitz_gradation_bound(self):
        nx, ny = 40, 35
        dx, dy = 0.05, 0.06
        grad_limit = 0.28

        rng = np.random.default_rng(12)
        h_init = np.full((nx, ny), 0.20, dtype=float)
        h_init[15:18, 12:14] = 0.03
        h_init += rng.uniform(0.0, 0.02, size=(nx, ny))

        h_out = enforce_lipschitz_gradation(h_init, dx, dy, grad_limit=grad_limit, n_sweeps=3)

        # Never increases any spacing value
        self.assertTrue(np.all(h_out <= h_init + 1e-14))

        # Finite-difference Lipschitz bound along x, y, and diagonals
        tol = 1e-12
        d_diag = math.hypot(dx, dy)
        max_gx = float(np.max(np.abs(np.diff(h_out, axis=0))) / dx)
        max_gy = float(np.max(np.abs(np.diff(h_out, axis=1))) / dy)
        max_gd1 = float(np.max(np.abs(h_out[1:, 1:] - h_out[:-1, :-1])) / d_diag)
        max_gd2 = float(np.max(np.abs(h_out[1:, :-1] - h_out[:-1, 1:])) / d_diag)

        self.assertLessEqual(max_gx, grad_limit + tol)
        self.assertLessEqual(max_gy, grad_limit + tol)
        self.assertLessEqual(max_gd1, grad_limit + tol)
        self.assertLessEqual(max_gd2, grad_limit + tol)

    def test_spacing_field_update_and_monotonicity(self):
        dom = LShapeDomain2D()
        # Synthetic cloud & Gauss points
        gp, _ = generate_adaptive_lshape_quadrature(None, half_size=1.0, min_sub=6, points_per_dir=2)
        rng = np.random.default_rng(3)
        pts = dom.sample_eval_grid(n_per_axis=20)
        coords = pts[rng.choice(len(pts), size=120, replace=False)]
        coords[0] = [-0.05, -0.05]  # guarantee a node near the re-entrant corner

        # Error sharply localized near re-entrant corner (0, 0)
        r_g = np.hypot(gp[:, 0], gp[:, 1])
        eta_gauss = np.exp(-((r_g / 0.18) ** 2)) + 1e-3

        h_init = 0.20
        h_min_floor = 0.04
        field, info = update_spacing_field(
            domain=dom,
            coords=coords,
            gauss_pts=gp,
            eta_gauss=eta_gauss,
            current_h_func=AdaptiveSpacingField2D.from_uniform(dom, h_init),
            theta=0.50,
            refine_factor=0.72,
            r_min=0.50,
            grad_limit=0.28,
            h_min_floor=h_min_floor,
            h_max_cap=h_init,
        )

        # Scalar __call__ matches vectorized eval_batch
        test_pts = np.array([[-0.05, -0.05], [-0.8, -0.8], [0.7, -0.6], [-0.6, 0.7]])
        batch_vals = field.eval_batch(test_pts)
        scalar_vals = np.array([field(p) for p in test_pts], dtype=float)
        np.testing.assert_allclose(scalar_vals, batch_vals, rtol=1e-13, atol=1e-13)

        # Bounds respected
        self.assertGreaterEqual(float(np.min(field.h_grid)), h_min_floor - 1e-12)
        self.assertLessEqual(float(np.max(field.h_grid)), h_init + 1e-12)

        # Corner spacing strictly smaller than far-field spacing
        self.assertLess(field(np.array([-0.05, -0.05])), 0.80 * field(np.array([-0.85, -0.85])))
        self.assertGreater(info["n_marked"], 0)

    def test_adaptive_quadtree_exact_area(self):
        hf = make_corner_spacing_func((0.0, 0.0), h_min=0.03, h_max=0.20, r_grad=0.9, power=1.2)
        gp, gw = generate_adaptive_lshape_quadrature(
            hf, half_size=1.0, min_sub=6, max_depth=4, cell_h_ratio=1.3, points_per_dir=3
        )
        self.assertAlmostEqual(float(np.sum(gw)), 3.0, places=13)

        # Strictly more Gauss points in corner quadrant box [-0.4, 0]^2 than far box [-1, -0.6]^2
        n_corner = int(np.sum((gp[:, 0] >= -0.4) & (gp[:, 0] <= 0.0) & (gp[:, 1] >= -0.4) & (gp[:, 1] <= 0.0)))
        n_far = int(np.sum((gp[:, 0] >= -1.0) & (gp[:, 0] <= -0.6) & (gp[:, 1] >= -1.0) & (gp[:, 1] <= -0.6)))
        self.assertGreater(n_corner, 3 * n_far)

    def test_adaptive_loop_reduces_error_on_lshape_a43(self):
        dom = LShapeDomain2D()
        alpha = 4.0 / 3.0
        field_fn = lambda p: eval_lshape_electrostatic_field(p, alpha=alpha)

        ref_hf = make_corner_spacing_func((0.0, 0.0), h_min=0.03, h_max=0.14, r_grad=0.8, power=1.1)
        ref_gp, ref_gw = generate_adaptive_lshape_quadrature(
            ref_hf, half_size=1.0, min_sub=6, max_depth=4, cell_h_ratio=1.3, points_per_dir=3
        )
        E_ref = field_fn(ref_gp)
        grad_ref = eval_lshape_grad(ref_gp, alpha=alpha)
        ref_E_norm = math.sqrt(float(np.sum(ref_gw * np.sum(E_ref ** 2, axis=1))))
        ref_g_norm = math.sqrt(float(np.sum(ref_gw * np.sum(grad_ref ** 2, axis=1))))

        def _solve_and_eval(coords, vecs, is_b, h_func, _it):
            gp, gw = generate_adaptive_lshape_quadrature(
                h_func, half_size=1.0, min_sub=6, max_depth=4, cell_h_ratio=1.35, points_per_dir=3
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
            rel_L2 = math.sqrt(float(np.sum(ref_gw * np.sum((rfd["E_h"] - E_ref) ** 2, axis=1)))) / ref_E_norm
            rel_grad = math.sqrt(float(np.sum(ref_gw * np.sum((rfd["grad_E"] - grad_ref) ** 2, axis=1)))) / ref_g_norm
            n_corner = int(np.sum(np.hypot(coords[:, 0], coords[:, 1]) < 0.35))
            return {
                "e_full": e_full,
                "gd": gd,
                "gp": gp,
                "gw": gw,
                "s_div": 1.0,
                "lam": 0.0,
                "stats": stats,
                "eval_metrics": {"rel_L2": rel_L2, "rel_grad": rel_grad, "n_corner": n_corner},
            }

        res = run_adaptive_loop(
            domain=dom,
            solve_and_eval_fn=_solve_and_eval,
            estimator="Residual_Jump",
            h_init=0.22,
            n_iters=3,
            n_max_nodes=800,
            theta=0.50,
            refine_factor=0.72,
            r_min=0.52,
            grad_limit=0.28,
            h_min_floor=0.03,
            n_relax=8,
            seed=42,
        )
        hist = res["history"]
        self.assertEqual(len(hist), 3)
        self.assertLess(hist[0]["n_nodes"], hist[1]["n_nodes"])
        self.assertLess(hist[1]["n_nodes"], hist[2]["n_nodes"])
        self.assertGreater(hist[2]["n_corner"], hist[0]["n_corner"])
        self.assertLess(hist[2]["rel_L2"], hist[0]["rel_L2"])
        self.assertLess(hist[2]["rel_grad"], hist[0]["rel_grad"])

    def test_incremental_preserves_old_nodes_and_directors(self):
        cases = [
            (LShapeDomain2D(), 0.20, (0.0, 0.0), 0.06, 0.20, 0.90),
            (EccentricCoaxDomain2D(r_outer=1.0, r_inner=0.35, offset=0.40), 0.14, (0.875, 0.0), 0.045, 0.14, 0.70),
        ]
        for dom, h0, center, h_min, h_max, r_grad in cases:
            c_old, v_ref, b_old = generate_pds_repulsion_cloud(
                dom, h=h0, n_relax=8, director_mode="random", seed=42
            )
            v_old = assign_directors(c_old, b_old, v_ref, strategy="crossed_4color", domain=dom, seed=42)
            h_fn = make_corner_spacing_func(center, h_min=h_min, h_max=h_max, r_grad=r_grad, power=1.2)

            c_new, v_new, b_new, info = refine_cloud_incremental(
                domain=dom,
                coords_old=c_old,
                vectors_old=v_old,
                is_boundary_old=b_old,
                h_func=h_fn,
                h_ref=h0,
                director_strategy="crossed_4color",
                seed=43,
            )

            # Exact preservation of every old node and director
            idx_map = info["old_to_new_indices"]
            np.testing.assert_allclose(c_new[idx_map], c_old, rtol=0.0, atol=1e-14)
            np.testing.assert_allclose(v_new[idx_map], v_old, rtol=0.0, atol=1e-14)
            np.testing.assert_array_equal(b_new[idx_map], b_old)

            # Geometry validity for newly added nodes
            is_new = info["is_new_node"]
            new_int = is_new & (~b_new)
            new_bnd = is_new & b_new
            if np.any(new_int):
                self.assertTrue(np.all(dom.signed_distance(c_new[new_int]) < 0.0))
            if np.any(new_bnd):
                self.assertTrue(np.all(np.abs(dom.signed_distance(c_new[new_bnd])) < 1e-12))

            # All directors unit-normalized
            norms = np.linalg.norm(v_new, axis=1)
            np.testing.assert_allclose(norms, 1.0, rtol=0.0, atol=1e-12)

            # Strictly grew and concentrated near the target feature
            self.assertGreater(len(c_new), len(c_old))
            cx, cy = center
            n_near_old = int(np.sum(np.hypot(c_old[:, 0] - cx, c_old[:, 1] - cy) < 0.35))
            n_near_new = int(np.sum(np.hypot(c_new[:, 0] - cx, c_new[:, 1] - cy) < 0.35))
            self.assertGreater(n_near_new, n_near_old)

    def test_incremental_uniform_spacing_stability(self):
        dom = LShapeDomain2D()
        h0 = 0.20
        c_old, v_ref, b_old = generate_pds_repulsion_cloud(
            dom, h=h0, n_relax=8, director_mode="random", seed=42
        )
        v_old = assign_directors(c_old, b_old, v_ref, strategy="crossed_4color", domain=dom, seed=42)
        h_unif = AdaptiveSpacingField2D.from_uniform(dom, h0)

        c_new, v_new, _, info = refine_cloud_incremental(
            domain=dom,
            coords_old=c_old,
            vectors_old=v_old,
            is_boundary_old=b_old,
            h_func=h_unif,
            h_ref=h0,
            director_strategy="crossed_4color",
            seed=43,
        )
        idx_map = info["old_to_new_indices"]
        np.testing.assert_allclose(c_new[idx_map], c_old, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(v_new[idx_map], v_old, rtol=0.0, atol=1e-14)
        growth = (len(c_new) - len(c_old)) / len(c_old)
        self.assertLess(growth, 0.20, msg=f"Uniform spacing inserted too many nodes: {growth:.2%}")

    def test_incremental_loop_reduces_error_on_lshape_a43(self):
        dom = LShapeDomain2D()
        alpha = 4.0 / 3.0
        field_fn = lambda p: eval_lshape_electrostatic_field(p, alpha=alpha)

        ref_hf = make_corner_spacing_func((0.0, 0.0), h_min=0.03, h_max=0.14, r_grad=0.8, power=1.1)
        ref_gp, ref_gw = generate_adaptive_lshape_quadrature(
            ref_hf, half_size=1.0, min_sub=6, max_depth=4, cell_h_ratio=1.3, points_per_dir=3
        )
        E_ref = field_fn(ref_gp)
        grad_ref = eval_lshape_grad(ref_gp, alpha=alpha)
        ref_E_norm = math.sqrt(float(np.sum(ref_gw * np.sum(E_ref ** 2, axis=1))))
        ref_g_norm = math.sqrt(float(np.sum(ref_gw * np.sum(grad_ref ** 2, axis=1))))

        def _solve_and_eval(coords, vecs, is_b, h_func, _it):
            gp, gw = generate_adaptive_lshape_quadrature(
                h_func, half_size=1.0, min_sub=6, max_depth=4, cell_h_ratio=1.35, points_per_dir=3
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
            rel_L2 = math.sqrt(float(np.sum(ref_gw * np.sum((rfd["E_h"] - E_ref) ** 2, axis=1)))) / ref_E_norm
            rel_grad = math.sqrt(float(np.sum(ref_gw * np.sum((rfd["grad_E"] - grad_ref) ** 2, axis=1)))) / ref_g_norm
            return {
                "e_full": e_full,
                "gd": gd,
                "gp": gp,
                "gw": gw,
                "s_div": 1.0,
                "lam": 0.0,
                "stats": stats,
                "eval_metrics": {"rel_L2": rel_L2, "rel_grad": rel_grad},
            }

        res = run_adaptive_loop(
            domain=dom,
            solve_and_eval_fn=_solve_and_eval,
            estimator="ZZ_grad",
            refinement_mode="incremental",
            h_init=0.22,
            n_iters=4,
            n_max_nodes=850,
            theta=0.50,
            refine_factor=0.72,
            r_min=0.52,
            grad_limit=0.28,
            h_min_floor=0.03,
            n_relax=8,
            seed=42,
        )
        hist = res["history"]
        self.assertEqual(len(hist), 4)
        for m in range(1, 4):
            self.assertGreater(hist[m]["n_nodes"], hist[m - 1]["n_nodes"])
            self.assertGreater(hist[m]["preserved_frac"], 0.50)
            self.assertLess(hist[m]["cond_median"], 15.0)
            self.assertLess(hist[m]["fallback_pct"], 2.0)
        self.assertLess(hist[-1]["rel_L2"], hist[0]["rel_L2"])
        self.assertLess(hist[-1]["rel_grad"], hist[0]["rel_grad"])
        self.assertEqual(len(res["final_birth_iter"]), hist[-1]["n_nodes"])
        self.assertGreater(int(np.sum(res["final_birth_iter"] == 0)), 0)
        self.assertGreater(int(np.sum(res["final_birth_iter"] == 3)), 0)


if __name__ == "__main__":
    unittest.main()
