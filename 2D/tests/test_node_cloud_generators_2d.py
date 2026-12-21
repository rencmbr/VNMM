#!/usr/bin/env python3
"""Unit tests for 2D spatial node-cloud generators (2D/src/node_cloud_generators_2d.py)."""

import os
import sys
import unittest
import warnings

import numpy as np

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
DIR_2D = os.path.dirname(TEST_DIR)
ROOT_DIR = os.path.dirname(DIR_2D)
SCRIPTS_DIR = os.path.join(DIR_2D, "scripts")
for p in [DIR_2D, ROOT_DIR, SCRIPTS_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.node_cloud_generators_2d import (
    DiskDomain2D,
    EccentricCoaxDomain2D,
    LShapeDomain2D,
    RectDomain2D,
    StarfishDomain2D,
    compute_geometric_metrics,
    generate_cartesian_cloud,
    generate_cvt_lloyd_cloud,
    generate_hexagonal_cloud,
    generate_pds_repulsion_cloud,
    generate_qmc_cloud,
    generate_slak_kosec_pds_cloud,
    make_corner_spacing_func,
)
from scripts.eabe_revision.common_vnmm_eabe import assemble_vnmm_dimensionless_fast


def _all_generators():
    return {
        "cartesian": lambda dom, h: generate_cartesian_cloud(dom, h, director_mode="random", seed=42),
        "hexagonal": lambda dom, h: generate_hexagonal_cloud(dom, h, director_mode="random", seed=42),
        "halton": lambda dom, h: generate_qmc_cloud(dom, h, sequence="halton", director_mode="random", seed=42),
        "sobol": lambda dom, h: generate_qmc_cloud(dom, h, sequence="sobol", director_mode="random", seed=42),
        "slak_kosec_pds": lambda dom, h: generate_slak_kosec_pds_cloud(dom, h, director_mode="random", seed=42),
        "pds_repulsion": lambda dom, h: generate_pds_repulsion_cloud(dom, h, n_relax=8, director_mode="random", seed=42),
        "cvt_lloyd": lambda dom, h: generate_cvt_lloyd_cloud(dom, h, n_iter=10, eval_grid_n=100, director_mode="random", seed=42),
    }


class TestNodeCloudGenerators2D(unittest.TestCase):
    def _validate_cloud(self, domain, coords, vectors, is_boundary, h):
        n = len(coords)
        self.assertGreater(n, 20)
        self.assertEqual(coords.shape, (n, 2))
        self.assertEqual(vectors.shape, (n, 2))
        self.assertEqual(is_boundary.shape, (n,))
        self.assertEqual(is_boundary.dtype, bool)

        # Unit directors
        norms = np.linalg.norm(vectors, axis=1)
        np.testing.assert_allclose(norms, np.ones(n), atol=1e-12)

        # Interior nodes strictly inside domain; boundary nodes on boundary
        int_coords = coords[~is_boundary]
        bnd_coords = coords[is_boundary]
        self.assertGreater(len(int_coords), 10)
        self.assertGreater(len(bnd_coords), 8)
        self.assertTrue(np.all(domain.signed_distance(int_coords) < 0.0))
        np.testing.assert_allclose(domain.signed_distance(bnd_coords), 0.0, atol=1e-12)

        # Exact tangents on boundary
        b_vecs = vectors[is_boundary]
        if isinstance(domain, DiskDomain2D):
            radial = bnd_coords - np.array(domain.center)
            radial /= np.linalg.norm(radial, axis=1, keepdims=True)
            dots = np.abs(np.sum(b_vecs * radial, axis=1))
            np.testing.assert_allclose(dots, 0.0, atol=1e-12)
        elif isinstance(domain, RectDomain2D):
            on_horiz = (np.abs(bnd_coords[:, 1]) < 1e-12) | (np.abs(bnd_coords[:, 1] - domain.ly) < 1e-12)
            on_vert = (np.abs(bnd_coords[:, 0]) < 1e-12) | (np.abs(bnd_coords[:, 0] - domain.lx) < 1e-12)
            # No corner nodes
            self.assertFalse(np.any(on_horiz & on_vert))
            np.testing.assert_allclose(np.abs(b_vecs[on_horiz, 0]), 1.0, atol=1e-12)
            np.testing.assert_allclose(np.abs(b_vecs[on_vert, 1]), 1.0, atol=1e-12)

        # Geometric metrics valid and finite
        metrics = compute_geometric_metrics(coords, is_boundary, domain, h_target=h, eval_grid_n=80)
        self.assertGreater(metrics["q_sep"], 0.0)
        self.assertTrue(np.isfinite(metrics["rho_mesh"]))
        self.assertGreaterEqual(metrics["rho_mesh"], 1.0)
        self.assertGreater(metrics["min_int_to_bnd_over_h"], 0.25)

    def test_all_generators_rect_domain(self):
        dom = RectDomain2D(np.pi, np.pi)
        h = np.pi / 10.0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for name, fn in _all_generators().items():
                with self.subTest(generator=name):
                    coords, vectors, is_boundary = fn(dom, h)
                    self._validate_cloud(dom, coords, vectors, is_boundary, h)
            sobol_warns = [w for w in caught if "balance" in str(w.message).lower()]
            self.assertEqual(len(sobol_warns), 0, f"Unexpected Sobol balance warnings: {sobol_warns}")

    def test_all_generators_disk_domain(self):
        dom = DiskDomain2D(radius=1.0)
        h = 0.22
        for name, fn in _all_generators().items():
            with self.subTest(generator=name):
                coords, vectors, is_boundary = fn(dom, h)
                self._validate_cloud(dom, coords, vectors, is_boundary, h)

    def test_variable_density_pds(self):
        dom = RectDomain2D(np.pi, np.pi)
        h_base = 0.38
        # Finer near center (pi/2, pi/2)
        def h_func(p):
            r = np.hypot(p[0] - 0.5 * np.pi, p[1] - 0.5 * np.pi)
            return 0.16 + 0.14 * (r / (0.5 * np.pi))

        coords, vectors, is_boundary = generate_slak_kosec_pds_cloud(
            dom, h=h_base, h_func=h_func, seed=7
        )
        self.assertTrue(np.all(dom.signed_distance(coords[~is_boundary]) < 0.0))
        # Node density near center should be strictly higher than near corners
        d_center = np.hypot(coords[:, 0] - 0.5 * np.pi, coords[:, 1] - 0.5 * np.pi)
        n_inner = int(np.sum(d_center < 0.7))
        n_outer_corner = int(np.sum((coords[:, 0] < 0.7) & (coords[:, 1] < 0.7)))
        self.assertGreater(n_inner, n_outer_corner)

    def test_compatibility_with_vnmm_assembler(self):
        dom = RectDomain2D(np.pi, np.pi)
        h = np.pi / 10.0
        coords, vectors, is_boundary = generate_pds_repulsion_cloud(
            dom, h=h, n_relax=6, director_mode="random", seed=42
        )
        K_tot, K_curl, K_div, M, stats = assemble_vnmm_dimensionless_fast(
            coords=coords,
            vectors=vectors,
            basis="P1",
            tol_hat=0.80,
            s_div=6.0,
            ncx=10,
            ncy=10,
            lx=np.pi,
            ly=np.pi,
            points_per_dir=3,
            max_k=24,
        )
        self.assertEqual(K_tot.shape, (len(coords), len(coords)))
        self.assertEqual(M.shape, (len(coords), len(coords)))
        self.assertTrue(np.isfinite(stats["cond_hat_mean"]))
        self.assertGreater(stats["det_hat_mean"], 0.0)

    def test_lshape_sdf_exact(self):
        dom = LShapeDomain2D(half_size=1.0)
        self.assertAlmostEqual(dom.area, 3.0)
        # Inside all 3 quadrants
        self.assertLess(float(dom.signed_distance(np.array([-0.5, -0.5]))), 0.0)
        self.assertLess(float(dom.signed_distance(np.array([0.5, -0.5]))), 0.0)
        self.assertLess(float(dom.signed_distance(np.array([-0.5, 0.5]))), 0.0)
        # Outside in cut quadrant
        self.assertGreater(float(dom.signed_distance(np.array([0.5, 0.5]))), 0.0)
        # Exact Euclidean distance from (-0.3, -0.4) to re-entrant corner (0, 0) is 0.5
        self.assertAlmostEqual(float(dom.signed_distance(np.array([-0.3, -0.4]))), -0.5, places=12)
        # Points on all 6 edges have sdf == 0
        edge_mids = np.array([
            [0.0, -1.0], [1.0, -0.5], [0.5, 0.0],
            [0.0, 0.5], [-0.5, 1.0], [-1.0, 0.0],
        ])
        np.testing.assert_allclose(dom.signed_distance(edge_mids), 0.0, atol=1e-12)

    def test_lshape_nonuniform_boundary_no_vertices(self):
        dom = LShapeDomain2D(half_size=1.0)
        h_min, h_max = 0.05, 0.16
        h_func = make_corner_spacing_func(corner=(0.0, 0.0), h_min=h_min, h_max=h_max, r_grad=1.0, power=1.0)
        b_coords, b_vecs = dom.boundary_nodes(h=h_max, h_func=h_func)

        # All boundary nodes lie on boundary with unit tangents
        np.testing.assert_allclose(dom.signed_distance(b_coords), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(b_vecs, axis=1), 1.0, atol=1e-12)

        # No node sits on the re-entrant corner or any outer vertex
        for v in dom.vertices:
            d_min = float(np.min(np.linalg.norm(b_coords - v[None, :], axis=1)))
            self.assertGreater(d_min, 0.1 * h_min)

        # Higher boundary concentration near (0,0) on incident edge [0,1]x{0}
        on_inc_h = (np.abs(b_coords[:, 1]) < 1e-12) & (b_coords[:, 0] > 0.0)
        xs = np.sort(b_coords[on_inc_h, 0])
        self.assertLess(xs[1] - xs[0], xs[-1] - xs[-2])

    def test_lshape_graded_generators(self):
        dom = LShapeDomain2D(half_size=1.0)
        h_min, h_max = 0.06, 0.18
        h_func = make_corner_spacing_func(corner=(0.0, 0.0), h_min=h_min, h_max=h_max, r_grad=1.0, power=1.0)

        gens = {
            "pds_graded": lambda: generate_slak_kosec_pds_cloud(dom, h=h_max, h_func=h_func, seed=42),
            "pds_rep_graded": lambda: generate_pds_repulsion_cloud(dom, h=h_max, h_func=h_func, n_relax=8, seed=42),
            "cvt_graded": lambda: generate_cvt_lloyd_cloud(dom, h=h_max, h_func=h_func, n_iter=10, eval_grid_n=140, seed=42),
        }
        for name, fn in gens.items():
            with self.subTest(generator=name):
                coords, vectors, is_boundary = fn()
                int_c = coords[~is_boundary]
                self.assertTrue(np.all(dom.signed_distance(int_c) < 0.0))
                np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-12)
                # No node placed at the re-entrant corner
                r = np.hypot(coords[:, 0], coords[:, 1])
                self.assertGreater(float(np.min(r)), 0.1 * h_min)
                # Strictly higher density near (0,0) (r < 0.35) than far (r > 0.70)
                area_near = 0.75 * np.pi * (0.35 ** 2)
                area_far = dom.area - 0.75 * np.pi * (0.70 ** 2)
                rho_near = int(np.sum(r < 0.35)) / area_near
                rho_far = int(np.sum(r > 0.70)) / area_far
                self.assertGreater(rho_near, 1.8 * rho_far)
                m = compute_geometric_metrics(coords, is_boundary, dom, h_target=h_max, h_func=h_func, eval_grid_n=120)
                self.assertTrue(np.isfinite(m["rho_local"]))
                self.assertGreater(m["q_sep"], 0.0)

    def test_starfish_domain_and_pds_repulsion(self):
        dom = StarfishDomain2D(r0=1.0, amplitude=0.25, n_lobes=5)
        expected_area = np.pi * (1.0 + 0.5 * 0.25 ** 2)
        self.assertAlmostEqual(dom.area, expected_area, places=12)
        self.assertLess(dom.signed_distance(np.array([0.0, 0.0])), -0.7)
        self.assertGreater(dom.signed_distance(np.array([1.5, 0.0])), 0.2)

        b_coords, b_vecs = dom.boundary_nodes(h=0.14)
        np.testing.assert_allclose(dom.signed_distance(b_coords), 0.0, atol=2e-3)
        np.testing.assert_allclose(np.linalg.norm(b_vecs, axis=1), 1.0, atol=1e-12)
        # Verify tangency against exact polar derivative
        th = np.arctan2(b_coords[:, 1], b_coords[:, 0])
        r = dom.boundary_radius(th)
        dr = dom.boundary_dr(th)
        tx = dr * np.cos(th) - r * np.sin(th)
        ty = dr * np.sin(th) + r * np.cos(th)
        t_exact = np.column_stack([tx, ty]) / np.hypot(tx, ty)[:, None]
        np.testing.assert_allclose(np.abs(np.sum(b_vecs * t_exact, axis=1)), 1.0, atol=1e-10)

        coords, vecs, is_b = generate_pds_repulsion_cloud(dom, h=0.14, n_relax=8, seed=42)
        self.assertTrue(np.all(dom.signed_distance(coords[~is_b]) < 0.0))
        np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-12)
        m = compute_geometric_metrics(coords, is_b, dom, h_target=0.14, eval_grid_n=120)
        self.assertGreater(m["min_int_to_bnd_over_h"], 0.25)

    def test_eccentric_coax_domain_and_graded_pds(self):
        dom = EccentricCoaxDomain2D(r_outer=1.0, r_inner=0.35, offset=0.40)
        self.assertAlmostEqual(dom.area, np.pi * (1.0 ** 2 - 0.35 ** 2), places=12)
        # Inside inner conductor is outside the domain (sdf > 0)
        self.assertGreater(dom.signed_distance(np.array([0.40, 0.0])), 0.3)
        # Narrow gap midpoint (x=0.875, y=0) is inside the domain (sdf = -0.125)
        self.assertAlmostEqual(dom.signed_distance(np.array([0.875, 0.0])), -0.125, places=12)
        with self.assertRaises(ValueError):
            EccentricCoaxDomain2D(r_outer=1.0, r_inner=0.5, offset=0.55)

        h_func = make_corner_spacing_func(corner=(0.875, 0.0), h_min=0.055, h_max=0.13, r_grad=0.90, power=1.2)
        coords, vecs, is_b = generate_pds_repulsion_cloud(dom, h=0.13, h_func=h_func, n_relax=8, seed=42)
        np.testing.assert_allclose(dom.signed_distance(coords[is_b]), 0.0, atol=1e-12)
        self.assertTrue(np.all(dom.signed_distance(coords[~is_b]) < 0.0))
        np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-12)
        # Higher node density inside narrow gap (x > 0.55, |y| < 0.40) than opposite side (x < -0.55)
        n_gap = int(np.sum((coords[:, 0] > 0.55) & (np.abs(coords[:, 1]) < 0.40)))
        n_opp = int(np.sum((coords[:, 0] < -0.55) & (np.abs(coords[:, 1]) < 0.40)))
        self.assertGreater(n_gap, n_opp)


if __name__ == "__main__":
    unittest.main()
