#!/usr/bin/env python3
"""Unit tests for 2D interior vector-director assignment strategies."""

import os
import sys
import unittest

import numpy as np
from scipy.spatial import cKDTree

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
DIR_2D = os.path.dirname(TEST_DIR)
ROOT_DIR = os.path.dirname(DIR_2D)
SCRIPTS_DIR = os.path.join(DIR_2D, "scripts")
for p in [DIR_2D, ROOT_DIR, SCRIPTS_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.director_generators_2d import (
    DIRECTOR_STRATEGIES,
    assign_directors,
    compute_director_metrics,
)
from src.node_cloud_generators_2d import (
    DiskDomain2D,
    LShapeDomain2D,
    RectDomain2D,
    generate_pds_repulsion_cloud,
    make_corner_spacing_func,
)
from scripts.eabe_revision.common_vnmm_eabe import assemble_vnmm_dimensionless_fast


def _median_6nn_det_hat(coords: np.ndarray, vectors: np.ndarray) -> float:
    tree = cKDTree(coords)
    dists, st = tree.query(coords, k=6)
    h_eff = np.where(np.mean(dists, axis=1) > 1e-14, np.mean(dists, axis=1), 1.0)
    loc = coords[st] - coords[:, None, :]
    dx = loc[:, :, 0] / h_eff[:, None]
    dy = loc[:, :, 1] / h_eff[:, None]
    tx = vectors[st, 0]
    ty = vectors[st, 1]
    A = np.empty((len(coords), 6, 6), dtype=float)
    A[:, :, 0] = tx
    A[:, :, 1] = ty
    A[:, :, 2] = dx * tx
    A[:, :, 3] = dy * tx
    A[:, :, 4] = dx * ty
    A[:, :, 5] = dy * ty
    return float(np.median(np.abs(np.linalg.det(A))))


class TestDirectorGenerators2D(unittest.TestCase):
    def test_all_strategies_all_domains(self):
        domains = [
            ("rect", RectDomain2D(np.pi, np.pi), np.pi / 10.0, None),
            ("disk", DiskDomain2D(1.0), 0.20, None),
            (
                "lshape",
                LShapeDomain2D(1.0),
                0.18,
                make_corner_spacing_func((0.0, 0.0), 0.08, 0.18, 1.0, 1.0),
            ),
        ]
        for dname, dom, h, hf in domains:
            coords, b_full_vecs, is_b = generate_pds_repulsion_cloud(
                dom, h=h, h_func=hf, n_relax=8, seed=42
            )
            b_orig = b_full_vecs[is_b].copy()
            for strat in DIRECTOR_STRATEGIES:
                with self.subTest(domain=dname, strategy=strat):
                    vecs = assign_directors(
                        coords, is_b, b_orig, strategy=strat, domain=dom, seed=42
                    )
                    self.assertEqual(vecs.shape, (len(coords), 2))
                    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-12)
                    np.testing.assert_allclose(vecs[is_b], b_orig, atol=1e-12)

    def test_nematic_relax_improves_overlap_and_isotropy(self):
        dom = RectDomain2D(np.pi, np.pi)
        coords, v_ref, is_b = generate_pds_repulsion_cloud(dom, h=np.pi / 14.0, n_relax=10, seed=42)
        v_rand = assign_directors(coords, is_b, v_ref, strategy="random", domain=dom, seed=42)
        v_nem = assign_directors(coords, is_b, v_ref, strategy="nematic_relax", domain=dom, seed=42)

        m_rand = compute_director_metrics(coords, v_rand, is_b)
        m_nem = compute_director_metrics(coords, v_nem, is_b)
        self.assertLess(m_nem["mean_nn_overlap"], m_rand["mean_nn_overlap"])
        self.assertGreater(m_nem["local_isotropy"], m_rand["local_isotropy"])

    def test_det_greedy_improves_median_det_hat(self):
        dom = RectDomain2D(np.pi, np.pi)
        coords, v_ref, is_b = generate_pds_repulsion_cloud(dom, h=np.pi / 12.0, n_relax=10, seed=42)
        v_rand = assign_directors(coords, is_b, v_ref, strategy="random", domain=dom, seed=42)
        v_det = assign_directors(coords, is_b, v_ref, strategy="det_greedy", domain=dom, seed=42)

        d_rand = _median_6nn_det_hat(coords, v_rand)
        d_det = _median_6nn_det_hat(coords, v_det)
        self.assertGreater(d_det, d_rand)

    def test_hybrid_crossed4_det_greedy_beats_crossed4_det_hat(self):
        dom = RectDomain2D(np.pi, np.pi)
        coords, v_ref, is_b = generate_pds_repulsion_cloud(dom, h=np.pi / 12.0, n_relax=10, seed=42)
        v_c4 = assign_directors(coords, is_b, v_ref, strategy="crossed_4color", domain=dom, seed=42)
        v_hyb = assign_directors(coords, is_b, v_ref, strategy="crossed4_det_greedy", domain=dom, seed=42)

        d_c4 = _median_6nn_det_hat(coords, v_c4)
        d_hyb = _median_6nn_det_hat(coords, v_hyb)
        self.assertGreaterEqual(d_hyb, d_c4)

    def test_crossed4_rotational_equivariance_with_4rosy_frame(self):
        dom = RectDomain2D(np.pi, np.pi)
        coords, v_ref, is_b = generate_pds_repulsion_cloud(dom, h=np.pi / 12.0, n_relax=10, seed=42)
        v_orig = assign_directors(
            coords, is_b, v_ref, strategy="crossed_4color", domain=dom, seed=42, align_boundary_frame=True
        )

        # Rotate cloud and boundary tangents rigidly by 20 degrees
        ang = np.deg2rad(20.0)
        c, s = np.cos(ang), np.sin(ang)
        R = np.array([[c, -s], [s, c]])
        coords_rot = coords @ R.T
        v_ref_rot = v_ref @ R.T

        v_rot = assign_directors(
            coords_rot, is_b, v_ref_rot, strategy="crossed_4color", domain=dom, seed=42, align_boundary_frame=True
        )
        v_expected = v_orig @ R.T
        # Directors live on RP^1: check |v_rot . v_expected| == 1
        dots = np.abs(np.sum(v_rot * v_expected, axis=1))
        np.testing.assert_allclose(dots, 1.0, atol=1e-12)

    def test_finer_discrete_palettes(self):
        dom = DiskDomain2D(1.0)
        coords, v_ref, is_b = generate_pds_repulsion_cloud(dom, h=0.20, n_relax=8, seed=42)
        b_orig = v_ref[is_b].copy()
        for strat in ("palette_6color", "palette_8color"):
            vecs = assign_directors(coords, is_b, b_orig, strategy=strat, domain=dom, seed=42)
            self.assertEqual(vecs.shape, (len(coords), 2))
            np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-12)
            np.testing.assert_allclose(vecs[is_b], b_orig, atol=1e-12)

    def test_compatibility_with_vnmm_assembler(self):
        dom = RectDomain2D(np.pi, np.pi)
        coords, v_ref, is_b = generate_pds_repulsion_cloud(dom, h=np.pi / 10.0, n_relax=8, seed=42)
        vecs = assign_directors(coords, is_b, v_ref, strategy="nematic_relax", domain=dom, seed=42)
        K_tot, _, _, M, stats = assemble_vnmm_dimensionless_fast(
            coords=coords,
            vectors=vecs,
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


if __name__ == "__main__":
    unittest.main()
