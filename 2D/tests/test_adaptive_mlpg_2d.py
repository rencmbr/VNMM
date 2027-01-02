#!/usr/bin/env python3
"""Unit tests for adaptive symmetric 2D VNMM-MLPG (subdomain_galerkin)."""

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
    generate_adaptive_lshape_quadrature,
    generate_adaptive_rect_quadrature,
    refine_cloud_incremental,
)
from src.adaptive_mlpg_2d import (
    MLPGIncrementalBlockCache,
    compute_nodal_voronoi_areas,
    evaluate_mlpg_on_reference_grid,
    reconstruct_mlpg_nodal_fields,
    run_adaptive_mlpg_loop,
)
from src.director_generators_2d import assign_directors
from src.error_estimators_2d import estimate_residual_jump_error, estimate_zz_recovery_error
from src.mlpg_assembler_2d import compute_subdomain_geometric_moments
from src.mlpg_subdomains import (
    MLPGSubdomain2D,
    build_mlpg_subdomains_2d,
    compute_disk_domain_moments_sdf,
)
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
from scripts.validate_adaptive_loop_2d import (
    MMS_SIGMA,
    MMS_X0,
    MMS_Y0,
    eval_mms_curl,
    eval_mms_field,
    eval_mms_grad,
    eval_mms_rhs,
)
from scripts.validate_error_estimators_2d import eval_coax_grad, eval_lshape_grad


class TestAdaptiveMLPG2D(unittest.TestCase):
    def test_mlpg_local_det_scaling_on_graded_cloud(self):
        dom = RectDomain2D(lx=1.0, ly=1.0)
        hf = make_corner_spacing_func((0.35, 0.65), h_min=0.025, h_max=0.12, r_grad=0.55, power=1.2)
        coords, v_ref, is_b = generate_pds_repulsion_cloud(
            dom, h=0.12, h_func=hf, n_relax=8, director_mode="random", seed=42
        )
        vecs = assign_directors(coords, is_b, v_ref, strategy="crossed_4color", domain=dom, seed=42)

        subs = build_mlpg_subdomains_2d(
            coords=coords,
            vectors=vecs,
            is_boundary=is_b,
            alpha_s=0.80,
            domain_bounds=dom.bbox,
            h_func=hf,
            local_det_scaling=True,
        )
        self.assertEqual(len(subs), len(coords))

        fine_ratios = []
        for i, sub in enumerate(subs):
            self.assertGreater(sub.det_a, 0.0)
            hi = float(hf(coords[i]))
            if hi < 0.05:
                fine_ratios.append(sub.radius_u / hi)
        self.assertGreater(len(fine_ratios), 0)
        self.assertLess(float(np.median(fine_ratios)), 4.5)

        e_dummy = np.zeros(len(coords), dtype=float)
        fd = reconstruct_mlpg_nodal_fields(subs, coords, vecs, e_dummy)
        self.assertLess(float(np.median(fd["cond_hat"])), 15.0)

    def test_mlpg_incremental_block_cache_exact_equivalence(self):
        dom = RectDomain2D(lx=1.0, ly=1.0)
        h0 = 0.14
        c0, vr0, b0 = generate_pds_repulsion_cloud(
            dom, h=h0, n_relax=8, director_mode="random", seed=42
        )
        v0 = assign_directors(c0, b0, vr0, strategy="crossed_4color", domain=dom, seed=42)
        lh0 = np.full(len(c0), h0, dtype=float)
        vor0 = compute_nodal_voronoi_areas(dom, c0, grid_n=140)

        cache = MLPGIncrementalBlockCache()
        cache.assemble(
            coords=c0, vectors=v0, is_boundary=b0, local_h=lh0, domain_bounds=dom.bbox,
            voronoi_areas=vor0, weight_mode="voronoi", curl_ex_fn=eval_mms_curl,
            E_ex_fn=eval_mms_field, use_cache=True,
        )

        # Refine locally near (0.35, 0.65)
        hf1 = make_corner_spacing_func((MMS_X0, MMS_Y0), h_min=0.06, h_max=h0, r_grad=0.35, power=1.3)
        c1, v1, b1, ref_info = refine_cloud_incremental(
            domain=dom, coords_old=c0, vectors_old=v0, is_boundary_old=b0,
            h_func=hf1, h_ref=h0, director_strategy="crossed_4color", seed=43,
        )
        lh1 = np.array([float(hf1(p)) for p in c1], dtype=float)
        # Keep h_i frozen on far-field old nodes matching the actual spacing field
        lh1[np.abs(lh1 - h0) < 1e-12] = h0
        vor1 = compute_nodal_voronoi_areas(dom, c1, grid_n=140)

        A_c, F_c, _, stats_c = cache.assemble(
            coords=c1, vectors=v1, is_boundary=b1, local_h=lh1, domain_bounds=dom.bbox,
            voronoi_areas=vor1, weight_mode="voronoi", curl_ex_fn=eval_mms_curl,
            E_ex_fn=eval_mms_field,
            old_to_new_indices=ref_info["old_to_new_indices"],
            is_new_node=ref_info["is_new_node"],
            use_cache=True,
        )
        fresh = MLPGIncrementalBlockCache()
        A_f, F_f, _, _ = fresh.assemble(
            coords=c1, vectors=v1, is_boundary=b1, local_h=lh1, domain_bounds=dom.bbox,
            voronoi_areas=vor1, weight_mode="voronoi", curl_ex_fn=eval_mms_curl,
            E_ex_fn=eval_mms_field, use_cache=False,
        )

        self.assertGreater(stats_c["reused_frac"], 0.25)
        self.assertLess(float(np.max(np.abs((A_c - A_f).toarray()))), 1e-12)
        self.assertLess(float(np.max(np.abs(F_c - F_f))), 1e-12)

        int_idx = np.where(~b1)[0]
        bnd_idx = np.where(b1)[0]
        e_bnd = np.sum(eval_mms_field(c1[bnd_idx]) * v1[bnd_idx], axis=1)
        e_c = spsolve(A_c[int_idx, :][:, int_idx].tocsc(), F_c[int_idx] - A_c[int_idx, :][:, bnd_idx] @ e_bnd)
        e_f = spsolve(A_f[int_idx, :][:, int_idx].tocsc(), F_f[int_idx] - A_f[int_idx, :][:, bnd_idx] @ e_bnd)
        self.assertLess(float(np.max(np.abs(e_c - e_f))), 1e-12)

    def test_mlpg_nodal_affine_patch_zero_error(self):
        dom = RectDomain2D(lx=1.0, ly=1.0)
        h0 = 0.16
        coords, v_ref, is_b = generate_pds_repulsion_cloud(
            dom, h=h0, n_relax=8, director_mode="random", seed=42
        )
        vecs = assign_directors(coords, is_b, v_ref, strategy="crossed_4color", domain=dom, seed=42)
        lh = np.full(len(coords), h0, dtype=float)
        vor = compute_nodal_voronoi_areas(dom, coords, grid_n=120)

        # Exact affine harmonic field E = [x, -y]
        E_aff = np.column_stack([coords[:, 0], -coords[:, 1]])
        e_full = np.sum(E_aff * vecs, axis=1)
        subs = build_mlpg_subdomains_2d(
            coords=coords, vectors=vecs, is_boundary=is_b, alpha_s=0.80,
            domain_bounds=dom.bbox, h_func=lambda _p: h0, local_det_scaling=True,
        )
        fd = reconstruct_mlpg_nodal_fields(subs, coords, vecs, e_full)
        zz = estimate_zz_recovery_error(coords, vor, fd, domain=dom, s_div=1.0)
        res = estimate_residual_jump_error(coords, vor, fd, domain=dom, lam=0.0, s_div=1.0)

        self.assertLess(float(np.max(zz["eta_energy"])), 1e-10)
        self.assertLess(float(np.max(res["eta_energy"])), 1e-10)

    def test_adaptive_mlpg_loop_reduces_error_on_mms_peak(self):
        dom = RectDomain2D(lx=1.0, ly=1.0)
        ref_hf = make_corner_spacing_func((MMS_X0, MMS_Y0), h_min=0.018, h_max=0.09, r_grad=0.5, power=1.2)
        ref_gp, ref_gw = generate_adaptive_rect_quadrature(
            ref_hf, lx=1.0, ly=1.0, min_sub=6, max_depth=4, cell_h_ratio=1.3, points_per_dir=3
        )
        E_ref = eval_mms_field(ref_gp)
        grad_ref = eval_mms_grad(ref_gp)
        peak_mask = np.hypot(ref_gp[:, 0] - MMS_X0, ref_gp[:, 1] - MMS_Y0) < 2.2 * MMS_SIGMA

        res = run_adaptive_mlpg_loop(
            domain=dom,
            field_fn=eval_mms_field,
            curl_fn=eval_mms_curl,
            rhs_fn=eval_mms_rhs,
            eval_fn=lambda c, v, e: evaluate_mlpg_on_reference_grid(
                c, v, e, ref_gp, ref_gw, E_ref, grad_ref, region_mask=peak_mask, lx=1.0, ly=1.0
            ),
            estimator="ZZ_grad",
            refinement_mode="incremental",
            weight_mode="voronoi",
            h_init=0.12,
            n_iters=4,
            n_max_nodes=800,
            theta=0.50,
            refine_factor=0.72,
            r_min=0.50,
            grad_limit=0.20,
            h_min_floor=0.018,
            n_relax=8,
            seed=42,
        )
        hist = res["history"]
        self.assertEqual(len(hist), 4)
        for m in range(1, 4):
            self.assertGreater(hist[m]["n_nodes"], hist[m - 1]["n_nodes"])
            self.assertGreater(hist[m]["preserved_frac"], 0.50)
            self.assertGreater(hist[m]["reused_subdomains_frac"], 0.0)
        self.assertGreater(float(np.mean([hist[m]["reused_subdomains_frac"] for m in range(1, 4)])), 0.30)
        self.assertLess(hist[-1]["rel_L2"], hist[0]["rel_L2"])
        self.assertLess(hist[-1]["rel_grad"], hist[0]["rel_grad"])

    def test_sdf_subdomain_moments_rect_lshape_coax(self):
        r_s = 0.12
        full_area = np.pi * (r_s ** 2)
        i2_full = 0.25 * np.pi * (r_s ** 4)

        # 1. Compare SDF moments vs closed-form analytical box moments on RectDomain2D
        rect = RectDomain2D(lx=1.0, ly=1.0)
        for center in [np.array([0.5, 0.5]), np.array([0.5, 0.0]), np.array([0.0, 0.0])]:
            sub_box = MLPGSubdomain2D(
                node_idx=0, center=center, director=np.array([1.0, 0.0]),
                radius_s=r_s, radius_u=2.0 * r_s, stencil_nodes=np.arange(6),
                matrix_a=np.eye(6), beta=np.eye(6), det_a=1.0,
                domain_bounds=rect.bbox,
            )
            m_box = np.array(compute_subdomain_geometric_moments(sub_box), dtype=float)
            m_sdf = np.array(compute_disk_domain_moments_sdf(center, r_s, rect), dtype=float)
            scale = np.maximum(np.abs(m_box), 1e-6 * full_area)
            rel_err = float(np.max(np.abs(m_sdf - m_box) / scale))
            self.assertLess(rel_err, 1e-2)

        # 2. LShapeDomain2D: re-entrant corner (3/4 disk) & strictly interior fast path
        lshape = LShapeDomain2D(half_size=1.0)
        m_int = compute_disk_domain_moments_sdf(np.array([-0.5, -0.5]), r_s, lshape)
        self.assertEqual(m_int, (full_area, 0.0, 0.0, i2_full, i2_full, 0.0))

        m_corner = compute_disk_domain_moments_sdf(np.array([0.0, 0.0]), r_s, lshape)
        self.assertLess(abs(m_corner[0] / full_area - 0.75), 0.02)

        # 3. EccentricCoaxDomain2D: interior fast path & curved outer/inner walls
        coax = EccentricCoaxDomain2D(r_outer=1.0, r_inner=0.35, offset=0.40)
        m_c_int = compute_disk_domain_moments_sdf(np.array([-0.5, 0.0]), r_s, coax)
        self.assertEqual(m_c_int, (full_area, 0.0, 0.0, i2_full, i2_full, 0.0))

        m_outer = compute_disk_domain_moments_sdf(np.array([1.0, 0.0]), r_s, coax)
        self.assertGreater(m_outer[0] / full_area, 0.35)
        self.assertLess(m_outer[0] / full_area, 0.65)

        m_inner = compute_disk_domain_moments_sdf(np.array([0.40 - 0.35, 0.0]), r_s, coax)
        self.assertGreater(m_inner[0] / full_area, 0.35)
        self.assertLess(m_inner[0] / full_area, 0.65)

    def test_adaptive_mlpg_lshape_and_coax_smoke(self):
        # 1. L-shape (alpha = 4/3, electrostatic)
        lshape = LShapeDomain2D()
        alpha = 4.0 / 3.0
        l_field = lambda p: eval_lshape_electrostatic_field(p, alpha=alpha)
        ref_hf = make_corner_spacing_func((0.0, 0.0), h_min=0.04, h_max=0.18, r_grad=0.8, power=1.1)
        ref_gp, ref_gw = generate_adaptive_lshape_quadrature(
            ref_hf, half_size=1.0, min_sub=4, max_depth=3, cell_h_ratio=1.5, points_per_dir=3
        )
        E_ref_l = l_field(ref_gp)
        grad_ref_l = eval_lshape_grad(ref_gp, alpha=alpha)
        corner_mask = np.hypot(ref_gp[:, 0], ref_gp[:, 1]) < 0.35

        res_l = run_adaptive_mlpg_loop(
            domain=lshape,
            field_fn=l_field,
            eval_fn=lambda c, v, e: evaluate_mlpg_on_reference_grid(
                c, v, e, ref_gp, ref_gw, E_ref_l, grad_ref_l,
                region_mask=corner_mask, lx=2.0, ly=2.0, region_key="rel_corner",
            ),
            problem_type="electrostatic",
            estimator="ZZ_grad",
            refinement_mode="incremental",
            weight_mode="voronoi",
            voronoi_grid_n=140,
            h_init=0.22,
            n_iters=3,
            n_max_nodes=500,
            theta=0.50,
            refine_factor=0.72,
            r_min=0.52,
            grad_limit=0.28,
            h_min_floor=0.025,
            alpha_s=0.80,
            s_div=1.0,
            alpha_stab=0.0,
            n_relax=8,
            seed=42,
        )
        hl = res_l["history"]
        self.assertEqual(len(hl), 3)
        for m in range(1, 3):
            self.assertGreater(hl[m]["n_nodes"], hl[m - 1]["n_nodes"])
            self.assertGreater(hl[m]["preserved_frac"], 0.50)
            self.assertGreater(hl[m]["reused_subdomains_frac"], 0.0)
        self.assertLess(hl[-1]["rel_L2"], hl[0]["rel_L2"])

        # 2. Eccentric Coaxial Cable (TEM eigenmode)
        coax = EccentricCoaxDomain2D(r_outer=1.0, r_inner=0.35, offset=0.40)
        c_gp, c_gw = generate_eccentric_coax_gauss_points(coax, n_r=18, n_theta=90)
        c_field = lambda p: eval_eccentric_coax_tem_field(p, coax)
        E_ref_c = c_field(c_gp)
        grad_ref_c = eval_coax_grad(c_gp, coax)
        gap_mask = (c_gp[:, 0] > 0.55) & (np.abs(c_gp[:, 1]) < 0.40)

        res_c = run_adaptive_mlpg_loop(
            domain=coax,
            field_fn=c_field,
            eval_fn=lambda c, v, e: evaluate_mlpg_on_reference_grid(
                c, v, e, c_gp, c_gw, E_ref_c, grad_ref_c,
                region_mask=gap_mask, lx=2.0, ly=2.0, region_key="rel_gap",
                align_eigenmode=True,
            ),
            problem_type="eigenvalue_tem",
            estimator="ZZ_grad",
            refinement_mode="incremental",
            weight_mode="voronoi",
            voronoi_grid_n=140,
            h_init=0.14,
            n_iters=3,
            n_max_nodes=500,
            theta=0.50,
            refine_factor=0.74,
            r_min=0.52,
            grad_limit=0.28,
            h_min_floor=0.025,
            alpha_s=0.80,
            s_div=1.0,
            alpha_stab=0.0,
            n_relax=8,
            seed=42,
        )
        hc = res_c["history"]
        self.assertEqual(len(hc), 3)
        for m in range(1, 3):
            self.assertGreater(hc[m]["n_nodes"], hc[m - 1]["n_nodes"])
            self.assertGreater(hc[m]["preserved_frac"], 0.50)
        self.assertGreater(hc[-1]["lam_tem"], 0.0)
        self.assertLess(hc[-1]["lam_tem"], 3.5)
        self.assertLess(hc[-1]["rel_L2"], hc[0]["rel_L2"])


if __name__ == "__main__":
    unittest.main()
