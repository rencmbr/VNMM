#!/usr/bin/env python3
"""
Adaptive node-cloud refinement and incremental symmetric 6x6 block assembly
for the 2D Vector Nodal Meshless Method via MLPG (``subdomain_galerkin``).

Key features:
- Per-node scale-invariant determinant qualification (``local_det_scaling=True``).
- Exact Voronoi area-partition weighting ``w_i = A_i^Vor / A_active(Omega_s^i)``
  to eliminate overlap-density bias on strongly graded clouds while preserving
  symmetric positive-semidefinite (PSD) 6x6 local blocks.
- Direct nodal evaluation of a posteriori error estimators (no Voronoi
  projection and no single-stencil collapse).
- ``MLPGIncrementalBlockCache`` reusing exact unweighted 6x6 blocks for clean
  preserved nodes whose spacing and candidate-search pool are unaffected by
  newly inserted nodes.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import eigsh, spsolve
from scipy.spatial import KDTree, cKDTree

from src.adaptive_cloud_2d import (
    AdaptiveSpacingField2D,
    refine_cloud_incremental,
    update_spacing_field,
)
from src.director_generators_2d import assign_directors
from src.eigen_solver_cavity_2d import apply_pec_boundary_conditions
from src.error_estimators_2d import (
    estimate_residual_jump_error,
    estimate_zz_recovery_error,
    reconstruct_p1_stencil_fields,
)
from src.mlpg_assembler_2d import (
    compute_subdomain_matrices_analytic,
    get_disk_quadrature_points_2d,
)
from src.mlpg_subdomains import (
    MLPGSubdomain2D,
    build_single_mlpg_subdomain_2d,
)
from src.node_cloud_generators_2d import (
    Domain2D,
    generate_pds_repulsion_cloud,
)
from scripts.eabe_revision.common_vnmm_eabe import assemble_vnmm_dimensionless_fast


def compute_nodal_voronoi_areas(
    domain: Domain2D,
    coords: np.ndarray,
    grid_n: int = 180,
) -> np.ndarray:
    """
    Estimate discrete Voronoi cell areas on ``domain`` summing identically to
    ``domain.area``.
    """
    coords = np.asarray(coords, dtype=float)
    n_nodes = len(coords)
    pts = domain.sample_eval_grid(n_per_axis=grid_n)
    tree = cKDTree(coords)
    _, nearest = tree.query(pts, k=1)
    counts = np.bincount(nearest, minlength=n_nodes).astype(float)
    floor = 1e-12 * max(float(np.sum(counts)), 1.0) / max(n_nodes, 1)
    counts = np.maximum(counts, floor)
    return counts * (float(domain.area) / float(np.sum(counts)))


def reconstruct_mlpg_nodal_fields(
    subdomains: List[MLPGSubdomain2D],
    coords: np.ndarray,
    vectors: np.ndarray,
    e_full: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Reconstruct P1 field, full Jacobian, curl, divergence, local nodal scale
    ``h_node``, and dimensionless conditioning directly at the ``N`` cloud nodes.

    Returns a dictionary compatible with ``estimate_zz_recovery_error`` and
    ``estimate_residual_jump_error``.
    """
    coords = np.asarray(coords, dtype=float)
    vectors = np.asarray(vectors, dtype=float)
    e_full = np.asarray(e_full, dtype=float)
    n_nodes = len(coords)

    tree = cKDTree(coords)
    k_q = min(6, n_nodes)
    d6, _ = tree.query(coords, k=k_q)
    if k_q == 1:
        d6 = d6[:, None]
    h_mean = np.mean(d6, axis=1)
    h_node = np.where(h_mean > 1e-14, h_mean, 1.0)

    E_h = np.empty((n_nodes, 2), dtype=float)
    grad_E = np.empty((n_nodes, 4), dtype=float)
    cond_hat = np.empty(n_nodes, dtype=float)
    det_hat = np.empty(n_nodes, dtype=float)

    for i, sub in enumerate(subdomains):
        e_loc = e_full[sub.stencil_nodes]
        E_h[i] = sub.beta[0:2, :] @ e_loc
        grad_E[i] = sub.beta[2:6, :] @ e_loc

        A_hat = sub.matrix_a.copy()
        A_hat[:, 2:6] /= h_node[i]
        cond_hat[i] = float(np.linalg.cond(A_hat))
        det_hat[i] = float(abs(np.linalg.det(A_hat)))

    curl_h = grad_E[:, 2] - grad_E[:, 1]
    div_h = grad_E[:, 0] + grad_E[:, 3]

    return {
        "E_h": E_h,
        "grad_E": grad_E,
        "curl_h": curl_h,
        "div_h": div_h,
        "h_node": h_node,
        "cond_hat": cond_hat,
        "det_hat": det_hat,
    }


def _compute_mlpg_local_block(
    sub: MLPGSubdomain2D,
    mu_r: float,
    epsilon_r: float,
    s_div: float,
    kappa: float,
    alpha_stab: float,
    curl_ex_fn: Optional[Callable[[np.ndarray], np.ndarray]],
    E_ex_fn: Optional[Callable[[np.ndarray], np.ndarray]],
    n_r: int,
    n_theta: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute unweighted symmetric 6x6 (k_loc, m_loc) and 6-vector f_loc."""
    k_loc, m_loc = compute_subdomain_matrices_analytic(
        subdomain=sub,
        mu_r=mu_r,
        epsilon_r=epsilon_r,
        s_div=s_div,
        alpha_stab=alpha_stab,
        matrix_format="6x6",
    )
    f_loc = np.zeros(6, dtype=float)
    if curl_ex_fn is not None or E_ex_fn is not None:
        pts, wts = get_disk_quadrature_points_2d(
            sub.center,
            sub.radius_s,
            n_r=n_r,
            n_theta=n_theta,
            domain_bounds=sub.domain_bounds,
            domain=getattr(sub, "domain", None),
        )
        if len(pts) > 0:
            if curl_ex_fn is not None:
                curls = sub.eval_shape_curl()
                curls_ex = np.asarray(curl_ex_fn(pts), dtype=float)
                f_loc += curls * float(np.sum(wts * curls_ex))
            if E_ex_fn is not None:
                N_all = sub.eval_shape_functions(pts)
                E_ex_pts = np.asarray(E_ex_fn(pts), dtype=float)
                dot_E_N = np.einsum("mq,mqa->ma", E_ex_pts, N_all)
                f_loc += float(kappa) * np.sum(wts[:, None] * dot_E_N, axis=0)
    return k_loc, m_loc, f_loc


def _remap_subdomain(
    sub_old: MLPGSubdomain2D,
    new_idx: int,
    old_to_new: np.ndarray,
) -> MLPGSubdomain2D:
    return MLPGSubdomain2D(
        node_idx=new_idx,
        center=sub_old.center.copy(),
        director=sub_old.director.copy(),
        radius_s=sub_old.radius_s,
        radius_u=sub_old.radius_u,
        stencil_nodes=old_to_new[sub_old.stencil_nodes].astype(int),
        matrix_a=sub_old.matrix_a.copy(),
        beta=sub_old.beta.copy(),
        det_a=sub_old.det_a,
        is_boundary=sub_old.is_boundary,
        is_pec=sub_old.is_pec,
        area_active=sub_old.area_active,
        area_fraction=sub_old.area_fraction,
        domain_bounds=sub_old.domain_bounds,
        domain=sub_old.domain,
        moments=sub_old.moments,
    )


class MLPGIncrementalBlockCache:
    """
    Cache of unweighted symmetric 6x6 MLPG subdomain blocks enabling exact
    incremental reassembly after local node insertion.

    An old node ``old_i -> new_i`` is reused iff:
      1. Its local target spacing ``h_i`` did not change (``|dh| <= 1e-9 * h``).
      2. No newly inserted node falls inside the candidate-search ball
         ``r_pool_i`` used when its 6-node stencil was originally selected.
    """

    def __init__(self) -> None:
        self._entries: Optional[List[Dict]] = None

    def assemble(
        self,
        coords: np.ndarray,
        vectors: np.ndarray,
        is_boundary: np.ndarray,
        local_h: np.ndarray,
        domain_bounds: Tuple[float, float, float, float],
        voronoi_areas: np.ndarray,
        weight_mode: str = "voronoi",
        alpha_s: float = 0.8,
        mu_r: float = 1.0,
        epsilon_r: float = 1.0,
        s_div: float = 1.0,
        kappa: float = 1.0,
        alpha_stab: float = 0.0,
        tol_hat: float = 0.80,
        K: int = 12,
        step_K: int = 4,
        K_max: Optional[int] = None,
        curl_ex_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        E_ex_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        n_r: int = 4,
        n_theta: int = 12,
        old_to_new_indices: Optional[np.ndarray] = None,
        is_new_node: Optional[np.ndarray] = None,
        use_cache: bool = True,
        domain: Optional[Domain2D] = None,
        return_separated: bool = False,
    ):
        t0 = time.perf_counter()
        coords = np.asarray(coords, dtype=float)
        vectors = np.asarray(vectors, dtype=float)
        is_boundary = np.asarray(is_boundary, dtype=bool)
        local_h = np.asarray(local_h, dtype=float)
        n_nodes = len(coords)

        search_tree = KDTree(coords)
        can_reuse = (
            use_cache
            and self._entries is not None
            and old_to_new_indices is not None
            and is_new_node is not None
            and len(old_to_new_indices) == len(self._entries)
        )

        # Reverse lookup: new_idx -> old_idx (or -1 if new node)
        new_to_old = np.full(n_nodes, -1, dtype=np.int64)
        d_to_new = np.full(n_nodes, np.inf, dtype=float)
        if can_reuse:
            new_to_old[old_to_new_indices] = np.arange(len(self._entries), dtype=np.int64)
            new_ids = np.where(is_new_node)[0]
            if len(new_ids) > 0:
                new_tree = cKDTree(coords[new_ids])
                d_to_new, _ = new_tree.query(coords, k=1)

        # Precompute candidate-pool radius for newly computed subdomains
        k_pool = min(max(K, 6), n_nodes)
        subdomains: List[MLPGSubdomain2D] = []
        new_entries: List[Dict] = []

        rows_buf = np.empty(n_nodes * 36, dtype=np.int32)
        cols_buf = np.empty(n_nodes * 36, dtype=np.int32)
        data_buf = np.empty(n_nodes * 36, dtype=float)
        data_m_buf = np.empty(n_nodes * 36, dtype=float) if return_separated else None
        F = np.zeros(n_nodes, dtype=float)

        n_reused = 0
        n_recomputed = 0

        for i in range(n_nodes):
            reused = False
            if can_reuse and new_to_old[i] >= 0:
                old_i = int(new_to_old[i])
                ent = self._entries[old_i]
                h_same = abs(float(local_h[i]) - ent["h_i"]) <= 1e-9 * max(ent["h_i"], 1e-12)
                pool_clear = float(d_to_new[i]) > ent["r_pool"] + 1e-9
                if h_same and pool_clear:
                    sub = _remap_subdomain(ent["sub"], i, old_to_new_indices)
                    k_loc = ent["k_loc"]
                    m_loc = ent["m_loc"]
                    f_loc = ent["f_loc"]
                    r_pool = ent["r_pool"]
                    reused = True
                    n_reused += 1

            if not reused:
                tol_det_i = float(tol_hat) * (float(local_h[i]) ** 4)
                sub = build_single_mlpg_subdomain_2d(
                    i=i,
                    coords=coords,
                    vectors=vectors,
                    is_boundary=is_boundary,
                    search_tree=search_tree,
                    local_h_i=float(local_h[i]),
                    alpha_s=alpha_s,
                    tol_det_i=tol_det_i,
                    K=K,
                    step_K=step_K,
                    K_max=K_max,
                    domain_bounds=domain_bounds,
                    truncate_subdomains=True,
                    domain=domain,
                )
                k_loc, m_loc, f_loc = _compute_mlpg_local_block(
                    sub=sub,
                    mu_r=mu_r,
                    epsilon_r=epsilon_r,
                    s_div=s_div,
                    kappa=kappa,
                    alpha_stab=alpha_stab,
                    curl_ex_fn=curl_ex_fn,
                    E_ex_fn=E_ex_fn,
                    n_r=n_r,
                    n_theta=n_theta,
                )
                # Conservative radius enclosing both the initial K-pool and chosen stencil
                d_pool, _ = search_tree.query(coords[i], k=k_pool)
                r_pool_k = float(np.max(d_pool)) if np.ndim(d_pool) > 0 else float(d_pool)
                r_pool = max(r_pool_k, float(sub.radius_u))
                n_recomputed += 1

            subdomains.append(sub)
            new_entries.append({
                "sub": sub,
                "k_loc": k_loc,
                "m_loc": m_loc,
                "f_loc": f_loc,
                "h_i": float(local_h[i]),
                "r_pool": float(r_pool),
            })

            if weight_mode == "voronoi":
                w_i = float(voronoi_areas[i]) / max(float(sub.area_active), 1e-18)
            elif weight_mode == "raw":
                w_i = 1.0
            else:
                raise ValueError(f"Unsupported weight_mode '{weight_mode}'. Use 'voronoi' or 'raw'.")

            st = sub.stencil_nodes.astype(np.int32)
            s0 = i * 36
            s1 = s0 + 36
            rows_buf[s0:s1] = np.repeat(st, 6)
            cols_buf[s0:s1] = np.tile(st, 6)
            if return_separated:
                data_buf[s0:s1] = (w_i * k_loc).ravel()
                data_m_buf[s0:s1] = (w_i * m_loc).ravel()
            else:
                a_loc = w_i * (k_loc + float(kappa) * m_loc)
                data_buf[s0:s1] = a_loc.ravel()
            F[st] += w_i * f_loc

        if return_separated:
            K_mat = coo_matrix((data_buf, (rows_buf, cols_buf)), shape=(n_nodes, n_nodes), dtype=float).tocsr()
            M_mat = coo_matrix((data_m_buf, (rows_buf, cols_buf)), shape=(n_nodes, n_nodes), dtype=float).tocsr()
            K_mat = 0.5 * (K_mat + K_mat.T)
            M_mat = 0.5 * (M_mat + M_mat.T)
        else:
            A = coo_matrix((data_buf, (rows_buf, cols_buf)), shape=(n_nodes, n_nodes), dtype=float).tocsr()
            A = 0.5 * (A + A.T)

        if use_cache:
            self._entries = new_entries

        asm_stats = {
            "n_reused": int(n_reused),
            "n_recomputed": int(n_recomputed),
            "reused_frac": float(n_reused / max(n_nodes, 1)),
            "t_asm_s": float(time.perf_counter() - t0),
        }
        if return_separated:
            return K_mat, M_mat, F, subdomains, asm_stats
        return A, F, subdomains, asm_stats


def evaluate_mlpg_on_reference_grid(
    coords: np.ndarray,
    vectors: np.ndarray,
    e_full: np.ndarray,
    ref_gp: np.ndarray,
    ref_gw: np.ndarray,
    E_ref: np.ndarray,
    grad_ref: np.ndarray,
    region_mask: Optional[np.ndarray] = None,
    lx: float = 1.0,
    ly: float = 1.0,
    region_key: str = "rel_peak",
    align_eigenmode: bool = False,
) -> Dict[str, float]:
    """Evaluate a discrete MLPG solution on a fixed reference quadrature grid."""
    ref_gd = assemble_vnmm_dimensionless_fast(
        coords=coords,
        vectors=vectors,
        basis="P1",
        tol_hat=0.80,
        s_div=1.0,
        lx=lx,
        ly=ly,
        gauss_pts=ref_gp,
        gauss_weights=ref_gw,
        max_k=24,
        return_stencils_only=True,
    )
    rfd = reconstruct_p1_stencil_fields(coords, vectors, e_full, ref_gd)
    E_h = rfd["E_h"]
    grad_h = rfd["grad_E"]
    norm_E = math.sqrt(float(np.sum(ref_gw * np.sum(E_ref ** 2, axis=1))))
    norm_g = math.sqrt(float(np.sum(ref_gw * np.sum(grad_ref ** 2, axis=1))))

    if align_eigenmode:
        norm_Eh = math.sqrt(float(np.sum(ref_gw * np.sum(E_h ** 2, axis=1))))
        sgn = 1.0 if float(np.sum(ref_gw * np.sum(E_h * E_ref, axis=1))) >= 0.0 else -1.0
        scale = sgn * norm_E / max(norm_Eh, 1e-30)
        E_h = E_h * scale
        grad_h = grad_h * scale

    diff_e2 = np.sum((E_h - E_ref) ** 2, axis=1)
    diff_g2 = np.sum((grad_h - grad_ref) ** 2, axis=1)

    out = {
        "rel_L2": math.sqrt(float(np.sum(ref_gw * diff_e2))) / max(norm_E, 1e-30),
        "rel_grad": math.sqrt(float(np.sum(ref_gw * diff_g2))) / max(norm_g, 1e-30),
    }
    if region_mask is not None and np.any(region_mask):
        norm_r = math.sqrt(float(np.sum(ref_gw[region_mask] * np.sum(E_ref[region_mask] ** 2, axis=1))))
        out[region_key] = math.sqrt(float(np.sum(ref_gw[region_mask] * diff_e2[region_mask]))) / max(norm_r, 1e-30)
    return out


def run_adaptive_mlpg_loop(
    domain: Domain2D,
    field_fn: Callable[[np.ndarray], np.ndarray],
    eval_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], Dict[str, float]],
    curl_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    rhs_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    problem_type: str = "source_spd",
    estimator: str = "ZZ_grad",
    refinement_mode: str = "incremental",
    weight_mode: str = "voronoi",
    voronoi_grid_n: int = 200,
    h_init: float = 0.12,
    n_iters: int = 6,
    n_max_nodes: int = 850,
    theta: float = 0.50,
    refine_factor: float = 0.72,
    r_min: float = 0.50,
    grad_limit: float = 0.20,
    h_min_floor: float = 0.018,
    alpha_s: float = 0.80,
    s_div: float = 1.0,
    kappa: float = 1.0,
    alpha_stab: float = 0.0,
    tol_hat: float = 0.80,
    director_strategy: str = "crossed_4color",
    n_relax: int = 12,
    seed: int = 42,
) -> Dict:
    """
    Run an adaptive symmetric 2D VNMM-MLPG loop with direct nodal error
    estimation and optional incremental 6x6 block caching.

    Supported ``problem_type`` values:
      - ``"source_spd"``: ``(K + kappa * M) e = F`` with tangential Dirichlet lifting.
      - ``"electrostatic"``: ``K e = 0`` with tangential Dirichlet lifting.
      - ``"eigenvalue_tem"``: ``K e = lam * M e`` with homogeneous PEC BCs.
    """
    if estimator not in ("ZZ_grad", "Residual_Jump"):
        raise ValueError(f"Unsupported estimator '{estimator}'. Use 'ZZ_grad' or 'Residual_Jump'.")
    if refinement_mode not in ("global_regen", "incremental"):
        raise ValueError(f"Unsupported refinement_mode '{refinement_mode}'.")
    if problem_type not in ("source_spd", "electrostatic", "eigenvalue_tem"):
        raise ValueError(f"Unsupported problem_type '{problem_type}'.")

    domain_bounds = domain.bbox
    h_func = AdaptiveSpacingField2D.from_uniform(domain, h_init)
    cache = MLPGIncrementalBlockCache()
    history: List[Dict] = []

    prev_coords = None
    prev_vecs = None
    prev_is_b = None
    last_marked = None
    node_birth_iter = None
    final_cloud = None
    final_subdomains = None

    for it in range(n_iters):
        t0 = time.perf_counter()
        t_gen0 = time.perf_counter()

        if refinement_mode == "incremental" and it > 0:
            coords, vecs, is_b, ref_info = refine_cloud_incremental(
                domain=domain,
                coords_old=prev_coords,
                vectors_old=prev_vecs,
                is_boundary_old=prev_is_b,
                h_func=h_func,
                h_ref=h_init,
                marked_nodes=last_marked,
                n_relax=min(n_relax, 8),
                director_strategy=director_strategy,
                seed=seed + it,
            )
            new_birth = np.full(len(coords), int(it), dtype=np.int64)
            new_birth[ref_info["old_to_new_indices"]] = node_birth_iter
            node_birth_iter = new_birth
            old_to_new = ref_info["old_to_new_indices"]
            is_new = ref_info["is_new_node"]
            preserved_frac = ref_info["preserved_frac"]
            n_new_int = ref_info["n_new_interior"]
            n_new_bnd = ref_info["n_new_boundary"]
        else:
            coords, v_ref, is_b = generate_pds_repulsion_cloud(
                domain,
                h=h_init,
                h_func=h_func,
                n_relax=n_relax,
                director_mode="random",
                seed=seed + it,
            )
            vecs = assign_directors(
                coords, is_b, v_ref, strategy=director_strategy, domain=domain, seed=seed + it
            )
            node_birth_iter = np.full(len(coords), int(it), dtype=np.int64)
            old_to_new = None
            is_new = None
            preserved_frac = 0.0
            n_new_int = int(np.sum(~is_b))
            n_new_bnd = int(np.sum(is_b))

        t_cloud_gen = time.perf_counter() - t_gen0

        local_h = h_func.eval_batch(coords)
        vor_areas = compute_nodal_voronoi_areas(domain, coords, grid_n=voronoi_grid_n)

        lam_tem: Optional[float] = None
        if problem_type == "source_spd":
            A, F, subdomains, asm_stats = cache.assemble(
                coords=coords,
                vectors=vecs,
                is_boundary=is_b,
                local_h=local_h,
                domain_bounds=domain_bounds,
                voronoi_areas=vor_areas,
                weight_mode=weight_mode,
                alpha_s=alpha_s,
                s_div=s_div,
                kappa=kappa,
                alpha_stab=alpha_stab,
                tol_hat=tol_hat,
                curl_ex_fn=curl_fn,
                E_ex_fn=field_fn,
                n_r=4,
                n_theta=12,
                old_to_new_indices=old_to_new,
                is_new_node=is_new,
                use_cache=(refinement_mode == "incremental"),
                domain=domain,
                return_separated=False,
            )
            int_idx = np.where(~is_b)[0]
            bnd_idx = np.where(is_b)[0]
            e_bnd = np.sum(field_fn(coords[bnd_idx]) * vecs[bnd_idx], axis=1)
            rhs = F[int_idx] - A[int_idx, :][:, bnd_idx] @ e_bnd
            e_int = spsolve(A[int_idx, :][:, int_idx].tocsc(), rhs)
            e_full = np.zeros(len(coords), dtype=float)
            e_full[int_idx] = e_int
            e_full[bnd_idx] = e_bnd
            lam_est = -float(kappa)
            rhs_est = rhs_fn
            fd = reconstruct_mlpg_nodal_fields(subdomains, coords, vecs, e_full)
        elif problem_type == "electrostatic":
            K_mat, _, subdomains, asm_stats = cache.assemble(
                coords=coords,
                vectors=vecs,
                is_boundary=is_b,
                local_h=local_h,
                domain_bounds=domain_bounds,
                voronoi_areas=vor_areas,
                weight_mode=weight_mode,
                alpha_s=alpha_s,
                s_div=s_div,
                kappa=0.0,
                alpha_stab=alpha_stab,
                tol_hat=tol_hat,
                curl_ex_fn=None,
                E_ex_fn=None,
                n_r=4,
                n_theta=12,
                old_to_new_indices=old_to_new,
                is_new_node=is_new,
                use_cache=(refinement_mode == "incremental"),
                domain=domain,
                return_separated=False,
            )
            int_idx = np.where(~is_b)[0]
            bnd_idx = np.where(is_b)[0]
            e_bnd = np.sum(field_fn(coords[bnd_idx]) * vecs[bnd_idx], axis=1)
            rhs = -(K_mat[int_idx, :][:, bnd_idx] @ e_bnd)
            e_int = spsolve(K_mat[int_idx, :][:, int_idx].tocsc(), rhs)
            e_full = np.zeros(len(coords), dtype=float)
            e_full[int_idx] = e_int
            e_full[bnd_idx] = e_bnd
            lam_est = 0.0
            rhs_est = None
            fd = reconstruct_mlpg_nodal_fields(subdomains, coords, vecs, e_full)
        else:  # "eigenvalue_tem"
            K_mat, M_mat, _, subdomains, asm_stats = cache.assemble(
                coords=coords,
                vectors=vecs,
                is_boundary=is_b,
                local_h=local_h,
                domain_bounds=domain_bounds,
                voronoi_areas=vor_areas,
                weight_mode=weight_mode,
                alpha_s=alpha_s,
                s_div=s_div,
                kappa=0.0,
                alpha_stab=alpha_stab,
                tol_hat=tol_hat,
                curl_ex_fn=None,
                E_ex_fn=None,
                n_r=4,
                n_theta=12,
                old_to_new_indices=old_to_new,
                is_new_node=is_new,
                use_cache=(refinement_mode == "incremental"),
                domain=domain,
                return_separated=True,
            )
            Kr, Mr, int_idx = apply_pec_boundary_conditions(K_mat, M_mat, is_b)
            try:
                evals, evecs = eigsh(Kr.tocsc(), k=2, M=Mr.tocsc(), sigma=-1e-5, which="LM")
            except Exception:
                evals, evecs = eigsh(Kr.tocsc(), k=2, M=Mr.tocsc(), sigma=0.0, which="LM")
            order = np.argsort(np.real(evals))
            lam_tem = float(np.real(evals[order[0]]))
            e_full = np.zeros(len(coords), dtype=float)
            e_full[int_idx] = np.real(evecs[:, order[0]])

            fd_raw = reconstruct_mlpg_nodal_fields(subdomains, coords, vecs, e_full)
            E_ref_nodal = field_fn(coords)
            norm_ref = math.sqrt(float(np.sum(vor_areas * np.sum(E_ref_nodal ** 2, axis=1))))
            norm_h = math.sqrt(float(np.sum(vor_areas * np.sum(fd_raw["E_h"] ** 2, axis=1))))
            sgn = 1.0 if float(np.sum(vor_areas * np.sum(fd_raw["E_h"] * E_ref_nodal, axis=1))) >= 0.0 else -1.0
            e_full *= sgn * norm_ref / max(norm_h, 1e-30)

            lam_est = lam_tem
            rhs_est = None
            fd = reconstruct_mlpg_nodal_fields(subdomains, coords, vecs, e_full)

        # Direct nodal a posteriori error estimation (no Voronoi projection!)
        if estimator == "ZZ_grad":
            est_out = estimate_zz_recovery_error(
                coords, vor_areas, fd, domain=domain, s_div=s_div
            )
        else:
            est_out = estimate_residual_jump_error(
                coords, vor_areas, fd, domain=domain, lam=lam_est, rhs_fn=rhs_est, s_div=s_div
            )

        eta_nodes = est_out["eta_energy"]
        eval_metrics = eval_fn(coords, vecs, e_full)
        dt = time.perf_counter() - t0

        rec = {
            "iter": int(it),
            "n_nodes": int(len(coords)),
            "n_new_interior": int(n_new_int),
            "n_new_boundary": int(n_new_bnd),
            "preserved_frac": float(preserved_frac),
            "reused_subdomains_frac": asm_stats["reused_frac"],
            "n_reused": asm_stats["n_reused"],
            "n_recomputed": asm_stats["n_recomputed"],
            "h_min": float(h_func.h_min),
            "h_max": float(h_func.h_max),
            "total_eta": float(np.sqrt(np.sum(eta_nodes ** 2))),
            "cond_median": float(np.median(fd["cond_hat"])),
            "t_cloud_gen_s": float(t_cloud_gen),
            "t_asm_s": asm_stats["t_asm_s"],
            "time_s": float(dt),
        }
        if lam_tem is not None:
            rec["lam_tem"] = lam_tem
        rec.update(eval_metrics)
        history.append(rec)

        final_cloud = (coords, vecs, is_b)
        final_subdomains = subdomains
        prev_coords, prev_vecs, prev_is_b = coords, vecs, is_b

        if it == n_iters - 1 or len(coords) >= n_max_nodes:
            break

        h_func, upd_info = update_spacing_field(
            domain=domain,
            coords=coords,
            gauss_pts=coords,
            eta_gauss=eta_nodes,
            current_h_func=h_func,
            theta=theta,
            refine_factor=refine_factor,
            r_min=r_min,
            grad_limit=grad_limit,
            h_min_floor=h_min_floor,
            h_max_cap=h_init,
        )
        last_marked = upd_info.pop("marked", None)
        rec["update_info"] = upd_info

    return {
        "estimator": estimator,
        "refinement_mode": refinement_mode,
        "weight_mode": weight_mode,
        "history": history,
        "final_cloud": final_cloud,
        "final_subdomains": final_subdomains,
        "final_h_func": h_func,
        "final_birth_iter": node_birth_iter,
    }
