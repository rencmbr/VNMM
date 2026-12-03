#!/usr/bin/env python3
"""
exp7_cost_benchmark_vnmm_vs_efem.py (R1-m3)
===========================================
Benchmarks end-to-end runtime (mesh/cloud generation, matrix assembly, sparse
shift-and-invert eigensolve via scipy.sparse.linalg.eigsh), stiffness matrix NNZ,
CSR memory footprint, peak tracemalloc allocation, and spectral accuracy across the
6 DoF-matched refinement levels of Table 14 comparing Edge FEM (Nedelec) vs
VNMM-Gauss P1 (Tol_hat=0.80, s_div=6.0 regular, s_div=8.0 jittered).
"""

import os
import sys
import time
import tracemalloc
import numpy as np
from scipy.sparse.linalg import eigsh

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common_vnmm_eabe import (
    generate_cavity_mesh,
    apply_pec_boundary_conditions,
    assemble_vnmm_dimensionless_fast,
    analytical_rect_modes,
    save_json,
)
from src.fem_edge_2d import generate_triangular_cavity_mesh, assemble_edge_fem_matrices_2d


def csr_bytes(mat):
    return int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)


def benchmark_efem_level(nex, ana_kc, n_repeats=3):
    t_meshes, t_asms, t_solves = [], [], []
    vals_pos = None
    K_red = M_red = int_idx = None
    for _ in range(n_repeats):
        tm0 = time.perf_counter()
        nodes, elements, edges, elem_edges, elem_edge_signs, is_bnd_edge = generate_triangular_cavity_mesh(
            Nex=nex, Ney=nex, Lx=np.pi, Ly=np.pi, jitter_frac=0.0, seed=42
        )
        t_mesh = time.perf_counter() - tm0

        ta0 = time.perf_counter()
        K_g, M_g = assemble_edge_fem_matrices_2d(nodes, elements, edges, elem_edges, elem_edge_signs)
        int_idx = np.where(~is_bnd_edge)[0]
        K_red = K_g[int_idx, :][:, int_idx]
        M_red = M_g[int_idx, :][:, int_idx]
        t_asm = time.perf_counter() - ta0

        ts0 = time.perf_counter()
        # Shift sigma=5.1 (band center of [1, 9]) guarantees |lambda - sigma| <= 4.1 < |0 - sigma| = 5.1,
        # preventing ARPACK from stalling in the large zero-eigenvalue curl nullspace of Nedelec elements.
        vals, _ = eigsh(K_red, M=M_red, k=12, sigma=5.1, which="LM")
        vals = np.sort(np.real(vals))
        vals_pos = vals[vals > 0.5][:10]
        t_sol = time.perf_counter() - ts0

        t_meshes.append(t_mesh)
        t_asms.append(t_asm)
        t_solves.append(t_sol)

    # Dedicated memory-only pass outside timing loop so tracemalloc hooks do not skew runtimes
    tracemalloc.start()
    nodes_m, elements_m, edges_m, elem_edges_m, elem_edge_signs_m, is_bnd_edge_m = generate_triangular_cavity_mesh(
        Nex=nex, Ney=nex, Lx=np.pi, Ly=np.pi, jitter_frac=0.0, seed=42
    )
    K_gm, M_gm = assemble_edge_fem_matrices_2d(nodes_m, elements_m, edges_m, elem_edges_m, elem_edge_signs_m)
    int_idx_m = np.where(~is_bnd_edge_m)[0]
    K_rm = K_gm[int_idx_m, :][:, int_idx_m]
    M_rm = M_gm[int_idx_m, :][:, int_idx_m]
    eigsh(K_rm, M=M_rm, k=12, sigma=5.1, which="LM")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    kc_num = np.sqrt(vals_pos)
    err_kc = np.abs(kc_num - ana_kc) / ana_kc * 100.0
    return {
        "nex": int(nex),
        "dofs": int(len(int_idx)),
        "t_setup_s": float(np.median(t_meshes)),
        "t_asm_s": float(np.median(t_asms)),
        "t_solve_s": float(np.median(t_solves)),
        "t_total_s": float(np.median(t_meshes) + np.median(t_asms) + np.median(t_solves)),
        "nnz_K": int(K_red.nnz),
        "nnz_per_row": float(K_red.nnz / len(int_idx)),
        "csr_KB": float((csr_bytes(K_red) + csr_bytes(M_red)) / 1024.0),
        "peak_tracemalloc_MB": float(peak / (1024.0 ** 2)),
        "mean_kc_err_pct": float(np.mean(err_kc)),
        "max_kc_err_pct": float(np.max(err_kc)),
    }


def benchmark_vnmm_level(nv, ana_kc, jitter_frac=0.0, interior_type="alternating", s_div=6.0, n_repeats=3):
    h_nom = np.pi / (nv - 1)
    t_meshes, t_asms, t_sups, t_pure_asms, t_solves = [], [], [], [], []
    vals_pos = vecs_pos = None
    K_g = Kc_g = Kd_g = M_g = is_bnd = K_red = M_red = int_idx = stats = None

    for _ in range(n_repeats):
        tm0 = time.perf_counter()
        coords, vecs, is_bnd = generate_cavity_mesh(
            Nx=nv, Ny=nv, Lx=np.pi, Ly=np.pi, interior_type=interior_type, jitter_frac=jitter_frac, seed=42
        )
        t_mesh = time.perf_counter() - tm0

        ta0 = time.perf_counter()
        K_g, Kc_g, Kd_g, M_g, stats = assemble_vnmm_dimensionless_fast(
            coords=coords,
            vectors=vecs,
            basis="P1",
            tol_hat=0.80,
            s_div=s_div,
            ncx=nv - 1,
            ncy=nv - 1,
            lx=np.pi,
            ly=np.pi,
            points_per_dir=3,
            h_local=h_nom,
            return_gauss_data=False,
        )
        K_red, M_red, int_idx = apply_pec_boundary_conditions(K_g, M_g, is_bnd)
        t_asm = time.perf_counter() - ta0

        ts0 = time.perf_counter()
        vals, eigvecs = eigsh(K_red, M=M_red, k=16, sigma=-1e-3, which="LM")
        vals = np.real(vals)
        eigvecs = np.real(eigvecs)
        order = np.argsort(vals)
        vals = vals[order]
        eigvecs = eigvecs[:, order]
        mask = vals > 0.05
        vals_pos = vals[mask][:10]
        vecs_pos = eigvecs[:, mask][:, :10]
        t_sol = time.perf_counter() - ts0

        t_meshes.append(t_mesh)
        t_asms.append(t_asm)
        t_sups.append(stats["time_support_eval"])
        t_pure_asms.append(stats["time_total_asm"])
        t_solves.append(t_sol)

    # Compute exact Rayleigh bias decomposition (curl vs s_div penalty) against analytical lambda = kc^2
    Kc_red = apply_pec_boundary_conditions(Kc_g, M_g, is_bnd)[0]
    Kd_red = apply_pec_boundary_conditions(Kd_g, M_g, is_bnd)[0]
    ana_lam = ana_kc ** 2
    lam_curls, lam_pens, lam_tots = [], [], []
    for j in range(len(vals_pos)):
        v = vecs_pos[:, j]
        denom = float(v @ (M_red @ v))
        lc = float((v @ (Kc_red @ v)) / denom)
        lp = s_div * float((v @ (Kd_red @ v)) / denom)
        lam_curls.append(lc)
        lam_pens.append(lp)
        lam_tots.append(lc + lp)
    lam_curls = np.array(lam_curls)
    lam_pens = np.array(lam_pens)
    curl_bias_pct = float(np.mean((lam_curls - ana_lam) / ana_lam * 100.0))
    pen_bias_pct = float(np.mean(lam_pens / ana_lam * 100.0))

    # Dedicated memory-only pass outside timing loop
    tracemalloc.start()
    cm, vm, bm = generate_cavity_mesh(
        Nx=nv, Ny=nv, Lx=np.pi, Ly=np.pi, interior_type=interior_type, jitter_frac=jitter_frac, seed=42
    )
    Km, _, _, Mm, _ = assemble_vnmm_dimensionless_fast(
        coords=cm,
        vectors=vm,
        basis="P1",
        tol_hat=0.80,
        s_div=s_div,
        ncx=nv - 1,
        ncy=nv - 1,
        lx=np.pi,
        ly=np.pi,
        points_per_dir=3,
        h_local=h_nom,
        return_gauss_data=False,
    )
    Krm, Mrm, _ = apply_pec_boundary_conditions(Km, Mm, bm)
    eigsh(Krm, M=Mrm, k=16, sigma=-1e-3, which="LM")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    kc_num = np.sqrt(vals_pos)
    err_kc = np.abs(kc_num - ana_kc) / ana_kc * 100.0
    return {
        "nv": int(nv),
        "s_div": float(s_div),
        "dofs": int(len(int_idx)),
        "n_gauss": int(stats["n_gauss"]),
        "k_avg": float(stats["k_mean"]),
        "t_setup_s": float(np.median(t_meshes)),
        "t_sup_s": float(np.median(t_sups)),
        "t_pure_asm_s": float(np.median(t_pure_asms)),
        "t_asm_s": float(np.median(t_asms)),
        "t_solve_s": float(np.median(t_solves)),
        "t_total_s": float(np.median(t_meshes) + np.median(t_asms) + np.median(t_solves)),
        "nnz_K": int(K_red.nnz),
        "nnz_per_row": float(K_red.nnz / len(int_idx)),
        "csr_KB": float((csr_bytes(K_red) + csr_bytes(M_red)) / 1024.0),
        "peak_tracemalloc_MB": float(peak / (1024.0 ** 2)),
        "mean_kc_err_pct": float(np.mean(err_kc)),
        "max_kc_err_pct": float(np.max(err_kc)),
        "curl_bias_lam_pct": curl_bias_pct,
        "pen_bias_lam_pct": pen_bias_pct,
        "total_lam_err_pct": float(curl_bias_pct + pen_bias_pct),
    }


def main():
    t0 = time.perf_counter()
    print("=" * 95)
    print("EXP 7: END-TO-END ACCURACY, RUNTIME, SPARSITY, AND MEMORY: EDGE FEM vs VNMM-P1")
    print("=" * 95)

    ana_kc = np.array([m["kc"] for m in analytical_rect_modes(np.pi, np.pi, 10)])
    efem_nex = [8, 12, 16, 20, 24, 28]
    vnmm_nv = [15, 22, 29, 36, 43, 49]

    rows = []
    for nex, nv in zip(efem_nex, vnmm_nv):
        n_rep = 3 if nv <= 36 else 2
        rf = benchmark_efem_level(nex, ana_kc, n_repeats=n_rep)
        rv_reg = benchmark_vnmm_level(nv, ana_kc, jitter_frac=0.0, interior_type="alternating", s_div=6.0, n_repeats=n_rep)
        rv_jit = benchmark_vnmm_level(nv, ana_kc, jitter_frac=0.25, interior_type="random", s_div=8.0, n_repeats=n_rep)
        rows.append({"efem": rf, "vnmm_regular": rv_reg, "vnmm_jitter25": rv_jit})
        print(f"DoFs {rf['dofs']:4d}/{rv_reg['dofs']:4d} | EFEM: err={rf['mean_kc_err_pct']:5.2f}% t_tot={rf['t_total_s']:6.3f}s nnz/r={rf['nnz_per_row']:4.1f} | "
              f"VNMM_reg(s6): err={rv_reg['mean_kc_err_pct']:5.2f}% | VNMM_jit(s8): err={rv_jit['mean_kc_err_pct']:5.2f}% t_tot={rv_jit['t_total_s']:6.3f}s")

    payload = {
        "metadata": {"s_div_regular": 6.0, "s_div_jitter25": 8.0, "tol_hat": 0.80, "elapsed_s": float(time.perf_counter() - t0)},
        "levels": rows,
    }
    out_path = save_json("exp7_cost_benchmark_vnmm_vs_efem.json", payload)
    print(f"\nSaved: {out_path} ({payload['metadata']['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
