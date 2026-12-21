#!/usr/bin/env python3
"""Regenerate all 7 manuscript figures from saved JSON benchmark results.

Avoids re-running PDE solves: only seed-42 point clouds are recreated for the
scatter-plot panels. Regenerated PNGs are saved to 2D/scripts/results/ and
copied into paper/VNMM-NodeCloud/.
"""

import json
import os
import shutil
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "src"))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
PAPER_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "paper", "VNMM-NodeCloud"))

for p in (SRC_DIR, SCRIPT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from node_cloud_generators_2d import (
    DiskDomain2D,
    EccentricCoaxDomain2D,
    LShapeDomain2D,
    RectDomain2D,
    StarfishDomain2D,
    generate_cartesian_cloud,
    generate_cvt_lloyd_cloud,
    generate_hexagonal_cloud,
    generate_pds_repulsion_cloud,
    generate_qmc_cloud,
    generate_slak_kosec_pds_cloud,
    make_corner_spacing_func,
)

import benchmark_node_cloud_generators_2d as b_ncg
import benchmark_lshape_graded_2d as b_ls
import benchmark_director_strategies_2d as b_dir
import benchmark_spatial_with_guided_directors_2d as b_cv
import benchmark_h_refinement_2d as b_hr
import benchmark_complex_domains_2d as b_cx_mod


def _load_json(name: str):
    with open(os.path.join(RESULTS_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


def replot_node_cloud_generators():
    for kind in ("rect", "disk"):
        data = _load_json(f"benchmark_node_cloud_generators_2d_{kind}.json")
        cfg = data["config"]
        h = cfg["h"]
        h_hex = cfg["h_hex"]
        n_int_target = cfg["n_int_qmc_target"]
        seed0 = cfg["seeds"][0]
        directors = cfg["directors"]
        domain = RectDomain2D(3.141592653589793, 3.141592653589793) if kind == "rect" else DiskDomain2D(radius=1.0)

        gen_map = {
            "Cartesian": lambda: generate_cartesian_cloud(domain, h, director_mode=directors, seed=seed0),
            "Hexagonal": lambda: generate_hexagonal_cloud(domain, h, director_mode=directors, seed=seed0, h_interior=h_hex),
            "Halton (QMC)": lambda: generate_qmc_cloud(domain, h, sequence="halton", director_mode=directors, seed=seed0, n_interior_target=n_int_target),
            "Sobol (QMC)": lambda: generate_qmc_cloud(domain, h, sequence="sobol", director_mode=directors, seed=seed0, n_interior_target=n_int_target),
            "Slak-Kosec PDS": lambda: generate_slak_kosec_pds_cloud(domain, h, director_mode=directors, seed=seed0),
            "PDS + Repulsion": lambda: generate_pds_repulsion_cloud(domain, h, n_relax=12, director_mode=directors, seed=seed0),
            "CVT / Lloyd": lambda: generate_cvt_lloyd_cloud(domain, h, n_iter=25, eval_grid_n=180, director_mode=directors, seed=seed0),
        }
        results = data["results"]
        for r in results:
            coords, _, is_b = gen_map[r["name"]]()
            r["_coords"] = coords
            r["_is_boundary"] = is_b

        out = os.path.join(RESULTS_DIR, f"fig_node_cloud_generators_comparison_{kind}.png")
        b_ncg._plot_comparison(results, domain, kind, len(cfg["seeds"]), cfg["equalize_n"], out)
        print(f"Wrote {out}")


def replot_lshape():
    data = _load_json("benchmark_lshape_graded_2d.json")
    cfg = data["config"]
    seed0 = cfg["seeds"][0]
    directors = cfg["directors"]
    h_unif = cfg["h_unif"]
    h_min = cfg["h_min"]
    h_max = cfg["h_max"]
    power = cfg["power"]
    domain = LShapeDomain2D(half_size=cfg["half_size"])
    h_func = make_corner_spacing_func(corner=(0.0, 0.0), h_min=h_min, h_max=h_max, r_grad=1.0, power=power)

    gen_map = {
        "Cartesian (Unif)": lambda: generate_cartesian_cloud(domain, h_unif, director_mode=directors, seed=seed0),
        "PDS (Unif)": lambda: generate_slak_kosec_pds_cloud(domain, h_unif, director_mode=directors, seed=seed0),
        "PDS+Rep (Unif)": lambda: generate_pds_repulsion_cloud(domain, h_unif, n_relax=12, director_mode=directors, seed=seed0),
        "PDS (Graded)": lambda: generate_slak_kosec_pds_cloud(domain, h_max, h_func=h_func, director_mode=directors, seed=seed0),
        "PDS+Rep (Graded)": lambda: generate_pds_repulsion_cloud(domain, h_max, h_func=h_func, n_relax=12, director_mode=directors, seed=seed0),
        "CVT/Lloyd (Graded)": lambda: generate_cvt_lloyd_cloud(domain, h_max, h_func=h_func, n_iter=25, eval_grid_n=240, director_mode=directors, seed=seed0),
    }
    results = data["results"]
    for r in results:
        coords, _, is_b = gen_map[r["name"]]()
        r["_coords"] = coords
        r["_is_boundary"] = is_b

    out = os.path.join(RESULTS_DIR, "fig_lshape_graded_comparison.png")
    b_ls._plot_lshape_results(results, domain, len(cfg["seeds"]), out)
    print(f"Wrote {out}")


def replot_directors():
    data = _load_json("benchmark_director_strategies_2d.json")
    out = os.path.join(RESULTS_DIR, "fig_director_strategies_comparison.png")
    b_dir.plot_comparison(data["rect"], data["disk"], data["lshape"], len(data["config"]["seeds"]), out)
    print(f"Wrote {out}")


def replot_crossval():
    data = _load_json("benchmark_spatial_guided_2d.json")
    out = os.path.join(RESULTS_DIR, "fig_spatial_guided_crossval.png")
    b_cv.plot_crossval(data["rect"], data["disk"], data["lshape"], out)
    print(f"Wrote {out}")


def replot_h_refinement():
    data = _load_json("benchmark_h_refinement_2d.json")
    out = os.path.join(RESULTS_DIR, "fig_h_refinement_convergence.png")
    b_hr.plot_convergence(data["rect"], data["disk"], data["lshape"], out)
    print(f"Wrote {out}")


def replot_complex():
    data = _load_json("benchmark_complex_domains_2d.json")
    seed0 = data["seeds"][0]

    dom_sf = StarfishDomain2D(r0=1.0, amplitude=0.25, n_lobes=5)
    c_sf, v_sf, b_sf = generate_pds_repulsion_cloud(dom_sf, h=0.115, n_relax=12, director_mode="random", seed=seed0)
    sf = dict(data["starfish"])
    sf["sample_layout"] = (c_sf, v_sf, b_sf)
    sf["dom_obj"] = dom_sf

    dom_cx = EccentricCoaxDomain2D(r_outer=1.0, r_inner=0.35, offset=0.40)
    h_func = make_corner_spacing_func((0.875, 0.0), h_min=0.048, h_max=0.118, r_grad=0.90, power=1.2)
    c_cx, v_cx, b_cx = generate_pds_repulsion_cloud(dom_cx, h=0.118, h_func=h_func, n_relax=12, director_mode="random", seed=seed0)
    cx = dict(data["eccentric_coax"])
    cx["sample_layout"] = (c_cx, v_cx, b_cx)
    cx["dom_obj"] = dom_cx

    out = os.path.join(RESULTS_DIR, "fig_complex_domains_comparison.png")
    b_cx_mod.plot_results(sf, cx, out)
    print(f"Wrote {out}")


def main():
    replot_node_cloud_generators()
    replot_lshape()
    replot_directors()
    replot_crossval()
    replot_h_refinement()
    replot_complex()

    fnames = [
        "fig_node_cloud_generators_comparison_rect.png",
        "fig_node_cloud_generators_comparison_disk.png",
        "fig_lshape_graded_comparison.png",
        "fig_director_strategies_comparison.png",
        "fig_spatial_guided_crossval.png",
        "fig_h_refinement_convergence.png",
        "fig_complex_domains_comparison.png",
    ]
    for fn in fnames:
        shutil.copy2(os.path.join(RESULTS_DIR, fn), os.path.join(PAPER_DIR, fn))
    print(f"Copied {len(fnames)} figures to {PAPER_DIR}")


if __name__ == "__main__":
    main()
