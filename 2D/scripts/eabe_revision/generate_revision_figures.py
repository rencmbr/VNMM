#!/usr/bin/env python3
"""
generate_revision_figures.py
============================
Generate publication-quality vector PDF + 300-dpi PNG figures in
paper/VNMM2D-EABE/ directly from the verified Phase 1 JSON datasets.
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(THIS_DIR, "results")
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(THIS_DIR)))
PAPER_DIR = os.path.join(ROOT_DIR, "paper", "VNMM2D-EABE")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.linewidth": 0.9,
    "lines.linewidth": 2.0,
    "lines.markersize": 6.5,
})


def load_json(name):
    with open(os.path.join(RESULTS_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig, stem):
    pdf_path = os.path.join(PAPER_DIR, f"{stem}.pdf")
    png_path = os.path.join(PAPER_DIR, f"{stem}.png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Generated: {stem}.pdf / .png")


def make_fig1b_interface_jumps():
    exp3 = load_json("exp3_tangential_jumps_and_pec_trace.json")

    fig, ax = plt.subplots(1, 1, figsize=(6.8, 4.8))

    curves = exp3["part_a_jump_and_pec_quantification"]["curves"]
    slopes = exp3["part_a_jump_and_pec_quantification"]["slopes"]
    h_reg = [r["h_nom"] for r in curves["regular_p1"]]

    ax.loglog(h_reg, [r["mms"]["jump_tan_L2_rel"] * 100 for r in curves["regular_p1"]],
              "o-", color="#004488", label=fr"$\mathcal{{P}}^1$ Reg. MMS $J_t$ ($p={slopes['regular_p1']['mms_jump_tan_L2_rel']['p']:.2f}$)")
    ax.loglog(h_reg, [r["mms"]["jump_tan_L2_rel"] * 100 for r in curves["jitter25_p1"]],
              "s--", color="#BB2222", label=fr"$\mathcal{{P}}^1$ Jitter MMS $J_t$ ($p={slopes['jitter25_p1']['mms_jump_tan_L2_rel']['p']:.2f}$)")
    ax.loglog(h_reg, [r["mms"]["jump_tan_L2_rel"] * 100 for r in curves["regular_l1"]],
              "^:", color="#666666", label=fr"$\mathcal{{L}}^1$ Reg. MMS $J_t$ ($p={slopes['regular_l1']['mms_jump_tan_L2_rel']['p']:.2f}$)")
    ax.loglog(h_reg, [r["cavity"]["TE11"]["jump_tan_L2_rel"] * 100 for r in curves["regular_p1"]],
              "v-.", color="#117733", label=fr"$\mathcal{{P}}^1$ Reg. $\mathrm{{TE}}_{{11}}$ $J_t$ ($p={slopes['regular_p1']['TE11_jump_tan_L2_rel']['p']:.2f}$)")

    ax.set_ylim(0.35, 58)
    ax.set_xlabel(r"Nominal Nodal Spacing $h_{\mathrm{nom}}$ [m]")
    ax.set_ylabel(r"Relative Interface Tangential Jump $J_t$ (%)")
    ax.set_title(r"Interface Tangential Jumps $[[\hat{\mathbf{n}}\times \vec{E}^h]]$ Under Refinement", pad=8)
    ax.grid(True, which="both", ls="--", lw=0.5, alpha=0.55)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.5)

    save_fig(fig, "figura_interface_jumps_pec_eabe")


def make_fig2_mms_extended():
    exp2 = load_json("exp2_mms_extended.json")
    over = load_json("diag_mms_overintegrated.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    fig.subplots_adjust(wspace=0.30)

    # Panel (a): Regular grids N=9..45
    r_m = exp2["regular_p1_dimless_tol_hat_080"]
    r_o = over["regular_overint_rows"]
    r_l1 = exp2["regular_l1"]
    h = np.array([r["h_nom"] for r in r_m])

    s_o_L2 = over["regular_overint_slopes"]["err_L2_pct"]["all_8_9_to_45"]["p"]
    s_o_Hc = over["regular_overint_slopes"]["err_curl_pct"]["orig_6_9_to_29"]["p"]
    s_loc = over["regular_overint_slopes"]["local_interp_curl_pct"]["all_8_9_to_45"]["p"]

    ax1.loglog(h, [r["err_L2_pct"] for r in r_m], "o:", color="#6699CC", alpha=0.85,
               label=r"$\mathcal{P}^1$ $L^2$: Matched $(N{-}1,\,3{\times}3)$")
    ax1.loglog(h, [r["err_L2_pct"] for r in r_o], "o-", color="#004488",
               label=r"$\mathcal{P}^1$ $L^2$: Over-int. $(2(N{-}1),\,4{\times}4)$")
    ax1.loglog(h, [r["err_curl_pct"] for r in r_m], "s:", color="#EE99AA", alpha=0.9,
               label=r"$\mathcal{P}^1$ $H(\mathbf{curl})$: Matched $(N{-}1,\,3{\times}3)$")
    ax1.loglog(h, [r["err_curl_pct"] for r in r_o], "s-", color="#BB2222",
               label=r"$\mathcal{P}^1$ $H(\mathbf{curl})$: Over-int. $(2(N{-}1),\,4{\times}4)$")
    ax1.loglog(h, [r["local_interp_curl_pct"] for r in r_o], "^--", color="#117733",
               label=r"$\mathcal{P}^1$ Local Interp. Curl")
    ax1.loglog(h, [r["err_L2_pct"] for r in r_l1], "d-.", color="#555555",
               label=r"$\mathcal{L}^1$ Incomplete $L^2$ (stagnation)")

    ax1.set_xlabel(r"Nominal Spacing $h_{\mathrm{nom}}$ [m] ($N=9\dots 45$)")
    ax1.set_ylabel(r"Relative MMS Error (%)")
    ax1.set_title(r"(a) Regular Clouds: Quadrature vs. Local Rate", pad=8, fontsize=11.0)
    ax1.set_ylim(0.015, 65)
    ax1.grid(True, which="both", ls="--", lw=0.5, alpha=0.55)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.0)

    # Panel (b): 25% Jitter 5-seed mean +/- std (N=9..45)
    j_m = exp2["random_p1_5seed_summary"]
    j_o = over["jitter25_overint_summary"]
    hj = np.array([r["h_nom"] for r in j_m])
    s_j_loc = exp2["random_slopes"]["local_interp_curl_L2_pct"]["all_8_9_to_45"]["p"]
    s_j_L2_init = over["jitter25_overint_slopes"]["err_L2_pct_mean"]["orig_6_9_to_29"]["p"]
    s_j_Hc_fine = over["jitter25_overint_slopes"]["err_curl_pct_mean"]["fine_4_25_to_45"]["p"]

    ax2.errorbar(hj, [r["err_L2_pct_mean"] for r in j_o], yerr=[r["err_L2_pct_std"] for r in j_o],
                 fmt="o-", color="#004488", capsize=3,
                 label=r"Global $\mathcal{P}^1$ $L^2$")
    ax2.errorbar(hj, [r["err_curl_pct_mean"] for r in j_o], yerr=[r["err_curl_pct_std"] for r in j_o],
                 fmt="s-", color="#BB2222", capsize=3,
                 label=r"Global $\mathcal{P}^1$ $H(\mathbf{curl})$")
    ax2.errorbar(hj, [r["local_interp_curl_pct_mean"] for r in j_o], yerr=[0.0 for _ in j_o],
                 fmt="^--", color="#117733", capsize=3,
                 label=r"Local $\mathcal{P}^1$ Interp. Curl")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Nominal Spacing $h_{\mathrm{nom}}$ [m] ($N=9\dots 45$)")
    ax2.set_ylabel(r"5-Seed Mean Relative Error $\pm 1\sigma$ (%)")
    ax2.set_title(r"(b) 25% Random Clouds: Local $\mathcal{O}(h)$ vs. Plateau", pad=8, fontsize=11.0)
    ax2.set_ylim(1.0, 65)
    ax2.grid(True, which="both", ls="--", lw=0.5, alpha=0.55)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.1)

    save_fig(fig, "figura_mms_extended_eabe")


def make_fig3_mode_branches():
    exp4 = load_json("exp4_mode_branch_tracking.json")
    sw = [r for r in exp4["s_div_sweep"] if r["s_div"] <= 12.0]
    sw_j = [r for r in exp4["s_div_sweep_jitter25"] if r["s_div"] <= 12.0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    fig.subplots_adjust(wspace=0.30)

    # Panel (a): Eigenvalue branches vs s_div in [0.5, 12]
    sw_pos = [r for r in sw if r["s_div"] >= 0.5]
    sw_j_pos = [r for r in sw_j if r["s_div"] >= 0.5]
    sp = np.array([r["s_div"] for r in sw_pos])
    sp_j = np.array([r["s_div"] for r in sw_j_pos])

    groups_plot = [
        ("TE_{10} + TE_{01}", 0, "#004488", r"$\mathrm{TE}_{10}/\mathrm{TE}_{01}$ ($\lambda_{\mathrm{ex}}=1$)"),
        ("TE_{11}",           0, "#117733", r"$\mathrm{TE}_{11}$ ($\lambda_{\mathrm{ex}}=2$)"),
        ("TE_{20} + TE_{02}", 0, "#0088AA", r"$\mathrm{TE}_{20}/\mathrm{TE}_{02}$ ($\lambda_{\mathrm{ex}}=4$)"),
        ("TE_{21} + TE_{12}", 0, "#882255", r"$\mathrm{TE}_{21}/\mathrm{TE}_{12}$ ($\lambda_{\mathrm{ex}}=5$)"),
        ("TE_{22}",           0, "#AA7700", r"$\mathrm{TE}_{22}$ ($\lambda_{\mathrm{ex}}=8$)"),
        ("TE_{30} + TE_{03}", 1, "#663399", r"$\mathrm{TE}_{03}$ ($\lambda_{\mathrm{ex}}=9$, num. $10.32$)"),
    ]
    for grp, idx, col, lbl in groups_plot:
        ys = [r["tracked_groups"][grp]["lambdas"][idx] for r in sw_pos]
        ax1.plot(sp, ys, "o-", color=col, lw=1.5, ms=3.8, label=lbl)

    low_sp = [r["lowest_spur"] for r in sw_pos]
    low_sp_j = [r["lowest_nonphys_combined"] for r in sw_j_pos]
    ax1.plot(sp, low_sp, "D-", color="#BB2222", lw=2.2, ms=5.0, label=r"Lowest Spur. — Reg. ($\mu_1 = 2.0$)")
    ax1.plot(sp_j, low_sp_j, "^--", color="#D55E00", lw=2.1, ms=5.2, label=r"Lowest Spur. — 25% Jit. ($\mu_{1,h}\approx 1.4$)")
    ax1.plot(sp, 2.0 * sp, ":", color="#555555", lw=1.3, label=r"Continuum Theory ($\mu_1 s_{\mathrm{div}} = 2.0\,s_{\mathrm{div}}$)")
    ax1.axhspan(0, 10.5, color="#EEF4FA", alpha=0.65, zorder=0)
    ax1.axvline(5.5, color="#BB2222", ls=":", lw=1.3)
    ax1.text(5.65, 2.85, r"Reg. $\geq 5.5$", fontsize=8.0, color="#BB2222", fontweight="bold")
    ax1.axvline(10.0, color="#D55E00", ls=":", lw=1.3)
    ax1.text(10.12, 2.85, r"Jit. $\geq 10$", fontsize=8.0, color="#D55E00", fontweight="bold")

    ax1.set_xlim(0.2, 12.2)
    ax1.set_ylim(0, 25.0)
    ax1.set_xlabel(r"Divergence Penalty Parameter $s_{\mathrm{div}}$")
    ax1.set_ylabel(r"Discrete Eigenvalue $\lambda = k_c^2$")
    ax1.set_title(r"(a) Physical & Spurious Branches ($21\times 21$, Reg. vs. Jit.)", pad=8, fontsize=10.8)
    ax1.grid(True, ls="--", lw=0.5, alpha=0.55)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.1)

    # Panel (b): Mean kc error & Min MAC (Regular vs 25% Jitter)
    sw_trade = [r for r in exp4["s_div_sweep"] if 0.5 <= r["s_div"] <= 20.0]
    sw_j_trade = [r for r in exp4["s_div_sweep_jitter25"] if 1.0 <= r["s_div"] <= 20.0]
    st = [r["s_div"] for r in sw_trade]
    ekc = [r["mean_kc_err_pct"] for r in sw_trade]
    mmac = [r["min_mac_first10"] for r in sw_trade]

    st_j = [r["s_div"] for r in sw_j_trade]
    ekc_j = [r["mean_kc_err_pct"] for r in sw_j_trade]
    mmac_j = [r["min_mac_first10"] for r in sw_j_trade]

    ax2.plot(st, ekc, "o-", color="#004488", lw=1.8, ms=4.2, label=r"Mean $k_c$ Err. — Regular")
    ax2.plot(st_j, ekc_j, "^--", color="#0088AA", lw=1.8, ms=4.8, label=r"Mean $k_c$ Err. — 25% Jitter")
    ax2.axvspan(6.0, 10.0, color="#E8F5E9", alpha=0.65, label=r"Window $s_{\mathrm{div}} \in [6, 10]$")
    ax2.set_xlabel(r"Divergence Penalty Parameter $s_{\mathrm{div}}$")
    ax2.set_ylabel(r"Mean Physical Cutoff Error $k_c$ (%)", color="#004488")
    ax2.tick_params(axis="y", labelcolor="#004488")
    ax2.set_ylim(0, 21.5)
    ax2.grid(True, ls="--", lw=0.5, alpha=0.55)

    ax2_r = ax2.twinx()
    ax2_r.plot(st, mmac, "s-", color="#CC6600", lw=1.5, ms=4.0, label="Min MAC — Regular")
    ax2_r.plot(st_j, mmac_j, "d:", color="#882255", lw=1.7, ms=4.8, label="Min MAC — 25% Jitter")
    ax2_r.set_ylabel(r"Minimum Subspace MAC (Modes 1–10)", color="#882255")
    ax2_r.tick_params(axis="y", labelcolor="#882255")
    ax2_r.set_ylim(0.05, 1.07)

    ax2.set_title(r"(b) Accuracy–Purity Trade-Off ($21\times 21$, Reg. vs. Jit.)", pad=8, fontsize=10.8)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", bbox_to_anchor=(0.985, 0.02), frameon=True, framealpha=0.95, fontsize=6.9)

    save_fig(fig, "figura_mode_branches_sdiv_eabe")


def make_fig4a_multiseed_graded():
    exp5 = load_json("exp5_multiseed_and_graded_clouds.json")

    fig, ax = plt.subplots(1, 1, figsize=(6.8, 4.8))

    # 10-seed Square 25% Jitter (s_div=8.0) + Graded/Anisotropic markers
    s8 = exp5["part_a_cavity_10seeds"]["s_div_8"]
    r8 = exp5["part_a_cavity_10seeds"]["s_div_8_rate_stats"]["p_mean"]

    h_sq = np.array([r["h_nom"] for r in s8])
    ax.errorbar(h_sq, [r["mean_kc_err_mean"] for r in s8], yerr=[r["mean_kc_err_std"] for r in s8],
                fmt="o-", color="#004488", capsize=3,
                label=fr"10-Seed 25% Jit. ($s_{{\mathrm{{div}}}}=8$, $p={r8:.2f}$, clean $N\geq 29$)")

    # Plot spurious-free local_h graded & 3:1 anisotropic at s_div=8
    gb = {r["label"]: r for r in exp5["part_b_graded_and_anisotropic"]}
    ax.plot(np.pi / 24.0, gb["Graded_beta1.5_local_h"]["mean_kc_err_pct_s8"], "^", color="#117733", ms=7.5,
            label=r"Graded $\beta=1.5, h_{\mathrm{loc}}$ ($2.2\times$, sp=0)")
    ax.plot(np.pi / 34.0, gb["Graded_beta1.5_local_h_fine"]["mean_kc_err_pct_s8"], "^", color="#117733", ms=7.5)
    ax.plot(np.pi / 24.0, gb["Graded_beta2.0_local_h"]["mean_kc_err_pct_s8"], "v", color="#CC6600", ms=7.5,
            label=r"Graded $\beta=2.0, h_{\mathrm{loc}}$ ($3.46\times$, sp=0)")
    ax.plot(np.pi / np.sqrt(36 * 12), gb["Aniso_3to1_local_h"]["mean_kc_err_pct_s8"], "D", color="#882255", ms=7,
            label=r"Aniso. 3:1, $K_{\max}=24$ (sp=0)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.55, 28)
    ax.set_xlabel(r"Nominal Spacing $h_{\mathrm{nom}}$ [m]")
    ax.set_ylabel(r"Mean Cutoff Error $k_c$ (%)")
    ax.set_title(r"10-Seed Square & Graded/Anisotropic Clouds ($s_{\mathrm{div}}=8.0$)", pad=8, fontsize=10.8)
    ax.grid(True, which="both", ls="--", lw=0.5, alpha=0.55)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.0)

    save_fig(fig, "figura_multiseed_graded_eabe")


def make_fig4b_complex_geometries():
    exp6 = load_json("exp6_complex_geometry_and_sdiv_transfer.json")
    diag = load_json("diag_mms_and_circ.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): Non-square 2:1 rectangular cavity (s_div=6.0)
    r2_reg = exp6["rectangular_2to1"]["conv_regular"]
    r2_jit = exp6["rectangular_2to1"]["conv_jitter25_5seed"]
    p2r = exp6["rectangular_2to1"]["rate_regular"]["p"]
    p2j = exp6["rectangular_2to1"]["rate_jitter25"]["p"]
    h2 = [r["h_nom"] for r in r2_reg]

    ax1.loglog(h2, [r["mean_kc_err_pct"] for r in r2_reg], "o-", color="#004488",
               label=fr"Regular Grid ($p={p2r:.2f}$, all 0 spur)")
    ax1.errorbar(h2, [r["mean_kc_err_mean"] for r in r2_jit], yerr=[r["mean_kc_err_std"] for r in r2_jit],
                 fmt="s--", color="#BB2222", capsize=3,
                 label=fr"25% Jitter 5-Seed ($p={p2j:.2f}$, 0 spur $N_x\geq 41$)")
    ax1.set_xlabel(r"Nominal Spacing $h_{\mathrm{nom}}$ [m]")
    ax1.set_ylabel(r"Mean Cutoff Error $k_c$ (%)")
    ax1.set_title(r"(a) 2:1 Rectangular Cavity ($\mu_1=5.0, s_{\mathrm{div}}=6.0$)", pad=8, fontsize=11.0)
    ax1.grid(True, which="both", ls="--", lw=0.5, alpha=0.55)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.0)

    # Panel (b): Circular PEC cavity (R=1.0)
    c_reg = exp6["circular_unit_disk"]["conv_regular"]
    c_jit = exp6["circular_unit_disk"]["conv_jitter20_5seed"]
    c_s10_reg = diag["circ_s10_reg"]
    pcr = exp6["circular_unit_disk"]["rate_regular"]["p"]
    pcj = exp6["circular_unit_disk"]["rate_jitter20"]["p"]
    hc = [r["h_r"] for r in c_reg]

    ax2.loglog(hc, [r["mean_kc_err_pct"] for r in c_reg], "o-", color="#004488",
               label=fr"Reg. $s_{{\mathrm{{div}}}}=6$ ($p={pcr:.2f}$, 1 spur $<28.4$)")
    ax2.errorbar(hc, [r["mean_kc_err_mean"] for r in c_jit], yerr=[r["mean_kc_err_std"] for r in c_jit],
                 fmt="s--", color="#BB2222", capsize=3,
                 label=fr"20% Jit. 5-Seed $s_{{\mathrm{{div}}}}=6$ ($p={pcj:.2f}$)")
    ax2.loglog(hc, [r["mean_kc_err_pct"] for r in c_s10_reg], "^-.", color="#117733",
               label=r"Reg. $s_{\mathrm{div}}=10$ (0 spur for $N_r\geq 12$)")

    # Inset: Continuous curved PEC trace error for TE11
    ax2_ins = inset_axes(ax2, width="100%", height="100%",
                         bbox_to_anchor=(0.10, 0.59, 0.37, 0.35), bbox_transform=ax2.transAxes)
    ax2_ins.loglog(hc, [r["pec_trace_te11_rel"] * 100 for r in c_reg], "o-", color="#0088AA", ms=4, label="Reg.")
    ax2_ins.loglog(hc, [r["pec_trace_te11_rel_seed0"] * 100 for r in c_jit], "s--", color="#882255", ms=4, label="Jit.")
    ax2_ins.set_title(r"Curved $\Gamma_{\mathrm{PEC}}$ Trace (%)", fontsize=7.5, fontweight="bold")
    ax2_ins.tick_params(labelsize=6.5)
    ax2_ins.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    ax2_ins.grid(True, which="both", ls="--", lw=0.4, alpha=0.5)
    ax2_ins.legend(loc="lower right", fontsize=6.4, frameon=True)

    ax2.set_ylim(0.5, 130)
    ax2.set_xlabel(r"Radial Spacing $h_r = R/N_r$ [m]")
    ax2.set_ylabel(r"Mean Cutoff Error $k_c$ (%)")
    ax2.set_title(r"(b) Curved Circular Cavity ($\mu_1 \approx 5.78, R=1$)", pad=8, fontsize=11.0)
    ax2.grid(True, which="both", ls="--", lw=0.5, alpha=0.55)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.8)

    save_fig(fig, "figura_complex_geometries_eabe")


def make_fig5_vnmm_vs_fem():
    exp7 = load_json("exp7_cost_benchmark_vnmm_vs_efem.json")
    lv = exp7["levels"]

    dofs_ef = [x["efem"]["dofs"] for x in lv]
    err_ef = [x["efem"]["mean_kc_err_pct"] for x in lv]
    tt_ef = [x["efem"]["t_total_s"] for x in lv]
    mem_ef = [x["efem"]["peak_tracemalloc_MB"] for x in lv]

    dofs_vr = [x["vnmm_regular"]["dofs"] for x in lv]
    err_vr = [x["vnmm_regular"]["mean_kc_err_pct"] for x in lv]
    tt_vr = [x["vnmm_regular"]["t_total_s"] for x in lv]
    tsol_vr = [x["vnmm_regular"]["t_solve_s"] for x in lv]
    mem_vr = [x["vnmm_regular"]["peak_tracemalloc_MB"] for x in lv]

    err_vj = [x["vnmm_jitter25"]["mean_kc_err_pct"] for x in lv]
    tt_vj = [x["vnmm_jitter25"]["t_total_s"] for x in lv]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    fig.subplots_adjust(wspace=0.30)

    ax1.loglog(dofs_ef, err_ef, "^-", color="#117733", ms=7, label=r"Whitney Edge FEM (1 DoF/edge, 4.9 nnz/row)")
    ax1.loglog(dofs_vr, err_vr, "o-", color="#004488", ms=6.5, label=r"VNMM $\mathcal{P}^1$ Reg. ($s_{\mathrm{div}}=6$, 20.2 nnz/row)")
    ax1.loglog(dofs_vr, err_vj, "s--", color="#BB2222", ms=6, label=r"VNMM $\mathcal{P}^1$ 25% Jit. ($s_{\mathrm{div}}=8$, 22.2 nnz/row)")
    ax1.set_ylim(0.025, 24)
    ax1.set_xlabel(r"Active Interior Degrees of Freedom ($N_{\mathrm{DoF}}$)")
    ax1.set_ylabel(r"Mean Cutoff Wavenumber Error $k_c$ (%)")
    ax1.set_title(r"(a) Accuracy vs. $N_{\mathrm{DoF}}$: Edge FEM vs. VNMM", pad=8, fontsize=11.0)
    ax1.grid(True, which="both", ls="--", lw=0.5, alpha=0.55)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.0)

    ax2.loglog(tt_ef, err_ef, "^-", color="#117733", ms=7, label=f"Edge FEM Total Time ({tt_ef[-1]:.2f}s, {mem_ef[-1]:.1f} MB at {dofs_ef[-1]})")
    ax2.loglog(tt_vr, err_vr, "o-", color="#004488", ms=6.5, label=f"VNMM Reg. ($s_{{\\mathrm{{div}}}}=6$, {tt_vr[-1]:.2f}s, solve {tsol_vr[-1]:.3f}s, {mem_vr[-1]:.1f} MB)")
    ax2.loglog(tt_vj, err_vj, "s--", color="#BB2222", ms=6, label=f"VNMM 25% Jit. ($s_{{\\mathrm{{div}}}}=8$, {tt_vj[-1]:.2f}s at {dofs_vr[-1]})")
    ax2.loglog(tsol_vr, err_vr, "o:", color="#0088AA", lw=1.5, ms=5, label=r"VNMM Eigensolver (eigsh) Time Only")

    ax2.set_ylim(0.010, 24)
    ax2.set_xlabel(r"Wall-Clock Runtime [s]")
    ax2.set_ylabel(r"Mean Cutoff Wavenumber Error $k_c$ (%)")
    ax2.set_title(r"(b) Accuracy–Cost Pareto: Total Time & Solve Cost", pad=8, fontsize=11.0)
    ax2.grid(True, which="both", ls="--", lw=0.5, alpha=0.55)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=7.6)

    save_fig(fig, "figura_convergencia_vnmm_vs_fem")


if __name__ == "__main__":
    make_fig1b_interface_jumps()
    make_fig2_mms_extended()
    make_fig3_mode_branches()
    make_fig4a_multiseed_graded()
    make_fig4b_complex_geometries()
    make_fig5_vnmm_vs_fem()
    print("All 6 revision figure pairs successfully generated.")
