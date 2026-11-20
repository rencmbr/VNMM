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


def make_fig1_quadrature_and_jumps():
    exp1 = load_json("exp1_quadrature_convergence.json")
    exp3 = load_json("exp3_tangential_jumps_and_pec_trace.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): Quadrature convergence on fixed 21x21 cloud
    reg = [r for r in exp1["regular_quadrature_convergence"] if r["mean_lambda_diff_vs_ref_pct"] > 0]
    jit = [r for r in exp1["jitter_quadrature_convergence"] if r["mean_lambda_diff_vs_ref_pct"] > 0]

    # Sort regular by Ng and separate odd rules on 20x20 cells vs even/non-matched rules
    reg_even = sorted([r for r in reg if not (r["nc"] == 20 and r["p"] in (3, 5))], key=lambda x: x["n_gauss"])
    reg_odd20 = [r for r in reg if (r["nc"] == 20 and r["p"] in (3, 5))]
    jit_s = sorted(jit, key=lambda x: x["n_gauss"])

    ax1.loglog([r["n_gauss"] for r in reg_even], [r["mean_lambda_diff_vs_ref_pct"] for r in reg_even],
               "o-", color="#004488", label=r"Regular $21\times 21$ (even / off-lattice rules)")
    ax1.loglog([r["n_gauss"] for r in reg_odd20], [r["mean_lambda_diff_vs_ref_pct"] for r in reg_odd20],
               "D", color="#CC6600", ms=8, zorder=5, label=r"Regular $20\times 20$ odd rule ($3{\times}3, 5{\times}5$ ties)")
    ax1.loglog([r["n_gauss"] for r in jit_s], [r["mean_lambda_diff_vs_ref_pct"] for r in jit_s],
               "s--", color="#BB2222", label=r"25% Jitter $21\times 21$ (all $N_{\mathrm{null}}=0$)")

    # Annotate key points cleanly
    p_base = [r for r in reg_odd20 if r["p"] == 3][0]
    ax1.annotate(f"Baseline (20x20, 3x3)\n2.35% vs ref (3.96% ana)",
                 xy=(p_base["n_gauss"], p_base["mean_lambda_diff_vs_ref_pct"]),
                 xytext=(1500, 12.0), fontsize=8.3, color="#994400",
                 arrowprops=dict(arrowstyle="->", color="#994400", lw=1.0))
    p_fine = [r for r in reg_even if r["nc"] == 60][0]
    ax1.annotate(f"(60x60, 4x4)\n0.13% diff",
                 xy=(p_fine["n_gauss"], p_fine["mean_lambda_diff_vs_ref_pct"]),
                 xytext=(17000, 0.28), fontsize=8.3, color="#004488",
                 arrowprops=dict(arrowstyle="->", color="#004488", lw=1.0))

    ax1.set_xlabel(r"Total Gauss Quadrature Points ($N_g$)")
    ax1.set_ylabel(r"Mean Eigenvalue Diff. vs. Reference (%)")
    ax1.set_title("(a) Quadrature Convergence at Fixed 21x21 Cloud", pad=8)
    ax1.grid(True, which="both", ls="--", lw=0.5, alpha=0.55)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95)

    # Panel (b): Tangential jumps & PEC continuous trace
    curves = exp3["part_a_jump_and_pec_quantification"]["curves"]
    slopes = exp3["part_a_jump_and_pec_quantification"]["slopes"]
    h_reg = [r["h_nom"] for r in curves["regular_p1"]]

    ax2.loglog(h_reg, [r["mms"]["jump_tan_L2_rel"] * 100 for r in curves["regular_p1"]],
               "o-", color="#004488", label=fr"$\mathcal{{P}}^1$ Reg. MMS $J_t$ ($p={slopes['regular_p1']['mms_jump_tan_L2_rel']['p']:.2f}$)")
    ax2.loglog(h_reg, [r["mms"]["jump_tan_L2_rel"] * 100 for r in curves["jitter25_p1"]],
               "s--", color="#BB2222", label=fr"$\mathcal{{P}}^1$ Jitter MMS $J_t$ ($p={slopes['jitter25_p1']['mms_jump_tan_L2_rel']['p']:.2f}$)")
    ax2.loglog(h_reg, [r["mms"]["jump_tan_L2_rel"] * 100 for r in curves["regular_l1"]],
               "^:", color="#666666", label=fr"$\mathcal{{L}}^1$ Reg. MMS $J_t$ ($p={slopes['regular_l1']['mms_jump_tan_L2_rel']['p']:.2f}$)")
    ax2.loglog(h_reg, [r["cavity"]["TE11"]["jump_tan_L2_rel"] * 100 for r in curves["regular_p1"]],
               "v-.", color="#117733", label=fr"$\mathcal{{P}}^1$ Reg. $\mathrm{{TE}}_{{11}}$ $J_t$ ($p={slopes['regular_p1']['TE11_jump_tan_L2_rel']['p']:.2f}$)")
    ax2.loglog(h_reg, [r["mms"]["pec_trace_L2_rel"] * 100 for r in curves["regular_p1"]],
               "P-", color="#0088AA", lw=1.6, label=fr"$\mathcal{{P}}^1$ Reg. PEC Trace $\varepsilon_{{\mathrm{{PEC}}}}$ ($p={slopes['regular_p1']['mms_pec_trace_L2_rel']['p']:.2f}$)")
    ax2.loglog(h_reg, [r["mms"]["pec_trace_L2_rel"] * 100 for r in curves["regular_l1"]],
               "x:", color="#882255", lw=1.6, label=fr"$\mathcal{{L}}^1$ Reg. PEC Trace ($p={slopes['regular_l1']['mms_pec_trace_L2_rel']['p']:.2f}$)")

    ax2.set_xlabel(r"Nominal Nodal Spacing $h_{\mathrm{nom}}$ [m]")
    ax2.set_ylabel(r"Relative Interface Jump / PEC Trace Error (%)")
    ax2.set_title(r"(b) Interface Jumps $[[\hat{\mathbf{n}}\times \vec{E}^h]]$ and Continuous PEC Trace", pad=8)
    ax2.grid(True, which="both", ls="--", lw=0.5, alpha=0.55)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.0)

    save_fig(fig, "figura_quadrature_and_jumps_eabe")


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
               label=r"$\mathcal{P}^1$ Matched $3{\times}3$ $L^2$")
    ax1.loglog(h, [r["err_L2_pct"] for r in r_o], "o-", color="#004488",
               label=fr"$\mathcal{{P}}^1$ Over-int. $2(N-1)$ $L^2$ ($p={s_o_L2:.2f}$)")
    ax1.loglog(h, [r["err_curl_pct"] for r in r_m], "s:", color="#EE99AA", alpha=0.9,
               label=r"$\mathcal{P}^1$ Matched $3{\times}3$ $H(\mathbf{curl})$ (aliasing)")
    ax1.loglog(h, [r["err_curl_pct"] for r in r_o], "s-", color="#BB2222",
               label=fr"$\mathcal{{P}}^1$ Over-int. $H(\mathbf{{curl}})$ ($p={s_o_Hc:.2f}$ on 9..29)")
    ax1.loglog(h, [r["local_interp_curl_pct"] for r in r_o], "^--", color="#117733",
               label=fr"$\mathcal{{P}}^1$ Local Interp. Curl ($p={s_loc:.2f}$)")
    ax1.loglog(h, [r["err_L2_pct"] for r in r_l1], "d-.", color="#555555",
               label=r"$\mathcal{L}^1$ Incomplete $L^2$ (stagnation)")

    ax1.set_xlabel(r"Nominal Spacing $h_{\mathrm{nom}}$ [m] ($N=9\dots 45$)")
    ax1.set_ylabel(r"Relative MMS Error (%)")
    ax1.set_title(r"(a) Regular Clouds: Quadrature vs. Local Rate", pad=8, fontsize=11.0)
    ax1.set_ylim(0.015, 65)
    ax1.grid(True, which="both", ls="--", lw=0.5, alpha=0.55)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=7.8)

    # Panel (b): 25% Jitter 5-seed mean +/- std (N=9..45)
    j_m = exp2["random_p1_5seed_summary"]
    j_o = over["jitter25_overint_summary"]
    hj = np.array([r["h_nom"] for r in j_m])
    s_j_loc = exp2["random_slopes"]["local_interp_curl_L2_pct"]["all_8_9_to_45"]["p"]
    s_j_L2_init = over["jitter25_overint_slopes"]["err_L2_pct_mean"]["orig_6_9_to_29"]["p"]
    s_j_Hc_fine = over["jitter25_overint_slopes"]["err_curl_pct_mean"]["fine_4_25_to_45"]["p"]

    ax2.errorbar(hj, [r["err_L2_pct_mean"] for r in j_o], yerr=[r["err_L2_pct_std"] for r in j_o],
                 fmt="o-", color="#004488", capsize=3,
                 label=fr"Global $L^2$ ($p={s_j_L2_init:.2f}$ on 9..29; plateau $\approx 2.35\%$)")
    ax2.errorbar(hj, [r["err_curl_pct_mean"] for r in j_o], yerr=[r["err_curl_pct_std"] for r in j_o],
                 fmt="s-", color="#BB2222", capsize=3,
                 label=fr"Global $H(\mathbf{{curl}})$ ($p={s_j_Hc_fine:.2f}$ on 25..45; $\approx 15.8\%$)")
    ax2.errorbar(hj, [r["local_interp_curl_pct_mean"] for r in j_o], yerr=[0.0 for _ in j_o],
                 fmt="^--", color="#117733", capsize=3,
                 label=fr"Local $\mathcal{{P}}^1$ Interp. Curl ($p={s_j_loc:.2f}$, no plateau)")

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
    s_vals = np.array([r["s_div"] for r in sw])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): Eigenvalue branches vs s_div in [0.25, 12]
    sw_pos = [r for r in sw if r["s_div"] >= 0.5]
    sp = np.array([r["s_div"] for r in sw_pos])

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
        ax1.plot(sp, ys, "o-", color=col, lw=1.6, ms=4, label=lbl)

    low_sp = [r["lowest_spur"] for r in sw_pos]
    ax1.plot(sp, low_sp, "D-", color="#BB2222", lw=2.3, ms=5.5, label=r"Lowest Spurious ($R_{\mathrm{div}} > 50\%$)")
    ax1.plot(sp, 2.0 * sp, "--", color="#555555", lw=1.3, label=r"Continuum Theory ($\mu_1 s_{\mathrm{div}} = 2.0\,s_{\mathrm{div}}$)")
    ax1.axhspan(0, 10.5, color="#EEF4FA", alpha=0.65, zorder=0)
    ax1.axvline(5.5, color="#BB2222", ls=":", lw=1.3)
    ax1.text(5.7, 1.3, r"Clean band ($s_{\mathrm{div}}\geq 5.5$)", fontsize=8.3, color="#BB2222")

    ax1.set_xlim(0.2, 12.2)
    ax1.set_ylim(0, 25.0)
    ax1.set_xlabel(r"Divergence Penalty Parameter $s_{\mathrm{div}}$")
    ax1.set_ylabel(r"Discrete Eigenvalue $\lambda = k_c^2$")
    ax1.set_title(r"(a) MAC-Tracked Physical & Spurious Branches ($21\times 21$)", pad=8)
    ax1.grid(True, ls="--", lw=0.5, alpha=0.55)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.6)

    # Panel (b): Mean kc error & Min MAC + Hellmann-Feynman bar inset
    sw_trade = [r for r in exp4["s_div_sweep"] if 0.5 <= r["s_div"] <= 20.0]
    st = [r["s_div"] for r in sw_trade]
    ekc = [r["mean_kc_err_pct"] for r in sw_trade]
    mmac = [r["min_mac_first10"] for r in sw_trade]

    ax2.plot(st, ekc, "o-", color="#004488", label=r"Mean Physical $k_c$ Error (%)")
    ax2.axvspan(6.0, 10.0, color="#E8F5E9", alpha=0.7, label=r"Operating Window $s_{\mathrm{div}} \in [6, 10]$")
    ax2.set_xlabel(r"Divergence Penalty Parameter $s_{\mathrm{div}}$")
    ax2.set_ylabel(r"Mean Physical Cutoff Error $k_c$ (%)", color="#004488")
    ax2.tick_params(axis="y", labelcolor="#004488")
    ax2.set_ylim(0, 12.2)
    ax2.grid(True, ls="--", lw=0.5, alpha=0.55)

    ax2_r = ax2.twinx()
    ax2_r.plot(st, mmac, "s--", color="#CC6600", lw=1.7, ms=4.5, label="Min Subspace MAC (Modes 1–10)")
    ax2_r.set_ylabel(r"Minimum Subspace MAC", color="#CC6600")
    ax2_r.tick_params(axis="y", labelcolor="#CC6600")
    ax2_r.set_ylim(0.70, 1.04)

    ax2.set_title(r"(b) Accuracy–Purity Trade-Off and $d\lambda_j / ds_{\mathrm{div}}$ ($s_{\mathrm{div}}=6$)", pad=8, fontsize=11.0)

    # Inset placed below MAC~0.99 curve and above low-s_div kc curve
    det = exp4["detailed_modes_at_s_div_6"]
    ax_ins = inset_axes(ax2, width="100%", height="100%",
                        bbox_to_anchor=(0.14, 0.37, 0.39, 0.34), bbox_transform=ax2.transAxes)
    m_nums = [d["mode_num"] for d in det]
    hf = [d["d_lambda_d_sdiv"] for d in det]
    ax_ins.bar(m_nums, hf, color="#004488", alpha=0.85)
    ax_ins.set_xticks(m_nums)
    ax_ins.set_xticklabels([str(m) for m in m_nums], fontsize=7)
    ax_ins.tick_params(axis="y", labelsize=7)
    ax_ins.set_title(r"$d\lambda_j/ds_{\mathrm{div}}$ at $s_{\mathrm{div}}=6$", fontsize=7.8, fontweight="bold")
    ax_ins.set_xlabel("Mode #", fontsize=7.2)
    ax_ins.grid(True, axis="y", ls="--", lw=0.4, alpha=0.5)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, framealpha=0.95, fontsize=7.7)

    save_fig(fig, "figura_mode_branches_sdiv_eabe")


def make_fig4_complex_geometries():
    exp5 = load_json("exp5_multiseed_and_graded_clouds.json")
    exp6 = load_json("exp6_complex_geometry_and_sdiv_transfer.json")
    diag = load_json("diag_mms_and_circ.json")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.7))
    fig.subplots_adjust(wspace=0.27)

    # Panel (a): 10-seed Square 25% Jitter + Graded/Anisotropic markers
    s6 = exp5["part_a_cavity_10seeds"]["s_div_6"]
    s8 = exp5["part_a_cavity_10seeds"]["s_div_8"]
    r6 = exp5["part_a_cavity_10seeds"]["s_div_6_rate_stats"]["p_mean"]
    r8 = exp5["part_a_cavity_10seeds"]["s_div_8_rate_stats"]["p_mean"]

    h_sq = np.array([r["h_nom"] for r in s6])
    ax1.errorbar(h_sq, [r["mean_kc_err_mean"] for r in s6], yerr=[r["mean_kc_err_std"] for r in s6],
                 fmt="s--", color="#CC6600", capsize=3,
                 label=fr"$s_{{\mathrm{{div}}}}=6.0$ ($p={r6:.2f}$, spur10=1 on some seeds)")
    ax1.errorbar(h_sq, [r["mean_kc_err_mean"] for r in s8], yerr=[r["mean_kc_err_std"] for r in s8],
                 fmt="o-", color="#004488", capsize=3,
                 label=fr"$s_{{\mathrm{{div}}}}=8.0$ ($p={r8:.2f}$, 10/10 spur-free $N\geq 29$)")

    # Plot local_h graded & 3:1 anisotropic at s_div=8
    gb = {r["label"]: r for r in exp5["part_b_graded_and_anisotropic"]}
    ax1.plot(np.pi / 24.0, gb["Graded_beta1.5_local_h"]["mean_kc_err_pct_s8"], "^", color="#117733", ms=7.5,
             label=r"Graded $\beta=1.5, h_{\mathrm{loc}}$ ($s_8$, sp=0)")
    ax1.plot(np.pi / 34.0, gb["Graded_beta1.5_local_h_fine"]["mean_kc_err_pct_s8"], "^", color="#117733", ms=7.5)
    ax1.plot(np.pi / np.sqrt(36 * 12), gb["Aniso_3to1_local_h"]["mean_kc_err_pct_s8"], "D", color="#882255", ms=7,
             label=r"Aniso. 3:1, $K_{\max}=24$ ($s_8$, sp=0)")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_ylim(0.52, 28)
    ax1.set_xlabel(r"Nominal Spacing $h_{\mathrm{nom}}$ [m]")
    ax1.set_ylabel(r"Mean Cutoff Error $k_c$ (%)")
    ax1.set_title("(a) 10-Seed Square & Graded/Aniso Clouds", pad=8, fontsize=11.0)
    ax1.grid(True, which="both", ls="--", lw=0.5, alpha=0.55)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.4)

    # Panel (b): Non-square 2:1 rectangular cavity (s_div=6.0)
    r2_reg = exp6["rectangular_2to1"]["conv_regular"]
    r2_jit = exp6["rectangular_2to1"]["conv_jitter25_5seed"]
    p2r = exp6["rectangular_2to1"]["rate_regular"]["p"]
    p2j = exp6["rectangular_2to1"]["rate_jitter25"]["p"]
    h2 = [r["h_nom"] for r in r2_reg]

    ax2.loglog(h2, [r["mean_kc_err_pct"] for r in r2_reg], "o-", color="#004488",
               label=fr"Regular Grid ($p={p2r:.2f}$, all 0 spur)")
    ax2.errorbar(h2, [r["mean_kc_err_mean"] for r in r2_jit], yerr=[r["mean_kc_err_std"] for r in r2_jit],
                 fmt="s--", color="#BB2222", capsize=3,
                 label=fr"25% Jitter 5-Seed ($p={p2j:.2f}$, 0 spur $N_x\geq 41$)")
    ax2.set_xlabel(r"Nominal Spacing $h_{\mathrm{nom}}$ [m]")
    ax2.set_ylabel(r"Mean Cutoff Error $k_c$ (%)")
    ax2.set_title(r"(b) 2:1 Rectangular Cavity ($\mu_1=5.0, s_{\mathrm{div}}=6.0$)", pad=8)
    ax2.grid(True, which="both", ls="--", lw=0.5, alpha=0.55)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.0)

    # Panel (c): Circular PEC cavity (R=1.0)
    c_reg = exp6["circular_unit_disk"]["conv_regular"]
    c_jit = exp6["circular_unit_disk"]["conv_jitter20_5seed"]
    c_s10_reg = diag["circ_s10_reg"]
    c_s10_jit = diag["circ_s10_jit0"]
    pcr = exp6["circular_unit_disk"]["rate_regular"]["p"]
    pcj = exp6["circular_unit_disk"]["rate_jitter20"]["p"]
    hc = [r["h_r"] for r in c_reg]

    ax3.loglog(hc, [r["mean_kc_err_pct"] for r in c_reg], "o-", color="#004488",
               label=fr"Reg. $s_{{\mathrm{{div}}}}=6$ ($p={pcr:.2f}$, 1 spur $<28.4$)")
    ax3.errorbar(hc, [r["mean_kc_err_mean"] for r in c_jit], yerr=[r["mean_kc_err_std"] for r in c_jit],
                 fmt="s--", color="#BB2222", capsize=3,
                 label=fr"20% Jit. 5-Seed $s_{{\mathrm{{div}}}}=6$ ($p={pcj:.2f}$)")
    ax3.loglog(hc, [r["mean_kc_err_pct"] for r in c_s10_reg], "^-.", color="#117733",
               label=r"Reg. $s_{\mathrm{div}}=10$ (0 spur for $N_r\geq 12$)")

    # Inset: Continuous curved PEC trace error for TE11
    ax3_ins = inset_axes(ax3, width="100%", height="100%",
                         bbox_to_anchor=(0.12, 0.56, 0.42, 0.35), bbox_transform=ax3.transAxes)
    ax3_ins.loglog(hc, [r["pec_trace_te11_rel"] * 100 for r in c_reg], "o-", color="#0088AA", ms=4, label="Reg.")
    ax3_ins.loglog(hc, [r["pec_trace_te11_rel_seed0"] * 100 for r in c_jit], "s--", color="#882255", ms=4, label="Jit.")
    ax3_ins.set_title(r"Curved $\Gamma_{\mathrm{PEC}}$ Trace (%)", fontsize=7.5, fontweight="bold")
    ax3_ins.tick_params(labelsize=6.5)
    ax3_ins.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    ax3_ins.grid(True, which="both", ls="--", lw=0.4, alpha=0.5)
    ax3_ins.legend(loc="lower right", fontsize=6.4, frameon=True)

    ax3.set_ylim(0.5, 95)
    ax3.set_xlabel(r"Radial Spacing $h_r = R/N_r$ [m]")
    ax3.set_ylabel(r"Mean Cutoff Error $k_c$ (%)")
    ax3.set_title(r"(c) Curved Circular Cavity ($\mu_1 \approx 5.78, R=1$)", pad=8, fontsize=11.0)
    ax3.grid(True, which="both", ls="--", lw=0.5, alpha=0.55)
    ax3.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.4)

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
    ax1.loglog(dofs_vr, err_vr, "o-", color="#004488", ms=6.5, label=r"VNMM $\mathcal{P}^1$ Regular (1 DoF/node, 20.2 nnz/row)")
    ax1.loglog(dofs_vr, err_vj, "s--", color="#BB2222", ms=6, label=r"VNMM $\mathcal{P}^1$ 25% Jitter (22.2 nnz/row)")
    ax1.set_ylim(0.025, 18)
    ax1.set_xlabel(r"Active Interior Degrees of Freedom ($N_{\mathrm{DoF}}$)")
    ax1.set_ylabel(r"Mean Cutoff Wavenumber Error $k_c$ (%)")
    ax1.set_title(r"(a) Accuracy vs. $N_{\mathrm{DoF}}$: Edge FEM vs. VNMM", pad=8, fontsize=11.0)
    ax1.grid(True, which="both", ls="--", lw=0.5, alpha=0.55)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.1)

    ax2.loglog(tt_ef, err_ef, "^-", color="#117733", ms=7, label=f"Edge FEM Total Time ({tt_ef[-1]:.2f}s, {mem_ef[-1]:.1f} MB at {dofs_ef[-1]})")
    ax2.loglog(tt_vr, err_vr, "o-", color="#004488", ms=6.5, label=f"VNMM Reg. Total ({tt_vr[-1]:.2f}s, solve {tsol_vr[-1]:.3f}s, {mem_vr[-1]:.1f} MB)")
    ax2.loglog(tt_vj, err_vj, "s--", color="#BB2222", ms=6, label=f"VNMM 25% Jit. Total ({tt_vj[-1]:.2f}s at {dofs_vr[-1]})")
    ax2.loglog(tsol_vr, err_vr, "o:", color="#0088AA", lw=1.5, ms=5, label=r"VNMM Eigensolver (eigsh) Time Only")

    ax2.set_ylim(0.015, 18)
    ax2.set_xlabel(r"Wall-Clock Runtime [s]")
    ax2.set_ylabel(r"Mean Cutoff Wavenumber Error $k_c$ (%)")
    ax2.set_title(r"(b) Accuracy–Cost Pareto: Total Time & Solve Cost", pad=8, fontsize=11.0)
    ax2.grid(True, which="both", ls="--", lw=0.5, alpha=0.55)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.0)

    save_fig(fig, "figura_convergencia_vnmm_vs_fem")


if __name__ == "__main__":
    make_fig1_quadrature_and_jumps()
    make_fig2_mms_extended()
    make_fig3_mode_branches()
    make_fig4_complex_geometries()
    make_fig5_vnmm_vs_fem()
    print("All 5 revision figure pairs successfully generated.")
