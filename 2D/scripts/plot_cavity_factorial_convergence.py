"""
Publication-grade single-panel convergence plot for Section 4.4:
  Spatial Convergence under Nodal Refinement on the Bimaterial Dielectric Cavity
  (Random interior directors theta_i ~ U(0, 2pi), 5 seeds).

Shows log-log 6-mode mean relative error in k_c (%) vs. spacing h / nodes N
for Regular (eta=0%) and Perturbed (eta=25%) clouds under
s_div(h) = max(6.0, 6.0 * h0 / h) in {6, 6, 12}, with O(h) and O(h^2) slopes.

Reads verified results from:
  optionB_sdiv_scaling_results.json
"""

import json
import os
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

JSON_PATH = Path(r"C:\Users\DELL\.gemini\antigravity\brain\a3134df3-a717-4de7-93da-9b58b1d1574f\scratch\optionB_sdiv_scaling_results.json")
OUT_REPO = Path(__file__).resolve().parents[2] / "paper" / "VNMM2D-Multimateriais" / "figures" / "VNMM_Cavity_Factorial_Convergence.png"
OUT_ART = Path(r"C:\Users\DELL\.gemini\antigravity\brain\a3134df3-a717-4de7-93da-9b58b1d1574f\figures\VNMM_Cavity_Factorial_Convergence.png")


def main():
    hs = np.array([np.pi / 12.0, np.pi / 24.0, np.pi / 48.0])
    sdiv_map = {"12": "6.0", "24": "6.0", "48": "12.0"}

    if JSON_PATH.exists():
        raw = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        series = {}
        for ckey in ["C", "D"]:
            kc, std = [], []
            for nc in ["12", "24", "48"]:
                sd = sdiv_map[nc]
                filt = "R05" if (ckey == "D" and nc == "48") else "R10"
                d = raw[ckey]["levels"][nc]["sdiv"][sd][filt]
                kc.append(d["mean6_kc"])
                std.append(d["std6_kc"])
            kc = np.array(kc)
            std = np.array(std)
            r_glob = float(np.log2(kc[0] / kc[2]) / 2.0)
            series[ckey] = {"kc": kc, "std": std, "r_glob": r_glob}
            print(f"Case {ckey}: mean6={np.round(kc, 2)}, std={np.round(std, 2)}, global_rate={r_glob:.2f}")
    else:
        # Exact verified values from Table tab:factorial_conv in Artigo_VNMM_Multimateriais.tex
        fallback = {
            "C": (np.array([27.78, 2.36, 0.80]), np.array([3.74, 0.10, 0.06])),
            "D": (np.array([21.79, 2.42, 0.90]), np.array([11.32, 0.17, 0.06])),
        }
        series = {}
        for ckey, (kc, std) in fallback.items():
            r_glob = float(np.log2(kc[0] / kc[2]) / 2.0)
            series[ckey] = {"kc": kc, "std": std, "r_glob": r_glob}
            print(f"Case {ckey} (table fallback): mean6={np.round(kc, 2)}, std={np.round(std, 2)}, global_rate={r_glob:.2f}")

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 10.5,
    })
    fig, ax = plt.subplots(figsize=(7.4, 5.15), dpi=250)

    c_kc, c_st = series["C"]["kc"], series["C"]["std"]
    d_kc, d_st = series["D"]["kc"], series["D"]["std"]

    l_C = ax.errorbar(
        hs, c_kc, yerr=c_st, fmt="-s", color="#1565C0", lw=2.3, ms=7.4, capsize=4.5, zorder=4,
        label=rf"Regular ($\eta=0\%$, Random, 5 seeds — rate {series['C']['r_glob']:.2f})",
    )
    l_D = ax.errorbar(
        hs, d_kc, yerr=d_st, fmt="--o", color="#C62828", lw=2.3, ms=7.4, capsize=4.5, zorder=5,
        label=rf"Perturbed ($\eta=25\%$, Random$^\ast$, 5 seeds — rate {series['D']['r_glob']:.2f})",
    )

    h_ref = np.array([hs[0], hs[-1]])
    l_oh, = ax.loglog(h_ref, 38.0 * (h_ref / h_ref[0]) ** 1.0, ":", color="gray", lw=1.5, label=r"$\mathcal{O}(h)$ reference slope")
    l_oh2, = ax.loglog(h_ref, 12.0 * (h_ref / h_ref[0]) ** 2.0, "--", color="black", alpha=0.55, lw=1.35, label=r"$\mathcal{O}(h^2)$ reference slope")

    bb = dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.92)
    # N = 169 annotations cleanly on the left
    ax.annotate(f"{c_kc[0]:.2f}%", (hs[0], c_kc[0]), textcoords="offset points", xytext=(-11, 4),
                ha="right", fontsize=8.8, color="#1565C0", fontweight="bold", bbox=bb)
    ax.annotate(f"{d_kc[0]:.2f}%", (hs[0], d_kc[0]), textcoords="offset points", xytext=(-11, -6),
                ha="right", fontsize=8.8, color="#C62828", fontweight="bold", bbox=bb)

    # N = 625 annotations cleanly separated above/below
    ax.annotate(f"{d_kc[1]:.2f}%", (hs[1], d_kc[1]), textcoords="offset points", xytext=(11, 9),
                ha="left", fontsize=8.8, color="#C62828", fontweight="bold", bbox=bb)
    ax.annotate(f"{c_kc[1]:.2f}%", (hs[1], c_kc[1]), textcoords="offset points", xytext=(-11, -15),
                ha="right", fontsize=8.8, color="#1565C0", fontweight="bold", bbox=bb)

    # N = 2401 annotations cleanly separated
    ax.annotate(f"{d_kc[2]:.2f}%", (hs[2], d_kc[2]), textcoords="offset points", xytext=(10, 6),
                ha="left", fontsize=8.8, color="#C62828", fontweight="bold", bbox=bb)
    ax.annotate(f"{c_kc[2]:.2f}%", (hs[2], c_kc[2]), textcoords="offset points", xytext=(-10, -14),
                ha="right", fontsize=8.8, color="#1565C0", fontweight="bold", bbox=bb)

    ax.invert_xaxis()
    ax.set_xticks(hs)
    ax.set_xticklabels([
        "$N=169$\n" + r"($h=\pi/12,\; s_{\mathrm{div}}=6$)",
        "$N=625$\n" + r"($h=\pi/24,\; s_{\mathrm{div}}=6$)",
        "$N=2401$\n" + r"($h=\pi/48,\; s_{\mathrm{div}}=12$)",
    ], fontsize=9.2)
    ax.minorticks_off()
    ax.set_xlim(hs[0] * 1.56, hs[-1] * 0.68)
    ax.set_ylim(0.45, 58.0)
    ax.set_xlabel(r"Number of Nodes ($N$) / Spacing ($h$) / Penalty ($s_{\mathrm{div}}$)", fontsize=10.5)
    ax.set_ylabel(r"6-Mode Mean Relative Error in $k_c$ (%)", fontsize=10.5)
    ax.set_title(
        "Mean Cutoff-Wavenumber Convergence (6 Modes, Random Directors)\n" +
        r"$s_{\mathrm{div}}(h)=\max(6,\,6\,h_0/h)$, Aligned Grid, $3\times 3$ Gauss",
        fontweight="bold", fontsize=11.0, pad=10,
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.55)
    ax.legend(handles=[l_C, l_D, l_oh, l_oh2], loc="lower left", fontsize=8.6, framealpha=0.95)

    plt.tight_layout()
    OUT_REPO.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_REPO, dpi=250, bbox_inches="tight")
    plt.close(fig)
    if os.name == "nt" and OUT_ART.parent.exists():
        shutil.copy2(OUT_REPO, OUT_ART)
    print(f"\nSaved single-panel figure to:\n  {OUT_REPO}")


if __name__ == "__main__":
    main()
