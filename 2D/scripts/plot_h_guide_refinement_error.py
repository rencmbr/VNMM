"""
Publication-grade single-panel convergence plot for Section 5.2:
  H-Shaped Anisotropic Ridge Waveguide (eta = 25% jitter, s_div = 0.0).
  Compares Local Corner Refinement (Approach A: +-45 deg + random corner rings)
  against Uniform Refinement (+-45 deg).
"""

import os
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_REPO = Path(__file__).resolve().parents[2] / "paper" / "VNMM2D-Multimateriais" / "figures" / "VNMM_H_Guide_Refinement_Error.png"
OUT_ART = Path(r"C:\Users\DELL\.gemini\antigravity\brain\a3134df3-a717-4de7-93da-9b58b1d1574f\figures\VNMM_H_Guide_Refinement_Error.png")


def main():
    n_corner = np.array([553, 836, 1082])
    err_corner = np.array([0.99, 0.91, 0.62])

    n_unif = np.array([553, 909, 1201])
    err_unif = np.array([1.78, 1.00, 0.62])

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 10.5,
    })
    fig, ax = plt.subplots(figsize=(7.3, 4.95), dpi=250)

    ax.plot(
        n_unif, err_unif, "--^", color="#2E7D32", lw=2.2, ms=7.6, zorder=4,
        label=r"Uniform Refinement ($\pm 45^\circ$)",
    )
    ax.plot(
        n_corner, err_corner, "-o", color="#1565C0", lw=2.3, ms=7.6, zorder=5,
        label=r"Local Corner Refinement — Approach (A) ($\pm 45^\circ$ + Rings)",
    )

    bb = dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.92)
    # Uniform refinement labels
    for x, y, off, ha in [
        (553, 1.78, (10, 6), "left"),
        (909, 1.00, (8, 9), "left"),
        (1201, 0.62, (0, 11), "center"),
    ]:
        ax.annotate(
            f"{y:.2f}%", (x, y), textcoords="offset points", xytext=off,
            ha=ha, fontsize=9.0, color="#2E7D32", fontweight="bold", bbox=bb,
        )

    # Local corner refinement labels
    for x, y, off, ha in [
        (553, 0.99, (0, -17), "center"),
        (836, 0.91, (0, -17), "center"),
        (1082, 0.62, (0, -17), "center"),
    ]:
        ax.annotate(
            f"{y:.2f}%", (x, y), textcoords="offset points", xytext=off,
            ha=ha, fontsize=9.0, color="#1565C0", fontweight="bold", bbox=bb,
        )

    ax.axhline(0.62, color="gray", ls=":", lw=1.0, alpha=0.55, zorder=1)
    ax.annotate(
        r"$\approx 10\%$ fewer nodes",
        xy=(1082, 0.62), xytext=(1142, 0.30),
        ha="center", fontsize=8.4, color="#37474F",
        arrowprops=dict(arrowstyle="->", color="#607D8B", lw=1.0),
    )

    ax.set_xticks([553, 836, 1082, 1201])
    ax.set_xticklabels(["553", "836", "1082", "1201"], fontsize=9.6)
    ax.set_xlim(495, 1265)
    ax.set_ylim(0.0, 2.22)
    ax.set_xlabel(r"Number of Nodes ($N$)", fontsize=10.5)
    ax.set_ylabel(r"5-Mode Mean Relative Eigenvalue Error $\lambda$ (%)", fontsize=10.5)
    ax.set_title(
        "H-Shaped Anisotropic Waveguide: Local vs. Uniform Refinement\n" +
        r"($\eta = 25\%$ Jitter, $s_{\mathrm{div}} = 0.0$)",
        fontweight="bold", fontsize=11.0, pad=10,
    )
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.8, framealpha=0.95)

    plt.tight_layout()
    OUT_REPO.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_REPO, dpi=250, bbox_inches="tight")
    plt.close(fig)
    if os.name == "nt" and OUT_ART.parent.exists():
        shutil.copy2(OUT_REPO, OUT_ART)
    print(f"Saved figure to:\n  {OUT_REPO}")


if __name__ == "__main__":
    main()
