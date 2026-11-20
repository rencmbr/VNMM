#!/usr/bin/env python3
"""
diag_mms_overintegrated.py
==========================
Step 3 follow-up check for MMS convergence under over-integrated quadrature
relative to nodal spacing (nc = 2*(N-1)):
- Regular clouds N in [9, 13, 17, 21, 25, 29, 37, 45] with nc = 2*(N-1), 4x4 Gauss
- 5-seed 25%-jitter random clouds N in [9..45] with nc = 2*(N-1), 2x2 Gauss
Computes OLS log-log slopes, R^2, SE, and 95% CIs across windows:
  all_8 (9..45), orig_6 (9..29), fine_4 (25..45).
"""

import os
import sys
import time
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common_vnmm_eabe import fit_ols_log_rate, save_json
from diag_mms_and_circ import solve_mms_variant


def compute_window_slopes(rows, metric_key):
    h = np.array([r["h_nom"] for r in rows], dtype=float)
    y = np.array([r[metric_key] for r in rows], dtype=float)
    return {
        "all_8_9_to_45": fit_ols_log_rate(h, y),
        "orig_6_9_to_29": fit_ols_log_rate(h[:6], y[:6]),
        "fine_4_25_to_45": fit_ols_log_rate(h[4:], y[4:]),
    }


def main():
    t0 = time.perf_counter()
    levels = [9, 13, 17, 21, 25, 29, 37, 45]
    seeds = [42, 101, 202, 303, 404]

    print("=" * 90)
    print("DIAGNOSTIC: OVER-INTEGRATED MMS CONVERGENCE (nc = 2*(N-1))")
    print("=" * 90)

    reg_rows = []
    for N in levels:
        r = solve_mms_variant(N, jitter_frac=0.0, ncx=2 * (N - 1), p_dir=4, gamma_J=0.0)
        r["h_nom"] = float(np.pi / (N - 1))
        reg_rows.append(r)
        print(f"[Reg 2*(N-1), 4x4] N={N:2d} | L2={r['err_L2_pct']:6.3f}% | Hcurl={r['err_curl_pct']:6.3f}% | "
              f"loc_curl={r['local_interp_curl_pct']:6.3f}% | (Ih-Eh)_curl={r['galerkin_minus_interp_curl_pct']:6.3f}%")

    reg_slopes = {
        k: compute_window_slopes(reg_rows, k)
        for k in ["err_L2_pct", "err_curl_pct", "local_interp_curl_pct"]
    }

    jit_summary = []
    for N in levels:
        per = [solve_mms_variant(N, jitter_frac=0.25, seed=s, ncx=2 * (N - 1), p_dir=2, gamma_J=0.0) for s in seeds]
        row = {
            "nx": N,
            "h_nom": float(np.pi / (N - 1)),
            "err_L2_pct_mean": float(np.mean([x["err_L2_pct"] for x in per])),
            "err_L2_pct_std": float(np.std([x["err_L2_pct"] for x in per], ddof=1)),
            "err_curl_pct_mean": float(np.mean([x["err_curl_pct"] for x in per])),
            "err_curl_pct_std": float(np.std([x["err_curl_pct"] for x in per], ddof=1)),
            "local_interp_curl_pct_mean": float(np.mean([x["local_interp_curl_pct"] for x in per])),
            "galerkin_minus_interp_curl_pct_mean": float(np.mean([x["galerkin_minus_interp_curl_pct"] for x in per])),
        }
        jit_summary.append(row)
        print(f"[Jit25 2*(N-1), 2x2] N={N:2d} | L2={row['err_L2_pct_mean']:6.3f}+/-{row['err_L2_pct_std']:5.3f}% | "
              f"Hcurl={row['err_curl_pct_mean']:6.3f}+/-{row['err_curl_pct_std']:5.3f}% | "
              f"loc_curl={row['local_interp_curl_pct_mean']:6.3f}%")

    jit_slopes = {
        k: compute_window_slopes(jit_summary, k)
        for k in ["err_L2_pct_mean", "err_curl_pct_mean", "local_interp_curl_pct_mean"]
    }

    payload = {
        "metadata": {"levels": levels, "seeds": seeds, "elapsed_s": float(time.perf_counter() - t0)},
        "regular_overint_rows": reg_rows,
        "regular_overint_slopes": reg_slopes,
        "jitter25_overint_summary": jit_summary,
        "jitter25_overint_slopes": jit_slopes,
    }
    out = save_json("diag_mms_overintegrated.json", payload)
    print(f"\nSaved: {out} ({payload['metadata']['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
