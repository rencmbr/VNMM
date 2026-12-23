"""
Gyrotropic H-Shaped Waveguide with Local Channel + Corner Refinement (Variable-Density
Poisson-Disk Sampling + Gentle Repulsion + 4-Color Nematic Directors) and
Costabel-Dauge Weighted Regularization (2D VNMM).

Geometry:
    Omega_H = [-2.5, 2.5] x [-1.5, 1.5] \\ ([-1, 1] x ((0.5, 1.5] U [-1.5, -0.5)))
    4 reentrant 90-deg corners at (+-1.0, +-0.5)
    mu_r = 1.0, eps_r = [[1, -j], [j, 4]], w_m = 1 / det(eps_r) = 1/3
    REF_LAMBDAS = [0.041212, 0.400641, 0.786745, 0.998524, 1.638579]
"""

import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as la
from scipy.sparse import csr_matrix
from scipy.spatial import KDTree

DIR_EXP = Path(__file__).resolve().parent
DIR_2D = DIR_EXP.parent
ROOT_DIR = DIR_2D.parent

for p in [str(DIR_2D), str(ROOT_DIR), str(DIR_EXP)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.support_nodes_vnmm_2d_6_p1 import support_nodes_vnmm_2d_6_p1
from src.gauss_quadrature_2d import get_gauss_points_weights_1d

REF_LAMBDAS = np.array([0.041212, 0.400641, 0.786745, 0.998524, 1.638579])
CORNERS = np.array([[-1.0, 0.5], [1.0, 0.5], [-1.0, -0.5], [1.0, -0.5]], dtype=float)
EPS = np.array([[1.0, -1j], [1j, 4.0]], dtype=complex)
W_M = 1.0 / float(np.real(np.linalg.det(EPS)))  # 1/3

# 12 straight PEC boundary segments: (x0, y0, x1, y1, tx, ty)
SEGMENTS = [
    (-2.5, -1.5, -2.5,  1.5, 0.0, 1.0),
    ( 2.5, -1.5,  2.5,  1.5, 0.0, 1.0),
    (-2.5, -1.5, -1.0, -1.5, 1.0, 0.0),
    ( 1.0, -1.5,  2.5, -1.5, 1.0, 0.0),
    (-2.5,  1.5, -1.0,  1.5, 1.0, 0.0),
    ( 1.0,  1.5,  2.5,  1.5, 1.0, 0.0),
    (-1.0,  0.5, -1.0,  1.5, 0.0, 1.0),
    ( 1.0,  0.5,  1.0,  1.5, 0.0, 1.0),
    (-1.0, -1.5, -1.0, -0.5, 0.0, 1.0),
    ( 1.0, -1.5,  1.0, -0.5, 0.0, 1.0),
    (-1.0,  0.5,  1.0,  0.5, 1.0, 0.0),
    (-1.0, -0.5,  1.0, -0.5, 1.0, 0.0),
]


def is_inside_H(x, y, tol=1e-12):
    if x < -2.5 - tol or x > 2.5 + tol or y < -1.5 - tol or y > 1.5 + tol:
        return False
    if -1.0 + tol < x < 1.0 - tol and y > 0.5 + tol:
        return False
    if -1.0 + tol < x < 1.0 - tol and y < -0.5 - tol:
        return False
    return True


def is_inside_H_vec(pts):
    x, y = pts[:, 0], pts[:, 1]
    ok = (x >= -2.5) & (x <= 2.5) & (y >= -1.5) & (y <= 1.5)
    cut_top = (x > -1.0) & (x < 1.0) & (y > 0.5)
    cut_bot = (x > -1.0) & (x < 1.0) & (y < -0.5)
    return ok & (~cut_top) & (~cut_bot)


def dist_to_H_boundary(x, y):
    """Exact minimum Euclidean distance from (x, y) to the 12 PEC boundary segments."""
    best2 = 1e30
    for x0, y0, x1, y1, _, _ in SEGMENTS:
        vx, vy = x1 - x0, y1 - y0
        l2 = vx * vx + vy * vy
        t = ((x - x0) * vx + (y - y0) * vy) / l2
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        dx = x - (x0 + t * vx)
        dy = y - (y0 + t * vy)
        d2 = dx * dx + dy * dy
        if d2 < best2:
            best2 = d2
    return float(np.sqrt(best2))


def dist_to_H_boundary_vec(pts):
    px, py = pts[:, 0], pts[:, 1]
    best2 = np.full(len(pts), 1e30)
    for x0, y0, x1, y1, _, _ in SEGMENTS:
        vx, vy = x1 - x0, y1 - y0
        l2 = vx * vx + vy * vy
        t = np.clip(((px - x0) * vx + (py - y0) * vy) / l2, 0.0, 1.0)
        d2 = (px - (x0 + t * vx)) ** 2 + (py - (y0 + t * vy)) ** 2
        best2 = np.minimum(best2, d2)
    return np.sqrt(best2)


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def h_target(x, y, h_corner, h_channel, h_bulk, r_trans=0.55, ch_trans=0.70):
    """Smooth target nodal spacing refined at the 4 reentrant corners and central ridge channel."""
    rc = np.min(np.hypot(x - CORNERS[:, 0], y - CORNERS[:, 1]))
    dx_box = max(0.0, abs(x) - 1.0)
    dy_box = max(0.0, abs(y) - 0.5)
    d_ch = np.hypot(dx_box, dy_box)
    h_ch = h_channel + (h_bulk - h_channel) * float(smoothstep(d_ch / ch_trans))
    return float(h_corner + (h_ch - h_corner) * float(smoothstep(rc / r_trans)))


def h_target_vec(pts, h_corner, h_channel, h_bulk, r_trans=0.55, ch_trans=0.70):
    x, y = pts[:, 0], pts[:, 1]
    rc = np.full(len(pts), 1e30)
    for cx, cy in CORNERS:
        rc = np.minimum(rc, np.hypot(x - cx, y - cy))
    dx_box = np.maximum(0.0, np.abs(x) - 1.0)
    dy_box = np.maximum(0.0, np.abs(y) - 0.5)
    d_ch = np.hypot(dx_box, dy_box)
    h_ch = h_channel + (h_bulk - h_channel) * smoothstep(d_ch / ch_trans)
    return h_corner + (h_ch - h_corner) * smoothstep(rc / r_trans)


def sample_graded_segment(x0, y0, x1, y1, h_corner, h_channel, h_bulk):
    """Sample interior points of a straight segment with arc-length density 1/h_target (endpoints excluded)."""
    L = np.hypot(x1 - x0, y1 - y0)
    s_dense = np.linspace(0.0, L, 400)
    xd = x0 + (x1 - x0) * (s_dense / L)
    yd = y0 + (y1 - y0) * (s_dense / L)
    hd = h_target_vec(np.column_stack([xd, yd]), h_corner, h_channel, h_bulk)
    rho = 1.0 / hd
    cum = np.zeros_like(s_dense)
    cum[1:] = np.cumsum(0.5 * (rho[:-1] + rho[1:]) * np.diff(s_dense))
    n_seg = max(2, int(round(cum[-1])))
    # Midpoint-like offset avoids landing on either corner vertex (gives 0.5*h offset at corners)
    targets = (np.arange(n_seg) + 0.5) * (cum[-1] / n_seg)
    s_pts = np.interp(targets, cum, s_dense)
    pts = np.column_stack([x0 + (x1 - x0) * (s_pts / L), y0 + (y1 - y0) * (s_pts / L)])
    return pts


def generate_graded_H_cloud(h_corner, h_channel, h_bulk, seed=42, n_repel=10):
    """
    Generate variable-density Poisson-disk point cloud on Omega_H with gentle pairwise
    repulsion and exact tangential PEC boundary directors (excluding the 12 corner vertices).
    """
    rng = np.random.default_rng(seed)

    # 1. Sample all 12 PEC boundary segments (corner vertices excluded)
    bnd_pts, bnd_vecs = [], []
    for x0, y0, x1, y1, tx, ty in SEGMENTS:
        seg_pts = sample_graded_segment(x0, y0, x1, y1, h_corner, h_channel, h_bulk)
        bnd_pts.append(seg_pts)
        bnd_vecs.append(np.tile([tx, ty], (len(seg_pts), 1)))
    bnd_pts = np.vstack(bnd_pts)
    bnd_vecs = np.vstack(bnd_vecs)
    n_bnd = len(bnd_pts)

    # 2. Variable-density Poisson-disk sampling (rejection/dart-throwing with periodic KDTree rebuild)
    pts_list = list(bnd_pts)
    h_list = list(h_target_vec(bnd_pts, h_corner, h_channel, h_bulk))
    tree = KDTree(np.array(pts_list))
    pending_pts = []
    pending_h = []

    # Oversampled proposal pool weighted by 1 / h^2 (much faster & more uniform than blind uniform)
    grid_x = np.linspace(-2.5, 2.5, 160)
    grid_y = np.linspace(-1.5, 1.5, 96)
    GX, GY = np.meshgrid(grid_x, grid_y)
    gpts = np.column_stack([GX.ravel(), GY.ravel()])
    gpts = gpts[is_inside_H_vec(gpts)]
    gh = h_target_vec(gpts, h_corner, h_channel, h_bulk)
    probs = (1.0 / (gh ** 2))
    probs /= probs.sum()

    # Two passes: tight 0.86*h then slight gap-fill 0.78*h
    for factor, n_draws in [(0.86, 45000), (0.76, 25000)]:
        idxs = rng.choice(len(gpts), size=n_draws, replace=True, p=probs)
        jdx = 0.04 * gh[idxs]
        cand_x = gpts[idxs, 0] + rng.uniform(-jdx, jdx)
        cand_y = gpts[idxs, 1] + rng.uniform(-jdx, jdx)
        cands = np.column_stack([cand_x, cand_y])
        inside = is_inside_H_vec(cands)
        cands = cands[inside]
        dbnd = dist_to_H_boundary_vec(cands)
        ch = h_target_vec(cands, h_corner, h_channel, h_bulk)
        valid = dbnd >= 0.45 * ch
        cands = cands[valid]
        ch = ch[valid]

        for p_new, h_new in zip(cands, ch):
            d_near, _ = tree.query(p_new, k=1)
            if d_near < factor * h_new:
                continue
            ok = True
            for pp, hp in zip(pending_pts, pending_h):
                if np.hypot(p_new[0] - pp[0], p_new[1] - pp[1]) < factor * 0.5 * (h_new + hp):
                    ok = False
                    break
            if ok:
                pending_pts.append(p_new)
                pending_h.append(h_new)
                if len(pending_pts) >= 64:
                    pts_list.extend(pending_pts)
                    h_list.extend(pending_h)
                    pending_pts.clear()
                    pending_h.clear()
                    tree = KDTree(np.array(pts_list))
        if pending_pts:
            pts_list.extend(pending_pts)
            h_list.extend(pending_h)
            pending_pts.clear()
            pending_h.clear()
            tree = KDTree(np.array(pts_list))

    coords = np.array(pts_list, dtype=float)
    is_pec = np.zeros(len(coords), dtype=bool)
    is_pec[:n_bnd] = True
    int_idx = np.arange(n_bnd, len(coords))

    # 3. Gentle pairwise repulsion on interior nodes (keeps boundary fixed & wall margin >= 0.42*h)
    for _ in range(n_repel):
        h_all = h_target_vec(coords, h_corner, h_channel, h_bulk)
        tree = KDTree(coords)
        dists, nbrs = tree.query(coords[int_idx], k=min(10, len(coords)))
        disp = np.zeros((len(int_idx), 2), dtype=float)
        for li, gi in enumerate(int_idx):
            pi = coords[gi]
            hi = h_all[gi]
            fx, fy = 0.0, 0.0
            for jpos in range(1, nbrs.shape[1]):
                gj = nbrs[li, jpos]
                rij = pi - coords[gj]
                d = float(dists[li, jpos])
                r_eq = 0.92 * 0.5 * (hi + h_all[gj])
                if 1e-12 < d < r_eq:
                    mag = ((r_eq - d) / r_eq) * 0.25 * hi
                    fx += mag * (rij[0] / d)
                    fy += mag * (rij[1] / d)
            disp[li, 0] = fx
            disp[li, 1] = fy
        # Clamp displacement per step and reject moves that leave Omega_H or get too close to walls
        cand = coords[int_idx] + disp
        ok_in = is_inside_H_vec(cand)
        ok_bnd = dist_to_H_boundary_vec(cand) >= 0.42 * h_all[int_idx]
        ok = ok_in & ok_bnd
        coords[int_idx[ok]] = cand[ok]

    # 4. 4-color greedy nematic director assignment (BFS rooted near (0, 0))
    vectors = assign_crossed_4color_directors(coords, is_pec, bnd_vecs)
    return coords, vectors, is_pec


def assign_crossed_4color_directors(coords, is_pec, bnd_vecs, k_nn=6):
    """
    Assign unit directors from the 4-color palette {0, 90, 45, 135} deg to interior nodes
    in BFS order rooted at the interior node closest to (0, 0), minimizing the local
    nematic alignment energy sum_j (t_i . t_j)^2 / (d_ij^2 + eps).
    """
    N = len(coords)
    angles = np.array([0.0, 0.5 * np.pi, 0.25 * np.pi, 0.75 * np.pi])
    palette = np.column_stack([np.cos(angles), np.sin(angles)])

    vectors = np.zeros((N, 2), dtype=float)
    assigned = np.zeros(N, dtype=bool)
    pec_idx = np.where(is_pec)[0]
    vectors[pec_idx] = bnd_vecs
    assigned[pec_idx] = True

    tree = KDTree(coords)
    dists, nbrs = tree.query(coords, k=min(k_nn + 1, N))

    # Root BFS at interior node closest to centroid (0, 0)
    int_idx = np.where(~is_pec)[0]
    root = int(int_idx[np.argmin(np.hypot(coords[int_idx, 0], coords[int_idx, 1]))])
    visited = np.zeros(N, dtype=bool)
    visited[root] = True
    q = collections.deque([root])
    order = []
    while q:
        u = q.popleft()
        if not is_pec[u]:
            order.append(u)
        for v in nbrs[u, 1:]:
            if not visited[v]:
                visited[v] = True
                q.append(int(v))
    # Append any disconnected interior nodes defensively
    for u in int_idx:
        if not visited[u]:
            order.append(int(u))

    for u in order:
        best_c = 0
        best_e = 1e30
        for c_id in range(4):
            t_cand = palette[c_id]
            e = 0.0
            for jpos in range(1, nbrs.shape[1]):
                v = nbrs[u, jpos]
                if assigned[v]:
                    dot = t_cand[0] * vectors[v, 0] + t_cand[1] * vectors[v, 1]
                    d = dists[u, jpos]
                    e += (dot * dot) / (d * d + 1e-12)
            if e < best_e:
                best_e = e
                best_c = c_id
        vectors[u] = palette[best_c]
        assigned[u] = True

    return vectors


def solve_H_guide_cd(
    coords,
    vectors,
    is_pec,
    Ncx=30,
    Ncy=18,
    gauss_pts=2,
    tol_hat=0.5,
    s_div=8.0,
    cd_gamma=2.0,
    cd_r0=1.0,
    rdiv_thresh=5.0,
):
    t0 = time.time()
    N = len(coords)
    tree = KDTree(coords)
    x_edges = np.linspace(-2.5, 2.5, Ncx + 1)
    y_edges = np.linspace(-1.5, 1.5, Ncy + 1)
    xi_1d, w_1d = get_gauss_points_weights_1d(gauss_pts)
    xi_c, w_c = get_gauss_points_weights_1d(max(gauss_pts, 3))

    rKc, cKc, dKc = [], [], []
    rKd, cKd, dKd = [], [], []
    rM, cM, dM = [], [], []
    n_fallback = 0
    k_eff_list = []

    for j in range(Ncy):
        y0, y1 = y_edges[j], y_edges[j + 1]
        dy_c = y1 - y0
        yc = 0.5 * (y0 + y1)
        for i in range(Ncx):
            x0, x1 = x_edges[i], x_edges[i + 1]
            dx_c = x1 - x0
            xc = 0.5 * (x0 + x1)
            if not is_inside_H(xc, yc):
                continue

            rc = float(np.min(np.hypot(xc - CORNERS[:, 0], yc - CORNERS[:, 1])))
            in_channel = (abs(xc) <= 1.15 and abs(yc) <= 0.60)
            if rc < 0.35:
                n_sub = 3
                xi_u, w_u = xi_c, w_c
            elif in_channel:
                n_sub = 2
                xi_u, w_u = xi_1d, w_1d
            else:
                n_sub = 1
                xi_u, w_u = xi_1d, w_1d

            sdx, sdy = dx_c / n_sub, dy_c / n_sub
            sdet = 0.25 * sdx * sdy
            for sy in range(n_sub):
                syc = y0 + (sy + 0.5) * sdy
                for sx in range(n_sub):
                    sxc = x0 + (sx + 0.5) * sdx
                    for wi, xi in zip(w_u, xi_u):
                        xg = sxc + 0.5 * sdx * xi
                        for wj, eta in zip(w_u, xi_u):
                            yg = syc + 0.5 * sdy * eta
                            if not is_inside_H(xg, yg):
                                continue
                            Pg = np.array([xg, yg])
                            wg = wi * wj * sdet
                            dists, _ = tree.query(Pg, k=6)
                            h_loc = float(np.mean(dists))
                            sel, det_A, A, eff_k = support_nodes_vnmm_2d_6_p1(
                                Pg, coords, vectors, search_tree=tree,
                                K=14, Tol_det=tol_hat * (h_loc ** 4), adaptive=True,
                            )
                            if sel is None or det_A < 1e-18:
                                n_fallback += 1
                                continue
                            k_eff_list.append(eff_k)
                            B = np.linalg.inv(A)
                            Phi = B[0:2, :]
                            rot = B[4, :] - B[3, :]
                            divD = (
                                EPS[0, 0] * B[2, :]
                                + EPS[0, 1] * B[4, :]
                                + EPS[1, 0] * B[3, :]
                                + EPS[1, 1] * B[5, :]
                            )
                            if cd_gamma is None:
                                w_cd = 1.0
                            else:
                                rg = float(np.min(np.hypot(xg - CORNERS[:, 0], yg - CORNERS[:, 1])))
                                w_cd = min(1.0, (rg / cd_r0) ** (2.0 * cd_gamma))

                            ro = np.outer(rot, rot) * wg
                            do = (W_M * w_cd * np.outer(divD.conj(), divD)) * wg
                            mo = (Phi.T @ EPS @ Phi) * wg
                            for a in range(6):
                                Ia = sel[a]
                                for b in range(6):
                                    Ib = sel[b]
                                    rKc.append(Ia); cKc.append(Ib); dKc.append(ro[a, b])
                                    rKd.append(Ia); cKd.append(Ib); dKd.append(do[a, b])
                                    rM.append(Ia); cM.append(Ib); dM.append(mo[a, b])

    Kc = csr_matrix((dKc, (rKc, cKc)), shape=(N, N), dtype=complex)
    Kd = csr_matrix((dKd, (rKd, cKd)), shape=(N, N), dtype=complex)
    M = csr_matrix((dM, (rM, cM)), shape=(N, N), dtype=complex)
    act = np.where(~is_pec)[0]
    Kcr = Kc[act, :][:, act].toarray(); Kcr = 0.5 * (Kcr + Kcr.conj().T)
    Kdr = Kd[act, :][:, act].toarray(); Kdr = 0.5 * (Kdr + Kdr.conj().T)
    Mr = M[act, :][:, act].toarray(); Mr = 0.5 * (Mr + Mr.conj().T)

    # Return assembled matrices so parameter sweeps avoid re-assembly for fixed (gamma, r0)
    return Kcr, Kdr, Mr, {
        "n_nodes": int(N),
        "n_active": int(len(act)),
        "n_fallback": int(n_fallback),
        "k_eff_mean": float(np.mean(k_eff_list)) if k_eff_list else 0.0,
        "assembly_s": float(time.time() - t0),
    }


def evaluate_spectrum(Kcr, Kdr, Mr, s_div, band_max=1.95, rdiv_thresh=5.0):
    vals, vecs = la.eigh(Kcr + s_div * Kdr, Mr)
    pos = vals > 1e-4
    pv, pvec = vals[pos], vecs[:, pos]
    bm = pv <= band_max
    bv, bvec = pv[bm], pvec[:, bm]

    rds = np.empty(len(bv), dtype=float)
    for m in range(len(bv)):
        v = bvec[:, m]
        ec = float(np.real(v.conj() @ (Kcr @ v)))
        ed = float(np.real(v.conj() @ (Kdr @ v)))
        rds[m] = (ed / (ec + ed) * 100.0) if (ec + ed) > 0.0 else 100.0

    if s_div == 0.0:
        matched = np.array([float(pv[np.argmin(np.abs(pv - r))]) for r in REF_LAMBDAS])
        errs = np.abs(matched - REF_LAMBDAS) / REF_LAMBDAS * 100.0
        return {
            "s_div": 0.0,
            "n_raw": int(len(bv)),
            "n_acc": 0,
            "n_rej": int(len(bv)),
            "max_rdiv_acc": None,
            "min_rdiv_rej": float(np.min(rds)) if len(rds) else None,
            "vals": [float(x) for x in matched],
            "errs": [float(x) for x in errs],
            "mean_err": float(np.mean(errs)),
            "n_acc_6": 0,
        }

    acc_m = rds < rdiv_thresh
    acc_v, acc_r = bv[acc_m], rds[acc_m]
    rej_r = rds[~acc_m]
    n_acc_6 = int(np.sum(rds < 6.0))
    if len(acc_v) >= 5:
        first5 = acc_v[:5]
        errs = np.abs(first5 - REF_LAMBDAS) / REF_LAMBDAS * 100.0
        vals_out = [float(x) for x in first5]
        errs_out = [float(x) for x in errs]
        mean_out = float(np.mean(errs))
    else:
        vals_out = [float(x) for x in acc_v]
        errs_out = None
        mean_out = None
    return {
        "s_div": float(s_div),
        "n_raw": int(len(bv)),
        "n_acc": int(len(acc_v)),
        "n_rej": int(len(rej_r)),
        "n_acc_6": n_acc_6,
        "max_rdiv_acc": float(np.max(acc_r)) if len(acc_r) else None,
        "min_rdiv_rej": float(np.min(rej_r)) if len(rej_r) else None,
        "vals": vals_out,
        "errs": errs_out,
        "mean_err": mean_out,
        "all_band": [(float(v), float(r)) for v, r in zip(bv[:8], rds[:8])],
    }


def fmt_spec(label, res):
    ma = f"{res['max_rdiv_acc']:.2f}%" if res["max_rdiv_acc"] is not None else "—"
    mr = f"{res['min_rdiv_rej']:.1f}%" if res["min_rdiv_rej"] is not None else "—"
    if res["errs"] is not None:
        mstr = " ".join(f"{v:.4f}({e:4.1f}%)" for v, e in zip(res["vals"], res["errs"]))
        me = f"{res['mean_err']:5.2f}%"
    else:
        mstr = str([(round(v, 4), round(r, 1)) for v, r in res["all_band"][:5]])
        me = "  N/A "
    return (
        f"{label:<22} | raw={res['n_raw']:3d} acc={res['n_acc']}(<6%:{res['n_acc_6']}) rej={res['n_rej']:3d} | "
        f"Rd={ma:>6}/{mr:>6} | {mstr} | mean={me}"
    )


def main():
    levels = [
        ("L1_coarse",  0.075, 0.14, 0.24, 30, 18),
        ("L2_medium",  0.055, 0.105, 0.19, 40, 24),
        ("L3_fine",    0.042, 0.082, 0.155, 50, 30),
    ]
    results = {"ref_lambdas": [float(x) for x in REF_LAMBDAS], "levels": []}

    print("=" * 140)
    print("  H-GUIDE GRADED PDS + 4-COLOR DIRECTORS + COSTABEL-DAUGE WEIGHTED REGULARIZATION")
    print("=" * 140)

    for lvl_name, hc, hch, hb, Ncx, Ncy in levels:
        t0 = time.time()
        coords, vecs, is_pec = generate_graded_H_cloud(hc, hch, hb, seed=42, n_repel=10)
        n_bnd = int(np.sum(is_pec))
        print(f"\n--- {lvl_name}: h=(corner={hc}, chan={hch}, bulk={hb}) | N={len(coords)} (act={len(coords)-n_bnd}, PEC={n_bnd}) | gen={time.time()-t0:.1f}s ---")

        lvl_entry = {
            "name": lvl_name,
            "h_corner": hc,
            "h_channel": hch,
            "h_bulk": hb,
            "n_nodes": int(len(coords)),
            "n_active": int(len(coords) - n_bnd),
            "n_pec": n_bnd,
            "runs": [],
        }

        # (gamma, r0) assemblies
        for w_lbl, gamma, r0, s_list in [
            ("unwt",      None, 1.00, [0.0, 6.0]),
            ("g1.5_r0.75", 1.5, 0.75, [6.0, 8.0, 10.0]),
            ("g2.0_r0.75", 2.0, 0.75, [6.0, 8.0, 10.0]),
            ("g2.0_r1.00", 2.0, 1.00, [6.0, 8.0, 10.0]),
        ]:
            Kcr, Kdr, Mr, meta = solve_H_guide_cd(
                coords, vecs, is_pec, Ncx=Ncx, Ncy=Ncy,
                gauss_pts=2, tol_hat=0.5, s_div=8.0, cd_gamma=gamma, cd_r0=r0,
            )
            if w_lbl == "unwt":
                lvl_entry["assembly_meta"] = meta
                print(f"  [Assembly {meta['assembly_s']:.1f}s | fallback={meta['n_fallback']} | k_eff_mean={meta['k_eff_mean']:.2f}]")
            for sd in s_list:
                res = evaluate_spectrum(Kcr, Kdr, Mr, s_div=sd)
                tag = f"{w_lbl} s={sd:.0f}"
                res["weight_label"] = w_lbl
                res["cd_gamma"] = gamma
                res["cd_r0"] = r0
                res["tag"] = tag
                lvl_entry["runs"].append(res)
                print("  " + fmt_spec(tag, res))

        results["levels"].append(lvl_entry)

    out_path = DIR_EXP / "results" / "h_guide_costabel_dauge_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to: {out_path}")


if __name__ == "__main__":
    main()
