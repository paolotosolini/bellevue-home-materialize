"""Coarse (level + height + yaw/xy grid search, FPFH fallback) and fine (multi-scale ICP)."""
from __future__ import annotations

import numpy as np
import open3d as o3d
from scipy import fft, ndimage

reg = o3d.pipelines.registration


def hom(R: np.ndarray, t=np.zeros(3), s: float = 1.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = t
    return T


def decompose(T: np.ndarray):
    M = T[:3, :3]
    s = float(np.cbrt(np.linalg.det(M)))
    return s, M / s, T[:3, 3].copy()


def rz(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def icp_p2plane(src, tgt, voxel, T0, max_dist=None, iters=60):
    est = reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=2 * voxel))
    return reg.registration_icp(src, tgt, max_dist or 3 * voxel, T0, est,
                                reg.ICPConvergenceCriteria(1e-8, 1e-8, iters))


# --------------------------------------------------------------- height
def height_offset(h_e: np.ndarray, h_s: np.ndarray, max_shift=5.0, bin_=0.01):
    """Shift dh so that staged heights + dh best match empty heights (1-D cross-correlation of
    horizontal-surface height histograms; floor, ceiling, garage and yard levels all vote)."""
    lo = min(h_e.min(), h_s.min()) - max_shift
    hi = max(h_e.max(), h_s.max()) + max_shift
    edges = np.arange(lo, hi + bin_, bin_)
    a = np.log1p(np.histogram(h_e, edges)[0].astype(float))
    b = np.log1p(np.histogram(h_s, edges)[0].astype(float))
    a, b = ndimage.gaussian_filter1d(a, 1), ndimage.gaussian_filter1d(b, 1)
    n = len(a)
    corr = np.real(fft.ifft(fft.fft(a, 2 * n) * np.conj(fft.fft(b, 2 * n))))
    lags = np.arange(2 * n)
    lags[lags >= n] -= 2 * n
    ok = np.abs(lags * bin_) <= max_shift
    k = np.flatnonzero(ok)[np.argmax(corr[ok])]
    # parabolic sub-bin refinement
    y0, y1, y2 = corr[k - 1], corr[k], corr[(k + 1) % len(corr)]
    off = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0.0
    return float((lags[k] + off) * bin_)


# --------------------------------------------------------------- yaw / xy
def raster(XY: np.ndarray, origin: np.ndarray, shape, cell: float) -> np.ndarray:
    ij = np.floor((XY - origin) / cell).astype(np.int64)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < shape[1])
    g = np.zeros(shape, np.float32)
    np.add.at(g, (ij[ok, 0], ij[ok, 1]), 1.0)
    g = (g > 0).astype(np.float32)
    return ndimage.gaussian_filter(g, 1.0)


def yaw_search(XY_e: np.ndarray, XY_s: np.ndarray, cell=0.05, step_deg=1.0, log=print):
    """For each yaw, rotate staged wall points, rasterize to a 2-D occupancy grid and
    cross-correlate (FFT) with the empty grid. Returns best (theta, t_xy, score) and the curve."""
    o_e = XY_e.min(0) - 1.0
    shp_e = tuple(np.ceil((XY_e.max(0) + 1.0 - o_e) / cell).astype(int))
    E = raster(XY_e, o_e, shp_e, cell)
    c_s = XY_s.mean(0)
    rad = np.sqrt(((XY_s - c_s) ** 2).sum(1).max()) + 1.0
    m = int(np.ceil(2 * rad / cell))
    full = (shp_e[0] + m, shp_e[1] + m)
    fshape = tuple(fft.next_fast_len(x, real=True) for x in full)
    FE = fft.rfft2(E, fshape, workers=-1)
    nE = float(np.sqrt((E ** 2).sum()))
    thetas = np.radians(np.arange(0, 360, step_deg))
    scores = np.zeros(len(thetas))
    shifts = []
    for i, th in enumerate(thetas):
        R2 = rz(th)[:2, :2]
        X = (XY_s - c_s) @ R2.T
        o_s = np.array([-rad, -rad])
        S = raster(X, o_s, (m, m), cell)
        corr = fft.irfft2(FE * np.conj(fft.rfft2(S, fshape, workers=-1)), fshape, workers=-1)
        k = np.unravel_index(np.argmax(corr), corr.shape)
        scores[i] = corr[k] / (nE * np.sqrt((S ** 2).sum()))
        # sub-cell peak
        sub = []
        for ax in (0, 1):
            km, kp = list(k), list(k)
            km[ax] = (k[ax] - 1) % fshape[ax]
            kp[ax] = (k[ax] + 1) % fshape[ax]
            y0, y1, y2 = corr[tuple(km)], corr[k], corr[tuple(kp)]
            den = y0 - 2 * y1 + y2
            sub.append(0.5 * (y0 - y2) / den if den != 0 else 0.0)
        kk = np.array(k, float)
        neg = kk >= np.array(shp_e)          # valid lags: [-(m-1), shp_e-1]
        kk[neg] -= np.array(fshape)[neg]
        shifts.append((kk + sub) * cell + o_e - o_s)
        if i % 45 == 0:
            log(f"  yaw {np.degrees(th):5.1f}°  score {scores[i]:.3f}")
    b = int(np.argmax(scores))
    d = np.abs((np.arange(len(thetas)) - b + len(thetas) / 2) % len(thetas) - len(thetas) / 2)
    second = float(scores[d * step_deg > 5].max())
    th = thetas[b]
    t_xy = shifts[b] - rz(th)[:2, :2] @ c_s   # staged xy -> R xy + t_xy
    return {"theta": float(th), "t_xy": t_xy, "score": float(scores[b]), "second": second,
            "ambiguous": second >= 0.95 * scores[b], "curve": scores}


# --------------------------------------------------------------- FPFH fallback
def fpfh_global(src: o3d.geometry.PointCloud, tgt: o3d.geometry.PointCloud, voxel=0.05, seed=0):
    p = o3d.geometry.KDTreeSearchParamHybrid(radius=5 * voxel, max_nn=100)
    fs = reg.compute_fpfh_feature(src, p)
    ft = reg.compute_fpfh_feature(tgt, p)
    d = 1.5 * voxel
    res = reg.registration_ransac_based_on_feature_matching(
        src, tgt, fs, ft, True, d, reg.TransformationEstimationPointToPoint(False), 3,
        [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(d)],
        reg.RANSACConvergenceCriteria(400000, 0.9999))
    return res.transformation


# --------------------------------------------------------------- main entry
def coarse_align(E: dict, S: dict, log, seed=0) -> tuple[np.ndarray, dict]:
    """Returns T (4x4, staged original -> empty original) and diagnostics."""
    info = {}
    src5, tgt5 = S["clouds"][0.05], E["clouds"][0.05]
    r = icp_p2plane(src5, tgt5, 0.05, np.eye(4), max_dist=0.10)
    info["identity_icp_fitness"] = float(r.fitness)
    log(f"coarse: ICP from identity fitness {r.fitness:.3f} (skip coarse if >= 0.6)")
    if r.fitness >= 0.6:
        info["method"] = "identity"
        return r.transformation, info

    He = E["L2"][E["hstruct"], 2]
    Hs = S["L2"][S["hstruct"], 2]
    dh = height_offset(He, Hs)
    info["dh_leveled"] = dh
    log(f"coarse: levelled both clouds; height offset from horizontal-surface profiles {dh:+.3f} m")

    XYe = E["L2"][E["wstruct"], :2]
    XYs = S["L2"][S["wstruct"], :2]
    log(f"coarse: yaw search 0-359° (1° steps, 5 cm grids, {len(XYe):,} / {len(XYs):,} wall pts)")
    ys = yaw_search(XYe, XYs, log=log)
    info.update({"yaw_deg": np.degrees(ys["theta"]), "yaw_score": ys["score"],
                 "yaw_second_peak": ys["second"], "yaw_ambiguous": bool(ys["ambiguous"]),
                 "yaw_curve": ys["curve"].tolist()})
    log(f"coarse: best yaw {np.degrees(ys['theta']):.1f}° score {ys['score']:.3f}, "
        f"next peak (>5° away) {ys['second']:.3f} -> "
        f"{'AMBIGUOUS' if ys['ambiguous'] else 'unambiguous'}")
    Rlev = rz(ys["theta"])
    t_lev = np.array([ys["t_xy"][0], ys["t_xy"][1], dh])
    M = hom(Rlev, t_lev)
    T = hom(E["Rl"].T) @ M @ hom(S["Rl"])
    info["method"] = "level+yaw-grid"
    if ys["ambiguous"]:
        log("coarse: yaw ambiguous -> FPFH + RANSAC global registration at 5 cm")
        T = fpfh_global(src5, tgt5, 0.05, seed)
        info["method"] = "fpfh-ransac"
    ev = reg.evaluate_registration(src5, tgt5, 0.10, T)
    info["coarse_fitness_10cm"] = float(ev.fitness)
    log(f"coarse: fitness at 10 cm after coarse step {ev.fitness:.3f}")
    return T, info


def transform(P: np.ndarray, T: np.ndarray) -> np.ndarray:
    return P @ T[:3, :3].T + T[:3, 3]


def interior_clouds(E: dict, S: dict, T0: np.ndarray, log) -> tuple[dict, dict]:
    """Registration clouds restricted to the empty scan's indoor living level (staged points
    selected after the coarse transform), so yard, garage slab and eaves can't bias the fit."""
    from structure import build_clouds, interior_mask
    Pe = E["P2"][E["struct"]]
    Ps = S["P2"][S["struct"]]
    me = interior_mask(E, Pe)
    ms = interior_mask(E, transform(Ps, T0), below=0.25, above=0.30)
    log(f"fine: indoor structure {me.sum():,}/{len(me):,} empty, {ms.sum():,}/{len(ms):,} staged")
    return build_clouds(Pe[me]), build_clouds(Ps[ms])


def fine_align(E: dict, S: dict, T0: np.ndarray, use_scale: bool, log) -> tuple[np.ndarray, dict]:
    T = T0
    info = {"stages": []}
    if "reg_clouds" not in E:
        E["reg_clouds"], S["reg_clouds"] = interior_clouds(E, S, T0, log)
    Ce, Cs = E["reg_clouds"], S["reg_clouds"]
    for v, md in ((0.10, 0.30), (0.05, 0.15), (0.02, 0.06)):
        r = icp_p2plane(Cs[v], Ce[v], v, T, max_dist=md)
        T = r.transformation
        info["stages"].append({"voxel": v, "max_dist": md, "fitness": float(r.fitness),
                               "rmse": float(r.inlier_rmse)})
        log(f"fine: point-to-plane ICP {int(v * 100)} cm (Tukey k={2 * v:.2f}, max {md} m): "
            f"fitness {r.fitness:.3f}, inlier RMSE {r.inlier_rmse * 100:.2f} cm")
    if use_scale:
        r = reg.registration_icp(Cs[0.02], Ce[0.02], 0.04, T,
                                 reg.TransformationEstimationPointToPoint(with_scaling=True),
                                 reg.ICPConvergenceCriteria(1e-9, 1e-9, 100))
        T = r.transformation
        info["stages"].append({"voxel": 0.02, "max_dist": 0.04, "scaling": True,
                               "fitness": float(r.fitness), "rmse": float(r.inlier_rmse)})
        log(f"fine: point-to-point ICP with scaling: s={decompose(T)[0]:.5f}, "
            f"fitness {r.fitness:.3f}")
    return T, info
