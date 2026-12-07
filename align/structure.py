"""Filtering, up-axis detection, house footprint, floor/ceiling and structural point extraction."""
from __future__ import annotations

import numpy as np
import open3d as o3d
from scipy import ndimage

HORIZ_COS = 0.97   # |n·up| above this = horizontal surface (floor, ceiling)
WALL_COS = 0.15    # |n·up| below this = vertical surface (wall)


def to_pcd(P: np.ndarray, normals: np.ndarray | None = None) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(P, np.float64)))
    if normals is not None:
        pcd.normals = o3d.utility.Vector3dVector(np.asarray(normals, np.float64))
    return pcd


def voxel(P: np.ndarray, size: float) -> np.ndarray:
    return np.asarray(to_pcd(P).voxel_down_sample(size).points)


def with_normals(P: np.ndarray, size: float) -> o3d.geometry.PointCloud:
    pcd = to_pcd(P)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2.5 * size, max_nn=30))
    return pcd


def local_geometry(P: np.ndarray, radius: float, max_nn: int = 30, ratio: float = 0.1):
    """PCA normals and a planarity flag (smallest eigenvalue < ratio x the middle one)."""
    pcd = to_pcd(P)
    pcd.estimate_covariances(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))
    w, v = np.linalg.eigh(np.asarray(pcd.covariances))
    return v[:, :, 0], (w[:, 0] < ratio * w[:, 1]) & (w[:, 1] > 0)


def filter_splats(d: np.ndarray):
    """Opacity >= 0.3, max scale <= p99, statistical outlier removal (20 nn, 2 std).
    Returns indices into d and the float64 centers."""
    op = d["rgba"][:, 3] / 255.0
    mx = d["scale"].max(1)
    thr = float(np.percentile(mx, 99))
    idx = np.flatnonzero((op >= 0.3) & (mx <= thr))
    pcd, ind = to_pcd(d["pos"][idx]).remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    idx = idx[np.asarray(ind, dtype=np.int64)]
    return idx, np.asarray(pcd.points), {"opacity_kept": int(((op >= 0.3) & (mx <= thr)).sum()),
                                         "max_scale_p99": thr, "after_sor": int(len(idx))}


def fibonacci_hemisphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = i / n
    phi = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def detect_up(P: np.ndarray, n: np.ndarray, planar: np.ndarray, rng) -> tuple[np.ndarray, dict]:
    """Up = dominant planar-normal direction (floors, ceilings, ground share one normal while
    walls split over several). Sign: heights have a long tail upward (trees, roof)."""
    N = n[planar]
    N = N[rng.choice(len(N), size=min(200_000, len(N)), replace=False)]
    dirs = fibonacci_hemisphere(4000)
    cos5 = np.cos(np.radians(5))
    counts = np.zeros(len(dirs))
    for s in range(0, len(N), 20_000):
        counts += (np.abs(N[s:s + 20_000] @ dirs.T) > cos5).sum(0)
    u = dirs[np.argmax(counts)]
    for _ in range(3):
        sel = np.abs(N @ u) > cos5
        a = N[sel] * np.sign(N[sel] @ u)[:, None]
        u = a.mean(0)
        u /= np.linalg.norm(u)
    h = P @ u
    p = np.percentile(h, [0.5, 50, 99.5])
    flipped = (p[1] - p[0]) > (p[2] - p[1])
    if flipped:
        u = -u
    return u, {"share_planar_normals_on_up": float(counts.max() / len(N)),
               "tail_up_m": float(max(p[2] - p[1], p[1] - p[0])),
               "tail_down_m": float(min(p[2] - p[1], p[1] - p[0]))}


def rot_to_z(u: np.ndarray) -> np.ndarray:
    """Minimal rotation taking unit vector u to +Z."""
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(u, z)
    c = float(u @ z)
    s = np.linalg.norm(v)
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def column_spans(XY: np.ndarray, h: np.ndarray, cell: float):
    """Group points into square columns; return (cell keys (M,2), inverse (N,), span, count)."""
    ij = np.floor(XY / cell).astype(np.int64)
    keys, inv = np.unique(ij, axis=0, return_inverse=True)
    inv = inv.ravel()
    lo = np.full(len(keys), np.inf)
    hi = np.full(len(keys), -np.inf)
    np.minimum.at(lo, inv, h)
    np.maximum.at(hi, inv, h)
    return keys, inv, hi - lo, np.bincount(inv, minlength=len(keys))


def house_footprint(L: np.ndarray, n_lev: np.ndarray, margin: float = 0.75):
    """Footprint box (leveled frame): the largest connected network of tall (>= 1.5 m) wall
    columns whose bounding box contains the median splat position. Excludes yard and trees."""
    wall = np.abs(n_lev[:, 2]) < WALL_COS
    lo_xy = np.percentile(L[:, :2], 1, axis=0)
    hi_xy = np.percentile(L[:, :2], 99, axis=0)
    inb = wall & np.all((L[:, :2] >= lo_xy) & (L[:, :2] <= hi_xy), axis=1)
    c = 0.10
    keys, _, span, cnt = column_spans(L[inb, :2] - lo_xy, L[inb, 2], c)
    tall = keys[(span >= 1.5) & (cnt >= 3)]
    shape = tuple(np.ceil((hi_xy - lo_xy) / c).astype(int) + 1)
    g = np.zeros(shape, bool)
    g[tall[:, 0], tall[:, 1]] = True
    lab, nlab = ndimage.label(ndimage.binary_dilation(g, iterations=4), structure=np.ones((3, 3)))
    med = (np.median(L[:, :2], axis=0) - lo_xy) / c
    best, best_n = None, 0
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        n_cells = int(((lab[sl] == k) & g[sl]).sum())
        contains = sl[0].start <= med[0] < sl[0].stop and sl[1].start <= med[1] < sl[1].stop
        if contains and n_cells > best_n:
            best, best_n = k, n_cells
    if best is None:
        raise RuntimeError("no wall network surrounds the median splat position")
    cells = np.argwhere((lab == best) & g)
    mn = lo_xy + cells.min(0) * c - margin
    mx = lo_xy + (cells.max(0) + 1) * c + margin
    return np.array([mn[0], mx[0], mn[1], mx[1]]), {"components": int(nlab),
                                                    "wall_cells_in_house": int(len(cells))}


def in_box(L: np.ndarray, box: np.ndarray) -> np.ndarray:
    return (L[:, 0] >= box[0]) & (L[:, 0] <= box[1]) & (L[:, 1] >= box[2]) & (L[:, 1] <= box[3])


def peak(h: np.ndarray, lo: float, hi: float, bin_: float = 0.02) -> float:
    edges = np.arange(lo, hi + bin_, bin_)
    if len(edges) < 3 or len(h) == 0:
        raise RuntimeError(f"no horizontal surfaces between {lo:.2f} and {hi:.2f} m")
    hist, _ = np.histogram(h, edges)
    hist = ndimage.gaussian_filter1d(hist.astype(float), 1.0)
    i = int(np.argmax(hist))
    return float(edges[i] + bin_ / 2)


def fit_plane(P: np.ndarray):
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    nrm = vt[2] if vt[2][2] >= 0 else -vt[2]
    return nrm, c


def floor_and_ceiling(L: np.ndarray, n_lev: np.ndarray, planar: np.ndarray) -> dict:
    """Floor and ceiling of the main living level.

    Tall wall columns (span >= 1.5 m) give the rough storey: wall-normal points stop ~0.2 m
    short of floor and ceiling because normals blur in the corners. Ceiling = strongest
    horizontal level above (wall tops - 0.3 m). Floor = strongest horizontal level under that
    ceiling and within 0.5 m below the wall bottoms, so yard, garage and furniture tops don't win
    even where furniture hides most of the floor. Both are refined by plane fits (+-4 cm)."""
    wall = planar & (np.abs(n_lev[:, 2]) < WALL_COS)
    W = L[wall]
    keys, inv, span, cnt = column_spans(W[:, :2], W[:, 2], 0.05)
    lo = np.full(len(keys), np.inf)
    hi = np.full(len(keys), -np.inf)
    np.minimum.at(lo, inv, W[:, 2])
    np.maximum.at(hi, inv, W[:, 2])
    tall = (span >= 1.5) & (cnt >= 5)
    if tall.sum() < 100:
        raise RuntimeError(f"only {tall.sum()} tall wall columns; can't find floor/ceiling")
    wall_bot = peak(lo[tall], float(lo[tall].min()), float(lo[tall].max()))
    wall_top = peak(hi[tall], float(hi[tall].min()), float(hi[tall].max()))

    H = L[planar & (np.abs(n_lev[:, 2]) > HORIZ_COS)]
    up = H[H[:, 2] > wall_top - 0.3]
    h_ceil_pk = peak(up[:, 2], float(up[:, 2].min()), float(up[:, 2].max()))
    c = 0.20
    o = H[:, :2].min(0)
    shape = tuple(np.floor((H[:, :2].max(0) - o) / c).astype(int) + 1)
    ce_all = H[np.abs(H[:, 2] - h_ceil_pk) < 0.15]
    ij = np.floor((ce_all[:, :2] - o) / c).astype(int)
    cov = np.zeros(shape, bool)
    cov[ij[:, 0], ij[:, 1]] = True
    cov = ndimage.binary_dilation(cov, iterations=1)
    hij = np.floor((H[:, :2] - o) / c).astype(int)
    covered = cov[hij[:, 0], hij[:, 1]]
    band = covered & (H[:, 2] > wall_bot - 0.5) & (H[:, 2] < wall_bot + 0.05)
    h_floor_pk = peak(H[band, 2], wall_bot - 0.5, wall_bot + 0.05)

    fl = H[covered & (np.abs(H[:, 2] - h_floor_pk) < 0.04)]
    ce = H[covered & (np.abs(H[:, 2] - h_ceil_pk) < 0.04)]
    nrm, ctr = fit_plane(fl)
    _, cctr = fit_plane(ce)
    return {"h_floor": float(ctr[2]), "h_ceiling": float(cctr[2]),
            "wall_bottoms_peak": wall_bot, "wall_tops_peak": wall_top,
            "floor_normal_lev": nrm, "floor_center_lev": ctr, "floor_points": int(len(fl)),
            "ceiling_points": int(len(ce)), "tall_wall_columns": int(tall.sum()),
            "cover": (o, c, cov)}


def ransac_horizontal_planes(L_hor: np.ndarray, max_planes=15, dist=0.02, min_share=0.02):
    """Spec step 5: iterative RANSAC; keep roughly horizontal planes with >= 2% of points."""
    pcd = to_pcd(L_hor)
    alive = np.arange(len(L_hor))
    keep = np.zeros(len(L_hor), bool)
    planes = []
    for _ in range(max_planes):
        if len(alive) < 3:
            break
        model, inl = pcd.segment_plane(distance_threshold=dist, ransac_n=3, num_iterations=1000)
        inl = np.asarray(inl, dtype=np.int64)
        if len(inl) < min_share * len(L_hor):
            break
        nz = abs(model[2]) / np.linalg.norm(model[:3])
        if nz > HORIZ_COS:
            keep[alive[inl]] = True
            planes.append({"normal": [float(x) for x in model[:3]], "d": float(model[3]),
                           "points": int(len(inl))})
        pcd = pcd.select_by_index(inl.tolist(), invert=True)
        alive = np.delete(alive, inl)
    return keep, planes


def wall_points(L: np.ndarray, n_lev: np.ndarray, planar: np.ndarray, h_floor: float, h_ceil: float):
    """Vertical planar points in 5 cm columns that span >= 1.5 m of height (walls, not furniture)."""
    wall = planar & (np.abs(n_lev[:, 2]) < WALL_COS) & \
        (L[:, 2] > h_floor - 0.10) & (L[:, 2] < h_ceil + 0.30)
    w = np.flatnonzero(wall)
    _, inv, span, cnt = column_spans(L[w, :2], L[w, 2], 0.05)
    good = (span >= 1.5) & (cnt >= 5)
    out = np.zeros(len(L), bool)
    out[w[good[inv]]] = True
    return out


def interior_mask(E: dict, P: np.ndarray, below=0.10, above=0.15) -> np.ndarray:
    """Points (in the empty frame) under the empty scan's ceiling and between its floor - below
    and ceiling + above: the indoor living level, without yard, garage slab or roof."""
    L = P @ E["Rl"].T
    o, c, cov = E["fc"]["cover"]
    ij = np.floor((L[:, :2] - o) / c).astype(np.int64)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < cov.shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < cov.shape[1])
    m = np.zeros(len(P), bool)
    m[ok] = cov[ij[ok, 0], ij[ok, 1]]
    return m & (L[:, 2] > E["fc"]["h_floor"] - below) & (L[:, 2] < E["fc"]["h_ceiling"] + above)


def build_clouds(S2: np.ndarray) -> dict:
    return {v: with_normals(S2 if v == 0.02 else voxel(S2, v), v) for v in (0.10, 0.05, 0.02)}


def analyse_scan(name: str, d: np.ndarray, rng, log) -> dict:
    """Everything up to structural clouds for one capture (all in its own original frame)."""
    idx, P, fstats = filter_splats(d)
    log(f"[{name}] filtered: {fstats['opacity_kept']:,} opaque+non-huge -> {len(P):,} after SOR")
    P10 = voxel(P, 0.10)
    n10, pl10 = local_geometry(P10, 0.30)
    u, ustats = detect_up(P10, n10, pl10, rng)
    Rl = rot_to_z(u)
    log(f"[{name}] up vector {np.round(u, 4).tolist()} "
        f"({ustats['share_planar_normals_on_up']:.0%} of planar normals within 5°)")
    L10 = P10 @ Rl.T
    box, bstats = house_footprint(L10, n10 @ Rl.T)
    log(f"[{name}] house footprint (leveled) {np.round(box, 2).tolist()} "
        f"= {box[1] - box[0]:.1f} x {box[3] - box[2]:.1f} m")
    LP = P @ Rl.T
    house = in_box(LP, box)
    P2 = voxel(P[house], 0.02)
    n2, pl2 = local_geometry(P2, 0.15, max_nn=60, ratio=0.3)
    L2 = P2 @ Rl.T
    nl2 = n2 @ Rl.T
    fc = floor_and_ceiling(L2, nl2, pl2)
    log(f"[{name}] floor h={fc['h_floor']:.3f} m ({fc['floor_points']:,} pts), ceiling "
        f"h={fc['h_ceiling']:.3f} m, storey height {fc['h_ceiling'] - fc['h_floor']:.3f} m "
        f"(wall bottoms/tops {fc['wall_bottoms_peak']:.2f}/{fc['wall_tops_peak']:.2f}, leveled)")
    hor = pl2 & (np.abs(nl2[:, 2]) > HORIZ_COS)
    hidx = np.flatnonzero(hor)
    keep, planes = ransac_horizontal_planes(L2[hidx])
    hstruct = np.zeros(len(L2), bool)
    hstruct[hidx[keep]] = True
    wstruct = wall_points(L2, nl2, pl2, fc["h_floor"], fc["h_ceiling"])
    struct = hstruct | wstruct
    log(f"[{name}] structure: {len(planes)} horizontal RANSAC planes ({hstruct.sum():,} pts) + "
        f"wall columns ({wstruct.sum():,} pts) of {len(P2):,} 2 cm points")
    clouds = build_clouds(P2[struct])
    return {"name": name, "filt_idx": idx, "P": P, "u": u, "Rl": Rl, "box": box, "fc": fc,
            "P2": P2, "L2": L2, "struct": struct, "hstruct": hstruct, "wstruct": wstruct,
            "planes": planes, "clouds": clouds, "filter_stats": fstats, "up_stats": ustats,
            "box_stats": bstats}
