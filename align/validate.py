"""Fit metrics and proof images."""
from __future__ import annotations

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from register import transform  # noqa: E402
from structure import fit_plane, interior_mask  # noqa: E402

reg = o3d.pipelines.registration
BLUE = np.array([0.12, 0.47, 0.71])
ORANGE = np.array([1.0, 0.50, 0.05])
# Acceptance (agreed after the spec's point metrics proved unreachable on splat centres: two
# halves of the same capture, perfectly aligned, already fail p90 and fitness).
THRESHOLDS = {"wall_tile_offset_cm": ("<=", 1.0), "floor_ceiling_tile_offset_cm": ("<=", 1.0),
              "floor_normal_angle_deg": ("<=", 0.2)}
SPEC_INFO = {"median_p2plane_cm": ("<=", 1.0), "p90_p2plane_cm": ("<=", 2.5),
             "icp_fitness_2cm": (">=", 0.7)}


def point_metrics(src_pts: np.ndarray, tgt) -> dict:
    """Spec point metrics (info only): point-to-plane distances for pairs within 10 cm and
    the share of source points with a target point within 2 cm."""
    B = np.asarray(tgt.points)
    nB = np.asarray(tgt.normals)
    d, j = cKDTree(B).query(src_pts, distance_upper_bound=0.10, workers=-1)
    ok = np.isfinite(d)
    p2pl = np.abs(((src_pts[ok] - B[j[ok]]) * nB[j[ok]]).sum(1)) * 100
    return {"median_p2plane_cm": float(np.median(p2pl)), "p90_p2plane_cm": float(np.percentile(p2pl, 90)),
            "icp_fitness_2cm": float((d <= 0.02).mean()), "overlap_share_within_10cm": float(ok.mean()),
            "pairs_used": int(ok.sum())}


def tile_offsets(A_lev: np.ndarray, B_lev: np.ndarray, nB_lev: np.ndarray, tile=1.0, min_pairs=50):
    """Signed staged-minus-empty offsets along the surface normal, median per 1 m tile.
    Per-point splat noise averages out in a tile median; a misalignment (shift, tilt, scale,
    warp) shows as tiles consistently off zero."""
    d, j = cKDTree(B_lev).query(A_lev, distance_upper_bound=0.08, workers=-1)
    ok = np.isfinite(d)
    A, Bj, n = A_lev[ok], B_lev[j[ok]], nB_lev[j[ok]]
    res = {}
    for name, axes in (("wall", (0, 1)), ("floor_ceiling", (2,))):
        offs, keys = [], []
        for ax in axes:
            sel = np.abs(n[:, ax]) > 0.9
            offs.append((A[sel, ax] - Bj[sel, ax]) * 100)
            keys.append(np.column_stack([np.floor(A[sel, :2] / tile).astype(np.int64),
                                         np.full(sel.sum(), ax)]))
        off = np.concatenate(offs)
        key = np.concatenate(keys)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        order = np.argsort(inv, kind="stable")
        bounds = np.cumsum(cnt)[:-1]
        med = np.array([np.median(g) for g in np.split(off[order], bounds)])
        med = med[cnt >= min_pairs]
        res[name] = {"median_abs_tile_offset_cm": float(np.median(np.abs(med))),
                     "p90_abs_tile_offset_cm": float(np.percentile(np.abs(med), 90)),
                     "mean_signed_tile_offset_cm": float(med.mean()), "tiles": int(len(med))}
    return res


def noise_floor(E: dict, seed: int) -> dict:
    """Spec point metrics for two random halves of the empty capture (perfect alignment)."""
    from structure import build_clouds, voxel
    ref = E["P2"][E["struct"]]
    ref = ref[interior_mask(E, ref)]
    tree = cKDTree(ref)
    perm = np.random.default_rng(seed).permutation(len(E["P"]))
    half = len(perm) // 2
    parts = []
    for idx in (perm[:half], perm[half:]):
        P2 = voxel(E["P"][np.sort(idx)], 0.02)
        dd, _ = tree.query(P2, distance_upper_bound=0.01, workers=-1)
        parts.append(P2[np.isfinite(dd)])
    tgt = build_clouds(parts[1])[0.02]
    m = point_metrics(parts[0], tgt)
    Rl = E["Rl"]
    m["tiles"] = tile_offsets(parts[0] @ Rl.T, np.asarray(tgt.points) @ Rl.T,
                              np.asarray(tgt.normals) @ Rl.T)
    return m


def metrics(E: dict, S: dict, T: np.ndarray, seed: int = 0) -> dict:
    src, tgt = S["reg_clouds"][0.02], E["reg_clouds"][0.02]
    A = transform(np.asarray(src.points), T)
    m = point_metrics(A, tgt)
    fit = reg.evaluate_registration(src, tgt, 0.02, T)
    Rl = E["Rl"]
    tiles = tile_offsets(A @ Rl.T, np.asarray(tgt.points) @ Rl.T, np.asarray(tgt.normals) @ Rl.T)

    # floor normal: empty floor plane vs. staged floor fitted after alignment at the same level
    nE_lev = E["fc"]["floor_normal_lev"]
    hE = E["fc"]["h_floor"]
    Ps = transform(S["P2"][S["hstruct"]], T)
    Ls = Ps @ Rl.T
    inside = interior_mask(E, Ps, below=0.05, above=10.0)
    near = inside & (np.abs(Ls[:, 2] - hE) < 0.04)
    nS_lev, cS = fit_plane(Ls[near])
    ang = float(np.degrees(np.arccos(np.clip(abs(nE_lev @ nS_lev), -1, 1))))
    m.update({"wall_tile_offset_cm": tiles["wall"]["median_abs_tile_offset_cm"],
              "floor_ceiling_tile_offset_cm": tiles["floor_ceiling"]["median_abs_tile_offset_cm"],
              "tiles": tiles, "floor_normal_angle_deg": ang,
              "icp_inlier_rmse_2cm_cm": float(fit.inlier_rmse * 100),
              "floor_offset_cm": float((cS[2] - E["fc"]["floor_center_lev"][2]) * 100),
              "staged_floor_points": int(near.sum())})
    m["noise_floor"] = noise_floor(E, seed)
    m["pass"] = {k: (m[k] <= v if op == "<=" else m[k] >= v) for k, (op, v) in THRESHOLDS.items()}
    m["spec_info_pass"] = {k: (m[k] <= v if op == "<=" else m[k] >= v) for k, (op, v) in SPEC_INFO.items()}
    m["all_pass"] = all(m["pass"].values())
    return m


# ------------------------------------------------------------------ rendering
def _alpha(XY, ext, px, sat):
    bx = np.arange(ext[0], ext[1] + px, px)
    by = np.arange(ext[2], ext[3] + px, px)
    h, _, _ = np.histogram2d(XY[:, 0], XY[:, 1], bins=[bx, by])
    return np.clip(h / sat, 0, 1).T


def blend(layers, ext, px=0.03, sat=3):
    """Multiply-blend point layers [(XY, rgb)] onto white: overlap shows dark."""
    img = None
    for XY, rgb in layers:
        a = _alpha(XY, ext, px, sat)[..., None]
        lay = 1 - a * (1 - rgb)
        img = lay if img is None else img * lay
    return img


def _panel(ax, img, ext, title, xlabel="x (m)", ylabel="y (m)"):
    ax.imshow(img, origin="lower", extent=ext, interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)


def _legend(ax):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="empty"), Patch(color=ORANGE, label="staged (aligned)"),
                       Patch(color=BLUE * ORANGE, label="both")], loc="upper right")


def render_all(E, S, T, out, objects=None, P_furn=None, labels=None):
    Rl = E["Rl"]
    box = E["box"]
    ext = [box[0], box[1], box[2], box[3]]
    fs = (max(8, (ext[1] - ext[0]) * 0.8), max(8, (ext[3] - ext[2]) * 0.8))
    Le_s = (E["P2"][E["struct"]]) @ Rl.T
    Ls_s = transform(S["P2"][S["struct"]], T) @ Rl.T
    files = {}

    # overlay_top
    fig, ax = plt.subplots(figsize=fs)
    _panel(ax, blend([(Le_s[:, :2], BLUE), (Ls_s[:, :2], ORANGE)], ext), ext,
           "Top-down, structural points (empty leveled frame)")
    _legend(ax)
    fig.tight_layout()
    fig.savefig(f"{out}/overlay_top.png", dpi=110)
    plt.close(fig)
    files["overlay_top"] = "overlay_top.png"

    # slices use all filtered points
    LeP = E["P"] @ Rl.T
    LsP = transform(S["P"], T) @ Rl.T
    hz = E["fc"]["h_floor"] + 1.2
    se = np.abs(LeP[:, 2] - hz) < 0.02
    ss = np.abs(LsP[:, 2] - hz) < 0.02
    fig, ax = plt.subplots(figsize=fs)
    _panel(ax, blend([(LeP[se, :2], BLUE), (LsP[ss, :2], ORANGE)], ext, px=0.02, sat=2), ext,
           f"Horizontal slice: 4 cm slab at floor + 1.2 m")
    _legend(ax)
    fig.tight_layout()
    fig.savefig(f"{out}/slice_horizontal.png", dpi=110)
    plt.close(fig)
    files["slice_horizontal"] = "slice_horizontal.png"

    yc = 0.5 * (box[2] + box[3])
    ve = (np.abs(LeP[:, 1] - yc) < 0.02) & (LeP[:, 0] > box[0]) & (LeP[:, 0] < box[1])
    vs = (np.abs(LsP[:, 1] - yc) < 0.02) & (LsP[:, 0] > box[0]) & (LsP[:, 0] < box[1])
    vext = [box[0], box[1], E["fc"]["h_floor"] - 0.8, E["fc"]["h_ceiling"] + 0.8]
    fig, ax = plt.subplots(figsize=(fs[0], 5))
    _panel(ax, blend([(LeP[ve][:, [0, 2]], BLUE), (LsP[vs][:, [0, 2]], ORANGE)], vext,
                     px=0.015, sat=2), vext,
           f"Vertical slice: 4 cm slab at y = {yc:.2f} m (house centre)", "x (m)", "height (m)")
    _legend(ax)
    fig.tight_layout()
    fig.savefig(f"{out}/slice_vertical.png", dpi=110)
    plt.close(fig)
    files["slice_vertical"] = "slice_vertical.png"

    # before / after
    Ls_raw = S["P2"][S["struct"]] @ Rl.T
    allxy = np.vstack([Le_s[:, :2], Ls_raw[:, :2]])
    lo, hi = np.percentile(allxy, 0.5, 0), np.percentile(allxy, 99.5, 0)
    bext = [lo[0] - 1, hi[0] + 1, lo[1] - 1, hi[1] + 1]
    fig, ax = plt.subplots(1, 2, figsize=(2 * fs[0], fs[1]))
    _panel(ax[0], blend([(Le_s[:, :2], BLUE), (Ls_raw[:, :2], ORANGE)], bext, px=0.05, sat=2),
           bext, "Before alignment (raw coordinates)")
    _panel(ax[1], blend([(Le_s[:, :2], BLUE), (Ls_s[:, :2], ORANGE)], ext), ext, "After alignment")
    _legend(ax[1])
    fig.tight_layout()
    fig.savefig(f"{out}/before_after_top.png", dpi=90)
    plt.close(fig)
    files["before_after_top"] = "before_after_top.png"

    if P_furn is not None and len(P_furn):
        Lw = E["P2"][E["wstruct"]] @ Rl.T
        Lf = P_furn @ Rl.T
        fig, ax = plt.subplots(figsize=fs)
        base = blend([(Lw[:, :2], np.array([0.55, 0.55, 0.55]))], ext)
        ax.imshow(base, origin="lower", extent=ext)
        cmap = plt.get_cmap("tab20")
        sub = np.random.default_rng(0).permutation(len(Lf))[:400_000]
        ax.scatter(Lf[sub, 0], Lf[sub, 1], s=0.3, c=cmap(labels[sub] % 20), linewidths=0)
        for o in objects:
            c = np.asarray(o["centroid"]) @ Rl.T
            ax.text(c[0], c[1], str(o["id"]), fontsize=7, ha="center", va="center")
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect("equal")
        ax.set_title(f"Furniture clusters ({len(objects)}) over empty walls")
        fig.tight_layout()
        fig.savefig(f"{out}/furniture_top.png", dpi=110)
        plt.close(fig)
        files["furniture_top"] = "furniture_top.png"
    return files


def floor_rgb(d, E, P_in_empty_frame, idx_opaque):
    """Median RGB of opaque Gaussians within 2 cm of the empty floor plane, indoors."""
    L = P_in_empty_frame @ E["Rl"].T
    m = interior_mask(E, P_in_empty_frame, below=0.05, above=10.0)
    m &= np.abs(L[:, 2] - E["fc"]["h_floor"]) < 0.02
    rgb = d["rgba"][idx_opaque[m], :3]
    return [int(x) for x in np.median(rgb, axis=0)], int(m.sum())
