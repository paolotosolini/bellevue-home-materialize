"""Furniture diff: staged Gaussians far from every empty Gaussian, clustered into objects."""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.spatial import cKDTree

from splat_io import write_splat
from structure import interior_mask, to_pcd


def furniture_diff(E: dict, aligned: np.ndarray, out: str, thr: float, log,
                   eps=0.05, min_pts=50, min_cluster=2000, min_dim=0.10, pad=0.02) -> dict:
    A = aligned["pos"].astype(np.float64)
    op = aligned["rgba"][:, 3] / 255.0
    region = interior_mask(E, A, below=0.05, above=-0.05)  # indoors, floor-5 cm .. ceiling-5 cm
    q = np.flatnonzero((op >= 0.3) & region)
    log(f"diff: KD-tree on {len(E['P']):,} filtered empty centres; querying {len(q):,} "
        f"opaque indoor staged Gaussians")
    dist, _ = cKDTree(E["P"]).query(A[q], workers=-1)
    cand = q[dist > thr]
    band = int(((dist > 0.02) & (dist <= thr)).sum())
    log(f"diff: {len(cand):,} candidates > {thr * 100:.0f} cm; {band:,} between 2 and "
        f"{thr * 100:.0f} cm (rugs / thin decor may hide here)")

    log(f"diff: DBSCAN eps {eps * 100:.0f} cm, min {min_pts} pts on {len(cand):,} points")
    labels = np.asarray(to_pcd(A[cand]).cluster_dbscan(eps=eps, min_points=min_pts,
                                                       print_progress=False))
    n_raw = int(labels.max() + 1) if len(labels) else 0
    Lc = A[cand] @ E["Rl"].T
    kept = []
    for k in range(n_raw):
        m = np.flatnonzero(labels == k)
        if len(m) < min_cluster:
            continue
        ext = Lc[m].max(0) - Lc[m].min(0)
        if np.all(ext < min_dim):
            continue
        kept.append((len(m), k, m))
    kept.sort(key=lambda x: (-x[0], x[1]))
    log(f"diff: {n_raw} raw clusters -> {len(kept)} kept (>= {min_cluster} Gaussians, "
        f">= {min_dim * 100:.0f} cm in some dimension); noise {int((labels < 0).sum()):,}")

    low = np.flatnonzero((op < 0.3) & region)
    taken = np.zeros(len(A), bool)
    os.makedirs(os.path.join(out, "objects"), exist_ok=True)
    objects, members_all, lab_all = [], [], []
    for i, (n, _, m) in enumerate(kept, start=1):
        core = cand[m]
        mn, mx = A[core].min(0) - pad, A[core].max(0) + pad
        inb = low[np.all((A[low] >= mn) & (A[low] <= mx), axis=1) & ~taken[low]]
        members = np.concatenate([core, inb])
        members = members[~taken[members]]
        taken[members] = True
        fname = f"obj_{i:03d}.splat"
        write_splat(os.path.join(out, "objects", fname), aligned[np.sort(members)])
        L = A[core] @ E["Rl"].T
        objects.append({
            "id": i, "file": f"objects/{fname}", "splat_count": int(len(members)),
            "opaque_count": int(len(core)), "pulled_back_low_opacity": int(len(inb)),
            "bbox_min": A[members].min(0).round(4).tolist(),
            "bbox_max": A[members].max(0).round(4).tolist(),
            "centroid": A[core].mean(0).round(4).tolist(),
            "size_leveled_m": (L.max(0) - L.min(0)).round(3).tolist(),
            "height_above_floor_m": [round(float(L[:, 2].min() - E["fc"]["h_floor"]), 3),
                                     round(float(L[:, 2].max() - E["fc"]["h_floor"]), 3)]})
        members_all.append(members)
        lab_all.append(np.full(len(members), i))
    if members_all:
        allm = np.concatenate(members_all)
        labs = np.concatenate(lab_all)
        order = np.argsort(allm)
        write_splat(os.path.join(out, "furniture.splat"), aligned[allm[order]])
    else:
        allm, labs = np.zeros(0, int), np.zeros(0, int)
        write_splat(os.path.join(out, "furniture.splat"), aligned[:0])
    with open(os.path.join(out, "objects.json"), "w") as f:
        json.dump({"frame": "empty capture (same as staged_aligned.splat)",
                   "params": {"diff_threshold_m": thr, "dbscan_eps_m": eps,
                              "dbscan_min_points": min_pts, "min_cluster": min_cluster,
                              "min_dim_m": min_dim, "bbox_pad_m": pad},
                   "objects": objects}, f, indent=2)
    log(f"diff: furniture.splat {len(allm):,} Gaussians in {len(objects)} objects")
    return {"queried": int(len(q)), "candidates": int(len(cand)), "band_2cm_to_thr": band,
            "raw_clusters": n_raw, "objects": len(objects), "furniture_gaussians": int(len(allm)),
            "dbscan_noise": int((labels < 0).sum()), "objects_list": objects,
            "P_furn": A[allm], "labels": labs}
