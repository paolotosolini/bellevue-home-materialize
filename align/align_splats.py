#!/usr/bin/env python3
"""Align a staged .splat capture into an empty capture's frame (see SPEC.md).

"""
from __future__ import annotations

import argparse
import glob
import json
import os
import resource
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from splat_io import (SPLAT_DTYPE, apply_similarity, decode_quat, encode_quat,  # noqa: E402
                      quat_to_rotmats, read_splat, sha256, write_splat)

T0 = time.time()


def log(msg: str) -> None:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS
    print(f"[{time.time() - T0:7.1f}s | peak {rss:5.2f} GB] {msg}", flush=True)


# ---------------------------------------------------------------- inputs
def identify_inputs(ref_dir: str) -> tuple[str, str]:
    files = sorted(glob.glob(os.path.join(ref_dir, "*.splat")))
    if len(files) != 2:
        sys.exit(f"Expected exactly two .splat files in {ref_dir}, found {len(files)}: {files}. "
                 "Pass --empty and --staged explicitly.")
    empty = [f for f in files if "empty" in os.path.basename(f).lower()]
    staged = [f for f in files if "staged" in os.path.basename(f).lower()]
    if len(empty) != 1 or len(staged) != 1 or empty == staged:
        sys.exit(f"Can't tell which file is empty vs staged: {files}. Pass --empty and --staged.")
    return empty[0], staged[0]


# ---------------------------------------------------------------- sanity
def pct(a, qs=(0, 1, 2, 50, 98, 99, 100)):
    return {f"p{q}": float(v) for q, v in zip(qs, np.percentile(a, qs))}


def rotation_order_test(d: np.ndarray, rng: np.random.Generator, n_sample: int = 50_000) -> dict:
    """Compare splat normals (axis of smallest scale) under w-first vs x-first decoding
    with local surface normals from position PCA. The right order gives small angles."""
    op = d["rgba"][:, 3] / 255.0
    sc = d["scale"].astype(np.float64)
    srt = np.sort(sc, axis=1)
    flat = (op >= 0.3) & (srt[:, 0] < 0.25 * srt[:, 1])
    idx_all = np.flatnonzero(op >= 0.3)
    cand = np.flatnonzero(flat)
    if len(cand) < 1000:
        return {"error": f"only {len(cand)} flat opaque splats"}
    pick = rng.choice(cand, size=min(n_sample, len(cand)), replace=False)

    # local PCA normals on a 2M-point opaque subsample for speed
    sub = rng.choice(idx_all, size=min(2_000_000, len(idx_all)), replace=False)
    P = d["pos"][sub].astype(np.float64)
    tree = cKDTree(P)
    Q = d["pos"][pick].astype(np.float64)
    _, nn = tree.query(Q, k=24, workers=-1)
    nb = P[nn] - P[nn].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    evals, evecs = np.linalg.eigh(cov)
    n_geo = evecs[:, :, 0]
    planar = evals[:, 0] < 0.1 * evals[:, 1]  # only trust well-defined local planes

    raw = d["rot"][pick]
    out = {"n_flat_sampled": int(len(pick)), "n_planar_neighbourhoods": int(planar.sum())}
    for name, perm in (("wxyz", [0, 1, 2, 3]), ("xyzw", [3, 0, 1, 2])):
        q, _ = decode_quat(raw[:, perm])
        R = quat_to_rotmats(q)
        ax = np.argmin(sc[pick], axis=1)
        n_spl = R[np.arange(len(pick)), :, ax]
        ang = np.degrees(np.arccos(np.clip(np.abs((n_spl * n_geo).sum(1)), 0, 1)))[planar]
        out[name] = {"median_deg": float(np.median(ang)),
                     "share_within_15deg": float((ang < 15).mean())}
    return out


def sanity(path: str, label: str, rng: np.random.Generator) -> dict:
    log(f"[{label}] reading {os.path.basename(path)}")
    d = read_splat(path)
    n = len(d)
    log(f"[{label}] {n:,} Gaussians ({os.path.getsize(path) / 2**20:,.1f} MiB)")
    pos = d["pos"]
    finite = np.isfinite(pos).all(1) & np.isfinite(d["scale"]).all(1)
    st = {"file": os.path.basename(path), "count": int(n), "non_finite": int((~finite).sum())}
    st["pos_min"] = pos.min(0).tolist()
    st["pos_max"] = pos.max(0).tolist()
    st["pos_pct"] = {ax: pct(pos[:, i]) for i, ax in enumerate("xyz")}
    st["scale_pct"] = {ax: pct(d["scale"][:, i]) for i, ax in enumerate("xyz")}
    mx = d["scale"].max(1)
    st["max_scale_pct"] = pct(mx)
    st["negative_scales"] = int((d["scale"] <= 0).sum())
    op = d["rgba"][:, 3] / 255.0
    st["opacity_pct"] = pct(op)
    st["share_opacity_lt_0.3"] = float((op < 0.3).mean())
    _, norms = decode_quat(d["rot"])
    st["quat_norm_pct"] = pct(norms)
    st["share_quat_norm_within_0.05"] = float((np.abs(norms - 1) < 0.05).mean())
    st["share_quat_norm_within_0.10"] = float((np.abs(norms - 1) < 0.10).mean())
    st["share_quat_bytes_reencode_identical"] = float(
        (encode_quat(decode_quat(d["rot"])[0]) == d["rot"]).all(1).mean())
    log(f"[{label}] rotation-order test")
    st["rotation_order_test"] = rotation_order_test(d, rng)
    return st


def round_trip(path: str, out_dir: str, label: str) -> dict:
    tmp = os.path.join(out_dir, f"_roundtrip_{label}.splat")
    d = read_splat(path)
    d2 = apply_similarity(d, 1.0, np.eye(3), np.zeros(3))
    write_splat(tmp, d2)
    ok = sha256(tmp) == sha256(path)
    os.remove(tmp)  # our own temp file in out/
    log(f"[{label}] round-trip identity read→transform→write byte-identical: {ok}")
    return {"byte_identical": ok}


def print_stats(st: dict) -> None:
    f = lambda v: f"{v:9.3f}"  # noqa: E731
    print(f"\n=== {st['file']}: {st['count']:,} Gaussians, non-finite {st['non_finite']}, "
          f"non-positive scales {st['negative_scales']}")
    print("position (m)   p0        p1        p2        p50       p98       p99       p100")
    for ax in "xyz":
        print(f"  {ax}       " + " ".join(f(v) for v in st["pos_pct"][ax].values()))
    print("scale (m)")
    for ax in "xyz":
        print(f"  {ax}       " + " ".join(f(v) for v in st["scale_pct"][ax].values()))
    print("  max     " + " ".join(f(v) for v in st["max_scale_pct"].values()))
    print("opacity  " + " ".join(f(v) for v in st["opacity_pct"].values()),
          f"| share < 0.3: {st['share_opacity_lt_0.3']:.1%}")
    print("quat |q| " + " ".join(f(v) for v in st["quat_norm_pct"].values()),
          f"| within ±0.05: {st['share_quat_norm_within_0.05']:.1%}, "
          f"±0.10: {st['share_quat_norm_within_0.10']:.1%}")
    rt = st["rotation_order_test"]
    if "error" in rt:
        print("rotation order test:", rt["error"])
    else:
        print(f"rotation order (splat normal vs local surface normal, "
              f"{rt['n_planar_neighbourhoods']:,} planar samples):")
        for k in ("wxyz", "xyzw"):
            print(f"  {k}: median {rt[k]['median_deg']:5.1f}°, within 15°: "
                  f"{rt[k]['share_within_15deg']:.1%}")


def scale_check(E, S, T_rigid, mode, log) -> tuple[np.ndarray, dict]:
    """Estimate relative scale with a point-to-point ICP with scaling on the indoor structure,
    started from the rigid fine result (both clouds then cover the same walls/floor/ceiling).
    auto: keep the scaled transform only if |s - 1| > 0.5 %."""
    import open3d as o3d
    from register import decompose
    reg = o3d.pipelines.registration
    r = reg.registration_icp(S["reg_clouds"][0.02], E["reg_clouds"][0.02], 0.04, T_rigid,
                             reg.TransformationEstimationPointToPoint(with_scaling=True),
                             reg.ICPConvergenceCriteria(1e-9, 1e-9, 100))
    s_est = decompose(r.transformation)[0]
    dev = abs(s_est - 1)
    use = mode == "on" or (mode == "auto" and dev > 0.005)
    why = ("forced on" if mode == "on" else "forced off" if mode == "off" else
           f"estimated scale differs from 1 by {dev:.3%} {'>' if use else '<='} 0.5%")
    log(f"scale check: point-to-point ICP with scaling gives s = {s_est:.5f} -> "
        f"{'scale ENABLED' if use else 'scale fixed at 1.0'} ({why})")
    info = {"estimated_scale": s_est, "deviation": dev, "enabled": bool(use), "reason": why,
            "fitness_4cm": float(r.fitness),
            "empty_storey_height_m": E["fc"]["h_ceiling"] - E["fc"]["h_floor"]}
    return (r.transformation if use else T_rigid), info


def write_report(out, R, files):
    m = R.get("metrics", {})
    L = []
    w = L.append
    w(f"# Alignment report: {R['staged']} → {R['empty']}\n")
    w(f"Generated {R['timestamp']} · seed {R['seed']} · runtime {R['runtime_s']:.0f} s · "
      f"peak memory {R['peak_rss_gb']:.1f} GB\n")
    if m:
        from validate import SPEC_INFO, THRESHOLDS
        w(f"**Result: {'ALL ACCEPTANCE METRICS PASS' if m['all_pass'] else 'VALIDATION FAILED'}**\n")
        w("## Acceptance metrics\n")
        w("Signed staged − empty offsets along the surface normal, on indoor structural points "
          "(2 cm voxels, pairs within 8 cm), median per 1 m tile; the metric is the median of "
          "|tile medians|. Tile medians average out the 3–5 cm per-point thickness of splat surfaces, "
          "so what remains is misalignment (shift, tilt, scale or warp).\n")
        nf = m["noise_floor"]
        w("| Metric | Aligned | Noise floor¹ | Threshold | Result |\n| --- | --- | --- | --- | --- |")
        t = m["tiles"]
        w(f"| Wall tile offset | {t['wall']['median_abs_tile_offset_cm']:.2f} cm "
          f"({t['wall']['tiles']} tiles, p90 {t['wall']['p90_abs_tile_offset_cm']:.2f}) | "
          f"{nf['tiles']['wall']['median_abs_tile_offset_cm']:.2f} cm | <= 1.0 cm | "
          f"{'PASS' if m['pass']['wall_tile_offset_cm'] else '**FAIL**'} |")
        w(f"| Floor/ceiling tile offset | {t['floor_ceiling']['median_abs_tile_offset_cm']:.2f} cm "
          f"({t['floor_ceiling']['tiles']} tiles, p90 {t['floor_ceiling']['p90_abs_tile_offset_cm']:.2f}) | "
          f"{nf['tiles']['floor_ceiling']['median_abs_tile_offset_cm']:.2f} cm | <= 1.0 cm | "
          f"{'PASS' if m['pass']['floor_ceiling_tile_offset_cm'] else '**FAIL**'} |")
        w(f"| Floor normal angle difference | {m['floor_normal_angle_deg']:.3f}° | – | <= 0.2° | "
          f"{'PASS' if m['pass']['floor_normal_angle_deg'] else '**FAIL**'} |")
        w("\n## Spec point metrics (information only)\n")
        w("Kept for comparison. On splat centres these are bounded by surface thickness: the noise "
          "floor column already misses the spec thresholds, so they can't be pass/fail here.\n")
        w("| Metric | Aligned | Noise floor¹ | Spec threshold |\n| --- | --- | --- | --- |")
        fmt = {"median_p2plane_cm": "{:.2f} cm", "p90_p2plane_cm": "{:.2f} cm", "icp_fitness_2cm": "{:.3f}"}
        names = {"median_p2plane_cm": "Median point-to-plane distance",
                 "p90_p2plane_cm": "90th-percentile distance", "icp_fitness_2cm": "Fitness at 2 cm"}
        for k, (op, v) in SPEC_INFO.items():
            w(f"| {names[k]} | {fmt[k].format(m[k])} | {fmt[k].format(nf[k])} | {op} {v} |")
        w(f"\n¹ Noise floor: two random halves of the empty capture scored against each other "
          f"(perfectly aligned by construction) — the best any alignment can reach.\n")
        w(f"Also: {m['overlap_share_within_10cm']:.0%} of staged structural points have an empty point "
          f"within 10 cm; ICP inlier RMSE at 2 cm {m['icp_inlier_rmse_2cm_cm']:.2f} cm; floor height "
          f"offset after alignment {m['floor_offset_cm']:+.2f} cm.\n")
    w("## Transform (staged → empty)\n")
    t = R["transform"]
    w(f"- scale s = {t['scale']:.6f}\n- rotation (axis-angle) {t['rotation_axis_angle_deg']:.3f}° about "
      f"{np.round(t['rotation_axis'], 4).tolist()}\n- translation t = {np.round(t['translation'], 4).tolist()} m")
    w("- 4×4 (row-major):\n\n```\n" + "\n".join(
        "  ".join(f"{x: .6f}" for x in row) for row in t["matrix_row_major"]) + "\n```\n")
    w("## Pipeline log\n")
    c = R["coarse"]
    w(f"- Inputs: empty `{R['empty']}` ({R['counts']['empty']:,} Gaussians), staged `{R['staged']}` "
      f"({R['counts']['staged']:,}).")
    for k in ("empty", "staged"):
        sc = R["scans"][k]
        w(f"- {k}: {sc['filter']['after_sor']:,} centres after filtering (opacity ≥ 0.3, max scale ≤ "
          f"{sc['filter']['max_scale_p99']:.3f} m, SOR); up vector {np.round(sc['up'], 4).tolist()}; "
          f"house footprint {sc['footprint_m'][0]:.1f} × {sc['footprint_m'][1]:.1f} m; "
          f"{sc['n_planes']} horizontal RANSAC planes + {sc['wall_pts']:,} wall points.")
    e_fc = R["scans"]["empty"]["fc"]
    w(f"- Empty floor at h = {e_fc['h_floor']:.3f} m, ceiling {e_fc['h_ceiling']:.3f} m (storey "
      f"{e_fc['h_ceiling'] - e_fc['h_floor']:.3f} m), leveled frame. **Detected up vector of the "
      f"reference (empty) frame: {np.round(R['scans']['empty']['up'], 4).tolist()}** "
      f"({'Y-down' if R['scans']['empty']['up'][1] < -0.9 else 'see vector'}); reference axes unchanged.")
    w(f"- Identity test: ICP fitness {c['identity_icp_fitness']:.3f} (< 0.6, so coarse search used)."
      if c["method"] != "identity" else "- Identity test passed; coarse search skipped.")
    if "yaw_deg" in c:
        w(f"- Coarse: height offset {c['dh_leveled']:+.3f} m; yaw {c['yaw_deg']:.1f}° (grid score "
          f"{c['yaw_score']:.3f}, next peak {c['yaw_second_peak']:.3f}, "
          f"{'ambiguous → FPFH' if c['yaw_ambiguous'] else 'unambiguous'}); fitness at 10 cm "
          f"{c['coarse_fitness_10cm']:.3f}.")
    sc = R["scale_check"]
    w(f"- Scale check: point-to-point ICP with scaling on indoor structure gives s = "
      f"{sc['estimated_scale']:.5f} → {'scaled transform used' if sc['enabled'] else 'scale fixed at 1.0'} "
      f"({sc['reason']}).")
    for st in R["fine"]["stages"]:
        w(f"- Fine ICP {int(st['voxel'] * 100)} cm{' (scaling)' if st.get('scaling') else ''}: fitness "
          f"{st['fitness']:.3f}, inlier RMSE {st['rmse'] * 100:.2f} cm.")
    w("")
    if "diff" in R:
        d = R["diff"]
        w("## Furniture diff\n")
        w(f"- {d['queried']:,} opaque indoor staged Gaussians checked; {d['candidates']:,} farther than "
          f"{R['params']['diff_threshold'] * 100:.0f} cm from any empty Gaussian.")
        w(f"- **{d['band_2cm_to_thr']:,} Gaussians lie between 2 and {R['params']['diff_threshold'] * 100:.0f} cm** "
          "(rugs and thin decor may be here; lower `--diff-threshold` to catch them).")
        w(f"- DBSCAN: {d['raw_clusters']} raw clusters → {d['objects']} objects; "
          f"{d['furniture_gaussians']:,} Gaussians in `furniture.splat` (incl. pulled-back soft edges).")
        w("\n| id | Gaussians | size (m, leveled) | height above floor (m) |\n| --- | --- | --- | --- |")
        for o in d["objects_list"][:40]:
            w(f"| {o['id']} | {o['splat_count']:,} | {' × '.join(f'{x:.2f}' for x in o['size_leveled_m'])} | "
              f"{o['height_above_floor_m'][0]:.2f} – {o['height_above_floor_m'][1]:.2f} |")
        if len(d["objects_list"]) > 40:
            w(f"| … | {len(d['objects_list']) - 40} more in objects.json | | |")
        w("")
    if "crop" in R:
        c = R["crop"]
        b = c["box_leveled_m"]
        w("## House crops\n")
        w(f"Same box for both scans (empty leveled frame): x {b[0]:.2f} … {b[1]:.2f} m, y {b[2]:.2f} … "
          f"{b[3]:.2f} m, height {c['height_range_leveled_m'][0]:.2f} … {c['height_range_leveled_m'][1]:.2f} m "
          "(floor − 1 m to ceiling + 4 m). All splats inside are kept, so the two files swap without a jump.\n")
        w("| File | Gaussians | .splat | .spz |\n| --- | --- | --- | --- |")
        for k in ("empty", "staged"):
            z = f"{c[k]['spz_mib']:.0f} MiB (`{c[k]['spz_file']}`)" if "spz_file" in c[k] else "–"
            w(f"| `{c[k]['file']}` | {c[k]['kept']:,} of {c[k]['of']:,} | {c[k]['mib']:.0f} MiB | {z} |")
        if "spz_file" in c["empty"]:
            e = c["staged"]["spz_roundtrip"]
            w("\n.spz files are SPZ v3 (gzip, Niantic reference layout) stored in **RUB axes** (y and z "
              "negated vs. the .splat files, a 180° turn about X), as the SPZ spec requires; readers "
              "convert back. `transform.json` matrices are in the .splat frame. Decode check (staged): "
              f"positions ≤ {e['pos_max_err_mm']:.2f} mm, rotation p99 {e['rot_err_deg_p99']:.2f}°, "
              f"scale ≤ {e['scale_ratio_max_err']:.1%}, colour ±{e['rgb_max_err']}, opacity exact.")
        w("")
    if "floor_rgb" in R:
        w(f"## Colour gap (for later)\n\nMedian floor RGB — empty {R['floor_rgb']['empty']}, staged "
          f"{R['floor_rgb']['staged']}.\n")
    w("## Checks\n")
    w(f"- Round-trip identity read → transform → write byte-identical: "
      f"{all(v['byte_identical'] for v in R['round_trip'].values())}")
    w(f"- Inputs unchanged (SHA-256 before = after): {R.get('inputs_unchanged')}")
    w(f"- Deterministic seed: {R['seed']} (re-run with the same seed and compare transform.json)\n")
    w("## Images\n")
    for k, f in files.items():
        w(f"### {k}\n\n![{k}]({f})\n")
    w("## Deviations from the spec\n")
    for dv in R["deviations"]:
        w(f"- {dv}")
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def main() -> None:
    import datetime
    import open3d as o3d
    from register import coarse_align, decompose, fine_align, transform
    from structure import analyse_scan
    import validate
    from diff import furniture_diff
    from scipy.spatial.transform import Rotation
    globals()["transform"] = transform

    ap = argparse.ArgumentParser(description=__doc__)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--empty")
    ap.add_argument("--staged")
    ap.add_argument("--out", default=os.path.join(root, "out"))
    ap.add_argument("--allow-scale", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--diff-threshold", type=float, default=0.04)
    ap.add_argument("--skip-diff", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-spz", action="store_true", help="don't write .spz copies of the crops")
    ap.add_argument("--crop-below", type=float, default=1.0,
                    help="house crop: metres kept below the floor (default 1.0)")
    ap.add_argument("--crop-above", type=float, default=4.0,
                    help="house crop: metres kept above the ceiling, for the roof (default 4.0)")
    ap.add_argument("--sanity-only", action="store_true",
                    help="run input sanity checks and round-trip test, then stop")
    a = ap.parse_args()

    if not (a.empty and a.staged):
        a.empty, a.staged = identify_inputs(os.path.join(root, "Reference"))
    out = os.path.abspath(a.out)
    for p in (a.empty, a.staged):
        if os.path.commonpath([os.path.abspath(p), out]) == out:
            sys.exit("Output folder must not contain the inputs")
    os.makedirs(out, exist_ok=True)
    o3d.utility.random.seed(a.seed)
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)

    log(f"[1/9] inputs: empty = {a.empty}")
    log(f"              staged = {a.staged}")
    hashes = {p: sha256(p) for p in (a.empty, a.staged)}
    R = {"empty": os.path.basename(a.empty), "staged": os.path.basename(a.staged),
         "sha256_before": {os.path.basename(k): v for k, v in hashes.items()},
         "seed": a.seed, "params": {"allow_scale": a.allow_scale, "diff_threshold": a.diff_threshold,
                                    "skip_diff": a.skip_diff},
         "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}

    log("[2/9] sanity checks and round-trip test")
    srng = np.random.default_rng(a.seed)
    R["sanity"] = {"empty": sanity(a.empty, "empty", srng), "staged": sanity(a.staged, "staged", srng)}
    for k in ("empty", "staged"):
        print_stats(R["sanity"][k])
    R["round_trip"] = {"empty": round_trip(a.empty, out, "empty"),
                       "staged": round_trip(a.staged, out, "staged")}
    if a.sanity_only:
        with open(os.path.join(out, "sanity.json"), "w") as f:
            json.dump(R, f, indent=2)
        return
    for k in ("empty", "staged"):
        rt = R["sanity"][k]["rotation_order_test"]
        if "error" in rt or rt["wxyz"]["median_deg"] > rt["xyzw"]["median_deg"]:
            sys.exit(f"{k}: rotation byte order doesn't look like w,x,y,z; stopping (see sanity).")
    if not all(v["byte_identical"] for v in R["round_trip"].values()):
        sys.exit("round-trip test failed; stopping")

    log("[3/9] load, filter, level, find house, floor, ceiling and structure")
    d_e = read_splat(a.empty)
    d_s = read_splat(a.staged)
    R["counts"] = {"empty": len(d_e), "staged": len(d_s)}
    rng = np.random.default_rng(a.seed)
    E = analyse_scan("empty", d_e, rng, log)
    S = analyse_scan("staged", d_s, rng, log)

    log("[4/9] coarse alignment")
    Tc, cinfo = coarse_align(E, S, log, a.seed)
    log("[5/9] fine alignment")
    from register import interior_clouds
    E["reg_clouds"], S["reg_clouds"] = interior_clouds(E, S, Tc, log)
    T_rigid, finfo = fine_align(E, S, Tc, False, log)
    T, sc = scale_check(E, S, T_rigid, a.allow_scale, log)
    R["free_scale_estimate"] = sc["estimated_scale"]
    # open3d's multithreaded ICP can differ in the last bit between runs; round the matrix
    # (1e-10 = 0.1 nm, far below float32 precision) so the same seed gives identical outputs.
    T = np.round(T, 10)
    s, Rm, t = decompose(T)
    rv = Rotation.from_matrix(Rm).as_rotvec()
    q = Rotation.from_matrix(Rm).as_quat()
    R["transform"] = {"scale": s, "rotation": Rm.tolist(), "translation": t.tolist(),
                      "rotation_quaternion_wxyz": [q[3], q[0], q[1], q[2]],
                      "rotation_axis": (rv / (np.linalg.norm(rv) or 1)).tolist(),
                      "rotation_axis_angle_deg": float(np.degrees(np.linalg.norm(rv))),
                      "matrix_row_major": T.tolist(),
                      "matrix_column_major_flat": T.T.ravel().tolist(),
                      "matrix_row_major_flat": T.ravel().tolist(),
                      "convention": "p_empty = s * R @ p_staged + t; matrix = [[s*R, t], [0, 1]]"}
    R["coarse"] = {k: v for k, v in cinfo.items() if k != "yaw_curve"}
    R["fine"] = finfo
    R["scale_check"] = sc
    R["scans"] = {k: {"up": X["u"].tolist(), "footprint_box_leveled": X["box"].tolist(),
                      "footprint_m": [X["box"][1] - X["box"][0], X["box"][3] - X["box"][2]],
                      "filter": X["filter_stats"], "n_planes": len(X["planes"]),
                      "planes": X["planes"], "wall_pts": int(X["wstruct"].sum()),
                      "fc": {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv)
                             for kk, vv in X["fc"].items() if kk != "cover"}}
                  for k, X in (("empty", E), ("staged", S))}
    R["deviations"] = [
        "Structure (step 5): whole-scene RANSAC only finds horizontal slabs (no single wall reaches 2 % "
        "of points), so registration uses RANSAC horizontal planes (2 cm, >= 2 %, up to 15) **plus** "
        "wall points from 5 cm columns whose vertical-normal points span >= 1.5 m (walls, not furniture).",
        "House crop: structure is limited to the house footprint (largest connected network of tall "
        "wall columns around the median splat), and fine ICP to the empty scan's indoor level (under its "
        "ceiling, floor - 10 cm to ceiling + 15 cm), so yard, garage slab, trees and eaves can't bias it.",
        "Floor (step 5): 'largest low plane' picks the yard or garage slab in the staged scan (its floor is "
        "mostly under furniture), so the floor is defined on the empty scan (level just below where tall "
        "walls end, under the ceiling); the staged floor for the angle metric is fitted after alignment "
        "at that level.",
        "Floor heights (step 6) are matched by cross-correlating the height profiles of all horizontal "
        "surfaces rather than two picked levels; ICP then refines.",
        "Scale check (step 4): instead of comparing 2-98 % extents (dominated by yard/trees, which differ "
        "between captures), scale is estimated directly by point-to-point ICP with scaling on the indoor "
        "structure after rigid ICP; the scaled result is used only if |s - 1| > 0.5 % (auto).",
        "Acceptance (agreed with the user): the spec's median / p90 point-to-plane and 2 cm fitness are "
        "unreachable on splat centres (two halves of the same capture fail them), so they are reported "
        "for information next to that noise floor; pass/fail uses per-1 m-tile median offsets of walls "
        "and floor/ceiling (<= 1.0 cm) plus the floor normal angle (<= 0.2°).",
    ]

    log("[6/9] validation metrics")
    m = validate.metrics(E, S, T, a.seed)
    R["metrics"] = m
    for k, ok in m["pass"].items():
        log(f"      {k}: {m[k]:.4f} {'PASS' if ok else 'FAIL'}")
    for k in validate.SPEC_INFO:
        log(f"      (info) {k}: {m[k]:.4f} vs noise floor {m['noise_floor'][k]:.4f}")

    log("[7/9] apply transform to all staged Gaussians and write")
    aligned = apply_similarity(d_s, s, Rm, t)
    write_splat(os.path.join(out, "staged_aligned.splat"), aligned)
    log(f"      wrote staged_aligned.splat ({len(aligned):,} Gaussians)")

    # house crops: one box (empty leveled frame) for both scans, so they swap seamlessly
    box = E["box"]
    h_lo = E["fc"]["h_floor"] - a.crop_below
    h_hi = E["fc"]["h_ceiling"] + a.crop_above
    R["crop"] = {"box_leveled_m": box.tolist(), "height_range_leveled_m": [h_lo, h_hi],
                 "note": "footprint of the empty house (tall-wall network + 0.75 m) in the empty "
                         "scan's leveled frame; all splats inside are kept, any opacity"}
    for label, data, fname in (("empty", d_e, "empty_house.splat"),
                               ("staged", aligned, "staged_house.splat")):
        L = data["pos"].astype(np.float64) @ E["Rl"].T
        keep = (L[:, 0] >= box[0]) & (L[:, 0] <= box[1]) & (L[:, 1] >= box[2]) & \
            (L[:, 1] <= box[3]) & (L[:, 2] >= h_lo) & (L[:, 2] <= h_hi)
        write_splat(os.path.join(out, fname), data[keep])
        R["crop"][label] = {"file": fname, "kept": int(keep.sum()), "of": int(len(data)),
                            "mib": float(keep.sum() * 32 / 2**20)}
        log(f"      wrote {fname}: {keep.sum():,} of {len(data):,} Gaussians "
            f"({keep.sum() * 32 / 2**20:,.0f} MiB)")
        if not a.skip_spz:
            from spz_io import read_spz, roundtrip_errors, write_spz
            sname = fname.replace(".splat", ".spz")
            nbytes = write_spz(os.path.join(out, sname), data[keep])
            err = roundtrip_errors(data[keep], read_spz(os.path.join(out, sname)))
            R["crop"][label].update({"spz_file": sname, "spz_mib": nbytes / 2**20, "spz_roundtrip": err})
            log(f"      wrote {sname}: {nbytes / 2**20:,.1f} MiB (SPZ v3, RUB axes); decode check: "
                f"pos <= {err['pos_max_err_mm']:.2f} mm, rot p99 {err['rot_err_deg_p99']:.2f}°, "
                f"rgb ±{err['rgb_max_err']}, opacity exact {err['opacity_identical']}")

    files = None
    if not m["all_pass"] or a.skip_diff:
        why = "validation failed" if not m["all_pass"] else "--skip-diff"
        log(f"[8/9] furniture diff skipped ({why})")
    else:
        log("[8/9] furniture diff")
        dres = furniture_diff(E, aligned, out, a.diff_threshold, log)
        R["diff"] = {k: v for k, v in dres.items() if k not in ("P_furn", "labels")}
        files = validate.render_all(E, S, T, out, dres["objects_list"], dres["P_furn"], dres["labels"])
    if files is None:
        files = validate.render_all(E, S, T, out)

    log("[9/9] report")
    Pe_op = E["P"]
    rgb_e, ne = validate.floor_rgb(d_e, E, Pe_op, E["filt_idx"])
    Ps_al = transform(S["P"], T)
    rgb_s, ns = validate.floor_rgb(d_s, E, Ps_al, S["filt_idx"])
    R["floor_rgb"] = {"empty": rgb_e, "staged": rgb_s, "n_empty": ne, "n_staged": ns}
    after = {p: sha256(p) for p in (a.empty, a.staged)}
    R["inputs_unchanged"] = after == hashes
    R["runtime_s"] = time.time() - T0
    R["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    import open3d, scipy, matplotlib
    R["versions"] = {"python": sys.version.split()[0], "numpy": np.__version__,
                     "scipy": scipy.__version__, "open3d": open3d.__version__,
                     "matplotlib": matplotlib.__version__}
    tj = {k: R[k] for k in ("timestamp", "empty", "staged", "sha256_before", "seed", "params",
                            "transform", "metrics", "scale_check", "free_scale_estimate", "coarse",
                            "fine", "inputs_unchanged", "runtime_s", "peak_rss_gb", "versions")}
    tj["up_vectors"] = {k: R["scans"][k]["up"] for k in ("empty", "staged")}
    tj["floor_rgb"] = R["floor_rgb"]
    tj["crop"] = R["crop"]
    if "diff" in R:
        tj["diff"] = {k: v for k, v in R["diff"].items() if k != "objects_list"}
    with open(os.path.join(out, "transform.json"), "w") as f:
        json.dump(tj, f, indent=2, default=float)
    write_report(out, R, files)
    log(f"inputs unchanged (SHA-256): {R['inputs_unchanged']}; runtime {R['runtime_s']:.0f} s; "
        f"peak memory {R['peak_rss_gb']:.1f} GB")
    log(f"report: {os.path.join(out, 'report.md')}")
    if not m["all_pass"]:
        print("\nVALIDATION FAILED: " + ", ".join(k for k, ok in m["pass"].items() if not ok) +
              ". Stopping before the furniture diff; see report.md.")
        sys.exit(2)


if __name__ == "__main__":
    main()
