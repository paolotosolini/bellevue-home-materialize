"""Build viewer/public/scene.json from the alignment outputs in out/.

World frame for the viewer = SPZ frame (RUB, as stored in out/*.spz) rotated so the empty
house's floor normal is exactly +Y. Contents: that rotation (quaternion for a three.js group),
floor / ceiling heights, house footprint, a 5 cm wall map (tall vertical structure of the empty
scan) used to stop the camera at walls, and a start pose in the living room.

Run: align/.venv/bin/python viewer/make_scene.py
"""
import base64
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "align"))
from scipy import ndimage  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from splat_io import read_splat  # noqa: E402
from structure import rot_to_z  # noqa: E402

RDF_TO_RUB = np.array([1.0, -1.0, -1.0])
# world-frame boxes (x0, x1, z0, z1) to keep out of the walkable area
EXCLUDE = {"front porch beyond the open front door": (3.38, 6.0, 8.2, 9.4)}


def main():
    out = os.path.join(ROOT, "out")
    tj = json.load(open(os.path.join(out, "transform.json")))
    crop = tj["crop"]
    u_rdf = np.array(tj["up_vectors"]["empty"])
    Rl = rot_to_z(u_rdf)                      # .splat (RDF) -> leveled (up = +z)
    u_rub = u_rdf * RDF_TO_RUB
    # Rw: RUB -> world with up exactly +Y (minimal rotation)
    Rw = Rotation.align_vectors([[0, 1, 0]], [u_rub])[0].as_matrix()

    def rdf_to_world(P):
        return (np.atleast_2d(P) * RDF_TO_RUB) @ Rw.T

    def lev_to_world(L):
        return rdf_to_world(np.atleast_2d(L) @ Rl)  # L = P Rl^T  ->  P = L Rl

    h_floor = crop["height_range_leveled_m"][0] + 1.0
    h_ceil = crop["height_range_leveled_m"][1] - 4.0
    b = crop["box_leveled_m"]
    corners_lev = np.array([[b[0], b[2], h_floor], [b[1], b[2], h_floor],
                            [b[1], b[3], h_floor], [b[0], b[3], h_floor]])
    cw = lev_to_world(corners_lev)
    floor_y = float(cw[:, 1].mean())
    ceil_y = float(lev_to_world([[0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), h_ceil]])[0, 1])
    print(f"floor y {floor_y:.3f} (corner spread {np.ptp(cw[:, 1]) * 100:.2f} cm), ceiling y {ceil_y:.3f}")

    # wall map from the empty scan: 5 cm columns whose opaque points span >= 1.5 m
    d = read_splat(os.path.join(out, "empty_house.splat"))
    op = d["rgba"][:, 3] >= 77
    W = rdf_to_world(d["pos"][op].astype(np.float64))
    band = (W[:, 1] > floor_y + 0.10) & (W[:, 1] < ceil_y - 0.10)
    W = W[band]
    cell = 0.05
    x0, z0 = cw[:, 0].min(), cw[:, 2].min()
    nx = int(np.ceil((cw[:, 0].max() - x0) / cell)) + 1
    nz = int(np.ceil((cw[:, 2].max() - z0) / cell)) + 1
    ix = np.clip(((W[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    iz = np.clip(((W[:, 2] - z0) / cell).astype(int), 0, nz - 1)
    key = iz * nx + ix
    lo = np.full(nx * nz, np.inf)
    hi = np.full(nx * nz, -np.inf)
    np.minimum.at(lo, key, W[:, 1])
    np.maximum.at(hi, key, W[:, 1])
    cnt = np.bincount(key, minlength=nx * nz)
    wall = ((hi - lo) >= 1.5) & (cnt >= 8)
    # window walls are only solid below the sill and above the header, so also block anything
    # solid between 0.2 and 0.8 m above the floor (sills, counters; doorways stay open)
    L = W[(W[:, 1] > floor_y + 0.2) & (W[:, 1] < floor_y + 0.8)]
    kl = np.clip(((L[:, 2] - z0) / cell).astype(int), 0, nz - 1) * nx + \
        np.clip(((L[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    llo = np.full(nx * nz, np.inf)
    lhi = np.full(nx * nz, -np.inf)
    np.minimum.at(llo, kl, L[:, 1])
    np.maximum.at(lhi, kl, L[:, 1])
    low_wall = ((lhi - llo) >= 0.4) & (np.bincount(kl, minlength=nx * nz) >= 8)
    print(f"tall-wall cells {wall.mean():.1%}, low-wall cells {(low_wall & ~wall).mean():.1%}")
    wall = wall | low_wall
    wall = ndimage.binary_closing(wall.reshape(nz, nx), iterations=1)
    wall = ndimage.binary_dilation(wall, iterations=1)
    print(f"wall map {nx} x {nz} cells, {wall.mean():.1%} wall")

    # indoor map: cells with ceiling overhead and floor underfoot. Walls have gaps at windows and doors; the ceiling
    # doesn't, so "no ceiling above" = outside (garden, porch) and is blocked like a wall.
    Wa = rdf_to_world(d["pos"][op].astype(np.float64))
    ce = Wa[np.abs(Wa[:, 1] - ceil_y) < 0.30]
    ix = np.clip(((ce[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    iz = np.clip(((ce[:, 2] - z0) / cell).astype(int), 0, nz - 1)
    ceil = (np.bincount(iz * nx + ix, minlength=nx * nz) >= 3).reshape(nz, nx)
    # ...and floor underfoot, at the main floor's height. Per-cell floor height: the most populated
    # 2 cm level between 0.8 m below and 0.12 m above the main floor (the camera follows it).
    lo_f, NB = floor_y - 0.80, 46
    fl = Wa[(Wa[:, 1] > lo_f) & (Wa[:, 1] < lo_f + NB * 0.02)]
    ix = np.clip(((fl[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    iz = np.clip(((fl[:, 2] - z0) / cell).astype(int), 0, nz - 1)
    ib = np.clip(((fl[:, 1] - lo_f) / 0.02).astype(int), 0, NB - 1)
    hist = np.bincount((iz * nx + ix) * NB + ib, minlength=nx * nz * NB).reshape(nz, nx, NB)
    floor = hist.max(2) >= 3
    fh = lo_f + (hist.argmax(2) + 0.5) * 0.02 - floor_y      # metres relative to floor_y
    fh = np.where(floor, fh, np.nan)
    # fill gaps with the nearest measured cell, then smooth out stray readings
    near = ndimage.distance_transform_edt(~floor, return_distances=False, return_indices=True)
    fh = ndimage.median_filter(fh[near[0], near[1]], size=7)
    fill = lambda m: ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=4))  # noqa: E731
    free = fill(ceil) & fill(floor) & ~wall
    # Main floor only: the lower level (~0.55 m down) is the garage, whose door is open to the
    # driveway, and the ground under the roof overhang outside is also lower.
    # patios just outside sit ~10-20 cm down; the indoor floor is within a few cm of level
    indoor = ndimage.binary_fill_holes(free & (fh > -0.08)) & free
    # Hand-placed exclusions (world x/z boxes) for spots the rules above can't tell from indoors:
    # the front door stands open onto a roofed porch at floor level.
    gx = x0 + (np.arange(nx) + 0.5) * cell
    gz = z0 + (np.arange(nz) + 0.5) * cell
    for name, (bx0, bx1, bz0, bz1) in EXCLUDE.items():
        box = (gz[:, None] >= bz0) & (gz[:, None] <= bz1) & (gx[None, :] >= bx0) & (gx[None, :] <= bx1)
        print(f"excluded {name}: {(indoor & box).sum() * cell * cell:.2f} m2")
        indoor &= ~box
    print(f"indoor cells {indoor.mean():.1%}; blocked = wall or outdoor; "
          f"indoor floor levels (cm): {np.unique(np.round(fh[indoor] * 10) * 10, return_counts=True)}")
    if "--png" in sys.argv:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        img = np.zeros((nz, nx, 3))
        img[fill(ceil)] = (0.3, 0.3, 0.45)
        img[indoor] = (0.85, 0.85, 0.8)
        img[wall] = (0.8, 0.2, 0.2)
        plt.imsave(sys.argv[sys.argv.index("--png") + 1], img, origin="lower")
    wall = wall | ~indoor

    # start pose: 2.5 m from the sectional (largest staged object near the living room),
    # toward the house centre, looking at it
    objs = json.load(open(os.path.join(out, "objects.json")))["objects"]
    sofa = max(objs[:3], key=lambda o: o["size_leveled_m"][0] * o["size_leveled_m"][1])
    c = rdf_to_world(np.array(sofa["centroid"]))[0]
    centre = cw.mean(0)
    v = centre - c
    v[1] = 0
    v /= np.linalg.norm(v)
    eye = 1.4
    start = c + v * 2.5
    start[1] = floor_y + eye
    si, sk = int((start[0] - x0) / cell), int((start[2] - z0) / cell)
    assert not wall[sk, si], "start pose is blocked"
    # walkable = the free area you can reach from the start; islands elsewhere become blocked
    lab, _ = ndimage.label(~wall)
    wall = lab != lab[sk, si]
    print(f"walkable from the start: {(~wall).mean():.1%} of the map")
    target = c.copy()
    target[1] = floor_y + 1.0

    q = Rotation.from_matrix(Rw).as_quat()  # x, y, z, w
    scene = {
        "scans": {"empty": "scans/empty_house.spz", "staged": "scans/staged_house.spz",
                  "preview": "scans/preview_house.spz"},
        "groupQuaternion": q.tolist(),
        "floorY": floor_y, "ceilingY": ceil_y, "eyeHeight": eye,
        "footprint": {"xMin": float(cw[:, 0].min()), "xMax": float(cw[:, 0].max()),
                      "zMin": float(cw[:, 2].min()), "zMax": float(cw[:, 2].max())},
        "walls": {"x0": float(x0), "z0": float(z0), "cell": cell, "nx": nx, "nz": nz,
                  "bits": base64.b64encode(np.packbits(wall.ravel()).tobytes()).decode()},
        "floor": {"note": "per wall-map cell, floor height in cm relative to floorY, int8",
                  "cm": base64.b64encode(np.clip(np.round(fh * 100), -127, 127).astype(np.int8).tobytes()).decode()},
        "start": {"position": start.tolist(), "lookAt": target.tolist()},
        "source": {"transform": "out/transform.json", "note": "world = Rw * RUB(.spz); RUB = RDF(.splat) * (1,-1,-1)"},
    }
    dst = os.path.join(ROOT, "viewer", "public", "scene.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w") as f:
        json.dump(scene, f, indent=1)
    print(f"wrote {dst}; start {np.round(start, 2).tolist()} looking at object {sofa['id']}")


if __name__ == "__main__":
    main()
