"""Web copies of the aligned house crops, for the viewer and its GitHub Pages demo.

Writes the *base* scans that viewer/bake-lod.html turns into the shipped level-of-detail files
(viewer/public/scans/*_house.spz.N parts + lod.json, LoD tree precomputed so the browser doesn't build it at load):
  - viewer/bake/empty_base.spz, staged_base.spz   most visible splats (BASE_SPLATS)
  - viewer/public/scans/preview_house.spz         tiny empty-house preview (~3 MB, no LoD)

The empty scan is kept whole (6.3M splats); the staged one (12.2M) is cut to its 6M most visible
splats to keep the download reasonable. Slimming further visibly blurs fine detail (wall
paneling, brick), so don't trade quality for size here: a baked LoD file holds ~28% more splats
than its base and goes over GitHub's 100 MB limit, so bake-lod.html splits it into parts.

Slimming keeps the most visible splats: importance = opacity x projected area
(alpha * (sx*sy*sz)^(2/3)). It drops small splats first, which is where the fine detail lives,
hence the warning above. Inputs are read from out/ (never modified).

Run: align/.venv/bin/python align/slim_scans.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from splat_io import read_splat  # noqa: E402
from spz_io import write_spz  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")
DST = os.path.join(ROOT, "viewer", "public", "scans")
BASE_SPLATS = {"empty": None, "staged": 6_000_000}  # None = keep all
BAKE = os.path.join(ROOT, "viewer", "bake")
PREVIEW = 200_000


def importance(d):
    s = d["scale"].astype(np.float64)
    return d["rgba"][:, 3].astype(np.float64) / 255.0 * np.prod(s, axis=1) ** (2.0 / 3.0)


def top(d, n):
    if n is None or len(d) <= n:
        return d
    keep = np.argpartition(-importance(d), n)[:n]
    return d[np.sort(keep)]  # keep file order (spatially coherent, compresses better)


def write(name, d, dst=DST):
    path = os.path.join(dst, name)
    if os.path.islink(path):
        os.unlink(path)  # replace the dev symlink into out/ with a real file
    write_spz(path, d)
    print(f"  {name}: {len(d):,} splats, {os.path.getsize(path) / 1e6:.1f} MB")


def main():
    os.makedirs(DST, exist_ok=True)
    os.makedirs(BAKE, exist_ok=True)
    print("empty …")
    empty = read_splat(os.path.join(OUT, "empty_house.splat"))
    write("empty_base.spz", top(empty, BASE_SPLATS["empty"]), BAKE)
    prev = top(empty, PREVIEW).copy()
    # fewer, so each preview splat covers more: grow them a little to keep surfaces closed
    prev["scale"] *= 1.6
    write("preview_house.spz", prev)
    del empty
    print("staged …")
    staged = read_splat(os.path.join(OUT, "staged_house.splat"))
    write("staged_base.spz", top(staged, BASE_SPLATS["staged"]), BAKE)


if __name__ == "__main__":
    main()
