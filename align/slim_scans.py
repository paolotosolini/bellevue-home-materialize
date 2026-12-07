"""Web copies of the aligned house crops, for the viewer and its GitHub Pages demo.

GitHub refuses files over 100 MB, and every visitor downloads the scans, so:
  - empty_house.spz    full empty crop (6.3M splats, ~94 MB)
  - staged_house.spz   staged crop slimmed to SLIM_STAGED splats (~90 MB)
  - preview_house.spz  tiny empty-house preview for the loading screen (~3 MB)

Slimming keeps the most visible splats: importance = opacity x projected area
(alpha * (sx*sy*sz)^(2/3)). The viewer's LoD only draws ~2.5M splats per scan at a time, so
dropping the faintest/smallest ones costs little. Inputs are read from out/ (never modified).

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
SLIM_STAGED = 6_000_000
PREVIEW = 200_000


def importance(d):
    s = d["scale"].astype(np.float64)
    return d["rgba"][:, 3].astype(np.float64) / 255.0 * np.prod(s, axis=1) ** (2.0 / 3.0)


def top(d, n):
    if len(d) <= n:
        return d
    keep = np.argpartition(-importance(d), n)[:n]
    return d[np.sort(keep)]  # keep file order (spatially coherent, compresses better)


def write(name, d):
    path = os.path.join(DST, name)
    if os.path.islink(path):
        os.unlink(path)  # replace the dev symlink into out/ with a real file
    write_spz(path, d)
    print(f"  {name}: {len(d):,} splats, {os.path.getsize(path) / 1e6:.1f} MB")


def main():
    os.makedirs(DST, exist_ok=True)
    print("empty …")
    empty = read_splat(os.path.join(OUT, "empty_house.splat"))
    write("empty_house.spz", empty)
    prev = top(empty, PREVIEW).copy()
    # fewer, so each preview splat covers more: grow them a little to keep surfaces closed
    prev["scale"] *= 1.6
    write("preview_house.spz", prev)
    del empty
    print("staged …")
    staged = read_splat(os.path.join(OUT, "staged_house.splat"))
    write("staged_house.spz", top(staged, SLIM_STAGED))


if __name__ == "__main__":
    main()
