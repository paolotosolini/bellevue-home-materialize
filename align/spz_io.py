"""Write/read Niantic SPZ version 3 (gzip) from antimatter15 .splat records.

Format per Niantic's reference implementation (github.com/nianticlabs/spz, src/cc/load-spz.cc):
gzip( 16-byte header | positions | alphas | colors | scales | rotations ), SH degree 0.
  header: magic 0x5053474E ("NGSP"), version u32 = 3, numPoints u32, shDegree u8 = 0,
          fractionalBits u8 = 12, flags u8 = 0, reserved u8 = 0
  positions: 3 x 24-bit signed fixed point (1/4096 m), little-endian
  alpha:     sigmoid(logit) * 255  (= the .splat opacity byte)
  colors:    f_dc * (0.15 * 255) + 127.5, with f_dc = (rgb - 0.5) / SH_C0
  scales:    (ln(scale) + 10) * 16
  rotations: smallest-three, u32: bits 30-31 = index of largest |q| (xyzw order), then three
             10-bit fields (sign bit 9 relative to the largest, 9-bit magnitude / sqrt(1/2))
Coordinates: SPZ stores RUB (OpenGL/three.js). .splat/PLY data is RDF, so by default positions
and quaternion y, z are negated on write (a 180° turn about X, no mirroring) and on read.

Run as a script to convert: python spz_io.py in.splat out.spz [--from rdf|none]
"""
from __future__ import annotations

import gzip
import struct

import numpy as np

from splat_io import SPLAT_DTYPE, decode_quat, encode_quat

MAGIC = 0x5053474E
VERSION = 3
FRAC_BITS = 12
SH_C0 = 0.28209479177387814
COLOR_SCALE = 0.15
SQRT1_2 = 0.7071067811865476


def _u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def splat_to_spz_bytes(d: np.ndarray, flip_rdf_to_rub: bool = True) -> bytes:
    n = len(d)
    flip = np.array([1.0, -1.0, -1.0]) if flip_rdf_to_rub else np.ones(3)

    # positions: 24-bit fixed point
    fx = np.round(d["pos"].astype(np.float64) * flip * (1 << FRAC_BITS)).astype(np.int64)
    if np.abs(fx).max(initial=0) >= (1 << 23):
        raise ValueError("position outside SPZ range (±2048 m at 12 fractional bits)")
    fx &= 0xFFFFFF
    pos = np.stack([fx & 0xFF, (fx >> 8) & 0xFF, (fx >> 16) & 0xFF], -1).astype(np.uint8)

    alpha = d["rgba"][:, 3].copy()  # sigmoid(logit)*255 is exactly the stored opacity byte
    f_dc = (d["rgba"][:, :3].astype(np.float64) / 255.0 - 0.5) / SH_C0
    colors = _u8(f_dc * (COLOR_SCALE * 255.0) + 127.5)
    scales = _u8((np.log(np.maximum(d["scale"].astype(np.float64), 1e-30)) + 10.0) * 16.0)

    # rotations: .splat is w,x,y,z -> xyzw, flip, smallest-three
    q_wxyz, _ = decode_quat(d["rot"])
    q = np.column_stack([q_wxyz[:, 1:], q_wxyz[:, 0]])
    q[:, :3] *= np.array([flip[1] * flip[2], flip[0] * flip[2], flip[0] * flip[1]])
    il = np.argmax(np.abs(q), axis=1)  # first max wins ties, as in the reference
    negate = q[np.arange(n), il] < 0
    comp = il.astype(np.uint64)
    for slot in range(3):  # components other than the largest, in ascending index order
        idx = np.where(slot >= il, slot + 1, slot)
        v = q[np.arange(n), idx]
        negbit = ((v < 0) ^ negate).astype(np.uint64)
        mag = np.floor(511.0 * (np.abs(v) / SQRT1_2) + 0.5).astype(np.uint64)
        mag = np.minimum(mag, 511)
        comp = (comp << np.uint64(10)) | (negbit << np.uint64(9)) | mag
    rot = comp.astype("<u4").view(np.uint8).reshape(n, 4)

    header = struct.pack("<IIIBBBB", MAGIC, VERSION, n, 0, FRAC_BITS, 0, 0)
    raw = b"".join([header, pos.tobytes(), alpha.tobytes(), colors.tobytes(),
                    scales.tobytes(), rot.tobytes()])
    return gzip.compress(raw, compresslevel=9, mtime=0)  # mtime=0: same input -> same bytes


def write_spz(path: str, d: np.ndarray, flip_rdf_to_rub: bool = True) -> int:
    data = splat_to_spz_bytes(d, flip_rdf_to_rub)
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


def read_spz(path: str, flip_rub_to_rdf: bool = True) -> np.ndarray:
    """Decode an SPZ v2/v3 (gzip, SH degree 0) file back to .splat records (for verification)."""
    with open(path, "rb") as f:
        raw = gzip.decompress(f.read())
    magic, ver, n, shd, fb, _, _ = struct.unpack_from("<IIIBBBB", raw, 0)
    if magic != MAGIC or ver not in (2, 3) or shd != 0:
        raise ValueError(f"unsupported spz: magic {magic:#x} version {ver} sh {shd}")
    o = 16
    b = np.frombuffer(raw, np.uint8, 9 * n, o).reshape(n, 3, 3).astype(np.int64)
    o += 9 * n
    fx = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
    fx = np.where(fx & 0x800000, fx - (1 << 24), fx)
    flip = np.array([1.0, -1.0, -1.0]) if flip_rub_to_rdf else np.ones(3)
    pos = fx / float(1 << fb) * flip
    alpha = np.frombuffer(raw, np.uint8, n, o).copy()
    o += n
    col = np.frombuffer(raw, np.uint8, 3 * n, o).reshape(n, 3).astype(np.float64)
    o += 3 * n
    sc = np.frombuffer(raw, np.uint8, 3 * n, o).reshape(n, 3).astype(np.float64)
    o += 3 * n
    if ver == 3:
        comp = np.frombuffer(raw, "<u4", n, o).astype(np.uint64)
        q = np.zeros((n, 4))
        il = (comp >> np.uint64(30)).astype(np.int64)
        c = comp.copy()
        for i in range(3, -1, -1):
            m = il != i
            mag = (c & np.uint64(511)).astype(np.float64)
            neg = ((c >> np.uint64(9)) & np.uint64(1)).astype(bool)
            val = SQRT1_2 * mag / 511.0
            q[m, i] = np.where(neg, -val, val)[m]
            c = np.where(m, c >> np.uint64(10), c)
        q[np.arange(n), il] = np.sqrt(np.maximum(0, 1 - (q ** 2).sum(1)))
    else:
        r = np.frombuffer(raw, np.uint8, 3 * n, o).reshape(n, 3).astype(np.float64)
        xyz = r / 127.5 - 1.0
        q = np.column_stack([xyz, np.sqrt(np.maximum(0, 1 - (xyz ** 2).sum(1)))])
    q[:, :3] *= np.array([flip[1] * flip[2], flip[0] * flip[2], flip[0] * flip[1]])
    out = np.zeros(n, SPLAT_DTYPE)
    out["pos"] = pos.astype(np.float32)
    out["scale"] = np.exp(sc / 16.0 - 10.0).astype(np.float32)
    f_dc = (col / 255.0 - 0.5) / COLOR_SCALE
    out["rgba"][:, :3] = _u8((0.5 + SH_C0 * f_dc) * 255.0)
    out["rgba"][:, 3] = alpha
    out["rot"] = encode_quat(np.column_stack([q[:, 3], q[:, :3]]))
    return out


def roundtrip_errors(src: np.ndarray, back: np.ndarray) -> dict:
    """Compare a .splat array with its SPZ decode (same order)."""
    qa, _ = decode_quat(src["rot"])
    qb, _ = decode_quat(back["rot"])
    ang = np.degrees(2 * np.arccos(np.clip(np.abs((qa * qb).sum(1)), 0, 1)))
    r = back["scale"].astype(np.float64) / src["scale"].astype(np.float64)
    return {"pos_max_err_mm": float(np.abs(back["pos"].astype(np.float64) - src["pos"]).max() * 1000),
            "rot_err_deg_p50": float(np.median(ang)), "rot_err_deg_p99": float(np.percentile(ang, 99)),
            "scale_ratio_max_err": float(np.nanmax(np.abs(r - 1))),
            "rgb_max_err": int(np.abs(back["rgba"][:, :3].astype(int) - src["rgba"][:, :3]).max()),
            "opacity_identical": bool(np.array_equal(back["rgba"][:, 3], src["rgba"][:, 3]))}


if __name__ == "__main__":
    import argparse
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from splat_io import read_splat
    ap = argparse.ArgumentParser(description="Convert .splat to .spz (v3, gzip)")
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--from", dest="frm", choices=["rdf", "none"], default="rdf",
                    help="rdf (default): .splat/PLY axes, stored as RUB; none: store as-is")
    a = ap.parse_args()
    nbytes = write_spz(a.dst, read_splat(a.src), a.frm == "rdf")
    print(f"wrote {a.dst}: {nbytes / 2**20:,.1f} MiB")
