"""Read/write antimatter15-style .splat files (32-byte little-endian records, no header)."""
from __future__ import annotations

import hashlib
import os

import numpy as np

SPLAT_DTYPE = np.dtype([
    ("pos", "<f4", (3,)),
    ("scale", "<f4", (3,)),
    ("rgba", "u1", (4,)),
    ("rot", "u1", (4,)),  # w, x, y, z
])
assert SPLAT_DTYPE.itemsize == 32


def read_splat(path: str, copy: bool = True) -> np.ndarray:
    """Memory-map a .splat file. With copy=True (default) return an in-memory copy,
    so nothing downstream can ever write through to the source file."""
    size = os.path.getsize(path)
    if size % 32 != 0:
        raise ValueError(f"{path}: size {size} is not a multiple of 32 bytes")
    mm = np.memmap(path, dtype=SPLAT_DTYPE, mode="r")
    return np.array(mm) if copy else mm


def write_splat(path: str, data: np.ndarray) -> None:
    if data.dtype != SPLAT_DTYPE:
        raise TypeError("data must use SPLAT_DTYPE")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.ascontiguousarray(data).tofile(path)


def decode_quat(rot_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (normalized w,x,y,z float64 quaternions, raw decoded norms)."""
    q = (rot_u8.astype(np.float64) - 128.0) / 128.0
    n = np.linalg.norm(q, axis=1)
    qn = q / np.where(n > 0, n, 1.0)[:, None]
    qn[n == 0] = (1.0, 0.0, 0.0, 0.0)
    return qn, n


def encode_quat(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.where(n > 0, n, 1.0)
    return np.clip(np.round(q * 128.0 + 128.0), 0, 255).astype(np.uint8)


def quat_to_rotmats(q: np.ndarray) -> np.ndarray:
    """(N,4) w-first unit quaternions -> (N,3,3) rotation matrices."""
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], 1)


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Single 3x3 rotation matrix -> w-first unit quaternion."""
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a ⊗ b, w-first. a: (4,), b: (N,4)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b.T
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], 1)


def apply_similarity(data: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply p' = s R p + t, q' = q_R ⊗ q, scale' = s * scale to every Gaussian."""
    out = data.copy()
    is_identity = s == 1.0 and np.array_equal(R, np.eye(3)) and not np.any(t)
    if is_identity:
        return out  # exact no-op: avoids re-quantizing rotations
    p = data["pos"].astype(np.float64)
    out["pos"] = (s * (p @ R.T) + t).astype(np.float32)
    out["scale"] = (data["scale"].astype(np.float64) * s).astype(np.float32)
    qR = rotmat_to_quat(R)
    q, _ = decode_quat(data["rot"])
    out["rot"] = encode_quat(quat_mul(qR, q))
    return out


def sha256(path: str, bufsize: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()
