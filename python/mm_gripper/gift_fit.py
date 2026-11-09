"""Place a generated gift mesh inside the original object's collider (numpy only).

The simulation keeps the original box / cylinder collider and mass; only the
rendered shape changes. So the mesh must be posed so that it never pokes out of
the collider: pick the axis-aligned rotation and scale that fill the collider
best, then rest the mesh on the collider's bottom face (the object sits on the
table visibly, and the fingers close on real geometry).

Conventions: glTF meshes are Y-up; the scene is Z-up. The object's local frame
is the collider frame: the box ``size`` is (x, y, z) in metres with the origin
at the collider centre; a cylinder has diameter ``size[0]`` and height ``size[2]``.
"""

from dataclasses import dataclass
import itertools

import numpy as np

UPRIGHT_BONUS = 1.10        # prefer keeping the photo's "up" unless lying down fills >10% better
MIN_EXTENT = 1e-6


def yup_to_zup(points):
    """glTF (x, y, z) with +Y up -> scene (x, -z, y) with +Z up."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], axis=1)


def axis_rotations():
    """The 24 proper rotations that map axes onto axes (entries in {-1, 0, 1})."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            m = np.zeros((3, 3))
            for row, (col, sign) in enumerate(zip(perm, signs)):
                m[row, col] = sign
            if np.isclose(np.linalg.det(m), 1.0):
                out.append(m)
    return out


_ROTATIONS = axis_rotations()


@dataclass(frozen=True)
class GiftFit:
    rotation: np.ndarray        # 3x3, mesh (Z-up) -> object local
    scale: np.ndarray           # per-axis scale applied after rotation (uniform unless stretch)
    offset: np.ndarray          # translation in object local metres
    fill: float                 # fraction of the collider's limiting dimension that is used

    def matrix(self):
        """4x4 (column vectors) mapping Z-up mesh coordinates to the object's local frame."""
        m = np.eye(4)
        m[:3, :3] = np.diag(self.scale) @ self.rotation
        m[:3, 3] = self.offset
        return m


def _extent_scale(points, shape, size):
    """Largest uniform scale so ``points`` (object frame, centred) stay inside the collider."""
    sx, sy, sz = (float(v) for v in size)
    ext = points.max(axis=0) - points.min(axis=0)
    ext = np.maximum(ext, MIN_EXTENT)
    if shape == "cylinder":
        centre = (points.max(axis=0) + points.min(axis=0)) / 2
        radial = np.linalg.norm(points[:, :2] - centre[:2], axis=1).max()
        return min(sx / 2 / max(radial, MIN_EXTENT), sz / ext[2])
    return min(sx / ext[0], sy / ext[1], sz / ext[2])


def fit_in_object(points_zup, shape, size, stretch=False, upright_bonus=UPRIGHT_BONUS):
    """Choose rotation/scale/offset so the Z-up mesh fits the collider of ``shape`` / ``size``.

    stretch=True scales each axis independently to fill a box exactly (used for the
    photo-box fallback whose proportions are arbitrary anyway); a cylinder is always
    fitted uniformly because a stretched box would poke through the round collider.
    """
    pts = np.asarray(points_zup, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        raise ValueError("Cannot fit an empty mesh")
    size = np.asarray(size, dtype=np.float64)
    best = None
    for rot in _ROTATIONS:
        rotated = pts @ rot.T
        scale = _extent_scale(rotated, shape, size)
        score = scale * (upright_bonus if rot[2, 2] > 0.5 else 1.0)
        if best is None or score > best[0]:
            best = (score, rot, rotated, scale)
    _, rot, rotated, uniform = best
    lo, hi = rotated.min(axis=0), rotated.max(axis=0)
    ext = np.maximum(hi - lo, MIN_EXTENT)
    if stretch and shape != "cylinder":
        scale = size / ext
    else:
        scale = np.full(3, uniform)
    scaled_lo, scaled_hi = lo * scale, hi * scale
    centre = (scaled_lo + scaled_hi) / 2
    offset = -centre
    offset[2] = -size[2] / 2 - scaled_lo[2]              # rest on the collider's bottom face
    limiting = ((scaled_hi - scaled_lo) / size).max()
    return GiftFit(rot, scale, offset, float(min(1.0, limiting)))


def quat_wxyz_to_matrix(q):
    w, x, y, z = (float(v) for v in np.asarray(q, dtype=np.float64) / max(np.linalg.norm(q), 1e-12))
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def world_matrix(position, quat_wxyz, local_matrix):
    """4x4 world transform of the visual mesh for an object at ``position`` / ``quat_wxyz``."""
    m = np.eye(4)
    m[:3, :3] = quat_wxyz_to_matrix(quat_wxyz)
    m[:3, 3] = np.asarray(position, dtype=np.float64)
    return m @ local_matrix


def transform_points(matrix, points):
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return (matrix[:3, :3] @ p.T).T + matrix[:3, 3]
