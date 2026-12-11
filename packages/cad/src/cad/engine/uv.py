"""Texture UVs: the reference for what a GLB's texture coordinates are (cases: ``uv_cases.json``).

The kernel meshes a face in its surface's own parameters: a plane's are millimetres across it, a
cylinder's are an angle (0 to 2 pi) and a height in millimetres. ``metric`` turns them into one scale
-- metres across a plane or along an axis, a turn of an angle as 0 to 1 -- so a cylinder's seam does not
break the map. ``normalized`` then fits each face to 0..1 where its material asks (``normalizeUvs``).
A material's ``textureRepeat`` and ``textureRotation`` are not baked into the UVs: the GLB carries them
as ``KHR_texture_transform`` on each texture (``threejs_materials`` writes it), and ``effective`` is
what a renderer shows after it.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["effective", "metric", "normalized", "planar"]

TWO_PI = 2.0 * math.pi
MM = 0.001


def planar(points: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """A plane face's UVs from where it stands, not from the kernel's arbitrary axes: the image's top edge
    on the face's up side -- the document's +Z, or on a horizontal face its +Y (far) -- and its right
    (up x normal) on the viewer's right, in metres. glTF's V runs down the image, so ``v = -up``."""
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    up = np.array([0.0, 0.0, 1.0]) - normal * normal[2]
    if np.linalg.norm(up) < 1e-6:
        up = np.array([0.0, 1.0, 0.0]) - normal * normal[1]
    up /= np.linalg.norm(up)
    right = np.cross(up, normal)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return np.stack([points @ right, -(points @ up)], axis=1) * MM


def metric(kind: str, uv: np.ndarray) -> np.ndarray:
    """A curved face's kernel UVs (``kind`` its surface: cylinder, cone, sphere, torus, other) on the
    metric scale, V negated for glTF (``planar``); a surface of another kind keeps its own parameters.
    A plane's come from ``planar``."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    out = uv.copy()
    out[:, 1] = -uv[:, 1]
    if kind in ("cylinder", "cone", "sphere", "torus"):
        out[:, 0] = uv[:, 0] / TWO_PI
        out[:, 1] = -{"cylinder": uv[:, 1] * MM, "cone": uv[:, 1] * MM,
                      "sphere": (uv[:, 1] + math.pi / 2) / math.pi, "torus": uv[:, 1] / TWO_PI}[kind]
    return out


def normalized(uvs: np.ndarray, indices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """``uvs`` with each face's (``faces``: ordinal, first index, index count; ``indices``: the triangles'
    vertices) scaled to 0..1 across its own extent; an axis with no extent stays at 0."""
    out = np.array(uvs, dtype=np.float64)
    for _ordinal, first, count in faces:
        vertices = np.unique(np.asarray(indices[first:first + count], dtype=np.int64))
        if not len(vertices):
            continue
        low, high = out[vertices].min(axis=0), out[vertices].max(axis=0)
        span = np.where(high - low > 0, high - low, 1.0)
        out[vertices] = (out[vertices] - low) / span
    return out


def effective(uvs: np.ndarray, repeat: tuple[float, float] | None) -> np.ndarray:
    """The UVs a renderer samples with after ``KHR_texture_transform``'s scale."""
    uvs = np.asarray(uvs, dtype=np.float64)
    return uvs if repeat is None else uvs * np.asarray(repeat, dtype=np.float64)
