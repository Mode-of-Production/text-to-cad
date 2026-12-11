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

__all__ = ["effective", "metric", "normalized"]

TWO_PI = 2.0 * math.pi
MM = 0.001


def metric(kind: str, uv: np.ndarray) -> np.ndarray:
    """A face's kernel UVs (``kind`` its surface: plane, cylinder, cone, sphere, torus, other) on the
    metric scale; a surface of another kind keeps its own parameters."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    if kind == "plane":
        return uv * MM
    out = uv.copy()
    if kind in ("cylinder", "cone", "sphere", "torus"):
        out[:, 0] = uv[:, 0] / TWO_PI
        out[:, 1] = {"cylinder": uv[:, 1] * MM, "cone": uv[:, 1] * MM,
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
