"""Veneered fronts cut from one lay-up: the figure runs unbroken over doors and drawer fronts, in book match.

When to use: any set of fronts or panels that a maker veneers as one sheet and then cuts apart (cabinet fronts,
wall panelling, a run of doors). For solid wood parts use a board per part instead.

What makes it look real
1. One picture is the whole lay-up, W x H. Every front is made at its own place in the lay-up
   (`Solid.make_box(..., Plane(origin=(x, 0, z)))`), not made at the origin and moved. Texture coordinates of a
   flat face are the part's own coordinates in metres, so one shared material continues over all fronts and the
   gaps cut the figure exactly as a saw does.
2. Book match: the lay-up is leaf, mirrored leaf, leaf, ... Choose the leaf width so that a mirror joint falls
   on the meeting gap of a door pair; the two doors are then a mirrored pair.
3. A flat-cut leaf is a plane through a tapering log: ring count = distance to the pith line, whose depth behind
   the leaf falls from top to bottom. That gives one cathedral of nested arches over the full height, wide and
   irregular in the middle, straight and tight at the sides. Ring widths are random, not even.
4. Leaves are successive slices of one flitch: each lies a little deeper and its noise is turned a little, so the
   figure drifts slowly from leaf to leaf instead of repeating.
5. Finished veneer is flat: no normal map, low colour contrast, only the gloss follows pores and rings.
6. Only the face is painted with the lay-up. Edges and back take a plain matching colour, as an edge band does.

Limits: flat-cut figure only (no quarter-cut ray fleck, no burl). Tested lay-ups: 600 x 400, 1200 x 720 and
2400 x 2100 mm. The picture holds at most 6 million pixels, so a lay-up over 1 m2 gets fewer than 2.5 pixels
per mm and one over 6 m2 is refused. Move or hinge fronts only with locations (a boolean after a move
puts the location into the geometry and shifts the figure).
"""
import base64, io
import numpy as np
import build123d as bd
from PIL import Image
from cad import glb
from cad.build123d import is_sound, paint
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties

LIGHT, DARK = np.array([178, 134, 94.0]), np.array([128, 88, 58.0])


def noise(h, w, sx, sy, seed):
    """Smooth noise in -1..1; sx, sy = size of a blob in pixels."""
    f = np.fft.rfft2(np.random.default_rng(seed).standard_normal((h, w)))
    ky, kx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    n = np.fft.irfft2(f * np.exp(-20 * ((kx * sx) ** 2 + (ky * sy) ** 2)), s=(h, w))
    return n / np.abs(n).max()


def uri(a):
    b = io.BytesIO(); Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(b, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def plain(name, color, roughness=0.5):
    return FinishedMaterial(metals.aluminum().material, pbr=PbrProperties.create(name, color=color, metalness=0.0, roughness=roughness))


def flitch_leaf(i, w_mm, h_mm, px, ring_mm=3.5, slice_mm=1.0, seed=1):
    """Ring count, pore and tone fields of slice i of a flat-cut flitch, grain upright, arches pointing up."""
    h, w = round(h_mm * px), round(w_mm * px)
    def slow(sx, sy, s):                                   # noise that turns a little with every slice
        return np.cos(0.15 * i) * noise(h, w, sx * px, sy * px, seed + s) + np.sin(0.15 * i) * noise(h, w, sx * px, sy * px, seed + s + 50)
    y, x = np.mgrid[0:h, 0:w] / px
    heart = 0.5 * w_mm + 25 * slow(80, 500, 0)                             # the pith line wanders sideways
    depth = 60 + slice_mm * i + 45 * (1 - y / h_mm) + 9 * slow(60, 180, 1)   # pith depth behind the leaf
    edges = np.cumsum(np.random.default_rng(seed).uniform(0.4, 1.6, 400)) * ring_mm        # uneven ring widths
    rings = np.interp(np.hypot(x - heart, depth), edges, np.arange(400)) + 0.2 * slow(5, 60, 2)
    pores = (noise(h, w, 0.25 * px, 3 * px, seed + 3 + i) > 0.42) * 1.0    # fine upright dashes
    return rings, pores, slow(0.4, 40, 4) + slow(40, 200, 5)


def veneer(name, W, H, leaf=200.0):
    """Material whose picture is a W x H mm lay-up of book-matched leaves about `leaf` wide, lower left corner at the origin."""
    px, n = min(2.5, (6e6 / (W * H)) ** 0.5), max(1, round(W / leaf))   # a larger picture runs out of memory
    if px < 1: raise ValueError("lay-up over 6 m2: veneer it as two lay-ups")
    leaves = [flitch_leaf(i, W / n, H, px) for i in range(n)]
    rings, pores, tone = (np.hstack([f[k] if i % 2 == 0 else f[k][:, ::-1] for i, f in enumerate(leaves)]) for k in range(3))
    f = rings % 1.0; t = np.maximum(f ** 3, 1 - 6 * f)                     # slow rise to the dark line, short fade after it
    col = (LIGHT + (DARK - LIGHT) * (0.85 * t + 0.25 * pores)[..., None]) * (1 + 0.04 * tone)[..., None]
    q = PbrProperties.create(name, color="#ffffff", metalness=0.0, roughness=1.0)
    q.maps.color = uri(col)
    q.maps.roughness = uri(np.dstack([(0.36 + 0.12 * pores - 0.06 * t) * 255] * 3))
    q.normalize_uvs = False; q.texture_repeat = (1000 / W, 1000 / H)       # the picture spans the lay-up once
    return FinishedMaterial(metals.aluminum().material, pbr=q)


def front(label, x, z, w, h, gap, face, edge, t=19.0):
    """Front that owns the lay-up cell (x, z, w, h); it is smaller by half a gap on each side."""
    f = bd.Solid.make_box(w - gap, t, h - gap, bd.Plane(origin=(x + gap / 2, -t, z + gap / 2)))
    f.label = label; f.material = edge
    return paint(f, f.faces().sort_by(bd.Axis.Y)[0], face)


@glb("out.glb")
def cabinet(columns=(400.0, 400.0, 400.0), H=720.0, D=450.0, drawers=3, gap=3.0, plinth=60.0):
    W = sum(columns)
    face, edge = veneer("veneer", W, H), plain("front-edge", "#8a6244")
    fronts, x = [], 0.0
    for i, w in enumerate(columns):                       # column 0 is a bank of drawers, the others are doors
        rows = drawers if i == 0 else 1
        for j in range(rows):
            fronts.append(front(f"drawer-front-{j}" if i == 0 else f"door-{i}", x, j * H / rows, w, H / rows, gap, face, edge))
        x += w
    assert all(is_sound(f) for f in fronts)
    body = bd.Solid.make_box(W, D, H) + bd.Solid.make_box(W - 80, D - 80, plinth, bd.Plane(origin=(40, 40, -plinth)))
    body.label = "carcass"; body.material = plain("carcass", "#26262a", 0.45)
    return bd.Pos(-W / 2, 0, plinth) * bd.Compound(label="cabinet", children=[body, *fronts])


if __name__ == "__main__":
    cabinet()
