"""Solid wood parts with grain along the length and end grain on the cut ends, shown on a small stool.

When to use: any part sawn from solid wood (legs, rails, stiles, tops glued from staves, shelves, mouldings).

What makes it look real
1. A part is a board cut from the stock. `board()` makes it lying along X at a random place `at` of the stock and
   only then you move it into position. Texture coordinates of a flat face are the part's own coordinates in metres
   (they ignore its location), so the grain turns with the part and every part shows another piece of the pattern.
2. One long-grain material and one end-grain material serve all parts: three pictures each in the GLB, whatever
   the number of parts. The end faces (normal along X) are painted with the rings.
3. The long-grain picture repeats without a seam (noise filtered in the Fourier domain, whole number of rings) and
   its tile is longer than the longest part, so no repeat shows. Ring widths are random, not even.
4. A species is five numbers in SPECIES: ring width, two colours, ring contrast, pore amount. Planed and finished
   wood is nearly flat: the normal map is weak and only open-pored woods (oak) get pore grooves.
5. A wide top is several staves, each its own board. Long edges are eased (1-3 mm); ends stay sharp.

Limits: tested stools from 250 x 250 x 300 to 1200 x 400 x 450 mm. A part longer than TILE[0] (768 mm) shows the
long-grain picture twice. The ring picture does not repeat, so a cross-section must fit in END_TILE (256 mm); the rings on an end do
not continue the lines of the neighbouring faces. Shape the part (fillet, taper, cut) before you move it: an
operation after the move puts the location into the geometry and the grain then follows the world axes.
Edge rounding is for the look of the finished part: cut sizes come from the square board (L x W x T).
"""
import base64, functools, io, random
import numpy as np
import build123d as bd
from PIL import Image
from cad import glb
from cad.build123d import is_sound, paint
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties

TILE, END_TILE = (768.0, 384.0), 256.0     # mm covered by the long-grain and the end-grain picture
SPECIES = {   # ring width mm, earlywood and latewood colour, ring contrast 0..1, pore amount 0..1
    "pine": dict(ring=5.0, light=(216, 180, 130), dark=(170, 124, 78), contrast=0.7, pores=0.0),
    "oak": dict(ring=3.0, light=(190, 152, 104), dark=(138, 100, 62), contrast=0.5, pores=1.0),
    "walnut": dict(ring=4.0, light=(116, 82, 58), dark=(66, 45, 34), contrast=0.45, pores=0.35),
}


def noise(h, w, sx, sy, seed):
    """Smooth noise in -1..1 that repeats at the picture edges; sx, sy = size of a blob in pixels."""
    f = np.fft.rfft2(np.random.default_rng(seed).standard_normal((h, w)))
    ky, kx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    n = np.fft.irfft2(f * np.exp(-20 * ((kx * sx) ** 2 + (ky * sy) ** 2)), s=(h, w))
    return n / np.abs(n).max()


def uri(a):
    b = io.BytesIO(); Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(b, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def ring_count(dist_mm, ring_mm, span, seed=9):
    """Ring number at a distance, with random ring widths. A whole number of rings fills `span`, so it repeats."""
    e = np.cumsum(np.random.default_rng(seed).uniform(0.4, 1.6, round(span / ring_mm)))
    return np.interp(dist_mm % span, np.concatenate([[0], e * span / e[-1]]), np.arange(len(e) + 1))


def wood(name, sp, rings, pores, tile_mm, fibre=0.0, tint="#ffffff"):
    """Material from a ring count field `rings` (one unit = one year) and a 0..1 pore mask."""
    f = rings % 1.0; t = np.maximum(f ** 3, 1 - 6 * f)        # slow rise to the dark latewood, short fade after it
    pores = pores * sp["pores"]
    light, dark = np.array(sp["light"], float), np.array(sp["dark"], float)
    col = (light + (dark - light) * (sp["contrast"] * t + 0.4 * pores)[..., None]) * np.atleast_3d(1 + 0.05 * fibre)
    gy, gx = np.gradient(-pores - 0.1 * t)                    # pores are open grooves, the rings are nearly flush
    nrm = np.dstack([-gx * 0.5, gy * 0.5, np.ones_like(gx)]); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    q = PbrProperties.create(name, color=tint, metalness=0.0, roughness=1.0)
    q.maps.color, q.maps.normal = uri(col), uri(nrm * 127.5 + 127.5)
    q.maps.roughness = uri(np.dstack([(0.45 + 0.2 * pores - 0.06 * t) * 255] * 3))
    q.normalize_uvs = False; q.texture_repeat = (1000 / tile_mm[0], 1000 / tile_mm[1])   # UV in metres -> tiles
    return FinishedMaterial(metals.aluminum().material, pbr=q)


@functools.cache
def stock(species, w=2048, h=1024, n=1024):
    """(long-grain material, end-grain material) of a species; one pair serves every part."""
    sp = SPECIES[species]; r = sp["ring"]
    y = np.arange(h)[:, None] * TILE[1] / h + r * (12 * noise(h, w, 700, 110, 1) + 0.6 * noise(h, w, 150, 12, 2))
    rings = ring_count(y, r, TILE[1])                         # the wide wander makes the arches
    pores = (noise(h, w, 7, 0.6, 3) > 0.45) * (rings % 1.0 < 0.45)        # short dashes in the earlywood
    long = wood(f"{species}-long", sp, rings, pores, TILE, fibre=noise(h, w, 90, 0.8, 4) + noise(h, w, 400, 60, 8))
    y, x = np.mgrid[0:n, 0:n] * END_TILE / n
    rings = ring_count(np.hypot(x - 0.4 * END_TILE, y + 0.9 * END_TILE) + r * 0.8 * noise(n, n, 90, 90, 5), r, 700.0)   # pith outside
    pores = (noise(n, n, 1.0, 1.0, 6) > 0.45) * (rings % 1.0 < 0.4)
    return long, wood(f"{species}-end", sp, rings, pores, (END_TILE, END_TILE), tint="#c9c0b4")   # end grain drinks finish


RNG = random.Random(7)


def board(L, W, T, species="pine", ease=1.5):
    """Board L x W x T mm, grain along X, lower corner at the origin. Move it only after shaping."""
    if max(W, T) > END_TILE: raise ValueError(f"cross-section {W} x {T} mm is larger than the end-grain picture ({END_TILE} mm): glue it from staves")
    at = (RNG.uniform(0, TILE[0]), RNG.uniform(0, END_TILE - W), RNG.uniform(0, END_TILE - T))
    b = bd.Solid.make_box(L, W, T, bd.Plane(origin=at))       # geometry sits at `at` in the stock
    if ease: b = bd.fillet(b.edges().filter_by(bd.Axis.X), ease)
    b.material, end = stock(species)
    paint(b, b.faces().filter_by(bd.Axis.X), end)
    return bd.Pos(-at[0], -at[1], -at[2]) * b


UP, ACROSS = bd.Rot(0, -90, 0), bd.Rot(0, 0, 90)              # X -> +Z (part lies in -X), X -> +Y (part lies in -X)


def stool(species, W=420.0, D=300.0, H=450.0, top_t=22.0, leg=36.0, rail=(20.0, 70.0), inset=18.0, staves=3):
    parts, zl = [], H - top_t
    def add(label, loc, *size, **kw):
        p = loc * board(*size, species=species, **kw); p.label = label; parts.append(p)
    for i in range(staves):
        add(f"top-stave-{i}", bd.Pos(-W / 2, -D / 2 + i * D / staves, zl), W, D / staves, top_t, ease=0.3)
    x0, y0 = W / 2 - inset - leg, D / 2 - inset - leg         # inner corner of the leg square
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        add(f"leg-{i}", bd.Pos(sx * (x0 + leg / 2) + leg / 2, sy * (y0 + leg / 2) - leg / 2, 0) * UP, zl, leg, leg, ease=2.5)
    t, h = rail
    for i, s in enumerate((-1, 1)):                           # rails sit 4 mm back from the leg faces
        add(f"rail-long-{i}", bd.Pos(-x0, s * (y0 + leg / 2 - 4) - t / 2 + s * (leg / 2 - t / 2), zl - h), 2 * x0, t, h)
        add(f"rail-short-{i}", bd.Pos(s * (x0 + leg - 4 - t / 2) + t / 2, -y0, zl - h) * ACROSS, 2 * y0, t, h)
        add(f"stretcher-{i}", bd.Pos(s * (x0 + leg / 2) + t / 2, -y0, 110) * ACROSS, 2 * y0, t, 28.0)
    assert all(is_sound(p) for p in parts)
    return bd.Compound(label=f"stool-{species}", children=parts)


@glb("out.glb")
def stools(pitch=560.0):
    return bd.Compound(label="stools", children=[bd.Pos((i - 1) * pitch, 0, 0) * stool(s) for i, s in enumerate(SPECIES)])


if __name__ == "__main__":
    stools()
