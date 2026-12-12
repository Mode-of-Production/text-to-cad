"""See-through surfaces: a woven mesh in a frame that is curved both ways, and a perforated basket with real holes.

Decide by count and size, as measured here
- Real holes (`perforate`): about 110 triangles a hole and under 2 s for 300 holes in one cut. Right for holes of
  2 mm and more, up to a few hundred. The hole wall, the shadow through the holes and the depth order are all true.
- Alpha picture (`see_through`): for thousands of openings (weave, mesh cloth, speaker grille, fine perforation).
  A tile of the pattern at true pitch on a single face; the triangle count does not grow with the pattern.

What makes it look real
1. The membrane is a loft through cross lines of a grid fitted to the rounded outline. The picture follows that
   grid, so the strands lean and fan out with the shape. The rail is lofted through rings on the same boundary.
2. Soft edges, not blocks: alpha is the pixel coverage of the strand (16 px a pitch, a power of two) and the colour
   under the clear pixels is the strand colour. Every strand has the same mean tone, so the small mip levels are an
   even veil without bands as wide as the tile. Where a pitch is near one screen pixel a faint fine moire remains.
3. A membrane under 1 mm is one face with `side=2`. Two skins a millimetre apart beat against each other.
4. Relief of the strands is a normal map made from the same height field.

Limits: `opacity=0.999` gives blended alpha (cutout does not reach the GLB), so the shadow of an alpha face is solid
and two blended faces of one part can draw in the wrong order: keep each see-through face its own part. The pitch on a
tapered membrane is true at the mean width only. `basket` was run from 120x90x60 to 600x400x300.
"""
import base64, io, math
import build123d as bd
import numpy as np
from PIL import Image
from cad import glb
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties

LOW = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def uri(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def mat(name, color, **kw):
    return FinishedMaterial(metals.aluminum().material, pbr=PbrProperties.create(name, **{"color": color, "metalness": 0.0, "roughness": 0.5, **kw}))


def weave_tile(pitch=2.4, strands=32, px=16, strand=0.5, weft=0.5, fill=0.12, color=(74, 76, 82), seed=7):
    """One tile of a weave: round vertical strands `pitch` mm apart, thin cross threads every `weft` pitches,
    `fill` = how much the fine threads in the gaps hide (0 = open). Returns (rgba, normal, tile size in mm)."""
    n, rng = strands * px, np.random.default_rng(seed)
    x = (np.arange(n) + 0.5) / px; i = np.floor(x).astype(int); u = np.abs(x - i - 0.5) / (strand / 2)
    cover = np.clip((1 - u) * strand / 2 * px + 0.5, 0, 1)[None, :]           # pixel coverage of the strand edge
    dome = np.sqrt(np.clip(1 - u * u, 0, 1))[None, :]                         # half-cylinder section
    t = ((np.arange(n) + 0.5) / (px * weft))[:, None] + rng.random(strands)[i][None, :]
    bead = 0.5 - 0.5 * np.cos(2 * np.pi * t)                                  # yarn wraps along the strand
    thread = np.clip(1.6 - np.minimum(t % 1, 1 - t % 1) * px * weft, 0, 1)    # cross thread at each wrap
    alpha = np.maximum(cover, fill + (0.92 - fill) * thread)
    shade = (0.7 + 0.3 * bead) * (0.55 + 0.45 * np.maximum(dome, 1 - cover))
    rgba = np.dstack([np.clip(c * shade, 0, 255) for c in color] + [alpha * 255]).astype(np.uint8)
    h = (cover * dome * (0.9 + 0.1 * bead) + (1 - cover) * thread * 0.25) * strand / 2 * px   # height in pixels
    gx, gy = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2, (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2  # wraps: tiles
    nrm = np.dstack([-gx, gy, np.ones_like(h)]); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    return rgba, ((nrm * 0.5 + 0.5) * 255).astype(np.uint8), strands * pitch


def see_through(part, tile, name, radius=None, span=None, **pbr):
    """Give `part` (a face) the alpha picture `tile` = (rgba, normal, tile size in mm) at true scale.
    Flat face: no extra argument. Face on a cylinder: `radius` in mm (u counts turns, not metres).
    Loft face: `span` = (width, height) in mm; the picture follows the sections, so the strands follow the shape."""
    rgba, normal, size = tile
    m = mat(name, "#ffffff", opacity=0.999, side=2, **pbr)
    m.pbr.maps.color = uri(rgba); m.pbr.maps.normal = uri(normal)
    m.pbr.normalize_uvs = span is not None
    m.pbr.texture_repeat = (span[0] / size, span[1] / size) if span else ((2 * math.pi * radius if radius else 1000) / size, 1000 / size)
    part.label = name; part.material = m
    return part


def _side(L, r, n):
    """One side of a rounded outline, from the middle of one corner arc to the middle of the next: (along, inward)."""
    q = r * math.pi / 4
    qw = max(q, 10 * (L + 2 * q) / (n - 1))  # a corner arc gets at least 10 grid steps
    s = np.interp(np.linspace(0, L + 2 * qw, n), [0, qw, qw + L, 2 * qw + L], [0, q, q + L, 2 * q + L])
    f1, f2 = np.clip(q - s, 0, q) / r, np.clip(s - q - L, 0, q) / r
    return -L / 2 - r * np.sin(f1) + np.clip(s - q, 0, L) + r * np.sin(f2), r * (2 - np.cos(f1) - np.cos(f2))


def framed_membrane(top, bottom, height, corner_r, bow=0.0, bulge=0.0, rail=13.0, step=10.0):
    """A sheet curved both ways in a round rail that follows its edge. It stands on z=0, centred on x, seen from -y.
    top, bottom: widths; bow: how far the middle of a cross line lies behind its ends; bulge: how far the middle
    height comes forward. Returns (rail solid, membrane face, (mean width, height) for `see_through(span=...)`).
    Tested: 200 to 1200 wide and high, top/bottom from 0.6 to 1.6, bow and bulge from 0 to a fifth of the width."""
    wm = (top + bottom) / 2
    if not (2 * rail <= corner_r <= min(wm, height) / 2 and 0.6 <= top / bottom <= 1.6 and max(abs(bow), abs(bulge)) <= wm / 5):
        raise ValueError("need 2*rail <= corner_r <= half the short side, top/bottom in 0.6..1.6, bow and bulge <= width/5")
    ns, nt = max(int(wm / step), 40) + 1, max(int(height / step), 40) + 1
    ub, wb = _side(wm - 2 * corner_r, corner_r, ns)
    ul, wl = _side(height - 2 * corner_r, corner_r, nt)
    S, T = np.meshgrid(np.linspace(0, 1, ns), np.linspace(0, 1, nt), indexing="ij")
    U = ub[:, None] + (2 * S - 1) * (wm / 2 - wl[None, :] - ub[-1])   # grid fitted to the rounded outline
    V = ul[None, :] + (2 * T - 1) * (height / 2 - wb[:, None] - ul[-1])
    f = V / height + 0.5
    X = U * (bottom + (top - bottom) * f) / wm                         # taper: the grid lines fan out with the shape
    Y = bow * (1 - (2 * U / wm) ** 2) - bulge * np.sin(np.pi * f)
    P = np.dstack([X, Y, V + height / 2])
    par = list(np.linspace(0, 1, ns))  # top row first: the picture stands upright, its columns run along the loft
    rows = [bd.Wire([bd.Edge.make_spline([bd.Vector(*p) for p in P[:, j]], parameters=par)]) for j in range(nt - 1, -1, -1)]
    membrane = bd.Shell.make_loft(rows).faces()[0]
    ring = np.concatenate([P[:-1, 0], P[-1, :-1], P[:0:-1, -1], P[0, :0:-1]])
    path = bd.Spline(*[bd.Vector(*p) for p in ring[::len(ring) // 90 + 1]], periodic=True)  # a lighter curve sweeps faster
    def ring_at(t):  # every section starts on the outer side of the rail, so the loft does not twist
        return bd.Wire((bd.Plane(path @ t, x_dir=bd.Vector(0, 1, 0).cross(path % t), z_dir=path % t) * bd.Circle(rail)).edges())
    n = max(48, int(path.length / (2 * rail)))
    half = lambda k0, k1: bd.Solid.make_loft([ring_at(k / n) for k in range(k0, k1 + 1)])
    frame = half(0, n // 2) + half(n // 2, n)  # a loft back onto its first section keeps two inner end faces; two fused halves do not
    if not (frame.is_valid and len(frame.solids()) == 1 and abs(frame.volume / (path.length * math.pi * rail ** 2) - 1) < 0.05):
        raise ValueError("the rail is not one sound solid; use a larger corner_r or a thinner rail")
    return frame, membrane, (wm, height)


def perforate(wall, axis, centres, r):
    """Cut round holes through `wall` in one boolean. axis: any bd.Axis along the holes; centres: points on it."""
    reach = max(wall.bounding_box().size) * 2.2
    return wall - [bd.Plane(origin=c, z_dir=axis.direction) * bd.Cylinder(r, reach) for c in centres]


def basket(L=305.0, W=225.0, H=140.0, r=28.0, t=3.0, pitch=14.0, hole=3.4):
    plan = bd.RectangleRounded(L, W, r)
    shell = bd.extrude(plan, H) - bd.Pos(0, 0, t) * bd.extrude(bd.offset(plan, -t), H)
    rows = [H * 0.08 + 4 + k * pitch for k in range(int(H * 0.52 / pitch) + 1)]
    cols = lambda run: [(k - (n - 1) / 2) * pitch for n in [int((run - 2 * r - 30) / pitch) + 1] for k in range(n)]
    shell = perforate(shell, bd.Axis.Y, [(x, 0, z) for x in cols(L) for z in rows], hole)   # one cutter, both walls
    shell = perforate(shell, bd.Axis.X, [(0, y, z) for y in cols(W) for z in rows], hole)
    grip = bd.Pos(0, 0, H * 0.78) * bd.Rot(0, 90, 0) * bd.extrude(bd.SlotOverall(min(90, W * 0.4), min(26, H * 0.18), rotation=90), L, both=True)
    shell -= grip
    lip = bd.Pos(0, 0, H - 4) * bd.extrude(bd.offset(plan, 3.5) - bd.offset(plan, -t), 8)
    lip = bd.fillet(lip.edges(), 3.2)
    for p, n in ((shell, "basket-wall"), (lip, "basket-rim")): p.label = n; p.material = mat(n, "#e4e4e0", roughness=0.62, clearcoat=0.1)
    return bd.Compound(label="basket", children=[shell, lip])


@glb("out.glb")
def mesh_back_and_basket():
    frame, membrane, span = framed_membrane(top=470, bottom=360, height=520, corner_r=75, bow=70, bulge=35)
    frame.label = "frame"; frame.material = mat("graphite", "#1e1f22", roughness=0.46, clearcoat=0.12, clearcoat_roughness=0.32)
    see_through(membrane, weave_tile(), "mesh", span=span, roughness=0.55, specular_intensity=0.75)
    return bd.Compound(label="mesh-back-and-basket", children=[frame, membrane, bd.Pos(550, 0, 0) * basket()])


if __name__ == "__main__":
    mesh_back_and_basket()
