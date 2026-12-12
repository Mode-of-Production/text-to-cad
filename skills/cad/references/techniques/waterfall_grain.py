"""A slab of solid wood whose grain runs round every edge without a break, with a natural (live) edge, and the
same board mitred and turned down as a waterfall end.

When to use: thick solid tops, benches and shelves where ends and edges are seen together with the top;
slabs with a waney edge; tops whose grain must fall over a mitred end to the floor.

What makes it look real
1. The grain is a function of the place inside the log, not a picture laid on a face: `wood()` gives the colour at
   any point (x along the grain, y across, z up). Every flat face gets its own picture sampled from that function,
   so growth rings on an end meet the lines of the top exactly at the arris, as in a sawn board.
2. A waterfall is one board: paint it flat, cut a 90 degree groove from below, turn the far part down about the upper arris
   (`fold`). The two faces were one face before the cut, so the figure falls over the edge unbroken.
3. The live edge is the outside of the tree. Its outline wanders slowly, the rim is rounded, the face leans in
   under the top, and the rings near it bend to follow it. Sapwood is a pale band along it, on every face.
4. The live face itself has no ring lines: pale wood at the rim, one dark line where the bark sat, then brown
   fibrous cambium with dark rests of bark; its relief is a normal map.

Limits: tested boards 300 to 3200 long, 200 to 1300 wide and 18 to 80 mm thick, and folds of 130 to 720 mm; other sizes
are refused. One live edge, on the side y = 0; W is the width of the stock, the board is narrower by the wane. Sawn
arrises are sharp. A flat face holds at most 5 million pixels: over 2 m2 the grain is drawn at under 1.6 pixels per
mm. Move parts only with locations after painting.
"""
import base64, io
import numpy as np
import build123d as bd
from PIL import Image
from cad import glb
from cad.build123d import paint
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties

HEART, LATE, SAP = np.array([141, 98, 66.0]), np.array([70, 46, 33.0]), np.array([214, 186, 142.0])
RING_EDGES = np.cumsum(np.random.default_rng(9).uniform(2.0, 9.0, 900))      # uneven ring widths, mm


def uri(a):
    b = io.BytesIO(); Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(b, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def waves(seed, lo, hi, stretch=1.0, n=7):
    """Smooth field in about -1..1 defined at every point: n sine waves, lo..hi mm long, `stretch` times longer along x."""
    r = np.random.default_rng(seed); d = r.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
    k = 2 * np.pi * d / np.exp(r.uniform(np.log(lo), np.log(hi), n))[:, None]; k[:, 0] /= stretch; ph = r.uniform(0, 6.28, n)
    return lambda X, Y, Z: sum(np.sin(a * X + b * Y + c * Z + p) for (a, b, c), p in zip(k, ph)) * (1.4 / n ** 0.5)


WARP, TONE, STREAK = waves(1, 120, 500, 4), waves(2, 25, 140), waves(3, 6, 30, 60)   # TONE is read along the radius


def live_line(x, W, seed=4):
    """y of the live edge at x on a board W wide: a slow wander of about +-depth round y = depth + 3, so it never reaches the side of the stock."""
    depth = min(28.0, W / 14)
    r = np.random.default_rng(seed)
    return depth + 3 + depth * sum(a * np.sin(x / l + r.uniform(0, 6.28)) for a, l in ((0.55, 290.0), (0.3, 110.0), (0.15, 41.0)))


def wood(X, Y, Z, W, live=True):
    """Colour (..., 3) of the wood at points of a board W wide: x along the grain, y across from the live edge, z up."""
    edge = live_line(X, W) if live else 0 * X
    pith_y, pith_z = 0.6 * W + 30 * np.sin(X / 700.0), -25.0 + 0.035 * X             # the pith wanders and rises along the log
    r = np.hypot(Y - pith_y, Z - pith_z) + 22 * WARP(X, Y, Z) + (edge - min(28.0, W / 14)) * np.exp(-np.maximum(Y - edge, 0) / 160)
    f = np.interp(r, RING_EDGES, np.arange(900)) % 1.0
    t = np.maximum(f ** 3, 1 - 6 * f) * 0.6 + 0.42 * np.clip(TONE(r, 0, 0), -1, 1) + 0.25 + 0.12 * STREAK(X, Y, Z)
    col = HEART + (LATE - HEART) * np.clip(t, 0, 1)[..., None]
    sap = np.clip(1.3 - (Y - edge) / 45.0 + 0.35 * WARP(X, Y, Z), 0, 1) ** 2 if live else 0  # pale band under the bark
    return col + (SAP * (0.93 + 0.07 * f[..., None]) - col) * np.atleast_3d(sap)


def bark_face(name, length, tile=600.0, w=1536, h=192):
    """Material of the live face: picture x runs along the board and repeats every `tile` mm, y runs down the face."""
    def noise(sx, sy, seed):                                # repeats at the picture edges
        f = np.fft.rfft2(np.random.default_rng(seed).standard_normal((h, w)))
        n = np.fft.irfft2(f * np.exp(-20 * ((np.fft.rfftfreq(w)[None, :] * sx) ** 2 + (np.fft.fftfreq(h)[:, None] * sy) ** 2)), s=(h, w))
        return n / np.abs(n).max()
    v = np.linspace(0, 1, h)[:, None] + 0.05 * noise(200, 400, 1)
    fibre, rest = noise(160, 1.5, 2), np.clip(4 * noise(70, 12, 3) - 0.6, 0, 1) * (v > 0.3)   # rests of inner bark
    line = np.exp(-((v - 0.2) / 0.035) ** 2)                # the dark line where the bark sat
    col = SAP * 0.97 + (np.array([122, 84, 52.0]) - SAP * 0.97) * np.clip((v - 0.16) * 7, 0, 1)[..., None]
    col = col * (1 + 0.16 * fibre - 0.5 * line - 0.25 * v)[..., None] * (1 - 0.6 * rest)[..., None]
    gy, gx = np.gradient(-(0.6 * fibre + 1.5 * rest + line))
    nrm = np.dstack([-gx * 6, gy * 6, np.ones_like(gx)]); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    q = PbrProperties.create(name, color="#ffffff", metalness=0.0, roughness=0.8)
    q.maps.color, q.maps.normal = uri(col[::-1]), uri(nrm[::-1] * 127.5 + 127.5)   # the cut face runs from the underside up
    q.normalize_uvs = True; q.texture_repeat = (length / tile, 1)
    return FinishedMaterial(metals.aluminum().material, pbr=q)


def board(L, W, T, live=True):
    """Board L x W x T mm, grain along X, underside on z = 0. live=True shapes the side y = 0 as a live edge."""
    if not (300 <= L <= 3200 and 200 <= W <= 1300 and 18 <= T <= 80): raise ValueError("tested boards: 300-3200 x 200-1300 x 18-80 mm")
    slab, rim = bd.Solid.make_box(L, W, T), min(9.0, T / 4)                         # rim: rounding under the top face
    if not live: return slab
    x, sections = np.linspace(-40, L + 40, round(L / 30) + 4), []
    low = np.linspace(rim, T, 2 + round((T - rim) / 14))                          # even steps down the face, or the loft folds
    for d in (-3, 0, 0.15 * rim, 0.45 * rim, *low, T + 3):                           # depth under the top face
        c = min(max(d, 0), rim)
        lean = 0.45 * T * np.clip((d - rim) / (T - rim), 0, 1.1) ** 1.3 * (1 + 0.3 * np.sin(x / 170.0))
        y = live_line(x, W) + rim - np.sqrt(rim ** 2 - (rim - c) ** 2) - min(d, 0) + lean + 1.5 * np.sin(x / 37.0 + d / 9.0)
        curve = bd.Spline(*[(a, b, T - d) for a, b in zip(x, y)])
        sections.append(bd.Wire([curve, *bd.Polyline(curve @ 1, (L + 40, -300, T - d), (-40, -300, T - d), curve @ 0).edges()]))
    slab = slab - bd.Solid.make_loft(sections)
    if not slab.is_valid or len(slab.solids()) != 1 or not 0.8 * L * W * T < slab.volume < L * W * T: raise ValueError("the board came out broken: use a tested size")
    return slab


def timber(part, W, live=True, name="wood", px=1.6, roughness=0.4):
    """Paint every flat face of `part` with the wood at its place in the board; curved faces become the live face."""
    part.material = bark_face(name + "-live", part.bounding_box().size.X)
    for i, face in enumerate(f for f in part.faces() if f.geom_type == bd.GeomType.PLANE):
        n = face.normal_at(face.center())
        up = bd.Vector(0, 0, 1) if abs(n.Z) < 0.999 else bd.Vector(0, 1, 0)
        pl = bd.Plane(origin=face.center(), x_dir=up.cross(n), z_dir=n)     # the picture's x and y axes on the face
        bb = pl.to_local_coords(face).bounding_box()
        s = min(px if n.Z > -0.5 else px / 3, (5e6 / (bb.size.X * bb.size.Y)) ** 0.5)       # the underside needs less
        u = np.linspace(bb.min.X, bb.max.X, max(2, round(bb.size.X * s)))[None, :]
        v = np.linspace(bb.max.Y, bb.min.Y, max(2, round(bb.size.Y * s)))[:, None]
        X, Y, Z = (o + u * a + v * b for o, a, b in zip(pl.origin, pl.x_dir, pl.y_dir))
        q = PbrProperties.create(f"{name}-{i}", color="#ffffff", metalness=0.0, roughness=roughness)
        q.maps.color = uri(wood(X, Y, Z, W, live)); q.normalize_uvs = True
        paint(part, face, FinishedMaterial(metals.aluminum().material, pbr=q))
    return part


def fold(slab, at, T, W, live=True):
    """Mitre the unpainted board `at` mm along it and turn the far part down about the upper arris: (top, leg), painted."""
    if not 2 * T < slab.bounding_box().max.X - at: raise ValueError("the turned end must be longer than twice the thickness")
    arris = (at, 0, T)                                  # a 90 degree groove from below leaves the top face whole
    top = bd.split(slab, bd.Plane(origin=arris, z_dir=(1, 0, -1)), keep=bd.Keep.BOTTOM)
    leg = bd.split(slab, bd.Plane(origin=arris, z_dir=(1, 0, 1)), keep=bd.Keep.TOP)
    top, leg = timber(top, W, live, "top"), timber(leg, W, live, "leg")
    return top, bd.Pos(at, 0, T) * bd.Rot(0, 90, 0) * bd.Pos(-at, 0, -T) * leg


def waterfall(L, W, T, drop, live=True):
    """Table, bench or riser L x W, drop mm high: the top runs down the end x = L in one figure, a plain board carries the other end."""
    top, leg = fold(board(L + drop, W, T, live), L, T, W, live)
    inset = 60 if live else 0                                                   # the plain leg stays behind the live edge
    post = bd.Pos(0, inset, 0) * bd.Rot(0, -90, 0) * bd.Pos(0, 0, -T) * timber(bd.Solid.make_box(drop - T, W - inset, T), W, False, "post")
    for p, label in zip((top, leg, post), ("top", "waterfall-end", "plain-leg")): p.label = label
    return bd.Compound(label="waterfall", children=[bd.Pos(0, 0, drop - T) * top, bd.Pos(0, 0, drop - T) * leg, post])


@glb("out.glb", tolerance=0.3)
def slab(L=1825.0, W=1040.0, T=52.0):
    """A live-edge slab, and on it a small riser of a thin board folded at one end."""
    top = timber(board(L, W, T), W); top.label = "live-edge-slab"
    return bd.Compound(label="slab-and-riser", children=[bd.Pos(-L / 2, 0, 0) * top, bd.Pos(120, 480, T) * waterfall(480, 260, 20, 130)])


if __name__ == "__main__":
    slab()
