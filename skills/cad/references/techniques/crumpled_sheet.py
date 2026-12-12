"""Sheets that are not flat: paper with a curled end and crumple creases, and a rug with slight waves, pile and a bound edge.

When to use: `sheet` for paper, card, foil, a loose label or a cloth laid flat; `rug` for a rug, mat, blanket on the
floor or any slab of soft material that follows the floor but not exactly.

What makes it look real
1. Paper does not stretch. Crushed and flattened paper is flat facets between straight creases: `creases()` adds up ridges
   and valleys along random lines, each fading out at its own distance. A curl is a roll about one axis
   whose angle grows toward the end. Smooth sine bumps read as rubber, not paper.
2. The large folds are geometry (one face through a point grid); the many small creases are the same function at a
   finer size in the normal map.
3. A rug is a solid: a slab cut by a wavy surface 1-2 mm high over half a metre. The waves show only in the
   highlight, which is how a walked-on rug looks. The edge is a bound cord, a tube swept round the outline.
4. Pile is a picture, not geometry. One pixel is one knot, enlarged without smoothing, so every line has the
   stepped edge of a knotted rug. Mirrored flowers and vines, guard stripes and a medallion make the design;
   muted dyes rubbed unevenly toward the plain wool make it a used one. Tufts tilt the normal.

Limits: paper 0.1 mm thick is one face with `side=2`, not a solid. A crumple over an eighth of the short side needs
real folds, which a height over the sheet cannot make: `sheet` refuses it. Tested: sheets 50 x 90 to 900 x 600 mm,
crumple 0 to 12 % of the short side, curl 0 to 2.6 rad; rugs 600 x 900 to 4000 x 6000 mm.
"""
import base64, io, math, random
import numpy as np
import build123d as bd
from PIL import Image, ImageColor, ImageDraw
from cad import glb
from cad.build123d import is_sound, paint
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties

RUG = ["#343c4a", "#a89a80", "#2b2a2c", "#7d4a3e", "#927c55", "#5f7078", "#97796a", "#62644c", "#87908c"]     # see rug_picture


def noise(h, w, sx, sy, seed):
    """Smooth noise in -1..1; sx, sy = size of a blob in pixels."""
    f = np.fft.rfft2(np.random.default_rng(seed).standard_normal((h, w)))
    ky, kx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    n = np.fft.irfft2(f * np.exp(-20 * ((kx * sx) ** 2 + (ky * sy) ** 2)), s=(h, w))
    return n / np.abs(n).max()


def uri(a):
    b = io.BytesIO(); Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(b, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def normal_map(height, strength):
    gy, gx = np.gradient(height)
    n = np.dstack([-gx * strength, gy * strength, np.ones_like(gx)])
    return uri(n / np.linalg.norm(n, axis=2, keepdims=True) * 127.5 + 127.5)


def mat(name, color, **kw):
    return FinishedMaterial(metals.aluminum().material, pbr=PbrProperties.create(name, **{"color": color, "metalness": 0.0, "roughness": 0.6, **kw}))


def creases(x, y, w, h, folds, reach, soft, seed):
    """Crumple height 0..1 at points x, y (mm) of a w x h sheet: ridges and valleys along `folds` random lines. Each has
    flat flanks about `reach` mm wide and a crease rounded over `soft` mm: a point grid coarser than that cannot carry it."""
    rng, z = np.random.default_rng(seed), 0.0
    for _ in range(folds):
        a, r = rng.uniform(0, np.pi), reach * rng.uniform(0.5, 1.5)
        d = np.hypot((x - rng.uniform(0, w)) * np.cos(a) + (y - rng.uniform(0, h)) * np.sin(a), soft)
        z = z + rng.choice((-1, 1)) * (d + r - np.hypot(d - r, soft)) / 2      # a rounded min(d, r)
    return (z - z.min()) / (z.max() - z.min())


def sheet(label, w, h, curl=0.0, crumple=0.0, seed=1, color="#efece4", n=(40, 56)):
    """Face of a w x h mm sheet lying on z = 0. The end y = h rolls up by `curl` radians; creases are `crumple` mm high."""
    if not (50 <= min(w, h) and max(w, h) <= 1000 and max(w, h) <= 2 * min(w, h)): raise ValueError("tested sheets: sides 50 to 1000 mm, the long side at most twice the short one")
    if not (0 <= crumple <= min(w, h) / 8 and 0 <= curl <= 2.6): raise ValueError("crumple outside 0 to an eighth of the short side, or curl outside 0 to 2.6 rad")
    s = np.linspace(0, h, n[1]); a = curl * (s / h) ** 2                   # the roll tightens toward the end
    y, z = (np.concatenate([[0], np.cumsum(f(a[:-1]) * np.diff(s))]) for f in (np.cos, np.sin))
    X, S = np.meshgrid(np.linspace(0, w, n[0]), s, indexing="ij")
    H = creases(X, S, w, h, 24, 0.16 * min(w, h), max(w / n[0], h / n[1]), seed)
    H = 0.3 + crumple * (H - H.mean() * np.minimum(1, a))                  # along the normal: above the floor, but both ways where it rolls
    P = np.dstack([X, y - H * np.sin(a), z + H * np.cos(a)])
    f = bd.Face.make_surface_from_array_of_points([[tuple(p) for p in row] for row in P], tol=max(w, h) / 1000)
    py, px = np.mgrid[0:768, 0:round(768 * w / h)] * h / 768
    m = mat(label, color, side=2); m.pbr.normalize_uvs = True
    m.pbr.maps.normal = normal_map(creases(px, py, w, h, 45, h / 9, h / 900, seed + 1), 260 * min(1, crumple / min(w, h) / 0.06))
    if not is_sound(f) or f.bounding_box().size.Z > np.ptp(P[..., 2]) + 0.02 * max(w, h): raise ValueError("the surface fit failed: use less crumple, less curl or another seed")
    f.label = label; f.material = m
    return f


def flower(d, x, y, r, petals, fill, heart, line):
    for grow, c in ((1.0, line), (0.0, fill)):                         # the outline is the same shape drawn one knot larger
        for k in range(petals):
            px, py, s = x + 0.58 * r * math.cos(6.283 * k / petals), y + 0.58 * r * math.sin(6.283 * k / petals), 0.42 * r + grow
            d.ellipse([px - s, py - s, px + s, py + s], fill=c)
    d.ellipse([x - 0.4 * r, y - 0.4 * r, x + 0.4 * r, y + 0.4 * r], fill=heart, outline=line)

def leaf(d, x, y, t, l, fill, line):
    d.polygon([(x + a * l * math.cos(t) - b * l * math.sin(t), y + a * l * math.sin(t) + b * l * math.cos(t)) for a, b in ((0, 0), (0.5, 0.2), (1, 0), (0.5, -0.2))], fill=fill, outline=line)

def scallops(d, x, y, r, colours, line, lobes=16):   # medallion: nested lobed rings round (x, y)
    for k, c in enumerate(colours):
        rr = r * (1 - k / len(colours)) ** 1.2
        d.polygon([(x + rr * (1 + 0.07 * math.cos(lobes * t)) * math.cos(t), y + rr * (1 + 0.07 * math.cos(lobes * t)) * math.sin(t)) for t in np.linspace(0, 6.283, 200)], fill=c, outline=line)

def garden(w, h, ground, inks, line, rng):
    """w x h knots strewn with curling vines, outlined flowers of several sizes and leaves round them."""
    im = Image.new("RGB", (w, h), ground); d = ImageDraw.Draw(im); spots = []
    for _ in range(w * h // 300):
        x, y, r, a = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(8, 30), rng.uniform(0, 360)
        d.arc([x - r, y - r, x + r, y + r], a, a + rng.uniform(80, 220), fill=inks[5], width=1)
    for _ in range(w * h // 12):
        x, y, r = rng.uniform(0, w), rng.uniform(0, h), rng.choice((3, 4, 4, 5, 6, 9))
        if all(math.hypot(x - a, y - b) > r + c + 2 for a, b, c in spots):
            spots.append((x, y, r))
            for _ in range(rng.randint(2, 4)): leaf(d, x, y, rng.uniform(0, 6.283), 2.3 * r, rng.choice(inks[3:]), line)
            flower(d, x, y, r, rng.choice((5, 6, 8)), rng.choice(inks[:4]), rng.choice(inks[:4]), line)
    return im

def rug_picture(w, h, palette, knot=3.5, seed=1, wear=0.4):
    """Knotted rug w x h mm: (picture, height of the tufts). palette = field, border ground, outline, then six motif colours. wear 0 (new) .. 0.6 (old)."""
    W, H = round(w / knot) // 2 * 2, round(h / knot) // 2 * 2
    field, ground, line, *inks = palette; rng = random.Random(seed); g, b = max(2, W // 110), max(14, W // 9); o = 6 * g + b           # guard and border widths, field inset, in knots
    q = garden(W // 2 - o, H // 2 - o, field, inks, line, rng); d = ImageDraw.Draw(q)
    scallops(d, q.width, q.height, 0.62 * q.width, [inks[0], ground, inks[2], field, inks[1], ground, inks[0]], line)
    scallops(d, 0, 0, 0.4 * q.width, [inks[2], ground, inks[0], field], line)
    mirror = lambda a: np.hstack([a, a[:, ::-1]])
    rug = np.empty((H, W, 3), np.uint8); top = mirror(np.asarray(q)); rug[o:H - o, o:W - o] = np.vstack([top, top[::-1]])
    band = mirror(np.asarray(garden(W // 2, b, ground, inks, line, rng))); side = mirror(np.asarray(garden(H // 2, b, ground, inks, line, rng))).transpose(1, 0, 2)
    i, j = 3 * g, 3 * g + b; rug[i:j], rug[H - j:H - i] = band, band[::-1]
    rug[j:H - j, i:j], rug[j:H - j, W - j:W - i] = side[j:H - j], side[j:H - j, ::-1]
    y, x = np.mgrid[0:H, 0:W]; depth = np.minimum(np.minimum(x, W - 1 - x), np.minimum(y, H - 1 - y))        # knots from the edge
    for start in (0, j):                                       # guards: a plain stripe, a two-colour stripe, a plain stripe
        for k, (c0, c1) in enumerate(((inks[0], inks[0]), (ground, field), (inks[2], inks[2]))):
            ring = (depth >= start + k * g) & (depth < start + (k + 1) * g)
            rug[ring] = np.where(((x + y) // g % 2)[ring][:, None], ImageColor.getrgb(c0), ImageColor.getrgb(c1))
    r = np.random.default_rng(seed); lot = 1 + 0.05 * np.convolve(r.standard_normal(H + 40), np.ones(41) / 6, "valid")[:, None, None]       # tone drifts row by row
    blots = np.asarray(Image.fromarray(r.uniform(0, 1, (H // 60 + 2, W // 60 + 2)).astype(np.float32)).resize((W, H), Image.BICUBIC))
    rub = wear * np.clip(0.6 * blots + 0.4 * r.uniform(0, 1, (H, W)) + 0.25 * np.sin(np.pi * x / W) * np.sin(np.pi * y / H), 0, 1)[..., None]
    rug = rug * (1 - rub) + np.array([146, 136, 122.0]) * rub            # worn pile shows the undyed wool, most in the middle
    height = np.kron(r.uniform(0.5, 1.0, (H, W)), np.array([[1.0, 0.6], [0.6, 0.3]]))                      # a tuft per knot
    return np.kron(rug * lot * (1 + 0.05 * r.standard_normal((H, W, 1))), np.ones((2, 2, 1))), height

def rug(W, D, T=9.0, wave=2.0, cord=4.8, margin=60.0, seed=3):
    """Rug W x D mm, T thick, centred on the origin: wavy pile top, plain backing, bound edge."""
    if not (0 <= wave < T / 2 and 600 <= min(W, D) and max(W, D) <= 6000): raise ValueError("wave must stay under T / 2, and the sides between 600 and 6000 mm")
    n = (24, 30)
    Z = T + wave * noise(n[0], n[1], 4, 4, seed)
    X, Y = np.meshgrid(np.linspace(-W / 2 - margin, W / 2 + margin, n[0]), np.linspace(-D / 2 - margin, D / 2 + margin, n[1]), indexing="ij")
    top = bd.Face.make_surface_from_array_of_points([[tuple(p) for p in row] for row in np.dstack([X, Y, Z])], tol=0.05)
    box = bd.Solid.make_box(W, D, 2 * T, bd.Plane(origin=(-W / 2, -D / 2, 0)))
    slab = bd.split(bd.fillet(box.edges().filter_by(bd.Axis.Z), 3 * cord), bisect_by=top, keep=bd.Keep.BOTTOM)
    if not is_sound(slab) or len(slab.solids()) != 1 or not 0.8 < slab.volume / (W * D * T) < 1.2: raise ValueError("the rug came out broken: use a thicker rug or a smaller edge radius")
    knot = max(3.5, max(W, D) / 1100); picture, tuft = rug_picture(min(W, D), max(W, D), RUG, knot)
    if W > D: picture, tuft = picture.transpose(1, 0, 2), tuft.T
    pile = mat("pile", "#b8b8bc", roughness=0.97, sheen=0.15, sheen_roughness=0.8, sheen_color="#4a4640"); pile.pbr.normalize_uvs = True
    pile.pbr.maps.color, pile.pbr.maps.normal = uri(picture), normal_map(tuft, 1.5)
    slab.label = "rug"; slab.material = mat("backing", "#8a7f6c", roughness=0.9)
    paint(slab, slab.faces().sort_by(bd.Axis.Z)[-1], pile)
    path = bd.Pos(0, 0, cord) * bd.RectangleRounded(W, D, 3 * cord).wire()
    edge = bd.sweep(bd.Plane(path.location_at(0)) * bd.Circle(cord), path=path)
    edge.label = "binding"; edge.material = mat("binding", "#1d2233", roughness=0.85, sheen=0.4, sheen_roughness=0.6, sheen_color="#6b7390")
    return bd.Compound(label="rug-with-binding", children=[slab, edge])


@glb("out.glb", tolerance=0.1)
def scene(W=2440.0, D=3050.0, T=9.0):
    on_rug = lambda x, y, turn: bd.Pos(x, y, T + 2) * bd.Rot(0, 0, turn)
    return bd.Compound(label="rug-and-sheets", children=[
        rug(W, D, T),
        on_rug(700, -1300, 17) * sheet("crumpled-sheet", 210, 297, curl=0.25, crumple=22, seed=2),
        on_rug(250, -1450, -11) * sheet("curled-sheet", 210, 297, curl=2.2, crumple=3, seed=5)])


if __name__ == "__main__":
    scene()
