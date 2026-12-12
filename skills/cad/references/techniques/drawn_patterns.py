"""Patterns drawn in code at their true size: woven checks and stripes, a knotted rug, a framed abstract print.

When to use: any surface whose look is a pattern and not a shape: upholstery and curtain cloth, rugs and runners,
wallpaper, pictures on a wall. Each function returns a picture (and its relief) sized in millimetres.

What makes it look real
1. Cloth is drawn thread by thread. `weave()` shows the warp where it lies on top (plain weave or twill). Two colours
   that cross mix as fine diagonal lines, as in a real check. A tile is a whole number of repeats: no seam.
2. A rug is drawn knot by knot (one pixel = one knot) and enlarged without smoothing, so outlines get steps. It is
   built as a weaver builds it: guard stripes, main border, field, medallion, quarter medallions in the corners.
   Rows of knots differ in tone (dye lots). A used rug has muted dyes and is rubbed unevenly toward the plain wool.
3. Symmetry turns strewn motifs into a design: `garden()` fills one quarter of the field and one half of each
   border; mirroring does the rest. One small palette serves border and field.
4. A print is paint, not noise: broad strokes are bundles of bristle lines that share a direction and bend, laid
   large to small over a graded ground. It sits behind a bevelled mount in a mitred frame.

Limits: tested rugs 500 x 800 to 2500 x 4000 mm and 3000 x 3000 mm; cloth on boxes 300 to 900 mm; prints 300 x 400 to
1500 x 1000 mm. One rug style and one stroke style: change palettes and counts, not the method. The pattern meets
over an edge of a box only when the face is a whole number of cloth tiles.
"""
import base64, io, math, random
import numpy as np
import build123d as bd
from PIL import Image, ImageColor, ImageDraw, ImageFilter
from cad import glb
from cad.build123d import paint
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties

LOW = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
RUG = ["#343c4a", "#a89a80", "#2b2a2c", "#7d4a3e", "#927c55", "#5f7078", "#97796a", "#62644c", "#87908c"]     # see rug_picture
CHECK = [("#d9d6c8", 34), ("#8fa08d", 22), ("#d9d6c8", 10), ("#4f6357", 6), ("#d9d6c8", 4), ("#4f6357", 2), ("#b7b9a2", 16), ("#a8673c", 3), ("#d9d6c8", 9)]
STRIPE = [("#5f6a67", 18), ("#3f4a4a", 8), ("#5f6a67", 16), ("#93998f", 4), ("#5f6a67", 8), ("#93998f", 2), ("#5f6a67", 24), ("#4a5554", 10), ("#93998f", 6)]
PRINT = ["#3d5a55", "#9fb5a4", "#c4694a", "#ece3d2", "#24383a", "#7fa39b", "#8f4a38", "#f3ede0"]               # two grounds, then strokes

def uri(a):
    b = io.BytesIO(); (a if isinstance(a, Image.Image) else Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))).convert("RGB").save(b, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()

def relief(height, strength):
    """Normal map of a height field that repeats at its edges."""
    gy, gx = (np.roll(height, -1, k) - np.roll(height, 1, k) for k in (0, 1))
    n = np.dstack([-gx * strength, gy * strength, np.ones_like(gx)])
    return uri((n / np.linalg.norm(n, axis=2, keepdims=True)) * 127.5 + 127.5)

def mat(name, color="#ffffff", picture=None, normal=None, repeat=(1, 1), **kw):
    q = PbrProperties.create(name, **{"color": color, "metalness": 0.0, "roughness": 0.9, **kw})
    if picture is not None: q.maps.color = picture if isinstance(picture, str) else uri(picture)
    if normal is not None: q.maps.normal = normal
    q.normalize_uvs, q.texture_repeat = True, repeat
    return FinishedMaterial(metals.aluminum().material, pbr=q)

def threads(sett, mirror=False):
    """Colour of every thread of a sett [(colour, number of threads), ...]; mirror=True reverses it as a tartan does."""
    line = [ImageColor.getrgb(c) for c, n in sett for _ in range(n)]
    return np.array(line + line[::-1] if mirror else line, float)

def weave(warp, weft, twill=1, thread=0.8, px=4):
    """Cloth tile from thread colours: (picture, normal map, (w, h) in mm). twill=1 plain weave, 2 = 2/2 twill."""
    step = 2 * twill
    warp, weft = (t[: len(t) // step * step] if len(t) >= 48 else np.resize(t, (48 // step * step, 3)) for t in (warp, weft))
    y, x = np.mgrid[0:len(weft) * px, 0:len(warp) * px]
    over = (x // px + y // px) % step < twill                         # the warp thread is on top here
    col = np.where(over[..., None], warp[x // px], weft[y // px])
    bump = np.sin(np.pi * (np.where(over, x, y) % px + 0.5) / px)      # each thread is a round ridge
    return uri(col * (0.82 + 0.18 * bump[..., None])), relief(bump, 1.2), (len(warp) * thread, len(weft) * thread)

def upholster(part, name, tile):
    """Cover every flat face of `part` with a cloth tile at its true size; the picture runs level and up the face."""
    picture, normal, size = tile
    for i, face in enumerate(f for f in part.faces() if f.geom_type == bd.GeomType.PLANE):
        n = face.normal_at(face.center()); up = bd.Vector(0, 0, 1) if abs(n.Z) < 0.999 else bd.Vector(0, 1, 0)
        s = bd.Plane(origin=face.center(), x_dir=up.cross(n), z_dir=n).to_local_coords(face).bounding_box().size
        paint(part, face, mat(f"{name}-{i}", picture=picture, normal=normal, repeat=(s.X / size[0], s.Y / size[1]), roughness=0.95, sheen=0.4))
    return part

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
    """Knotted rug w x h mm: (picture, normal map). palette = field, border ground, outline, then six motif colours. wear 0 (new) .. 0.6 (old)."""
    knot = max(knot, (9 * w * h / 6e6) ** 0.5); W, H = round(w / knot) // 2 * 2, round(h / knot) // 2 * 2       # 3 x 3 pixels a knot, at most 6 million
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
    return np.kron(rug * lot * (1 + 0.05 * r.standard_normal((H, W, 1))), np.ones((3, 3, 1))), relief(height, 1.5)

def abstract(w, h, palette, seed=3, px=2.0, strokes=70):
    """Abstract painting w x h mm: broad bristle strokes over a graded ground: (picture, normal map)."""
    rng = random.Random(seed); W, H = round(w * px), round(h * px)
    yy, xx = np.mgrid[0:H, 0:W] / max(W, H); c0, c1 = (np.array(ImageColor.getrgb(c), float) for c in palette[:2])
    im = Image.fromarray((c0 + (c1 - c0) * (0.5 + 0.5 * np.sin(2.2 * xx + 3.1 * yy))[..., None]).astype(np.uint8)).convert("RGBA")
    for k in range(strokes):                                           # large strokes first, small accents last
        size = (1 - k / strokes) ** 1.5 * 0.5 + 0.05
        x, y, a = rng.uniform(0, W), rng.uniform(0, H), rng.choice((0.3, 0.3, 1.9, -0.6)) + rng.uniform(-0.25, 0.25)
        length, width, bend = size * W * rng.uniform(0.5, 1.2), size * H * rng.uniform(0.12, 0.3), rng.uniform(-0.25, 0.25)
        base, layer = ImageColor.getrgb(rng.choice(palette[2:])), Image.new("RGBA", (W, H)); d = ImageDraw.Draw(layer)
        for i in range(int(width / 1.5)):                              # one line per bristle
            o, l, shade = (i / (width / 1.5) - 0.5) * width, length * rng.uniform(0.8, 1.0), rng.uniform(0.85, 1.12)
            pts = [(x + t * l * math.cos(a + bend * t) - o * math.sin(a), y + t * l * math.sin(a + bend * t) + o * math.cos(a)) for t in np.linspace(-0.5, 0.5, 12)]
            d.line(pts, fill=tuple(int(min(255, v * shade)) for v in base) + (rng.randint(120, 235),), width=3, joint="curve")
        im = Image.alpha_composite(im, layer)
    grey = np.asarray(im.convert("L").resize((W // 2, H // 2)).filter(ImageFilter.GaussianBlur(0.8)), float) / 255
    return im, relief(grey, 2.5)

def framed(w, h, picture, normal, rail=34.0, mount=60.0):
    """Picture w x h mm behind a bevelled mount in a mitred frame; it stands in the XZ plane and faces -Y. Returns parts."""
    W, H = w + 2 * mount, h + 2 * mount; x, z = W / 2 + rail, H / 2 + rail
    profile = [(0, 0), (0, 16), (7, 24), (15, 24), (21, 15), (29, 13), (rail, 6), (rail, 0)]        # s inward, t to the front
    path = bd.Polyline((0, 0, -z), (x, 0, -z), (x, 0, z), (-x, 0, z), (-x, 0, -z), (0, 0, -z))      # starts mid-side: every corner is a mitre
    frame = bd.sweep(bd.Plane(origin=(0, 0, -z), x_dir=(0, 0, 1), z_dir=(1, 0, 0)) * bd.Polygon(*profile, align=None), path=path, transition=bd.Transition.RIGHT)
    board = bd.Pos(0, 3, 0) * (bd.Box(W + 12, 2, H + 12) - bd.Box(w, 2, h))
    board = bd.chamfer(board.edges().group_by(bd.Axis.Y)[0].filter_by(lambda e: abs((e @ 0.5).X) < W / 2 and abs((e @ 0.5).Z) < H / 2), 1.6)
    sheet = bd.Pos(0, 4.5, 0) * bd.Box(W, 1, H)
    paint(sheet, sheet.faces().sort_by(bd.Axis.Y)[0], mat("print", picture=picture, normal=normal, roughness=0.6))
    for p, label, m in ((frame, "frame", mat("gilt", "#b08a45", metalness=0.9, roughness=0.35)), (board, "mount", mat("mount-board", "#f1eee6")), (sheet, "print", mat("paper", "#f1eee6"))): p.label, p.material = label, m
    return [frame, board, sheet]

@glb("out.glb")
def patterns(rug=(2440.0, 3050.0), seat=(600.0, 600.0, 420.0), print_size=(900.0, 700.0)):
    if not (500 <= rug[0] <= rug[1] <= 4000): raise ValueError("rug: 500 mm or more wide, length at least the width and at most 4000 mm")
    if min(*seat[:2], *print_size) < 250 or max(seat) > 1000 or seat[2] < 100 or max(print_size) > 1500 or print_size[0] * print_size[1] > 1.5e6: raise ValueError("seat: 250 to 1000 mm, 100 mm or more high; print: sides 250 to 1500 mm and at most 1.5 m2")
    pile = bd.fillet(bd.Box(rug[0], rug[1], 9, align=LOW).edges().group_by(bd.Axis.Z)[-1], 4)
    pile.label, pile.material = "rug", mat("rug-binding", "#1d2233", sheen=0.4); picture, normal = rug_picture(rug[0] - 8, rug[1] - 8, RUG)
    paint(pile, pile.faces().sort_by(bd.Axis.Z)[-1], mat("rug-pile", "#bdbdc2", picture=picture, normal=normal, roughness=1.0, sheen=0.5))
    tartan = weave(*[threads(CHECK, mirror=True)] * 2, twill=2)
    stripe = weave(threads(STRIPE), threads([("#5d6663", 4)]))
    parts = [pile]; place = (550, 9) if rug[0] >= 1100 + seat[0] else ((rug[0] + seat[0]) / 2 + 50, 0)       # on the rug, or beside a narrow one
    for k, (name, tile) in enumerate((("check", tartan), ("stripe", stripe))):
        box = bd.Pos((2 * k - 1) * place[0], -600, place[1]) * bd.Box(*seat, align=LOW)
        box.label = f"seat-{name}"; parts.append(upholster(box, name, tile))
    parts += [bd.Pos(0, 1450, 1000) * p for p in framed(*print_size, *abstract(*print_size, PRINT))]
    for s in (-1, 1):
        post = bd.Pos(s * 300, 1470, 0) * bd.Box(40, 40, 1000 - print_size[1] / 2 - 94, align=LOW); post.label, post.material = f"post-{s}", mat("iron", "#2b2b2b", metalness=0.6, roughness=0.5); parts.append(post)
    return bd.Compound(label="patterns", children=parts)

if __name__ == "__main__":
    patterns()
