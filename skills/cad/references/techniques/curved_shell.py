"""Curved shell: a thin sheet that bends in two directions, cut to an outline, built from real layers.

Use it for moulded plywood (seat and back shells, bent chair parts), board decks, trays, curved panels,
any laminated or pressed sheet whose edge shows its layers.
What makes it look real:
1. The middle surface is a height function over a point grid, fitted once. Every layer boundary is that
   same face moved up or down, so layers fit each other exactly. Thickness is measured vertically: on a
   20 degree slope the sheet is 6 % thinner than nominal.
2. The face is cut to the outline once, then each layer is that sheet pushed straight up by its thickness:
   a valid solid with an exact outline. Cutting a prism twice per layer with `bd.split` lost material here.
   The edge shows the layers because they are separate bodies, each with its own colour.
3. Outer layers use a slightly smaller outline, so the edge is rounded in steps of one layer.
4. Skins are layers too: a thin sheet with a picture fitted once to the face, a gritty sheet with a tiled normal map.
Tested: deck 813 x 210 x 11.7 (9 layers), long board 1500 x 300 x 13, tray 300 x 150 x 4 (3 plies), seat pan 450 x 420 x 9.
Limits: the surface must be a single height z(x, y) with slopes under about 45 degrees. Holes go through all
layers (cut from the outline). No tube shapes, no undercuts.
"""
import base64, io
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import build123d as bd
from cad import glb
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties


def uri(a):
    b = io.BytesIO(); Image.fromarray(np.asarray(a).astype(np.uint8)).save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def finish(name, color, roughness, **kw):
    return FinishedMaterial(metals.aluminum().material, pbr=PbrProperties.create(name, color=color, metalness=0.0, roughness=roughness, **kw))


def grit(name, color, tile_mm=25, n=256, seed=1):
    """Coarse abrasive sheet: random grains in a seamless normal map and roughness map."""
    h = np.random.default_rng(seed).random((n, n))
    dx, dy = np.roll(h, -1, 1) - np.roll(h, 1, 1), np.roll(h, -1, 0) - np.roll(h, 1, 0)
    nrm = np.dstack([-dx, dy, np.ones_like(h) * 0.8]); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    m = finish(name, color, 1.0)
    m.pbr.maps.normal, m.pbr.maps.roughness = uri(nrm * 127.5 + 127.5), uri(np.dstack([180 + 75 * h] * 3))
    m.pbr.normalize_uvs = False; m.pbr.texture_repeat = (1000 / tile_mm,) * 2  # UVs of a nearly flat face are metres
    return m


def printed(name, picture):
    """A picture fitted once to the face. On a face cut by a prism u runs along x and v along y."""
    m = finish(name, "#ffffff", 0.45, clearcoat=0.3, clearcoat_roughness=0.3)
    m.pbr.maps.color = uri(picture)
    m.pbr.normalize_uvs = True; m.pbr.texture_repeat = (1, 1)
    return m


def curved_shell(height, outline, layers, step=None, hole_at=(), hole_r=2.5):
    """height(X, Y) -> Z of the middle surface (numpy arrays, mm). outline = closed wire in the XY plane.
    layers = [(thickness, edge_inset, material, label)] from the under side up. Returns the list of solids."""
    box = bd.Face(outline).bounding_box()
    step = step or min(max(box.size.X, box.size.Y) / 55, 20.0)
    m = 3 * step  # the grid runs a few steps past the outline, the prism trims it
    X, Y = np.meshgrid(np.arange(box.min.X - m, box.max.X + m + step, step), np.arange(box.min.Y - m, box.max.Y + m + step, step), indexing="ij")
    Z = height(X, Y)
    zx, zy = np.gradient(Z, step, step)
    total = sum(l[0] for l in layers)
    if np.hypot(zx, zy).max() > 1.0 or total <= 0:
        raise ValueError("the middle surface is steeper than 45 degrees somewhere: this method needs a shallow shell")
    mid = bd.Face.make_surface_from_array_of_points([[(X[i, j], Y[i, j], Z[i, j]) for j in range(X.shape[1])] for i in range(X.shape[0])], tol=0.05)
    lo, hi = Z.min() - 5, Z.max() + 5
    parts, d, sheets = [], -total / 2, {}
    for thick, inset, material, label in layers:
        if inset not in sheets:  # the fitted face cut to this outline, once per outline
            plan = bd.Face(outline) if not inset else bd.offset(bd.Face(outline), -inset)
            for x, y in hole_at:
                plan -= bd.Pos(x, y) * bd.Circle(hole_r)
            cut = (mid & (bd.Pos(0, 0, lo) * bd.extrude(plan, hi - lo))).faces()
            if len(cut) != 1:
                raise ValueError(f"the outline of layer {label} did not cut one sheet from the surface: use another step")
            sheets[inset] = (cut[0], plan.area)
        sheet, area = sheets[inset]
        part = bd.Solid.extrude(bd.Pos(0, 0, d) * sheet, bd.Vector(0, 0, thick))  # a curved face pushed straight up: no second cut
        if not (part.is_valid and 0.97 < part.volume / (area * thick) < 1.03):
            raise ValueError(f"layer {label} is not a sound sheet (volume ratio {part.volume / (area * thick):.2f}): use another step")
        part.label, part.material = label, material
        parts.append(part); d += thick
    return parts


def plywood(count, thick, round_r, tones=("#e8d2ae", "#cfae82"), top=None, bottom=None):
    """Layer list for a laminate of `count` plies with an edge rounded to round_r, and optional skins (thickness, material)."""
    t = thick / count
    c = (np.arange(count) + 0.5) * t - thick / 2  # ply centre from the middle
    inset = round_r - np.sqrt(np.maximum(round_r ** 2 - np.minimum(np.abs(c) + t / 2, round_r) ** 2, 0)) if round_r else np.zeros(count)
    plies = [(t, float(inset[i]), finish(f"ply_{i % 2}", tones[i % 2], 0.6), f"ply_{i}") for i in range(count)]
    skin = lambda s, i, label: [(s[0], float(inset[i]), s[1], label)] if s else []
    return skin(bottom, 0, "skin_under") + plies + skin(top, -1, "skin_top")


def board_outline(length, width, end):
    """Straight sides with a superellipse nose and tail of length `end`."""
    th = np.linspace(-np.pi / 2, np.pi / 2, 15)[1:-1]
    cap = np.c_[length / 2 - end + end * np.cos(th) ** 0.8, width / 2 * np.sign(th) * np.abs(np.sin(th)) ** 0.8]
    side = np.c_[np.linspace(length / 2 - end, -(length / 2 - end), 6), np.full(6, width / 2)]
    pts = np.r_[cap, side, -cap, -side]
    return bd.Wire([bd.Spline(*[(float(x), float(y)) for x, y in pts], periodic=True)])


def board_height(length, width, flat, kick_r, kick_deg, concave):
    """Middle surface of a deck: flat between the kicks, an arc then a straight rise at each end, a shallow trough across."""
    def z(X, Y):
        d = np.maximum(np.abs(X) - flat / 2, 0)
        b = kick_r * np.sin(np.radians(kick_deg))
        arc = kick_r - np.sqrt(kick_r ** 2 - np.minimum(d, b) ** 2)
        fade = 1 - 0.5 * np.clip(d / (length / 2 - flat / 2), 0, 1)
        return arc + np.maximum(d - b, 0) * np.tan(np.radians(kick_deg)) + concave * fade * (2 * Y / width) ** 2
    return z


def label_picture(text, size, ground="#111112", ink="#e8c21a", shadow="#77797c"):
    w, h = size
    im = Image.new("RGB", size, ground); dr = ImageDraw.Draw(im)
    wide = ImageFont.truetype("LiberationSans-Bold.ttf", 100).getlength(text) / 100  # width of the word per unit of font size
    font = ImageFont.truetype("LiberationSans-Bold.ttf", int(min(h * 0.62, w * 0.85 / wide)))  # fits the height and the width
    for off, col in ((h * 0.03, shadow), (0, ink)):
        dr.text((w / 2 + off, h / 2 + off), text, font=font, fill=col, anchor="mm")
    a = np.asarray(im, float)
    wear = np.random.default_rng(3).random((h, w, 1)) > 0.96  # worn print: specks of ground show through
    return np.where(wear, np.array([17, 17, 18.0]), a)


@glb("out.glb", tolerance=0.8)  # mm
def curved_shell_demo():
    L, W, ply = 32 * 25.4, 8.25 * 25.4, 1.5  # a 32 x 8.25 inch deck of seven 1.5 mm plies
    base = 14.25 * 25.4 / 2  # half the wheelbase; each truck has 4 bolts on a 2.125 x 1.625 inch pattern
    holes = [(sx * (base + dx), sy * 1.625 * 25.4 / 2) for sx in (-1, 1) for dx in (-2.125 * 25.4 / 2, 2.125 * 25.4 / 2) for sy in (-1, 1)]
    art = ImageOps.mirror(Image.fromarray(label_picture("maple.", (2048, 528)).astype(np.uint8)))  # seen from below: mirrored
    layers = plywood(7, 7 * ply, 5.5, top=(0.8, grit("grip", "#262627")), bottom=(0.4, printed("graphic", art)))
    parts = curved_shell(board_height(L, W, 2 * base + 90, 150, 22, 9), board_outline(L, W, 95), layers, hole_at=holes)
    return bd.Rot(X=63) * bd.Compound(label="curved_shell", children=parts)


if __name__ == "__main__":
    curved_shell_demo()
