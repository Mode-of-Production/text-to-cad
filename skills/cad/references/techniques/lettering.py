"""Lettering on a part: printed legends, a sticker label and raised letters, shown on a small desktop device.

When to use which
- Ink on the part (silk-screen, pad print, engraving too shallow to see): `printed()`. The picture goes on the face
  itself, so there is no second surface and nothing can z-fight. The ground of the picture is the part colour.
- A label with its own carrier (paper, foil, plate): `sticker()`. A real slab 0.1 mm thick that sits on the surface.
- Letters with visible depth (cast, embossed, a badge; 0.3 mm or more): `raised()`. Real solids from build123d `Text`.

What makes it look real
1. Size text in millimetres of cap height, not in font points: `cap_font()` measures the font and converts.
2. Draw at 20 px per mm for text read at arm's length. `legend_image` lowers that on a large face, so the long side
   of the picture never passes 4096 px (a 900 mm board gets 4.5 px per mm: use capitals of 8 mm and more there).
3. The picture has the aspect of the face it covers. `normalize_uvs` stretches one picture over the bounding box of
   the face; seen from outside it reads the right way round on the +-X, +-Y and +Z faces (up = +Z, on a top face +Y).
4. Ink is not metal: on a metal part the metalness map is the ink coverage, black under the ink and grey on its
   soft edge. A map cut at a threshold leaves a pale rim round dark ink.

Limits: one picture per face, so legends on a curved face need the face unrolled to its true size first. Raised
letters cost 25 triangles (straight sans capitals) to 500 (serif lower case, digits) a letter, measured. The safe font family in this image is Liberation Sans / Serif (same
metrics as Arial / Times); PIL takes the file name, build123d `Text` takes the family name.
"""
import base64, io
import build123d as bd
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps
from cad import glb
from cad.build123d import paint
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties

SANS, SERIF_FAMILY = "LiberationSans-Bold.ttf", "Liberation Serif"
LOW = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def uri(im):
    b = io.BytesIO(); im.save(b, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def mat(name, color="#ffffff", picture=None, metal_picture=None, **kw):
    q = PbrProperties.create(name, **{"color": color, "metalness": 0.0, "roughness": 0.5, **kw})
    if picture: q.maps.color = uri(picture)
    if metal_picture: q.maps.metalness = uri(metal_picture)
    q.normalize_uvs = bool(picture)  # one picture over the whole face
    return FinishedMaterial(metals.aluminum().material, pbr=q)


def cap_font(cap_mm, px_mm, file=SANS):
    """Font whose capital letters are `cap_mm` high in a picture of `px_mm` pixels per millimetre."""
    box = ImageFont.truetype(file, 1000).getbbox("H")
    return ImageFont.truetype(file, cap_mm * px_mm * 1000 / (box[3] - box[1]))


def legend_image(w, h, items, ink, ground, px_mm=20):
    """Picture for a w x h mm face. items: (text, x, y, cap height, anchor); mm from the lower left corner,
    y is the baseline, anchor is PIL's ("ms" centred, "ls" from the left, "rs" to the right).
    px_mm is lowered when the long side would pass 4096 px."""
    px_mm = min(px_mm, 4096 / max(w, h))
    im = Image.new("RGB", (round(w * px_mm), round(h * px_mm)), ground); d = ImageDraw.Draw(im)
    for text, x, y, cap, anchor in items:
        d.text((x * px_mm, (h - y) * px_mm), text, font=cap_font(cap, px_mm), fill=ink, anchor=anchor)
    return im


def printed(part, face, w, h, items, ink, ground, name, **pbr):
    """Print legends on `face` (w x h mm) of `part`. `ground` is the part colour; `pbr` are the part's own values."""
    im = legend_image(w, h, items, ink, ground)
    bare = None
    if pbr.get("metalness"):  # white where the bare metal shows, black under the ink, grey on the soft edge of a letter
        far = ImageChops.difference(im, Image.new("RGB", im.size, ground)).convert("L")
        bare = ImageOps.invert(ImageOps.autocontrast(far)).convert("RGB")
    return paint(part, face, mat(name, picture=im, metal_picture=bare, **pbr))


def sticker(plane, x, y, w, h, items, name, ink="#161616", ground="#f1efe8", thick=0.1):
    """Label slab on `plane` (local z points out of the surface), centre at (x, y) on it."""
    s = plane * bd.Pos(x, y, 0) * bd.Box(w, h, thick, align=LOW)
    s.label = name; s.material = mat(name, picture=legend_image(w, h, items, ink, ground, px_mm=24), roughness=0.7)
    return s


def raised(plane, x, y, text, size, depth, name, color, family=SERIF_FAMILY, **pbr):
    """Letters `depth` mm proud of `plane`. They start 0.05 mm inside the surface, so no gap shows at the foot."""
    t = plane * bd.Pos(x, y, -0.05) * bd.extrude(bd.Text(text, size, font=family, font_style=bd.FontStyle.BOLD), depth + 0.05)
    t.label = name; t.material = mat(name, color, **pbr)
    return t


def knob(r, h):
    c = bd.Cylinder(r, h, align=LOW)
    return bd.fillet(c.edges().sort_by(bd.Axis.Z)[-1], r * 0.18)


@glb("out.glb")
def device(W=175.0, D=99.0, H=43.6, R=9.0):
    front, top = bd.Plane.XZ.offset(D / 2), bd.Plane.XY.offset(H)  # front: local x = +X, local y = +Z, z out
    at = lambda x, z, p: front * bd.Pos(x - W / 2, z, 0) * p   # x from the left edge, z from the bottom
    body = bd.Pos(0, 0, H / 2) * bd.Box(W, D, H)
    body = bd.fillet(body.edges().filter_by(bd.Axis.Y), R)
    red = dict(metalness=0.55, roughness=0.36, clearcoat=0.35, clearcoat_roughness=0.35)
    body.label = "body"; body.material = mat("anodised", "#c3161c", **red)
    legends = [("1", 21.5, 37.6, 2.0, "ms"), ("2", 51.5, 37.6, 2.0, "ms"), ("GAIN", 81.0, 37.6, 2.0, "ms"),
               ("48V", 107.5, 32.0, 1.8, "rs"), ("AIR", 107.5, 21.0, 1.8, "rs"), ("INST", 107.5, 10.0, 1.8, "rs"),
               ("MONITOR", 139.5, 39.0, 2.0, "ms"), ("PHONES", 164.5, 39.0, 2.0, "ms"), ("Duet 2x2", 6.0, 3.0, 2.4, "ls")]
    printed(body, body.faces().sort_by(bd.Axis.Y)[0], W, H, legends, "#f4f4f4", "#c3161c", "front-print", **red)

    black = mat("black-plastic", "#0d0d0f", roughness=0.45)
    knobs = [at(x, z, knob(r, h)) for x, z, r, h in ((71.0, 22, 6.8, 12), (91.0, 22, 6.8, 12), (139.5, 21, 12.5, 13), (164.5, 30, 5, 8))]
    knobs += [at(112, z, bd.Box(6, 5, 2, align=LOW)) for z in (11, 22, 33)]
    jacks = [at(x, 22, bd.Cylinder(11.8, 2.5, align=LOW) + bd.Cylinder(8.5, 3.5, align=LOW) - bd.Cylinder(3.4, 3.5, align=LOW)) for x in (21.5, 51.5)]
    jacks.append(at(164.5, 13, bd.Cylinder(4.8, 2.5, align=LOW) - bd.Cylinder(3.2, 2.5, align=LOW)))
    controls = bd.Compound(label="controls", children=knobs + jacks)
    for i, c in enumerate(controls.children): c.label = f"control-{i}"; c.material = black
    rings = [at(x, 22, bd.Cylinder(9.6, 0.3, align=LOW) - bd.Cylinder(7.8, 0.3, align=LOW)) for x in (71.0, 91.0)]
    for i, r in enumerate(rings): r.label = f"level-ring-{i}"; r.material = mat("ring", "#20c060", emissive="#18d060", emissive_intensity=1.2)

    badge = raised(top, 10, 0, "Overture", 11, 0.4, "wordmark", "#1a0a0a", roughness=0.35)
    plate = sticker(top, -58, -33, 44, 18, [("MODEL 2x2  USB AUDIO", 2, 12.6, 1.7, "ls"), ("S/N 0421-778-A6", 2, 8.0, 1.7, "ls"),
                                           ("5 V  0.9 A   MADE IN EU", 2, 3.4, 1.7, "ls")], "rating-label")
    feet = [bd.Pos(x, y, -1.5) * bd.Cylinder(6, 1.5, align=LOW) for x in (-75, 75) for y in (-40, 40)]
    for i, f in enumerate(feet): f.label = f"foot-{i}"; f.material = mat("rubber", "#151515", roughness=0.9)
    return bd.Compound(label="device", children=[body, controls, *rings, badge, plate, *feet])


if __name__ == "__main__":
    device()
