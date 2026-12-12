"""Lit fabric: a studio softbox with an egg-crate grid, and a table lamp with a fabric drum shade that glows.

When to use: any lamp whose light comes through cloth or paper: softboxes, light panels, drum and cone shades,
paper lanterns. The shape is simple; the look is in the picture of the light on the fabric.

What makes it look real
1. Light through fabric is never even. `glow()` draws it: a hot zone in front of the lamp, a soft fall to the
   edges, darker corners, a warm centre and a cooler rim. This picture is the emissive map; the base colour is
   near black, so room light does not wash it out.
2. The fabric is in the same picture: thread texture, a hem with a stitch line, and on the shade the slubs of
   linen and one vertical seam. Without them a lit face reads as a plain white card.
3. Depth round the lit face: the diffuser sits back in a fabric lip, and the grid is real strips (one solid)
   in front of it. From the side the strips hide the glow, as a real grid does. The shell is lofted through a
   wider middle section, so the panels bow between the piped rods.
4. A shade is a thin revolved wall, lit on both faces: the outer face has the picture, the inner face is a
   plain brighter glow, and the bulb is a brighter ball. The fitter ring and spokes are real parts.
5. The strength decides whether it reads as a lamp. The room viewer tone maps the whole frame: 1 is light grey cloth,
   3 to 4 a lit shade, 5 to 8 a studio light. Above the bloom threshold (4.5) the light also spreads in the picture.

Limits: tested softbox faces 400 to 1800 mm with 4, 8 and 12 sides, depth 250 to 900 mm; shades 180 to 700 mm across.
An emissive face does not light other parts or the room; the scene needs a real light for that. The grid casts
no shadow on the diffuser. One shade type (straight or tapered drum); a pleated or folded paper shade is not here.
"""
import base64, io, math
import numpy as np
import build123d as bd
from PIL import Image
from cad import glb
from cad.build123d import paint
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties

LOW = (bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)


def uri(a):
    b = io.BytesIO(); Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(b, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def mat(name, color, light=None, strength=1.0, **kw):
    """Plain material; with `light` (a picture or a colour) the surface glows."""
    glowing = {} if light is None else {"emissive": light if isinstance(light, str) else "#ffffff", "emissive_intensity": strength}
    q = PbrProperties.create(name, **{"color": color, "metalness": 0.0, "roughness": 0.85, **glowing, **kw})
    if light is not None and not isinstance(light, str): q.maps.emissive = uri(light); q.normalize_uvs = True
    return FinishedMaterial(metals.aluminum().material, pbr=q)


def glow(w, h, planes, hot=(0.0, 0.0), spread=0.45, hem=14.0, slubs=False, px=0.6, seed=2):
    """Picture of light through fabric, w x h mm, centre at (0, 0). planes = edges of the fabric as (nx, ny, distance);
    hot = where the lamp is behind it, spread = size of the hot zone as a part of the smaller side."""
    W, H = round(w * px), round(h * px); r = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W]; X, Y = (x + 0.5) / px - w / 2, h / 2 - (y + 0.5) / px
    edge = np.min([dist - (nx * X + ny * Y) for nx, ny, dist in planes], axis=0)             # mm in from the nearest edge
    d = np.hypot(0 if hot[0] is None else X - hot[0], Y - hot[1]) / (spread * min(w, h))   # hot x None: a level band
    level = 0.22 + 0.78 * np.exp(-d * d)                                                     # hot zone and soft fall
    level *= 0.7 + 0.3 * np.clip(edge / (0.12 * min(w, h)), 0, 1) ** 0.6                     # the frame shades the rim
    level *= 1 + 0.05 * (np.sin(x * 2.1) * np.sin(y * 2.1)) + 0.02 * r.standard_normal((H, W))               # threads
    if slubs: level *= 1 - 0.12 * np.repeat(r.random((H, W // 40 + 1)) ** 6, 40, axis=1)[:, :W]              # thick places in the yarn
    level = np.where(edge < hem, level * 0.78, level)                                        # doubled fabric at the hem
    stitch = (np.abs(edge - 0.6 * hem) < 0.8) & ((x + y) // max(2, round(4 * px)) % 2 == 0)
    level = np.where(stitch, level * 0.6, level) * (edge > 0)
    warm = np.array([255, 228, 190.0]) * (1 - level[..., None]) + np.array([255, 250, 240.0]) * level[..., None]
    return warm * level[..., None]


def rod(a, b, r):
    a, b = bd.Vector(a), bd.Vector(b)
    return bd.extrude(bd.Plane(origin=a, z_dir=b - a) * bd.Circle(r), amount=(b - a).length)


def softbox(w=1000.0, h=None, sides=8, depth=420.0, cell=55.0, lip=60.0):
    """Softbox head, face in the XZ plane looking along -Y, lowest point at z = 0. sides=4: face w x h mm;
    sides 6 or more: regular face w mm across the flats. Returns labelled parts."""
    h = h if sides == 4 and h else w
    if not (sides == 4 or 6 <= sides <= 16) or not (400 <= w <= 1800 and 400 <= h <= 1800 and 250 <= depth <= 900):
        raise ValueError("softbox: 4 or 6-16 sides, face 400-1800 mm, depth 250-900 mm")
    black, turn = mat("shell-fabric", "#18181a", roughness=0.9, sheen=0.3), math.pi / sides
    at = lambda y: bd.Plane(origin=(0, y, h / 2), x_dir=(1, 0, 0), z_dir=(0, 1, 0))
    outline = lambda k, cut=0.0: bd.Rectangle(w * k - cut, h * k - cut) if sides == 4 else bd.RegularPolygon(w * k / 2 - cut / 2, sides, major_radius=False, rotation=math.degrees(turn))
    corners = [(sx * w / 2, sz * h / 2) for sx in (-1, 1) for sz in (-1, 1)] if sides == 4 else [(w / 2 / math.cos(turn) * math.cos((2 * i + 1) * turn), w / 2 / math.cos(turn) * math.sin((2 * i + 1) * turn)) for i in range(sides)]
    planes = [(1, 0, w / 2 - 2.5), (-1, 0, w / 2 - 2.5), (0, 1, h / 2 - 2.5), (0, -1, h / 2 - 2.5)] if sides == 4 else [(math.cos(2 * i * turn), math.sin(2 * i * turn), w / 2 - 2.5) for i in range(sides)]
    stations = [(lip, 1.0), (lip + 0.45 * (depth - lip), 0.84), (depth, 0.18)]           # the rods bow the fabric outward
    shell = bd.loft([at(y) * outline(k) for y, k in stations]) - bd.loft([at(y) * outline(k, 5) for y, k in stations])
    shell += bd.extrude(at(0) * (outline(1) - outline(1, 5)), amount=lip)                 # straight lip in front of the diffuser
    ribs = [bd.loft([bd.Plane(origin=(x * k, y, h / 2 + z * k), z_dir=(0, 1, 0)) * bd.Circle(5) for y, k in stations]) for x, z in corners]
    nx, nz = max(2, round(w / cell)), max(2, round(h / cell))
    holes = bd.GridLocations(w / nx, h / nz, nx, nz) * bd.Rectangle(w / nx - 1.6, h / nz - 1.6)
    grid = bd.extrude(at(2) * (outline(1, 5) - holes), amount=lip - 22)
    cloth = bd.extrude(at(lip - 12) * outline(1, 5), amount=1.2)
    cloth.material = mat("diffuser-back", "#e8e4da"); front = cloth.faces().sort_by(bd.Axis.Y)[0]; size = front.bounding_box().size
    paint(cloth, front, mat("diffuser", "#0a0a0a", glow(size.X, size.Z, planes), strength=7.0))
    ring = bd.Pos(0, depth, h / 2) * bd.Rot(-90, 0, 0) * (bd.Cylinder(w * 0.13, 22, align=LOW) + bd.Pos(0, 0, 22) * bd.Cylinder(w * 0.075, 190, align=LOW))
    ring.material = mat("lamp-housing", "#26272a", metalness=0.7, roughness=0.45)
    for i, r in enumerate(ribs): r.label, r.material = f"rib-{i}", mat("rib-piping", "#3c3c40", roughness=0.5)
    shell.material = grid.material = black
    shell.label, grid.label, cloth.label, ring.label = "shell", "egg-crate", "diffuser", "lamp"
    return [bd.Pos(0, 0, -min(z for _, z in corners) - h / 2) * p for p in [shell, grid, cloth, ring, *ribs]]


def drum_lamp(d=380.0, h=260.0, taper=0.85, stem=330.0):
    """Table lamp on z = 0 with a fabric drum shade d mm across at the bottom, h mm high. Returns labelled parts."""
    if not (180 <= d <= 700 and 0.5 <= taper <= 1 and 0.4 * d <= h <= 1.2 * d): raise ValueError("drum_lamp: d 180-700 mm, taper 0.5-1, h 0.4-1.2 x d")
    r0, r1, z0 = d / 2, d / 2 * taper, stem - 0.35 * h
    wall = bd.Plane.XZ * bd.Polygon((r0, z0), (r1, z0 + h), (r1 - 1.2, z0 + h), (r0 - 1.2, z0), align=None)
    shade = bd.revolve(wall, bd.Axis.Z)
    shade.material = mat("shade-lining", "#0a0a0a", "#ffe0b0", strength=5.0, side=2)
    picture = glow(math.pi * d, h, [(0, 1, h / 2), (0, -1, h / 2)], hot=(None, -0.1 * h), spread=0.5, hem=10.0, slubs=True, px=0.8)
    paint(shade, max(shade.faces(), key=lambda f: f.area), mat("shade-linen", "#0a0a0a", picture, strength=3.5, side=2))
    top = z0 + h - 12
    fitter = bd.Pos(0, 0, top) * (bd.Cylinder(16, 3) - bd.Cylinder(11, 3)) + bd.Pos(0, 0, stem - 25) * bd.Cylinder(2.5, top - stem + 50, align=LOW)
    for k in range(3): fitter += rod((0, 0, top), ((r1 - 1) * math.cos(2.094 * k), (r1 - 1) * math.sin(2.094 * k), top), 1.6)
    body = bd.Plane.XZ * bd.Polygon((0, 0), (0.24 * d, 0), (0.24 * d, 12), (0.1 * d, 24), (0.17 * d, 0.45 * stem), (0.12 * d, 0.72 * stem), (16, 0.8 * stem), (16, stem - 25), (0, stem - 25), align=None)
    base = bd.revolve(bd.fillet(body.vertices().filter_by(lambda v: v.X > 20 and v.Z > 20), 0.05 * d), bd.Axis.Z)
    bulb = bd.Pos(0, 0, stem + 20) * bd.Sphere(30)
    for p, label, m in ((shade, "shade", None), (fitter, "fitter", mat("brass", "#a98b55", metalness=0.9, roughness=0.35)), (base, "base", mat("glaze", "#31506a", roughness=0.25, clearcoat=0.6)), (bulb, "bulb", mat("bulb", "#0a0a0a", "#fff1d6", strength=9.0))):
        p.label = label; p.material = m or p.material
    return [shade, fitter, base, bulb]


@glb("out.glb")
def lit_fabric(face=1000.0, sides=8, depth=420.0, shade=380.0):
    parts = softbox(face, sides=sides, depth=depth)
    lamps = {"tapered": drum_lamp(shade, 0.68 * shade, 0.85), "straight": drum_lamp(shade, 0.9 * shade, 1.0)}
    assert all(p.is_valid and len(p.solids()) == 1 and p.volume > 0 for p in parts + sum(lamps.values(), []))
    for side, (name, lamp) in zip((1, -1), lamps.items()):               # one drum each side of the softbox
        parts.append(bd.Pos(side * (face / 2 + 300), depth / 2, 0) * bd.Compound(label=f"lamp-{name}", children=lamp))
    return bd.Compound(label="lit-fabric", children=parts)


if __name__ == "__main__":
    lit_fabric()
