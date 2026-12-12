"""A double-hung sash window set in a piece of wall: moulded casing, stool and apron, two sashes, glass.

When to use: any framed opening with glazing (sash and fixed windows, glazed doors, transom and fan lights) and any
trim that runs round an opening or a room (casing, picture rail, panel moulding): `moulding()` is the general part.

What makes it look real
1. Depth in layers. Wall face, casing, frame lining, lower sash, parting bead, upper sash: every layer is its own
   solid at its own depth, so each throws a shadow line. The two sashes are in different planes and overlap at the
   meeting rails; `open` slides the lower one up behind the upper one.
2. A moulding is one profile swept along the edge of the opening. `Transition.RIGHT` cuts a true mitre at every
   corner of a straight path; an arched head joins the legs without a corner. The profile is a few flats and
   bevels: light breaks on each of them, and flat strips cost few triangles.
3. Glass is its own 4 mm pane in a groove in the middle of the sash, behind a bevel on the sash and on the bars
   (the putty line). It is dark, very smooth and partly clear, so it mirrors the room and still shows what is behind.
4. Bars (muntins) are part of the sash solid and are bevelled with it, so their mitres at the crossings are real.

Limits: tested openings 500 x 700 to 1600 x 2200 mm, with and without the arched head, grids 1 x 1 to 4 x 3,
`open` 0 to the sash travel. The pane is one sheet per sash with the bars on both sides of it (not separate lights).
No weights, cords, locks or outside sill. The arched light has no bars.
"""
import build123d as bd
from build123d import Align, Axis, Plane, Pos
from cad import glb
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties

C, LO = Align.CENTER, Align.MIN
CASING = [(0, 0), (0, 11), (5, 16), (13, 16), (17, 12), (60, 15), (64, 23), (84, 23), (90, 17), (90, 0)]  # s out from the opening, t off the wall
APRON = [(0, 0), (0, 14), (58, 18), (66, 12), (74, 12), (80, 0)]                                         # s down from the stool


def mat(name, color, **kw):
    return FinishedMaterial(metals.aluminum().material, pbr=PbrProperties.create(name, **{"color": color, "metalness": 0.0, "roughness": 0.5, **kw}))


def named(part, label, material):
    part.label, part.material = label, material
    return part


def opening(w, h, arch):
    """Face of a w x h opening in the wall plane (X across, Z up, bottom centre at the origin); arch adds a round head."""
    f = bd.Rectangle(w, h, align=(C, LO))
    return Plane.XZ * (f + Pos(0, h) * bd.Circle(w / 2) if arch else f)


def moulding(profile, points, x_dir, arc_top=False):
    """Sweep `profile` [(s, t)] along the polyline `points`; s runs along x_dir at the start, t along
    tangent x s (choose the direction of travel so that t points off the wall).
    Corners are mitred. arc_top replaces the middle leg (points[1] to points[2]) by a half circle."""
    if arc_top:
        a, b = bd.Vector(points[1]), bd.Vector(points[2])
        top = (a + b) / 2 + bd.Vector(0, 0, (b - a).length / 2)
        path = bd.Wire([bd.Line(points[0], a), bd.ThreePointArc(a, top, b), bd.Line(b, points[3])])
    else:
        path = bd.Polyline(*points)
    start = Plane(origin=points[0], x_dir=x_dir, z_dir=path % 0)
    return bd.sweep(start * bd.Polygon(*profile, align=None), path=path, transition=bd.Transition.RIGHT)


def glazed(face, hole, t, bars=(), bevel=6.0, groove=8.0):
    """Frame and pane of a light of any outline. `face` and `hole` are sketches in the wall plane (frame outline and
    daylight), the frame is t deep (into +Y), `bars` are sketches of muntins. Every inner edge on the room side is bevelled."""
    ring = face - hole
    for b in bars: ring += b & hole
    frame = bd.extrude(ring, -t)
    rim = face.face().outer_wire()   # the frame is extruded from the wall plane, so its room face lies in y = 0
    inner = [e for e in frame.edges() if abs((e @ 0.5).Y) < 1e-6 and rim.distance_to(bd.Vertex(e @ 0.5)) > 1e-3]
    frame = bd.chamfer(inner, bevel)
    pane = Pos(0, t / 2 - 2, 0) * bd.extrude(bd.offset(hole, groove), -4)
    return frame - pane, pane


def sash(w, h, cols, rows, t, top, bottom, stile=45.0, bar=22.0):
    """Sash w x h with a cols x rows grid of lights; bottom centre of the room face at the origin."""
    dw, dh = w - 2 * stile, h - top - bottom
    bars = [Plane.XZ * Pos(-dw / 2 + i * dw / cols, bottom + dh / 2) * bd.Rectangle(bar, dh) for i in range(1, cols)]
    bars += [Plane.XZ * Pos(0, bottom + j * dh / rows) * bd.Rectangle(dw, bar) for j in range(1, rows)]
    return glazed(Plane.XZ * bd.Rectangle(w, h, align=(C, LO)), Plane.XZ * Pos(0, bottom) * bd.Rectangle(dw, dh, align=(C, LO)), t, bars)


@glb("out.glb")
def window(w=1100.0, h=1600.0, arch=True, grid=(2, 2), open=0.0, sill=750.0, wall=(1900.0, 3100.0, 300.0)):
    if not (500 <= w <= 1600 and 700 <= h <= 2200): raise ValueError("tested openings: 500-1600 wide, 700-2200 high (to the spring of the arch)")
    WW, WH, T = wall; lin, t, meet, set_back, bead = 20.0, 35.0, 30.0, 30.0, 10.0
    if w + 2 * 110 > WW or sill + h + (w / 2 if arch else 0) + 110 > WH: raise ValueError("the wall is too small for the opening and its casing")
    paint, white = mat("wall-paint", "#e6d6ba", roughness=0.9), mat("trim-paint", "#f1ece0", roughness=0.42)
    glass = mat("glass", "#0b1218", roughness=0.02, metalness=0.3, opacity=0.55, side=2)   # part mirror, part clear
    hole = opening(w, h, arch)
    parts = [named(bd.extrude(Plane.XZ * Pos(0, -sill) * bd.Rectangle(WW, WH, align=(C, LO)) - hole, -T), "wall", paint),
             named(bd.extrude(hole - bd.offset(hole, -lin), -T), "frame-lining", white)]
    # sashes: the zone between the lining sill and the head (or the transom bar under an arched light)
    w0, z0, z1 = w - 2 * lin, lin, h - lin
    hs = (z1 - z0 + meet) / 2
    if not 0 <= open <= z1 - z0 - hs: raise ValueError(f"open must be 0 to {z1 - z0 - hs:.0f} mm for this opening")
    for label, y, z, top, bottom in (("lower-sash", set_back, z0 + open, meet, 70.0), ("upper-sash", set_back + t + bead, z1 - hs, 45.0, meet)):
        frame, pane = sash(w0, hs, *grid, t, top, bottom)
        parts += [named(Pos(0, y, z) * frame, label, white), named(Pos(0, y, z) * pane, label + "-glass", glass)]
    for s in (-1, 1):   # parting bead between the sashes and the stop in front of the lower one
        parts.append(named(Pos(s * (w0 / 2 - 6), set_back + t + bead / 2, (z0 + z1) / 2) * bd.Box(12, bead, z1 - z0), f"parting-bead-{s}", white))
        parts.append(named(Pos(s * (w0 / 2 - 8), set_back - 9, (z0 + z1) / 2) * bd.Box(16, 18, z1 - z0), f"stop-{s}", white))
    brass = mat("brass", "#b08d57", metalness=1.0, roughness=0.3)   # catch on the meeting rail of the lower sash
    catch = bd.Cylinder(13, 7, align=(C, C, LO)) + Pos(0, 0, 7) * bd.Box(46, 9, 5, align=(C, C, LO))
    parts.append(named(Pos(0, set_back + t / 2, z0 + open + hs) * catch, "sash-catch", brass))
    if arch:
        parts.append(named(Pos(0, set_back, z1) * bd.Box(w0, 2 * t + bead, 2 * lin, align=(C, LO, LO)), "transom-bar", white))
        fan = Plane.XZ * ((Pos(0, h) * bd.Circle(w0 / 2)) & Pos(0, h + lin) * bd.Rectangle(w0, w0, align=(C, LO)))
        frame, pane = glazed(fan, bd.offset(fan, -38), t)
        parts += [named(Pos(0, set_back + t / 2, 0) * frame, "fan-light", white), named(Pos(0, set_back + t / 2, 0) * pane, "fan-light-glass", glass)]
    # trim on the room face: stool with a rounded nose, apron under it, casing standing on the stool
    x, cw = w / 2 + 5, CASING[-1][0]
    stool = bd.Box(2 * (x + cw + 18), 48, 30, align=(C, Align.MAX, Align.MAX))
    parts.append(named(Pos(0, 0, lin) * bd.fillet(stool.edges().filter_by(Axis.X).group_by(Axis.Y)[0], 9), "stool", white))
    parts.append(named(moulding(APRON, [(x + cw - 6, 0, lin - 30), (-x - cw + 6, 0, lin - 30)], (0, 0, -1)), "apron", white))
    top = h if arch else h + 5
    parts.append(named(moulding(CASING, [(-x, 0, lin), (-x, 0, top), (x, 0, top), (x, 0, lin)], (-1, 0, 0), arc_top=arch), "casing", white))
    assert all(p.is_valid and len(p.solids()) == 1 and p.volume > 0 for p in parts), [p.label for p in parts if not (p.is_valid and len(p.solids()) == 1)]
    return Pos(0, 0, sill) * bd.Compound(label="sash-window", children=parts)


if __name__ == "__main__":
    window()
