"""Even reveals between fronts and the right edge for each finish, shown on a cabinet with inset fronts.

When to use: any piece with doors, drawer fronts or visible panel joints. Flat boxes that touch with dead sharp
edges read as one block; real furniture reads through its gaps and through how each edge catches the light.

What makes it look real
1. Reveals: `reveal_cells()` shares an opening among the fronts with one `gap` between fronts and to the opening
   (2-3 mm inset, 3-4 mm overlay: common practice). Fronts get their size from the gap, never the other way round.
2. The edge follows the finish (EDGE below):
   - banded panel: only the band is rounded, radius = band thickness; a 0.4 mm band stays square (common practice)
   - solid wood: every edge eased 1-3 mm (common practice)
   - painted MDF: every edge R2; paint does not hold on a sharp arris (lacquered MDF fronts are sold with R2 at
     the front and R1.5 at the back, ostermann.eu "Furniture Fronts - Lacquered"; powder coaters ask for > R1)
   - mitre: both parts keep the sharp arris, so the two faces meet in one clean line
   - panel against panel (butt joint): a 0.3 mm break on the arrises of the part that ends, which shows as a
     thin dark line (common practice)
3. Each part is its own labelled body, so a joint is a real boundary and not a drawn line.

Limits: fronts are plain slabs (no hinges, handles or drawer boxes). The wood picture is streaks only. Tested: cabinets
400 to 2400 mm wide and 400 to 1800 mm high, 1 to 4 columns, 1 to 12 fronts in a column, gaps 2 to 4 mm.
A viewer without ambient occlusion lights the inside of the cabinet fully, so the back is dark: gaps then read dark.
Edge rounding is for the look of the finished part: cut sizes come from the square core or blank (w x h x t).
"""
import base64, io
import numpy as np
import build123d as bd
from PIL import Image
from cad import glb
from cad.build123d import paint
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties

EDGE = {"solid": 2.0, "painted": 2.0, "butt": 0.3}          # mm; a band takes its own thickness
STAND = bd.Rot(90, 0, 0)                                    # a front built lying in XY, face up -> upright, face to -Y


def plain(name, color, roughness=0.5):
    return FinishedMaterial(metals.aluminum().material, pbr=PbrProperties.create(name, color=color, metalness=0.0, roughness=roughness))


def streaks(name, light, dark, h=512, w=1024):
    """Wood with grain along the part's own X (texture coordinates are the part's own coordinates in metres)."""
    def noise(sx, sy, seed):
        f = np.fft.rfft2(np.random.default_rng(seed).standard_normal((h, w)))
        ky, kx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
        n = np.fft.irfft2(f * np.exp(-20 * ((kx * sx) ** 2 + (ky * sy) ** 2)), s=(h, w))
        return n / np.abs(n).max()
    v = 0.5 + 0.5 * noise(150, 1.5, 1) + 0.4 * noise(400, 14, 2)
    col = np.array(light, float) + (np.array(dark, float) - np.array(light, float)) * np.clip(v, 0, 1)[..., None]
    b = io.BytesIO(); Image.fromarray(col.astype(np.uint8)).save(b, format="JPEG", quality=88)
    q = PbrProperties.create(name, color="#ffffff", metalness=0.0, roughness=0.55)
    q.maps.color = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
    q.normalize_uvs = False; q.texture_repeat = (1000 / 600, 1000 / 300)     # one tile = 600 x 300 mm
    return FinishedMaterial(metals.aluminum().material, pbr=q)


def reveal_cells(w, h, columns, gap):
    """Fronts (x, y, w, h) in an opening w x h with `gap` between fronts and to the opening. columns: rows in each."""
    if not columns or any(n < 1 or n != int(n) for n in columns): raise ValueError("columns: one whole number of rows, 1 or more, for each column")
    cw = (w - gap * (len(columns) + 1)) / len(columns)
    if gap <= 0 or cw < 20 or min((h - gap * (n + 1)) / n for n in columns) < 20: raise ValueError("a front would be under 20 mm: fewer columns or rows, a smaller gap or a larger opening")
    for i, rows in enumerate(columns):
        ch = (h - gap * (rows + 1)) / rows
        for j in range(rows):
            yield gap + i * (cw + gap), gap + j * (ch + gap), cw, ch


def slab(label, cell, t, radius, material, round_color=None):
    """One-piece front (solid wood, painted MDF) at its lay-up place, every edge rounded by `radius`.
    round_color: plain colour for the rounded faces of a textured part (a picture smears on them)."""
    x, y, w, h = cell
    if not 0 < 2 * radius < min(w, h, t): raise ValueError("the edge radius must be over 0 and under half the front's thickness")
    s = bd.fillet(bd.Solid.make_box(w, h, t, bd.Plane(origin=(x, y, 0))).edges(), radius)
    s.label = label; s.material = material
    return paint(s, s.faces().filter_by(bd.GeomType.PLANE, reverse=True), round_color) if round_color else s


def banded(label, cell, t, band, face, edge):
    """Faced board with a band on all four edges. Square core, smaller by the band; only the bands are rounded."""
    x, y, w, h = cell
    if not 0 < 2 * band < min(w, h, t): raise ValueError("the band must be over 0 and under half the board's thickness")
    core = bd.Solid.make_box(w - 2 * band, h - 2 * band, t, bd.Plane(origin=(x + band, y + band, 0)))
    core.label = "core"; core.material = face
    parts = [core]
    for name, (bx, by, dx, dy), along, out, end in (            # short bands first, long bands over their ends
            ("band-bottom", (x + band, y, w - 2 * band, band), bd.Axis.X, bd.Axis.Y, 0),
            ("band-top", (x + band, y + h - band, w - 2 * band, band), bd.Axis.X, bd.Axis.Y, -1),
            ("band-left", (x, y, band, h), bd.Axis.Y, bd.Axis.X, 0),
            ("band-right", (x + w - band, y, band, h), bd.Axis.Y, bd.Axis.X, -1)):
        s = bd.Solid.make_box(dx, dy, t, bd.Plane(origin=(bx, by, 0)))
        if band >= 1.0: s = bd.fillet(s.edges().filter_by(along).group_by(out)[end], band - 0.02)
        s.label = name; s.material = edge
        parts.append(s)
    return bd.Compound(label=label, children=parts)


def carcass_board(label, L, D, t, material, mitre_start=False, mitre_end=False, butt=False):
    """Board along X, outer face at z = 0. A mitred end is cut at 45 degrees and keeps its sharp arris; a butt
    end gets the small break that makes the joint read as a thin line."""
    outline = bd.Polygon((0, 0), (L, 0), (L - t * mitre_end, t), (t * mitre_start, t), align=None)
    b = bd.extrude(bd.Plane.XZ * outline, -D)
    if butt: b = bd.chamfer(b.edges().filter_by(bd.Axis.X, reverse=True), EDGE["butt"])
    b.label = label; b.material = material
    return b


def cabinet(W=1200.0, H=760.0, D=420.0, t=19.0, plinth=70.0, gap=3.0, columns=(1, 2, 1), band=1.0):
    if not (10 <= t <= 40 and 0 <= plinth and D >= 100): raise ValueError("board thickness 10 to 40 mm, plinth 0 or more, depth 100 mm or more")
    oak = streaks("oak", (201, 164, 114), (150, 110, 68))
    white, sage = plain("laminate-white", "#e8e6e1", 0.45), plain("lacquer-sage", "#8a9a86", 0.3)
    body = [bd.Pos(-W / 2, D, H) * bd.Rot(180, 0, 0) * carcass_board("top", W, D, t, oak, True, True),
            bd.Pos(-W / 2, 0, H) * bd.Rot(0, 90, 0) * carcass_board("side-left", H, D, t, oak, mitre_start=True),
            bd.Pos(W / 2, 0, 0) * bd.Rot(0, -90, 0) * carcass_board("side-right", H, D, t, oak, mitre_end=True),
            bd.Pos(-W / 2 + t, 0, plinth) * carcass_board("bottom", W - 2 * t, D, t, oak, butt=True)]
    back = bd.Solid.make_box(W - 2 * t, 8, H - plinth - 2 * t, bd.Plane(origin=(-W / 2 + t, D - 8, plinth + t)))
    back.label = "back"; back.material = plain("back-dark", "#1c1a18", 0.8)   # see Limits
    cells, fronts = iter(list(reveal_cells(W - 2 * t, H - plinth - 2 * t, columns, gap))), []
    for i, rows in enumerate(columns):                         # a finish per column: solid drawers, a banded first door, painted doors
        for j in range(rows):
            if rows > 1: fronts.append(slab(f"drawer-front-solid-{i}-{j}", next(cells), t, EDGE["solid"], oak, "#b78d5c"))
            elif i == 0: fronts.append(banded("door-banded", next(cells), t, band, white, plain("band-white", "#e8e6e1")))
            else: fronts.append(slab(f"door-painted-{i}", next(cells), t, EDGE["painted"], sage))
    place = bd.Pos(-W / 2 + t, t, plinth + t) * STAND          # opening corner; fronts flush with the carcass
    return bd.Compound(label="cabinet", children=[*body, back, *[place * f for f in fronts]])


@glb("out.glb", tolerance=0.02)
def demo():
    return cabinet()


if __name__ == "__main__":
    demo()
