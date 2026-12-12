"""Tubes along a path: a solid whose radius changes along a 3D curve, and bent glass letters that glow.

When to use: `var_tube` for horns, spouts, tapering arms, handles, hoses with a swell; `bent` + `round_tube` for
neon signs, bent metal or glass tubing, wire frames and rails made from one round section.

What makes it look real
1. A changing radius is a loft through evenly spaced circles that stand square to the path (`location_at(t)`),
   not a sweep. Each end is a ball 4 % larger than the tube, as a sealed glass end is: a ball of the same
   radius only touches the tube wall and the fuse then fails for some ends. Shrinking dome sections close to
   the end make the loft cross itself: valid, but no boolean accepts it.
2. Glass and metal tube is bent, never mitred: a letter is a polyline whose corners are all rounded with one bend
   radius (`fillet_2d`), then one circle is swept along it. A P, S or O needs no arc mathematics.
3. A lit tube is two bodies. A thin core is much brighter than the rest and goes pale, as a real discharge does. The
   glass around it is half clear and keeps the hue. One body with one value reads as a painted plastic letter.
4. The light on the wall is a picture: the same paths, blurred near, middle and wide, in the emissive map of the dark
   panel behind the tubes. It must stay darker than the tube, and the wide part carries the impression of light.
5. The tone curve of the room viewer (AgX over the whole frame) turns every strong colour pale: a full yellow is deepest
   at an emissive strength of 0.3 to 1, pale at 2 and cream at 6. So the hue lives in the glass and on the wall, the
   brightness in the core. A core above the bloom threshold (4.5) also glows in front of other things.

Limits: an emissive material lights nothing; add a real light for light on other parts. Crossing strokes run
through each other (real tubes pass in front). Every stroke is its own solid. A path that touches itself must be
split into strokes. The tube must stay thinner than the bend radius of its path. Both limits raise a ValueError.
Letters: A-Z, 0-9, a small x, the hyphen and the space. Tested: every letter at cap heights 60, 120 and 300 mm;
`var_tube` on a curved tapering path from 0.3 to 6 times the size shown, on a straight 2 m taper and on a swell.
"""
import base64, io
import numpy as np
import build123d as bd
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from cad import glb
from cad.build123d import is_sound, paint
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties

# Strokes in eighths of the cap height: each point is two digits, x then y (baseline 0, top 8); a space starts a new
# stroke; a stroke that ends where it starts is closed. Sharp corners (A V, N, Z) are separate straight strokes.
GLYPHS = {
    "A": "00085850 0353", "B": "0008 08484404 04545000", "C": "58080050", "D": "0008 08585000", "E": "58080050 0444", "F": "580800 0444",
    "G": "580800505434", "H": "0008 5058 0454", "I": "1018 0828 0020", "J": "48400002", "K": "0008 0448 0440", "L": "080040", "M": "0008 0833 3368 6860",
    "N": "0008 0850 5058", "O": "0008585000", "P": "0008 08585303", "Q": "0008585000 3250", "R": "0008 08585404 2450", "S": "580804545000",
    "T": "0868 3830", "U": "08005058", "V": "0830 3068", "W": "0820 2046 4660 6088", "X": "0058 0850", "Y": "0834 3468 3430", "Z": "0858 5800 0050",
    "0": "0008484000", "1": "0628 2820", "2": "085854040050", "3": "08585000 1454", "4": "080454 5850", "5": "5808 0805555000",
    "6": "0004545000 020858", "7": "0858 5820", "8": "0408585404 0004545000", "9": "0408585404 565000", "x": "0246 0642", "-": "0444", " ": ""}


def mat(name, color, **kw):
    return FinishedMaterial(metals.aluminum().material, pbr=PbrProperties.create(name, **{"color": color, "metalness": 0.0, "roughness": 0.4, **kw}))


def check_bends(path, radius):
    """Refuse a tube thicker than the bend of its path: such a solid crosses itself, and the kernel still calls it valid."""
    n = max(100, int(4 * path.length / min(radius(t) for t in np.linspace(0, 1, 50))))
    d = np.array([tuple((path % t).normalized()) for t in np.linspace(0, 1, n + 1)])
    turn = np.linalg.norm(np.diff(d, axis=0), axis=1)      # angle over each piece; bend radius = piece length / angle
    for t, a in zip((np.arange(n) + 0.5) / n, turn):
        if 1.02 * radius(t) * a > path.length / n: raise ValueError(f"tube radius {radius(t):.1f} mm is over the bend radius {path.length / n / a:.1f} mm of the path at t = {t:.2f}")


def whole(body):
    if len(body.solids()) != 1 or body.volume <= 0 or not is_sound(body): raise ValueError("the tube runs into itself: use a thinner tube, a wider path or two strokes")
    return body


def capped(body, ends, swell=1.04):
    """Fuse a ball on each tube end. `ends` = [(point, tube radius)]. The ball is a little larger than the tube."""
    return whole(body.fuse(*[bd.Pos(*p) * bd.Sphere(swell * r) for p, r in ends]) if ends else body)   # same radius: the surfaces only touch, and the fuse fails for some ends


def var_tube(points, radius, sections=24, balls=(True, True)):
    """Solid tube through 3D `points` (mm); `radius(t)` in mm for t = 0..1 along the path. An end closes with a ball, or flat when its `balls` entry is False."""
    path = bd.Spline(*points)
    if min(radius(t) for t in np.linspace(0, 1, sections)) <= 0: raise ValueError("radius(t) must stay above zero")
    check_bends(path, radius)
    at = lambda t: path.location_at(t, frame_method=bd.FrameMethod.CORRECTED)   # z axis along the path
    body = bd.Solid.make_loft([bd.Wire.make_circle(radius(t), bd.Plane(at(t))) for t in np.linspace(0, 1, sections)])   # evenly spaced
    ends = [(path @ t, radius(t)) for t, on in zip((0, 1), balls) if on]
    return capped(body, ends)


def bent(points, bend):
    """Planar wire through `points` with every corner rounded to the bend radius; closed when the last point is the first."""
    closed = tuple(points[0]) == tuple(points[-1])
    P = np.array(points, float); d = np.diff(P, axis=0); size = np.linalg.norm(d, axis=1); d /= size[:, None]
    cos = np.einsum("ij,ij->i", d, np.roll(d, -1, axis=0))      # at the end of each segment
    cut = bend * np.sqrt(np.maximum(1 - cos, 0) / np.maximum(1 + cos, 1e-9)) * np.r_[np.ones(len(d) - 1), closed]     # length that the bend takes
    if (cut + np.roll(cut, 1) > size + 1e-6).any(): raise ValueError("a segment is too short for the bends at its ends: use a smaller bend or split the stroke")
    w = bd.Wire(bd.Polyline(*points[:len(points) - closed], close=closed).edges())
    corners = [v for v in w.vertices() if closed or min((v.center() - e).length for e in (w @ 0, w @ 1)) > 1e-6]
    return w.fillet_2d(bend, corners) if corners else w


def round_tube(wire, r):
    """Round tube of radius r along a wire; open ends get a ball."""
    check_bends(wire, lambda t: r)
    body = bd.sweep(bd.Plane(wire.location_at(0)) * bd.Circle(r), path=wire)
    return capped(body, [] if wire.is_closed else [(wire @ 0, r), (wire @ 1, r)])


def lettering(text, cap, gap, bend=0.23):
    """[(character, wire)] in the XZ plane, baseline z = 0, first letter at x = 0; and the total width."""
    out, x = [], 0.0
    if not text.strip() or set(text) - set(GLYPHS): raise ValueError(f"no strokes for {sorted(set(text) - set(GLYPHS))}: available are {''.join(GLYPHS)!r}")
    for ch in text:
        strokes = [[(int(a) / 8, int(b) / 8) for a, b in zip(s[::2], s[1::2])] for s in GLYPHS[ch].split()]
        out += [(ch, bent([(x + a * cap, 0, b * cap) for a, b in s], bend * cap)) for s in strokes]
        x += max((a for s in strokes for a, _ in s), default=0.3) * cap + gap
    return out, x - gap


def linear(hue):
    c = np.array([int(hue[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def glow_picture(strokes, colour, w_mm, h_mm, r, px=1.0, spread=((0.9, 2.0), (0.9, 5.0), (0.8, 15.0))):
    """Light that the tubes throw on a w x h mm panel. `spread` = (strength, blur in tube radii), near to wide. Origin lower left."""
    size, light = (round(w_mm * px), round(h_mm * px)), 0
    for hue in {colour(ch) for ch, _ in strokes}:          # blurred in floats: 8-bit steps show as bands in the faint part
        im = Image.new("L", size); d = ImageDraw.Draw(im)
        for ch, wire in strokes:
            if colour(ch) == hue: d.line([(p.X * px, (h_mm - p.Z) * px) for p in (wire @ t for t in np.linspace(0, 1, 60))], fill=255, width=max(1, round(3 * r * px)), joint="curve")
        a = np.asarray(im, np.float32) / 255
        light = light + sum(k * gaussian_filter(a, b * r * px) for k, b in spread)[..., None] * linear(hue)
    light = np.clip(light, 0, 1); a = np.where(light <= 0.0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - 0.055) * 255
    buf = io.BytesIO(); Image.fromarray((a + np.random.default_rng(0).random(a.shape)).clip(0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=92, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@glb("out.glb")
def sign(text="xHOTxTIPSx", cap=120.0, r=6.0, standoff=14.0, hues=("#ffee00", "#cfdcff"), accent="x"):
    if not 0 < r <= 0.1 * cap: raise ValueError("the tube radius must be over 0 and at most a tenth of the cap height")
    strokes, width = lettering(text, cap, 0.25 * cap)
    panel = (width + 3.4 * cap, 4.2 * cap)                 # the panel follows the text, so no word is clipped
    strokes = [(ch, bd.Pos((panel[0] - width) / 2, 0, (panel[1] - cap) / 2) * w) for ch, w in strokes]
    core = [mat(f"core-{i}", "#000000", emissive=h, emissive_intensity=7.0) for i, h in enumerate(hues)]
    glass = [mat(f"glass-{i}", "#000000", emissive=h, emissive_intensity=1.1, opacity=0.6, roughness=0.15) for i, h in enumerate(hues)]
    parts = []
    for i, (ch, w) in enumerate(strokes):
        for name, size, m in (("core", 0.62 * r, core), ("glass", r, glass)):
            p = round_tube(w, size); p.label = f"{name}-{i}"; p.material = m[ch == accent]; parts.append(p)
    back = bd.Solid.make_box(panel[0], 6, panel[1], bd.Plane(origin=(0, r + standoff, 0)))
    back.label = "panel"; back.material = mat("panel", "#0b0b0d", roughness=0.7)
    lit = mat("panel-glow", "#0b0b0d", roughness=0.7, emissive="#ffffff", emissive_intensity=1.0)
    lit.pbr.maps.emissive = glow_picture(strokes, lambda ch: hues[ch == accent], *panel, r, px=min(1.0, 2048 / panel[0])); lit.pbr.normalize_uvs = True
    paint(back, back.faces().sort_by(bd.Axis.Y)[0], lit)
    k = cap / 120                                         # a tapering tube beside the sign, at the same scale
    horn = var_tube([(220 * k, -220 * k, 32 * k), (340 * k, -200 * k, 50 * k), (440 * k, -220 * k, 140 * k), (480 * k, -250 * k, 260 * k)], lambda t: k * (4 + 28 * (1 - t) ** 1.5), balls=(False, True))
    horn.label = "tapered-tube"; horn.material = mat("horn", "#d9cdb4", roughness=0.35)
    return bd.Pos(-panel[0] / 2, 0, 0) * bd.Compound(label="sign", children=[back, *parts, horn])


if __name__ == "__main__":
    sign()
