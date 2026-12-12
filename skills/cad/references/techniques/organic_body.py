"""Smooth organic bodies: cross-sections that change along a curved axis, with limbs blended into the trunk.

When to use: animal and human figures, soft toys, bottles and jugs with a handle, shoes, gourds, pears, ergonomic
grips. Anything that has no flat face and no sharp edge, but still a clear axis.

What makes it look real
1. A body is a list of stations: a point of the axis, a half-width and a half-height. `limb()` spreads ellipses
   evenly along the axis, square to it, and lofts through them: one smooth face. A loft through the few given
   stations alone swings out between them.
2. The ends are domes inside the same face, so nothing ends in a flat disc or a point. Their shrinking sections
   keep the spacing of the body: uneven spacing makes a dent or a lump at the end. Let the dome do the closing: a body
   that narrows before its dome gets a waist there.
3. One limb per straight run of the body. Where the axis turns sharply (trunk to neck, trunk to leg), start a new
   limb deep inside the other one, fuse them, and round the seam with a fillet on the new edges only: the limbs
   then flow out of the trunk as on a moulded or stitched figure.
4. Sections are wider than high, or the reverse, and they change along the axis: a round tube reads as a balloon
   animal. Draw the side view first, then give every station its width.

Limits: a section must stay smaller than the bend radius of the axis at that station, or the loft folds (`limb` refuses it).
The seam fillet fails when two limbs meet at a grazing angle (sink the limb deeper) and when two seams come
closer than the fillet radius (move the limbs apart: a pair of legs must not touch, not even inside the trunk). A hollow
body (a vessel) needs an inner loft cut from the outer one. The exporter meshes every part to a quarter per cent
of its own size, so a small part costs as many triangles as a large one: join small solids of one material in
one part. Tested: `horse` at lengths from 150 to 600 mm, `gourd` at heights from 80 to 700 mm.
A small change of a station can make the blended body valid but not sound: run `is_sound` after a change, then
scale the finished solid. Do not scale the stations: the kernel works with fixed tolerances, so a fillet that works at
one size fails at another. For the same reason `is_sound` can report a fillet and the face it runs into on a scaled copy.
"""
import base64, io
import numpy as np
import build123d as bd
from PIL import Image
from cad import glb
from cad.build123d import is_sound
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties


def mat(name, color, **kw):
    return FinishedMaterial(metals.aluminum().material, pbr=PbrProperties.create(name, **{"color": color, "metalness": 0.0, "roughness": 0.5, **kw}))


def leather(name, color, tile_mm=25.0, size_mm=250.0, n=256, seed=1):
    """Glossy pebbled hide: a seamless grain in the normal and roughness maps."""
    f = np.fft.rfft2(np.random.default_rng(seed).standard_normal((n, n)))
    k = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None, :])
    g = np.fft.irfft2(f * np.exp(-((k - 0.06) / 0.03) ** 2), s=(n, n)); g /= np.abs(g).max()     # cells of about 0.7 mm
    gy, gx = np.gradient(-np.abs(g))
    nrm = np.dstack([-gx, gy, np.ones_like(g)]); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    def uri(a):
        b = io.BytesIO(); Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(b, format="JPEG", quality=88)
        return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
    m = mat(name, color, roughness=1.0, clearcoat=0.7, clearcoat_roughness=0.3)
    m.pbr.maps.normal, m.pbr.maps.roughness = uri(nrm * 127.5 + 127.5), uri(np.dstack([(0.42 + 0.2 * np.abs(g)) * 255] * 3))
    m.pbr.normalize_uvs = True; m.pbr.texture_repeat = (size_mm / tile_mm,) * 2
    return m


def limb(stations, side=(0, 1, 0), dome=0.7, step=12.0):
    """Solid through ellipses at `stations` = [((x, y, z), half_width, half_height), ...] in mm. The half-width lies
    along `side`, the half-height square to it and to the axis. Both ends close with a dome `dome` x the end radius long."""
    axis = bd.Spline(*[p for p, _, _ in stations])
    at = [axis.param_at_point(bd.Vector(p)) for p, _, _ in stations]
    t = np.linspace(0, 1, max(4, round(axis.length / step)))              # even spacing: uneven sections make the loft swing
    even = lambda v: np.convolve(np.pad(np.interp(t, at, v), 2, mode="edge"), np.ones(5) / 5, "valid")   # no overshoot
    W, H = even([w for _, w, _ in stations]), even([h for _, _, h in stations])
    if max(abs((axis % u).dot(bd.Vector(side))) for u in t) > 0.9: raise ValueError("the axis runs along `side`, so the half-width has no direction: choose a `side` square to the axis")
    for i, turn in enumerate(np.diff([tuple(axis % u) for u in t], axis=0)):      # both in mm: what the inner side loses by the turn, and the length of axis it has
        sideways = float(np.dot(turn, side)); up = np.sqrt(max(turn @ turn - sideways ** 2, 0))
        if np.hypot(W[i] * sideways, H[i] * up) > 0.95 * axis.length / (len(t) - 1): raise ValueError(f"the axis turns too sharply near {tuple(round(c) for c in axis @ t[i])}: the sections would cross. Thinner section, wider turn or two limbs")
    def ring(i, along=0.0, k=1.0):
        d = axis % t[i]
        pl = bd.Plane(origin=(axis @ t[i]) + d * (along * dome * min(W[i], H[i])), x_dir=bd.Vector(side) - d * d.dot(bd.Vector(side)), z_dir=d)
        return bd.Wire([bd.Spline(*[pl.from_local_coords((k * W[i] * np.cos(a), k * H[i] * np.sin(a), 0)) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)], periodic=True)])
    def cap(i):                                           # rings as far apart as on the body: a closer or wider pair dents the end
        n = max(2, round(1.25 * dome * max(W[i], H[i]) / step))
        return [(np.sin(a), np.cos(a)) for a in (*np.linspace(0, np.pi / 2, n + 1)[1:-1], np.radians(85))]
    return bd.Solid.make_loft([*(ring(0, -s, c) for s, c in reversed(cap(0))), *(ring(i) for i in range(len(t))), *(ring(-1, s, c) for s, c in cap(-1))])


def blend(trunk, limbs, radius):
    """Fuse limbs into a trunk one at a time and round only the seam that each one makes."""
    for part in limbs:                                    # all seams in one fillet call fail; one seam per call is safe
        fused = trunk + part
        seam = bd.new_edges(trunk, part, combined=fused)
        for r in (radius, 0.7 * radius, 0.5 * radius):    # the largest radius that the kernel accepts for this seam
            try: trunk = bd.fillet(seam, r); break
            except ValueError: continue
        else: raise ValueError(f"no fillet down to {0.5 * radius:.1f} mm on a seam: sink the limb deeper into the trunk")
    return trunk


def leg(x, y, hind):
    """Leg down to the fetlock: the hind leg has the hock bent back, the fore leg is straight. Its top ends inside the trunk, clear of the other leg."""
    s = ((8, 166, 23), (3, 122, 18), (-17, 82, 13), (-14, 38, 9.5), (-7, 17, 11.5)) if hind else ((0, 166, 23), (2, 118, 16.5), (4, 70, 12), (1, 34, 9), (5, 17, 11.5))
    return limb([((x + dx, y, z), r, r * (1.2 if z > 100 else 1)) for dx, z, r in s])


# Side view of a standing horse in mm, withers 234 high: body as long as it is high, chest half as deep as the withers are high,
# croup level with the withers, back dipped, belly rising to the flank, head two fifths of the height and steep.
BARREL = (((-112, 0, 184), 43, 47), ((-90, 0, 182), 49, 54), ((-46, 0, 180), 47, 48), ((6, 0, 174), 51, 53), ((52, 0, 176), 48, 58), ((76, 0, 180), 45, 55), ((91, 0, 182), 38, 46))
NECK = (((50, 0, 190), 30, 40), ((76, 0, 226), 29, 41), ((100, 0, 262), 24, 33), ((117, 0, 290), 20, 26))
HEAD = (((113, 0, 305), 20, 22), ((130, 0, 291), 24, 28), ((150, 0, 268), 20, 24), ((168, 0, 243), 16, 19), ((178, 0, 228), 14, 15))


@glb("out.glb")
def horse(length=367.0):
    """Toy horse `length` mm from tail to nose. Every number below is in mm for the 367 mm figure."""
    if not 150 <= length <= 600: raise ValueError("tested from 150 to 600 mm")
    at = bd.Pos
    hide, dark = leather("hide", "#7e3c1c"), mat("dark-leather", "#1c1310", roughness=0.5, clearcoat=0.5)
    barrel, neck, head = (limb(s, dome=d, step=p) for s, d, p in ((BARREL, 0.9, 8), (NECK, 0.7, 12), (HEAD, 0.7, 12)))      # closer sections where the body is thick
    legs = [leg(x, s * y, hind) for x, y, hind in ((66, 27, False), (-86, 27, True)) for s in (-1, 1)]   # tops hidden inside the trunk
    body = blend(barrel, [neck, head, *legs], 2.5)
    if len(body.solids()) != 1 or body.volume <= barrel.volume: raise ValueError("the limbs did not join the trunk")   # is_sound(body) is True too, but takes 20 s
    parts = []
    def add(label, shapes, material=dark):                # one part for several solids: the mesh tolerance follows the size of a part
        shapes = [bd.scale(s, length / 367, about=(0, 0, 0)) for s in shapes]      # without `about` each shape scales about its own place
        part = bd.Compound(shapes) if len(shapes) > 1 else shapes[0]
        part.label = label; part.material = material; parts.append(part)
    cone = lambda r1, r2, h: bd.Cone(r1, r2, h, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    add("body-and-ears", [body, *[at(109, s * 12, 314) * bd.Rot(s * -14, 12, 0) * cone(7.5, 1, 30) for s in (-1, 1)]], hide)
    def worn(proud, x0, x1, z0):                          # a layer `proud` mm outside the trunk: the same stations, wider, cut by a box
        return (limb([(p, w + proud, h + proud) for p, w, h in BARREL], dome=0.9, step=8) & at((x0 + x1) / 2, 0, z0) * bd.Box(x1 - x0, 200, 200, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))).solid()
    add("saddle-and-girth", [worn(3, -36, 44, 152), worn(2, 0, 9, 80)])
    crest = bd.Plane.XZ * bd.Polygon((24, 230), (36, 254), (64, 285), (90, 312), (106, 317), (104, 300), (76, 270), (46, 240), align=None)
    tail = limb([((-134, 0, 198), 7, 8), ((-154, 0, 174), 9, 10), ((-161, 0, 130), 11, 13), ((-156, 0, 90), 5, 5)])
    face = [shape for s in (-1, 1) for shape in (at(141, s * 22, 290) * bd.Rot(-90 * s, 0, 0) * bd.Sphere(5.5, arc_size1=0),
                                                                at(188, s * 6, 227.7) * bd.Rot(0, 45, 0) * bd.Cylinder(2.6, 5))]
    hooves = [at(x, s * y, 0) * cone(13, 12, 14) for x, y in ((71, 27), (-93, 27)) for s in (-1, 1)]
    add("mane-tail-face-hooves", [bd.extrude(crest, 4, both=True).solid(), tail, *face, *hooves])   # flat faces cost few triangles, round ones many
    return bd.Compound(label="horse-figure", children=parts)


@glb("gourd.glb")
def gourd(height=240.0):
    """A second body from another station list: a bottle gourd with a bent neck, `height` mm high."""
    if not 80 <= height <= 700: raise ValueError("tested from 80 to 700 mm")
    body = limb([((0, 0, 52), 50, 50), ((0, 0, 88), 58, 56), ((2, 0, 128), 33, 33), ((10, 0, 162), 22, 21), ((27, 0, 194), 17, 16), ((50, 0, 216), 9, 9)])
    body = bd.scale(body, height / body.bounding_box().size.Z)
    body.label = "gourd"; body.material = mat("gourd-skin", "#b98a2e", roughness=0.55)
    return body


if __name__ == "__main__":
    horse()
    gourd()
