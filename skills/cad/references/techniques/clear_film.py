"""Clear film: a thin plastic skin shrunk round an object or a bundle, with the oval openings that the
shrinking leaves at both ends, an optional torn end, and creases that catch the light.

Use it for shrink-wrapped multipacks, bottles in film, wrapped trays, bagged or blister-packed goods:
any object that must stay visible under a tight clear cover.
What makes it look real:
1. The film is one B-spline face (0 thickness, two-sided), a loft through even stations along the path of a real
   sleeve: body, a rounded turn over each end edge, then inward on the end face to an oval opening.
2. It touches nothing it should not: every edge is round (`r`), so the film lies about r / 2 off the flat sides
   and sharp edges of the contents stay inside it. `ribs` = pitch and depth of the dips between high points.
3. Clear plastic is `transmission=1` with low roughness and a clearcoat: the film is seen only by its
   reflections, as real film is, and the contents keep their colours.
4. Creases are a normal picture fitted once over the face: short random creases on the body and gathers
   that run toward the openings. They break the reflections, and that is what says "plastic".
Tested: 50 boxes 60-2827 long, sides 30-900, r 3-207, opening 0.3-1, some torn or ribbed. At 45,000 points per
film none is inside the contents and none is more than 0.95 r away. shrink_film measures this too and raises
ValueError when a film enters the contents. r must be (length + side) / 88 or more: a long thin box is refused.
`cad.build123d.is_sound` is True for 44 of the 50 films and False for 6, the demo included: it is one open face
whose two long edges meet under the contents unsewn. Do not use the film in a boolean or as a solid.
Limits: box-like contents only, no flaps, no film that sags free. The film passes below z = 0 by about r / 2: lift
the group by that. It adapts to the contents only by `ribs`; model the contents inside `outside(...) <= 0`.
"""
import base64, io
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import build123d as bd
from cad import glb
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties


def uri(a):
    b = io.BytesIO(); Image.fromarray(a.astype(np.uint8)).save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def mat(name, color, roughness=0.6, metalness=0.0, **kw):
    return FinishedMaterial(metals.aluminum().material, pbr=PbrProperties.create(name, color=color, metalness=metalness, roughness=roughness, **kw))


def film_material(name="film", creases=300, ends=0.14, strength=2.5, w=1024, h=512, seed=1):
    """Clear film with crease lines. w runs along the sleeve: its outer `ends` fractions get long gathers."""
    rnd = np.random.default_rng(seed)
    im = Image.new("L", (w, h), 0); d = ImageDraw.Draw(im)
    for _ in range(creases):  # short creases in any direction, a little more along the sleeve
        x, y, a, l = rnd.random() * w, rnd.random() * h, rnd.normal(0, 0.7), rnd.uniform(0.03, 0.15) * w
        d.line([(x, y), (x + l * np.cos(a), y + l * np.sin(a))], fill=int(rnd.uniform(60, 255)), width=2)
    for y in rnd.random(creases // 3) * h:  # gathers toward both openings
        for x0, x1 in ((0, ends * w * rnd.uniform(0.6, 1.2)), (w, w - ends * w * rnd.uniform(0.6, 1.2))):
            d.line([(x0, y), (x1, y + rnd.normal(0, 0.02) * h)], fill=int(rnd.uniform(120, 255)), width=3)
    hgt = np.asarray(im.filter(ImageFilter.GaussianBlur(1.2)), dtype=float).T / 255  # picture y runs along a loft
    nrm = np.dstack([-np.gradient(hgt, axis=1) * strength, np.gradient(hgt, axis=0) * strength, np.ones_like(hgt)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    q = PbrProperties.create(name, color="#f4f8fa", metalness=0.0, roughness=0.07, transmission=1.0, ior=1.45, thickness=0.0, clearcoat=1.0, clearcoat_roughness=0.05, side=2)
    q.maps.normal = uri(nrm * 127.5 + 127.5); q.normalize_uvs = True; q.texture_repeat = (1, 1)
    return FinishedMaterial(metals.aluminum().material, pbr=q)


def ring(hw, hh, rc, k=5, nf=5):
    """Closed outline of a rounded rectangle from the bottom centre: k points per corner, flats that get denser toward
    the corners. Always the same number of points, so point i means the same place on every ring."""
    mid = [(hw - rc, rc - hh), (hw - rc, hh - rc), (rc - hw, hh - rc), (rc - hw, rc - hh)]
    arcs = [np.array(m) + rc * np.c_[np.sin(t), -np.cos(t)] for q, m in enumerate(mid) for t in [np.linspace(q, q + 1, k) * np.pi / 2]]
    out = []
    for q in range(4):
        p0, p1 = arcs[q][-1], arcs[(q + 1) % 4][0]
        f = np.geomspace(min(0.12, 0.5 * rc / np.linalg.norm(p1 - p0)), 0.38, nf)
        out += [*arcs[q], *(p0 + np.r_[f, 0.5, 1 - f[::-1]][:, None] * (p1 - p0))]
    return np.array(out[-nf - 1:] + out[:-nf])


def dip(x, length, ribs):
    """How far the film (and so the contents) may lie below the top at x: 0 at the middle of every pitch."""
    return ribs[1] * (0.5 + 0.5 * np.cos(2 * np.pi * (x + length / 2) / ribs[0])) if ribs else 0 * x


def outside(points, length, width, height, ribs=None):
    """Distance in mm of each point from the contents box that stands on z = 0: negative = inside the contents."""
    x, y, z = np.asarray(points, float).T
    return np.max([np.abs(x) - length / 2, np.abs(y) - width / 2, -z, z - height + dip(x, length, ribs)], axis=0)


def shrink_film(length, width, height, r=12.0, opening=0.55, torn=0.0, ribs=None, seed=1):
    """Film face that stays outside contents of length x width x height (mm) which stand on z = 0, sleeve axis along x.
    r = radius of the film over every edge: it clears a sharp edge by lying r / 2 off the flat sides, also below z = 0.
    opening = height of the end openings / height (1 = open tube). torn = length left bare at the +x end, with a ragged
    edge. ribs = (pitch, depth) of dips in the top, between contents that reach the full height mid-pitch."""
    if not (60 <= length <= 3000 and 30 <= min(width, height) and max(width, height) <= 12 * min(width, height)):
        raise ValueError("length 60-3000, sides 30 or more and at most 12:1")
    c = 0.5 * r; L, W, H = length + 2 * c, width + 2 * c, height + 2 * c
    m, step = min(W, H) / 2, min(0.6 * r, ribs[0] / 8 if ribs else 1e9)
    if not (3 <= r <= 0.8 * m and (L + 2 * m) / step <= 150 and 0.2 <= opening <= 1 and 0 <= torn <= 0.6 * length and (not ribs or 0 <= ribs[1] <= 0.15 * ribs[0])):
        raise ValueError("r from 3 and (length + side) / 88 to 0.4 x the smaller side, opening 0.2-1, torn <= 0.6 x length, rib pitch >= (length + side) / 18 and depth <= 0.15 x pitch")
    dh, t = (1 - opening) * m, np.linspace(0, np.pi / 2, 60)  # inset of the edge of the opening; angle over the end edge
    turn = np.c_[L / 2 - r + r * np.cos(t), r * (1 - np.sin(t))]
    path = np.vstack([(L / 2, dh), turn]) if dh > r else turn[turn[:, 1] <= dh] if dh > 0 else np.array([(L / 2, 0.0)])
    path = np.vstack([path * (-1, 1), path[::-1] if torn == 0 else [(length / 2 - torn, 0.0)]])  # (x, inset) along the sleeve
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    arc = lambda p: np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    par = arc(ring(W / 2, H / 2, r)); par /= par[-1]
    phase = np.random.default_rng(seed).uniform(0, 2 * np.pi, 3)
    rag = (torn > 0) * 0.9 * r * sum(np.sin(2 * np.pi * n * par + p) for n, p in zip((4, 7, 11), phase))  # smooth round the ring: noise per point makes the spline swing
    for q in (1, 1.08, 0.92, 1.16, 0.84):  # between stations the kernel's fit can swing by centimetres: measure, and take another step
        f, wires = np.linspace(0, s[-1], int(s[-1] / (q * step)) + 1), []  # even stations: a loft through uneven ones swings by metres
        for x, d in zip(np.interp(f, s, path[:, 0]), np.interp(f, s, path[:, 1])):
            hw, hh = W / 2 - d, H / 2 - d
            y, z = ring(hw, hh, min(r + 0.8 * d, 0.9 * hw, 0.9 * hh)).T  # the corners open up toward the opening: it is an oval
            X = x + rag * np.clip((x - path[-1, 0]) / (6 * r) + 1, 0, 1)  # the ragged cut fades in
            z = z - dip(X, length, ribs) * max(0.0, 1 - d / r) * np.clip((z - hh + r) / r, 0, 1)
            # the same parameters on every ring: else each ring brings its own knots and the loft takes minutes
            wires.append(bd.Wire([bd.Edge.make_spline([(float(a), float(b), float(e) + height / 2) for a, b, e in zip(X, y, z)], parameters=[float(v) for v in par])]))
        face = bd.Shell.make_loft(wires).faces()[0]
        grid = [tuple(face.position_at(u, v)) for u in np.linspace(0, 1, 90) for v in 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 140))]
        if face.is_valid and outside(grid, length, width, height, ribs).min() > 0 and outside(grid, length, width, height).max() < r:
            face.label = "film"
            return face
    raise ValueError("these sizes do not give a film that stays outside the contents: use another r")


@glb("out.glb")
def clear_film_demo():
    cr, cl, cols, wall = 33.0, 120.0, 8, 4.0
    size = (2 * cols * cr + 2 * wall, 2 * cl + 2 + 2 * wall, wall + 4 * cr)  # contents: two layers of cans in a tray
    at = [bd.Pos((2 * i + 1 - cols) * cr, 0, wall + cr + 2 * cr * layer) * bd.Rot(90, 0, 0) for i in range(cols) for layer in range(2)]
    # the mesh tolerance is a share of the size of a part: all cans as one part cost a third of the triangles of single cans
    cans = bd.Compound([p * bd.Pos(0, 0, k) * bd.Cylinder(cr, cl) for p in at for k in (-cl / 2 - 1, cl / 2 + 1)])
    lids = bd.Compound([p * bd.Pos(0, 0, -cl - 2) * bd.extrude(bd.RegularPolygon(cr - 4, 20), 2 * cl + 4) for p in at])  # one hidden prism carries the lids of a row
    cans.label, cans.material = "cans", mat("can", "#1b3a8c", 0.3, 0.6, clearcoat=0.5)
    lids.label, lids.material = "lids", mat("aluminium", "#c9ccd0", 0.35, 0.9)
    tray = bd.Pos(0, 0, 18) * (bd.Box(size[0], size[1], 36) - bd.Pos(0, 0, wall) * bd.Box(size[0] - 2 * wall, size[1] - 2 * wall, 36))
    tray.label, tray.material = "tray", mat("cardboard", "#a98558", 0.9)
    ribs = (2 * cr, 5.0)  # wall shifts the pitch by 4 mm of 66: the dips still clear the round cans
    film = shrink_film(*size, r=8, torn=4 * cr, ribs=ribs, seed=3)
    film.material = film_material()
    kids = []
    for part in (cans, lids, tray, film):
        q = bd.Pos(0, 0, -film.bounding_box().min.Z) * part  # the film goes under the tray and stands on the floor
        q.label, q.material = part.label, part.material; kids.append(q)
    return bd.Compound(label="clear_film", children=kids)


if __name__ == "__main__":
    clear_film_demo()
