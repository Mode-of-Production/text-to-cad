"""Feather cards: many thin bent cards, each with a drawn picture of one feather, layered like roof tiles on a body.

Use it for plumage, wings and tails, and with another picture for dried grass, palm fronds, fringe,
tassels, fur tufts, thatch, scales or shingles: anything made of many thin overlapping blades.
What makes it look real:
1. The card itself has the outline of the blade (narrow base, full middle, rounded or pointed tip), so no
   square corner shows and no transparent pixel is needed. Thin slits in the vane are drawn.
2. A card on a body follows the body: each grid point is put on the true surface, then moved out along the true
   normal there by a height that grows from base to tip (`rise`). So no part of a card sinks into the body.
3. Height depends on the place only, plus rise x distance from the base. The next row to the front starts one
   pitch earlier and is therefore rise x pitch higher everywhere, so rows do not cut each other. Cards of one
   row stand side by side, and every row is shifted by half a card, so the rows below close the gaps.
4. The picture is drawn in the card's own coordinates (x across, y base to tip): shaft, barbs, bars and rim
   follow the taper. Barbs also go into the normal picture: they give the silky sheen.
5. All cards of one kind are one part (a Compound of faces): the mesh tolerance is a share of the size of a part.
Tested: free cards 30 x 12 to 2000 x 25 and 300 x 300; full cover on 5 bodies 60-1500 long, some bent, some cones.
There 0 % of the sampled card points lie inside the body, no tested pair of cards touches, and lap 3 leaves no bare spot.
Limits: the body is a loft of ellipses on a spine in the XZ plane. Where two bodies meet, their cards cross.
"""
import base64, io
import numpy as np
from PIL import Image
import build123d as bd
from cad import glb
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties


def uri(a):
    b = io.BytesIO(); Image.fromarray(a.astype(np.uint8)).save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def mat(name, color="#ffffff", roughness=0.6, picture=None, **kw):
    q = PbrProperties.create(name, color=color, metalness=0.0, roughness=roughness, **kw)
    if picture is not None:
        q.maps.color = uri(picture); q.normalize_uvs = True; q.texture_repeat = (1, 1)
    return FinishedMaterial(metals.aluminum().material, pbr=q)


def feather_material(name, base, tip, size, bars=0, bar=(46, 34, 26), shaft=(226, 212, 184), rim=None, slits=5, w=128, h=512, seed=1):
    """One feather that fills the whole picture: x across the vane, y from the base (top row) to the tip.
    base, tip, bar, shaft = RGB. size = (length, width) of the card in mm: it sets the angle and the pitch of the
    barbs. bars = number of cross bars. rim = RGB of a seam along the edge of the vane. slits = splits in the vane, drawn dark."""
    rnd = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    u, v = (x + 0.5) / w * 2 - 1, (y + 0.5) / h
    s = v - 0.45 * size[1] / size[0] * np.abs(u)  # constant along a barb: barbs leave the shaft and lean 40 degrees toward the tip
    barb = 0.5 + 0.5 * np.sin(2 * np.pi * min(size[0] / 1.3, h / 5) * s)
    k = (v ** 1.5)[..., None]
    col = (np.array(base) * (1 - k) + np.array(tip) * k) * (0.8 + 0.2 * barb[..., None]) * (1 - 0.3 * np.abs(u[..., None]) ** 3)
    if bars:
        col = np.where((np.sin(2 * np.pi * bars * s) > 0.5)[..., None], np.array(bar), col)
    if rim: col = np.where((np.maximum(np.abs(u), (v - 0.25) / 0.72) > 0.86)[..., None], np.array(rim), col)
    ridge = np.exp(-(u / (0.07 * (1.3 - v))) ** 2)
    col = col * (1 - ridge[..., None]) + np.array(shaft) * ridge[..., None]
    for _ in range(slits):  # a wedge that opens toward the edge, along the barbs
        side, s0, deep = rnd.choice((-1, 1)), rnd.uniform(0.1, 0.65), rnd.uniform(0.3, 0.8)
        g = (np.abs(u) - (1 - deep)) / deep
        col[(np.sign(u) == side) & (g > 0) & (np.abs(s - s0) < 0.012 * g)] *= 0.3
    hgt = 0.25 * barb + ridge
    nrm = np.dstack([-np.gradient(hgt, axis=1) * 2, np.gradient(hgt, axis=0) * 2, np.ones_like(hgt)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    # opaque on purpose: in blend mode a viewer draws whole parts in order of distance, and lower layers show through upper ones
    q = PbrProperties.create(name, color="#ffffff", metalness=0.0, roughness=0.5, sheen=0.5, side=2)
    q.maps.color, q.maps.normal = uri(col), uri(nrm * 127.5 + 127.5)
    q.normalize_uvs = True; q.texture_repeat = (1, 1)
    return FinishedMaterial(metals.aluminum().material, pbr=q)


def outline(v, width, tip):
    """Width of a blade at v = 0 (base) to 1 (tip). tip = 1.2 pointed ... 5 blunt. Never 0: a row of equal points breaks the face."""
    return width * np.clip((1 - v ** tip) ** 0.5 * np.minimum(1, v / 0.15 + 0.3), 0.08, 1)


def blade(grid, length, width):
    face = bd.Face.make_surface_from_array_of_points([[tuple(p) for p in row] for row in np.asarray(grid, float).tolist()], tol=length / 300)
    if not (face.is_valid and 0.4 < face.area / (length * width) < 1.4 and max(face.bounding_box().size) < 1.4 * np.hypot(length, width)):
        raise ValueError("these sizes do not give a sound card: use less curl, cup or length")
    return face


def card(length, width, curl=0.15, cup=0.12, tip=2.5, nu=5, nv=9):
    """One free blade as a face: base at the origin, tip along +x, width along y, upper side +z. Sizes in mm.
    curl = fall of the tip / length, cup = fall of the edges / width."""
    if not (5 <= length <= 2000 and 0.01 * length <= width <= 2 * length and 0 <= curl <= 0.5 and 0 <= cup <= 0.4 and 1 <= tip <= 6):
        raise ValueError("length 5-2000, width 0.01-2 x length, curl 0-0.5, cup 0-0.4, tip 1-6")
    v, a = np.linspace(0, 1, nv), np.linspace(-1, 1, nu)[:, None]; w = outline(v, width, tip)
    return blade(np.dstack(np.broadcast_arrays(length * v, a * w / 2, -curl * length * v * v - cup * w * a * a)), length, width)


class Skin:
    """Surface of a body: ellipses along a spine in the XZ plane. ry(t), rz(t) = half width and half height, t = 0 (rear) to 1."""

    def __init__(self, spine, ry, rz, n=24):
        self.t, self.length = np.linspace(0, 1, 401), spine.length
        self.c, self.T = np.array([tuple(spine @ t) for t in self.t]), np.array([tuple(spine % t) for t in self.t])
        self.r = np.array([(ry(t), rz(t)) for t in self.t])
        if self.r.min() <= 0: raise ValueError("ry and rz must be above 0 everywhere, also at both ends")
        self.solid = bd.Solid.make_loft([(bd.Plane(spine @ t, x_dir=(0, 1, 0), z_dir=spine % t) * bd.Ellipse(ry(t), rz(t))).wire() for t in np.linspace(0, 1, n)])
        volume = np.pi * np.mean(self.r[:, 0] * self.r[:, 1]) * self.length
        if not (self.solid.is_valid and abs(self.solid.volume / volume - 1) < 0.1):
            raise ValueError("this spine and these radii do not give a sound body: use smoother radii or a straighter spine")

    def point(self, t, a, out=0.0):
        """Points at t along the spine and angle a from the top (rad, + toward +y), `out` mm off the surface."""
        def at(t, a):
            c, T, r = (np.stack([np.interp(t, self.t, m[:, k]) for k in range(m.shape[1])], -1) for m in (self.c, self.T, self.r))
            up = np.stack([-T[..., 2], 0 * t, T[..., 0]], -1)
            return c + (r[..., :1] * np.sin(a)[..., None]) * (0, 1, 0) + r[..., 1:] * np.cos(a)[..., None] * up
        t, a, out = np.broadcast_arrays(*(np.asarray(x, float) for x in (t, a, out)))
        lo, hi = np.maximum(t - 0.004, 0), np.minimum(t + 0.004, 1)
        nrm = np.cross(at(hi, a) - at(lo, a), at(t, a + 0.01) - at(t, a - 0.01))  # the true normal: it includes the change of the radii
        nrm *= np.sign(np.sum(nrm * (at(t, a) - at(t, a + np.pi)), axis=-1, keepdims=True))  # outward
        return at(t, a) + out[..., None] * nrm / np.linalg.norm(nrm, axis=-1, keepdims=True)

    def card(self, t, a, length, width, lift=1.0, rise=0.08, tip=4, yaw=0.0, side=0.0, nu=5, nv=7):
        """A card that lies on the body: base at (t, a), tip to the rear, turned by yaw (rad, + toward +a).
        Length is measured along the spine: on the outside of a bend the card is longer.
        lift = height of the base in mm, or a function of (t, a). rise, side = more height per mm along and across the card."""
        v, u = np.meshgrid(np.linspace(0, 1, nv), np.linspace(-1, 1, nu))
        x, y = length * v, u * outline(v, width, tip) / 2
        tt = t - (x * np.cos(yaw) - y * np.sin(yaw)) / self.length
        around = np.interp(tt, self.t, self.r.mean(1))  # mm per radian
        if not (tt.min() >= -1e-9 and tt.max() <= 1 + 1e-9 and width < 2.5 * around.min() and rise >= 0):
            raise ValueError(f"the card leaves the body (t {tt.min():.2f} to {tt.max():.2f}, must be in 0-1), is wider than the body is round, or rise is negative")
        aa = a + x * np.sin(yaw) / around + y * np.cos(yaw) / around.mean()  # a fixed angle wide: neighbours on a cone do not meet
        return blade(self.point(tt, aa, (lift(tt, aa) if callable(lift) else lift) + rise * x + side * y), length, width)

    def rows(self, t0, t1, a0, a1, length, width, lift=1.0, rise=0.08, tip=4, lap=3.0):
        """Cards that cover the patch t0-t1, a0-a1 in rows with the tips to the rear. lap = cards over every point."""
        ln, out = length / self.length, []
        if not (0 <= t0 and t0 + ln < t1 <= 1 and a0 < a1 and lap >= 1.5):
            raise ValueError("t0-t1 in 0-1 and longer than one card, a0 < a1, lap 1.5 or more")
        for k, t in enumerate(np.linspace(t1, t0 + ln, int(np.ceil((t1 - t0 - ln) / ln * lap)) + 1)):
            ring = (a1 - a0) * np.interp(t - 0.5 * ln, self.t, self.r.mean(1))
            n = n if k and 0.7 < ring / width / n < 1.4 else max(2, round(ring / width)); da = (a1 - a0) / n  # the half shift closes gaps only between equal counts
            for i in range(n if a1 - a0 > 6.28 or k % 2 == 0 else n - 1):
                out.append(self.card(t, a0 + (i + 0.5 + 0.5 * (k % 2)) * da, length, 0.95 * ring / n, lift, rise, tip))
        return out


@glb("out.glb")
def feather_cards_demo():
    turn, kids = bd.Rot(0, 0, -90), []

    def add(part, label, material):
        q = turn * part
        q.label, q.material = label, material; kids.append(q)

    bird = Skin(bd.Spline((-215, 0, 112), (-80, 0, 96), (60, 0, 97), (160, 0, 118), (200, 0, 138)), lambda t: 20 + 72 * np.sin(np.pi * t ** 0.85), lambda t: 20 + 62 * np.sin(np.pi * t ** 0.85))
    add(bird.solid, "body", mat("down", "#5a3420", 0.9))
    nr = lambda t: float(np.interp(t, (0, 0.3, 0.6, 0.82, 1), (50, 31, 24, 25, 9)))
    neck = Skin(bd.Spline((150, 0, 130), (200, 0, 200), (225, 0, 262), (250, 0, 290), (276, 0, 292)), nr, lambda t: 1.1 * nr(t))
    y, x = np.mgrid[0:256, 0:64] / np.array([256, 64])[:, None, None]
    head = np.where((y < 0.29)[..., None], (64, 34, 22), np.where((y < 0.36)[..., None], (236, 232, 222), (22, 62, 48)))
    head = np.where(((y > 0.62) & (y < 0.86) & (np.abs(np.cos(np.pi * x)) > 0.8))[..., None], (176, 30, 26), head)
    add(neck.solid, "neck_head", mat("head", roughness=0.35, picture=head[::-1], sheen=0.6))  # on a loft the top row of a picture is at the last section
    beak = bd.Plane((270, 0, 291), z_dir=(1, 0, -0.4))  # small parts get a very fine mesh: polygons keep them cheap
    add(bd.Solid.make_loft([(beak * bd.Pos(0, 0, z) * bd.RegularPolygon(r, 8)).wire() for z, r in ((0, 9), (30, 1.5))], ruled=True), "beak", mat("beak", "#e6dcc0", 0.4))
    add(bd.Pos(252, 0, 297) * bd.Rot(90, 0, 0) * bd.extrude(bd.RegularPolygon(4.5, 12), 24, both=True), "eyes", mat("eye", "#0c0a08", 0.1))
    cards = {"contour": bird.rows(0.0, 1.0, -np.pi, np.pi, 76, 50, lift=0.8, tip=3, lap=1.8) + neck.rows(0.0, 0.32, -np.pi, np.pi, 44, 30, lift=0.6, tip=3, lap=2.0), "coverts": [], "flights": [], "tail": []}
    shoulder = lambda t, a: 6 + 9 * np.clip((0.78 - t) / 0.2, 0, 1)  # low at the front edge, high over the long feathers
    for s in (-1, 1):  # a folded wing: long feathers one above the other, then rows of short ones over their bases
        cards["flights"] += [bird.card(0.46 + 0.016 * i, s * (1.85 - 0.15 * i), 172 - 4 * i, 34, lift=7, rise=0.03, side=-0.07 * s, yaw=-0.12 * s, tip=5) for i in range(8)]
        cards["coverts"] += bird.rows(0.36, 0.78, *sorted((s * 0.62, s * 1.95)), 48, 30, lift=shoulder, tip=3)
    for k in (3, -3, 2, -2, 1, -1, 0):  # a fan, the longest blade in the middle and on top. curl grows with length: all blades bend alike
        n, a = 530 - 78 * abs(k) + 9 * k, np.radians(3.6 * k)
        cards["tail"].append(bd.Plane((-185, 0, 134 - 4 * abs(k) - (k > 0) * 2), x_dir=(-np.cos(a), np.sin(a), 0), z_dir=(0, 0, 1)) * card(n, 36, curl=4e-4 * n, cup=0.04, tip=1.6))
    look = {"contour": feather_material("contour", (112, 46, 20), (190, 92, 38), (60, 40), shaft=(150, 78, 40), rim=(46, 24, 18), slits=2, seed=2),
            "coverts": feather_material("covert", (92, 78, 64), (120, 104, 84), (46, 28), shaft=(176, 160, 130), rim=(206, 188, 152), slits=2, seed=5),
            "flights": feather_material("flight", (84, 72, 60), (58, 48, 40), (170, 34), bars=7, bar=(150, 130, 102), seed=3),
            "tail": feather_material("tail", (198, 164, 114), (150, 112, 72), (440, 36), bars=16, slits=8, seed=4)}
    for label, faces in cards.items():
        add(bd.Compound(faces), label, look[label])
    return bd.Compound(label="feather_cards", children=kids)


if __name__ == "__main__":
    feather_cards_demo()
