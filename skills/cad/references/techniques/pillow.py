"""Pillow: a plump cushion with pinched, pointed corners, a piped seam, light wrinkles and woven fabric.

Use it for bed pillows, throw pillows, loose seat and back cushions, floor cushions.
What makes it look real:
1. The height is a product of two edge profiles, so it is full in the middle, thin at the seam and thinnest
   at the corners. The sides are pulled in a little, so the corners stand out as points.
2. Front and back are two smooth B-spline faces that cut one prism of the outline: a single valid solid.
   The seam is a real bead along the outline, and it hides the thin wall where the faces meet.
3. Wrinkles (rays that fan out from each corner, short puckers along the seam) are a few mm deep. They go
   into the normal map as true slopes and into the occlusion map as shade in the valleys, in the same
   pictures as the weave. The pictures are fitted once to the face.
4. The weave is at true scale: 2 mm yarns, 4 pixels each, with uneven yarn shades.
A dent (depth, radius, x, y) presses the front in, for a head or a seated person.
Tested: 500 x 500 x 160, 700 x 450 x 180, 300 x 300 x 80, 600 x 600 x 150 with a dent. 1200 x 350 fails (piping), so the long side is limited to twice the short one.
Limits: rectangular plan, no buttons, no zipper, no flange. It does not bend over an arm or another object.
Wrinkles do not change the silhouette.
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


def wrinkles(width, depth, shape, height=4.0, seed=1):
    """Height in mm (rows along depth, columns along width) of light wrinkles on a pillow face: rays that
    fan out from each corner and short puckers that run in from the seam."""
    a, b = width / 2, depth / 2
    Y, X = np.meshgrid(np.linspace(-b, b, shape[0]), np.linspace(-a, a, shape[1]), indexing="ij")
    rnd = np.random.default_rng(seed)
    w = np.zeros(shape)
    for sx in (-1, 1):
        for sy in (-1, 1):  # strongest a short way in from the corner, gone by half the size
            dx, dy = a - sx * X, b - sy * Y
            r = np.hypot(dx, dy) / (0.2 * (a + b))
            w += np.cos(rnd.integers(3, 6) * 2 * np.arctan2(dy, dx) + rnd.random() * 6) * r * np.exp(1 - r)
    d, along = np.minimum(a - np.abs(X), b - np.abs(Y)), np.where(a - np.abs(X) < b - np.abs(Y), Y, X)
    w += 0.4 * np.cos(2 * np.pi * along / 38 + 2 * np.sin(along / 47 + rnd.random() * 6)) * np.exp(-d / 22)
    return height * w


def fabric(name, warp, weft, size_mm, relief=None, yarn_mm=2.0, seed=1):
    """Plain weave at true scale, fitted once over a face of size_mm = (width, depth), 4 pixels per yarn.
    relief(shape) adds a height field in mm to the same maps: relief too shallow to be worth triangles."""
    nx, ny = (8 * round(s / yarn_mm / 2) for s in size_mm)
    iy, ix = np.mgrid[0:ny, 0:nx]
    rnd = np.random.default_rng(seed)
    over = (ix // 4 + iy // 4) % 2  # 1 where the warp yarn is on top
    h = np.where(over > 0, np.abs(np.sin(ix * np.pi / 4 + 0.4)), np.abs(np.sin(iy * np.pi / 4 + 0.4)))
    slub = np.where(over > 0, rnd.random(nx // 4)[ix // 4], rnd.random(ny // 4)[iy // 4])
    col = np.where(over[..., None] > 0, np.array(warp), np.array(weft)) * (0.7 + 0.3 * h[..., None]) * (0.78 + 0.22 * slub[..., None])
    R = relief(h.shape) if relief else np.zeros_like(h)
    H = 0.2 * yarn_mm * h + R  # mm
    dx = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) / (2 * size_mm[0] / nx)  # true slopes: mm per mm
    dy = (np.roll(H, -1, 0) - np.roll(H, 1, 0)) / (2 * size_mm[1] / ny)
    nrm = np.dstack([-dx, dy, np.ones_like(H)]); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    shade = np.clip(1 + 0.12 * np.minimum(R, 0), 0.4, 1) * 255  # valleys of the relief are shaded
    q = PbrProperties.create(name, color="#ffffff", metalness=0.0, roughness=0.95)
    q.maps.color, q.maps.normal, q.maps.ao = uri(col), uri(nrm * 127.5 + 127.5), uri(np.dstack([shade] * 3))
    q.normalize_uvs = True; q.texture_repeat = (1, 1)  # measured: on a face cut by a prism, u runs along x and v along y, 0..1 over the outline
    return FinishedMaterial(metals.aluminum().material, pbr=q)


def pillow(width, depth, thick, pinch=0.06, seam=6.0, piping_r=3.0, dent=None, step=None):
    """Pillow centred on the origin, seam in the plane z=0, front toward +z. Sizes in mm.
    pinch = how far the sides pull in (fraction of the half size). dent = (depth, radius, x, y) or None."""
    if not (seam < thick <= min(width, depth) and 0 <= pinch <= 0.15 and max(width, depth) <= 2 * min(width, depth)):
        raise ValueError("pillow range: seam < thick <= shorter side, pinch 0 to 0.15, long side at most 2 times the short side")
    a, b = width / 2, depth / 2
    step = step or max(width, depth) / 50
    m = 2 * step  # the grid runs past the outline, the prism trims it
    X, Y = np.meshgrid(np.arange(-a - m, a + m + step, step), np.arange(-b - m, b + m + step, step), indexing="ij")
    side = lambda t: 1 - pinch * (1 - np.clip(t, -1, 1) ** 2)  # 1 at a corner, 1 - pinch at mid side
    eu, ev = 1 - np.abs(X) / (a * side(Y / b)), 1 - np.abs(Y) / (b * side(X / a))  # 0 at the seam, 1 at the centre
    prof = lambda e: np.where(e > 0, 1 - (1 - np.clip(e, 0, 1)) ** 3, 3 * np.maximum(e, -0.3))  # finite slope at the seam: no ringing
    pu, pv = prof(eu), prof(ev)
    full = np.where((pu > 0) & (pv > 0), pu * pv, np.minimum(pu, pv))

    def half(sign):
        Z = seam / 2 + (thick - seam) / 2 * full
        if dent and sign > 0:
            Z -= dent[0] * np.exp(-((X - dent[2]) ** 2 + (Y - dent[3]) ** 2) / dent[1] ** 2) * np.clip(full * 4, 0, 1)
        return bd.Face.make_surface_from_array_of_points(
            [[(X[i, j], Y[i, j], sign * Z[i, j]) for j in range(X.shape[1])] for i in range(X.shape[0])], tol=0.05)

    t = np.linspace(-0.96, 0.96, 13)  # the corner itself is skipped: the spline rounds it to a soft point
    sides = [(a * side(t), b * t), (-a * t, b * side(t)), (-a * side(t), -b * t), (a * t, -b * side(t))]
    outline = bd.Spline(*[(float(x), float(y)) for px, py in sides for x, y in zip(px, py)], periodic=True)
    body = bd.extrude(bd.make_face(outline), thick, both=True)
    body = bd.split(body, bisect_by=half(1), keep=bd.Keep.BOTTOM)
    body = bd.split(body, bisect_by=half(-1), keep=bd.Keep.TOP)
    if len(body.solids()) != 1 or not 0.25 < body.volume / (width * depth * thick) < 0.75:
        raise ValueError("the two faces did not cut one sound body: change step or pinch")
    body.label = "pillow"
    # piping: a ruled loft through octagons is about 8 times cheaper in triangles than a sweep; x_dir fixed, or sections turn
    parts = [body]
    for i in (0, 1):  # two halves: a loft whose last section lies on its first one can come out with no volume
        ts = np.linspace(i / 2, (i + 1) / 2, int(outline.length / 32) + 1)
        bead = bd.Solid.make_loft([(bd.Plane(outline @ t, x_dir=(0, 0, 1), z_dir=outline % t) * bd.RegularPolygon(piping_r, 8)).wire() for t in ts], ruled=True)
        if bead.volume < piping_r ** 2 * outline.length:  # a sound half holds about 1.4 r2 L
            raise ValueError("the piping loft is not sound: change piping_r or the size")
        bead.label = f"piping_{i}"; parts.append(bead)
    return parts


@glb("out.glb", tolerance=1.0, angle=28.5)  # mm and degrees: the smooth body needs few triangles
def pillow_demo():
    body, *piping = pillow(500, 500, 160)  # with a head dent: dent=(35, 120, 0, 0)
    body.material = fabric("linen", (214, 196, 160), (176, 140, 104), (500, 500), relief=lambda shape: wrinkles(500, 500, shape))
    q = PbrProperties.create("piping", color="#7a4f3a", metalness=0.0, roughness=0.85)
    for p in piping:
        p.material = FinishedMaterial(metals.aluminum().material, pbr=q)
    return bd.Pos(0, 0, 80) * bd.Compound(label="pillow", children=[body] + piping)


if __name__ == "__main__":
    pillow_demo()
