"""Tufted cushion: a padded slab with a button grid, pulled folds, edge piping and grained leather.

Use it for any buttoned upholstery: seat pads, round stool tops, headboards, bench cushions.
What makes it look real:
1. One smooth face through a height grid: crown that rolls down to the seam, a dimple at each button,
   a valley from button to button, and pulled folds that differ from button to button (seeded).
2. The grid is fitted to the plan outline, so the face ends on the seam. The body is that face, a wall that hangs
   from its boundary and a flat back, joined without a boolean: the cost grows with the grid only (about 1 s).
3. A piping bead swept along the seam, and a domed button sunk in each dimple.
4. Grain and fine wrinkles live in a seamless normal map at true scale (relief below 1 mm).
Limits: the plan is a rounded rectangle, a stadium or a disc, and the back is flat. It does not bend onto a curved shell.
"""
import base64, io
import numpy as np
from PIL import Image, ImageFilter
import build123d as bd
from cad import glb
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties


def uri(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def tile_noise(n, sigma, seed):
    """Seamless blurred noise in -1..1: blur a 3x3 tiling and keep the middle tile."""
    g = np.random.default_rng(seed).random((n, n))
    im = Image.fromarray((np.tile(g, (3, 3)) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma))
    a = np.asarray(im, float)[n:2 * n, n:2 * n]
    return (a - a.mean()) / (np.abs(a - a.mean()).max() + 1e-9)


def leather(name, color, tile_mm=60, n=512, rough=0.48):
    """Pebble grain (cells about 1 mm) plus soft wrinkles. One tile covers tile_mm."""
    cell = n * 1.0 / tile_mm
    h = 0.8 * tile_noise(n, cell * 0.2, 1) + 0.2 * tile_noise(n, cell * 0.8, 2)
    dx, dy = np.roll(h, -1, 1) - np.roll(h, 1, 1), np.roll(h, -1, 0) - np.roll(h, 1, 0)
    nrm = np.dstack([-dx * 1.5, dy * 1.5, np.ones_like(h)]); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    rough = np.clip(rough - 0.12 * h, 0, 1)  # grain valleys are duller than the polished tops
    q = PbrProperties.create(name, color=color, metalness=0.0, roughness=1.0, clearcoat=0.15, clearcoat_roughness=0.4)
    q.maps.normal = uri((nrm * 127.5 + 127.5).astype(np.uint8))
    q.maps.roughness = uri(np.dstack([rough * 255] * 3).astype(np.uint8))
    q.texture_repeat = (1000 / tile_mm,) * 2; q.normalize_uvs = False
    return FinishedMaterial(metals.aluminum().material, pbr=q)


def _side(L, r, n):
    """One side of a rounded outline, from the middle of one corner arc to the middle of the next: (along, inward)."""
    q = r * np.pi / 4
    qw = max(q, 10 * (L + 2 * q) / (n - 1))  # a corner arc gets at least 10 grid steps, however small it is
    s = np.interp(np.linspace(0, L + 2 * qw, n), [0, qw, qw + L, 2 * qw + L], [0, q, q + L, 2 * q + L])
    f1, f2 = np.clip(q - s, 0, q) / max(r, 1e-9), np.clip(s - q - L, 0, q) / max(r, 1e-9)
    return -L / 2 - r * np.sin(f1) + np.clip(s - q, 0, L) + r * np.sin(f2), r * (2 - np.cos(f1) - np.cos(f2))


def tufted_cushion(width, depth, thick, corner_r, buttons=(2, 1), seam=None, button_depth=None, fold_depth=None,
                   piping_r=4.0, button_r=None, max_points=12000, seed=1):
    """Cushion centred on the origin, back on z=0. buttons = (columns, rows). All sizes in mm.
    Tested: 300 to 1500 wide, 40 to 120 thick, corner_r from 30 up to half the short side (a disc), 1x1 to 6x3 buttons."""
    again = dict(locals())
    a, b = width / 2, depth / 2
    nx, ny = buttons
    seam = thick * 0.3 if seam is None else seam
    if not (30 <= corner_r <= min(a, b) and 0 < seam < thick and 2 * thick <= min(width, depth) and nx >= 1 and ny >= 1):
        raise ValueError("need 30 <= corner_r <= half the short side, 0 < seam < thick, thick <= half the short side")
    # the grid is fitted to the outline (four boundary curves blended inward), so the face ends exactly on the seam
    step = max(thick * 0.05, np.sqrt(width * depth / max_points))
    ns, nt = int(width / step) + 1, int(depth / step) + 1
    ub, wb = _side(width - 2 * corner_r, corner_r, ns)
    ul, wl = _side(depth - 2 * corner_r, corner_r, nt)
    S, T = np.meshgrid(np.linspace(0, 1, ns), np.linspace(0, 1, nt), indexing="ij")
    X = ub[:, None] + (2 * S - 1) * (a - wl[None, :] - ub[-1])
    Y = ul[None, :] + (2 * T - 1) * (b - wb[:, None] - ul[-1])

    qx, qy = np.abs(X) - (a - corner_r), np.abs(Y) - (b - corner_r)
    inside = np.maximum(corner_r - np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) - np.minimum(np.maximum(qx, qy), 0), 0)
    roll = min(thick * 0.8, a * 0.5, b * 0.5)
    k = np.clip(inside / roll, 0, 1)
    Z = seam + (thick - seam) * (1 - (1 - k) ** 3)  # finite slope at the seam
    cell = min(width / nx, depth / ny)
    g = float(np.clip(0.3 * cell, 0.6 * thick, 1.2 * thick))  # reach of a button pull
    fw = max(g * 0.11, 1.6 * step)  # a fold is never narrower than the grid can carry
    bdp = thick * 0.25 if button_depth is None else button_depth
    fd = thick * 0.1 if fold_depth is None else fold_depth
    bx = [(i + 0.5) / nx * width - a for i in range(nx)]
    by = [(j + 0.5) / ny * depth - b for j in range(ny)]
    pts = [(x, y) for x in bx for y in by]
    # valleys from button to next button; an edge button pulls a long fold straight out, which dies before the rim
    segs = [((bx[i], y), (bx[i + 1], y), 0) for y in by for i in range(nx - 1)]
    segs += [((x, by[j]), (x, by[j + 1]), 0) for x in bx for j in range(ny - 1)]
    segs += [((bx[k], y), (e, y), 1.0) for y in by for k, e in ((0, -a), (-1, a))]
    if ny > 1:
        segs += [((x, by[k]), (x, e), 1.0) for x in bx for k, e in ((0, -b), (-1, b))]
    rng = np.random.default_rng(seed)
    for p in pts:  # pulled folds: every button gets its own number, directions, lengths and depths
        n = rng.integers(3, 6)
        for ang in rng.uniform(0, 2 * np.pi) + (np.arange(n) + rng.uniform(-0.3, 0.3, n)) * 2 * np.pi / n:
            ln = g * rng.uniform(0.7, 1.7)
            segs.append((p, (p[0] + ln * np.cos(ang), p[1] + ln * np.sin(ang)), rng.uniform(0.5, 1.2)))
    dent = np.zeros_like(Z)
    for (x, y) in pts:
        r = np.hypot(X - x, Y - y)
        dent += bdp * (0.5 * np.exp(-(r / (g * 0.45)) ** 2) + 0.5 * np.exp(-(r / (g * 0.2)) ** 2))
    fold = np.zeros_like(Z)  # 4-norm, a smooth maximum: folds that meet at a button do not add up
    for (p, q, pull) in segs:
        ax, ay = q[0] - p[0], q[1] - p[1]
        s = np.clip(((X - p[0]) * ax + (Y - p[1]) * ay) / (ax * ax + ay * ay), 0, 1)
        r = np.hypot(X - p[0] - ax * s, Y - p[1] - ay * s)
        fold += (np.exp(-(r / fw) ** 2) * (pull * (1 - s) ** 1.5 if pull else 0.55 + 0.45 * np.abs(2 * s - 1))) ** 4
    # dents fade to zero at the outline, so the boundary of the face is the flat seam line
    Z -= (dent + fd * fold ** 0.25) * np.clip(inside / (2 * piping_r + 2 * step), 0, 1) ** 2
    # one smooth face: a spline through every grid row, all with the same parameters, and a loft through the splines
    par = list(np.linspace(0, 1, nt))
    rows = [bd.Wire([bd.Edge.make_spline([bd.Vector(X[i, j], Y[i, j], Z[i, j]) for j in range(nt)], parameters=par)])
            for i in range(ns)]
    top = bd.Shell.make_loft(rows).faces()[0]
    # closed body without a boolean: the top face, a wall that hangs from its own boundary, and a flat back
    rim = top.outer_wire()  # every grid point on it has z = seam, so it is flat
    if abs(rim.length / (2 * (width + depth) + (2 * np.pi - 8) * corner_r) - 1) > 0.004:
        # measured: a loft through 100+ sections now and then waves between the sections; another section count cures it
        if max_points < 3000:
            raise ValueError("cushion face does not follow the outline; change the proportions")
        return tufted_cushion(**{**again, "max_points": int(max_points * 0.87)})
    back = bd.Face(bd.Pos(0, 0, -seam) * rim)
    body = bd.Solid(bd.Shell([top, back] + [bd.Face.extrude(e, (0, 0, -seam)) for e in rim.edges()]))
    if not (body.is_valid and len(body.solids()) == 1 and seam * back.area < abs(body.volume) < thick * back.area):
        raise ValueError("cushion body is not one sound solid; change the proportions")
    body.label = "cushion"
    round_end = corner_r > min(a, b) - 0.01  # a disc or a stadium has no straight piece on its short side
    plan = bd.RectangleRounded(width, depth, corner_r) if not round_end else bd.Circle(a) if a == b else \
        bd.SlotOverall(max(width, depth), min(width, depth), rotation=0 if a > b else 90)
    path = bd.Pos(0, 0, seam) * plan.face().outer_wire()
    piping = bd.sweep(bd.Plane(path @ 0, z_dir=path % 0) * bd.Circle(piping_r), path)
    piping.label = "piping"
    parts = [body, piping]
    br = g * 0.16 if button_r is None else button_r
    for n, (x, y) in enumerate(pts):
        z = Z[np.unravel_index(np.argmin(np.hypot(X - x, Y - y)), X.shape)]
        btn = bd.Pos(x, y, z + br * 0.3) * bd.scale(bd.Sphere(br), by=(1, 1, 0.5))
        btn.label = f"button_{n}"; parts.append(btn)
    return parts


@glb("out.glb", tolerance=0.3)
def tufted_cushion_demo():
    parts = tufted_cushion(650, 520, 95, 115, buttons=(2, 1), seam=30)
    skins = {"c": leather("leather", "#0b0b0d"), "p": leather("leather_piping", "#101013"), "b": leather("leather_button", "#0b0b0d", rough=0.3)}
    for p in parts:
        p.material = skins[p.label[0]]
    return bd.Compound(label="tufted_cushion", children=parts)


if __name__ == "__main__":
    tufted_cushion_demo()
