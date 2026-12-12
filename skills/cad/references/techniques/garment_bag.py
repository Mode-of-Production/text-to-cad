"""Hanging garment and slumped soft bag: a jacket, coat, shirt or dress on a hanger, hook or chair rail, and a
tote or backpack that sags on the floor with its handles fallen down.

Use `hanging_garment` for cloth that hangs from a line shorter than its own width, `slumped_bag` for a soft
container on the floor, `knit` for ribbed bands, `rod` for straps, rods and hooks. What makes it look real:
1. Two panels (back, front) meet at the side seams, each one smooth face. Past the ends of the support the cloth falls
   at the `spread` angle. The lost width goes into few deep folds that start at nothing and drift sideways.
2. The sleeve head starts thin inside the body and fills as it comes out below the shoulder: no open end shows.
3. Collar, hem band and cuffs are folded knit bands that start on the edge points of the cloth itself.
4. The bag is one loft: flat base, low belly, pinched mouth, a lean, slanted buckles. The handles hang from the rim over the belly.
Tested: 10 garments, chest 320-1500, length 480-2400, 0.6-3.4 s: collar edge at most 5 mm from the neckline, sleeve heads
inside the body. 10 bags, width 200-1150, under 1 s: no handle volume inside the bag. Other sizes: ValueError or check the look.
Limits: the garment touches nothing behind it. Cloth has no thickness. The bag mouth is closed.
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

def mat(name, color, roughness=0.6, **kw):
    return FinishedMaterial(metals.aluminum().material, pbr=PbrProperties.create(name, color=color, metalness=0.0, roughness=roughness, **kw))

def textile(name, warp, weft, size_mm, tile_mm=40.0, yarns=16, rib=None, stripes=(), n=256, rough=0.85):
    """Seamless two-sided cloth: plain weave, or knit ribs that change along picture axis rib = "x" or "y" with
    stripes = [(from, to)] in the weft colour across the other axis (0-1). size_mm = size of the face it covers."""
    y, x = np.mgrid[0:n, 0:n] * (2 * np.pi * yarns / n)
    frac = (y if rib == "x" else x) / (2 * np.pi * yarns)
    over = 1 - sum(((lo < frac) & (frac < hi) for lo, hi in stripes), 0 * x) if rib else (np.floor(x / np.pi) + np.floor(y / np.pi)) % 2
    wx, wy = np.abs(np.sin(x)) * (0.6 + 0.4 * np.abs(np.sin(y / 2))), np.abs(np.sin(y)) * (0.6 + 0.4 * np.abs(np.sin(x / 2)))
    h = np.abs(np.sin(x if rib == "x" else y)) ** 0.6 if rib else np.where(over > 0, wx, wy)
    col = np.where(over[..., None] > 0, np.array(warp), np.array(weft)) * (0.7 + 0.3 * h[..., None])
    dx, dy = np.roll(h, -1, 1) - np.roll(h, 1, 1), np.roll(h, -1, 0) - np.roll(h, 1, 0)
    nrm = np.dstack([-dx * 3, dy * 3, np.ones_like(h)]); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    q = PbrProperties.create(name, color="#ffffff", metalness=0.0, roughness=rough, sheen=0.6, side=2)
    q.maps.color, q.maps.normal = uri(col), uri(nrm * 127.5 + 127.5)
    q.normalize_uvs = True; q.texture_repeat = (size_mm[0] / tile_mm, size_mm[1] / tile_mm)
    return FinishedMaterial(metals.aluminum().material, pbr=q)

def rod(points, d, x_dir, shape=None, n=40):
    """Solid rod of diameter d, or another flat shape, on a smooth path that lies in one plane. x_dir = normal of that plane."""
    c, shape = bd.Spline(*[tuple(float(v) for v in p) for p in points]), shape or bd.RegularPolygon(d / 2, 8)
    return bd.Solid.make_loft([(bd.Plane(c @ s, x_dir=tuple(x_dir), z_dir=c % s) * shape).wire() for s in np.linspace(0, 1, n)], ruled=True)

def cloth(section, n, label):
    """One smooth face: a loft through n or more curves section(v), v = 0 ... 1, each an array of the same number of points."""
    par = np.r_[0, np.cumsum(np.linalg.norm(np.diff(section(0.5), axis=0), axis=1))]; par /= par[-1]
    for k in (n, n + 1, n + 3, n + 5, n + 8, n + 14, n + 22):  # the kernel's fit can swing between the end curves: measure there, else take another count
        rows = [section(v).tolist() for v in np.linspace(0, 1, k)]  # the same parameters on every curve, else each curve adds its own knots
        face = bd.Shell.make_loft([bd.Wire([bd.Edge.make_spline([tuple(p) for p in row], parameters=par.tolist())]) for row in rows]).faces()[0]
        off = max(face.distance_to(bd.Vertex(*map(float, p))) for h in (0.5, 1.5, k - 2.5, k - 1.5) for p in section(h / (k - 1))[::3])
        if face.is_valid and off < max(0.7, 0.002 * max(face.bounding_box().size)):
            face.label = label; return face
    raise ValueError(f"these sizes do not give a sound {label}: use fewer folds or another step")

def knit(base, up, out, height, label, thick=6.0):
    """Folded knit band: a face with a U section that starts at the points `base`, runs `height` along `up`, turns and comes back."""
    prof = np.array([(0.5, 0), (0.5, 0.35), (0.5, 0.7), (0.45, 0.93), (0, 1), (-0.45, 0.93), (-0.5, 0.6), (-0.5, 0.05)])
    at = lambda m, v: np.array([np.interp(v * (len(m) - 1), np.arange(len(m)), m[:, k]) for k in range(3)])
    return cloth(lambda v: at(base, v) + prof[:, :1] * thick * at(out, v) + prof[:, 1:] * height * at(up, v), max(25, len(base) // 3), label)

unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
ease = lambda x: (lambda c: c * c * (3 - 2 * c))(np.clip(x, 0, 1))

def hanging_garment(chest, length, support_w, slope=0.3, depth=110.0, support_d=35.0, open_front=0.0, neck=(85.0, 70.0),
                    collar=45.0, sleeve=None, folds=4, spread=0.55, hem=50.0, gather=0.0, step=14.0):
    """Labelled faces of a garment that hangs in the XZ plane, front toward -y, top of the support at the origin.
    chest = flat width, support_w = hanger width (a hook: 40), slope = fall of the support per mm, neck = (half width, depth),
    sleeve = (length, flat width) or None, open_front = gap, gather = share of the width that the hem band pulls in. Sizes in mm."""
    if not (300 <= chest <= 1600 and 0.5 * chest <= length <= 4 * chest and support_w >= 20 and 0 <= open_front < 0.5 * chest and 1 <= folds <= 8 and 0 <= hem <= 0.2 * length
            and 0 <= gather <= 0.3 and 40 <= neck[0] < 0.4 * chest and (not sleeve or (0.15 * chest <= sleeve[1] <= 0.4 * length and 2 * sleeve[1] <= sleeve[0] <= 1.5 * length))):
        raise ValueError("chest 300-1600, length 0.5-4 x chest, support_w >= 20, open_front < 0.5 x chest, folds 1-8, hem 0-0.2 x length, gather 0-0.3, neck 40 to 0.4 x chest, sleeve width 0.15 x chest to 0.4 x length, sleeve length 2 x its width to 1.5 x length")
    F, H0, nw, edge, g, parts = chest / 2, min(support_w, 0.9 * chest) / 2, neck[0], 1 - hem / length, np.arcsin(open_front / chest), []
    q = np.linspace(0, F, 400)  # flat distance from the centre: the top edge bends from the slope of the support to the angle of free cloth
    bend = np.arctan(slope) + (np.arctan(1 / spread) - np.arctan(slope)) * ease((q - H0 + 30) / 90)
    tx, tz = np.cumsum(np.cos(bend)) * q[1], -np.cumsum(np.sin(bend)) * q[1]
    Ht, tip = tx[-1], np.array([tx[-1], 0, tz[-1]])

    def at(U, V, sign):  # sign 1 = back, -1 = front
        X0, Z0 = np.sign(U) * np.interp(F * np.abs(U), q, tx), np.interp(F * np.abs(U), q, tz)
        Hv, pull = min(max(0.9 * F, Ht), Ht + 0.12 * V * length), ease((V - 0.78) / 0.2)  # cloth widens a little as it hangs
        ring = np.maximum(0, 1 - (X0 / nw) ** 2) ** 0.75; side = np.sqrt(np.maximum(0, 1 - U * U)) ** 1.2
        Z = -V * length + Z0 * (1 - 0.7 * V) - ring * (neck[1] if sign < 0 else 12) * (1 - V) ** 3
        lens = (support_d * np.tanh(V / 0.03) + (depth - support_d) * np.sin(np.pi / 2 * min(1.6 * V, 1))) / 2 * side + 0.4 * nw * ring * np.exp(-V / 0.12)
        amp = 8 * Hv / (np.pi * folds) * np.sqrt(max(F / Hv - 1, 0.01))  # twice the wave that uses up the lost width: cloth falls in few deep folds
        phase = folds * (U + 1 + 0.10 * np.sin(5 * U + 1.3 * sign) + 0.22 * U * (1 - V) + 0.05 * np.sin(4 * V + 3 * U))  # folds drift, they are never parallel
        fold = amp * (0.5 - 0.5 * np.cos(np.pi * phase)) ** 1.6 * (0.7 + 0.3 * np.cos(np.pi * (U + 1) + 1 + sign)) * 1.6 * V * V * (3 - 2 * V)
        return np.c_[X0 * Hv / Ht * (1 - gather * pull), sign * (lens + fold * (1 - U ** 6) * (1 - 2.5 * gather * pull)), Z]

    for w0, w1, sign, label in ((-np.pi / 2, np.pi / 2, 1, "back"),) + (((-np.pi / 2, np.pi / 2, -1, "front"),) if g == 0 else ((-np.pi / 2, -g, -1, "front_l"), (g, np.pi / 2, -1, "front_r"))):
        U = np.sin(np.linspace(w0, w1, max(12, int((w1 - w0) * F / step))))  # denser toward the side seams, where the section turns
        parts.append(cloth(lambda v: at(U, v * (edge + 0.01), sign), max(48, int(length / step)), label))
        if hem > 0:
            W = np.sin(np.linspace(w0, w1, 3 * len(U))); b = at(W, edge, sign); d = unit(at(W, 1, sign) - b)
            parts.append(knit(b, d, unit(np.cross(np.gradient(b, axis=0), d)) * sign, hem, "hem_" + label))
    if collar > 0:  # it starts on the neckline of the panels, so it cannot float
        us = np.interp(nw, tx, q) / F
        path = np.vstack([at(np.linspace(np.sin(g), us, 40), 0, -1), at(np.linspace(us, -us, 60), 0, 1), at(np.linspace(-us, -np.sin(g), 40), 0, -1)])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        path = np.stack([np.interp(np.linspace(0, s[-1], 91), s, path[:, k]) for k in range(3)], 1)
        for _ in range(12): path[1:-1] = (path[:-2] + 2 * path[1:-1] + path[2:]) / 4  # round the turns at the shoulders
        out = unit(path * (1, 1, 0) + (0, 0, 1e-6))
        parts.append(knit(path - (0, 0, 4), unit(out * 0.15 + (0, 0, 1)), out, collar, "collar"))
    for m in (-1, 1) if sleeve else ():
        ln, sw = sleeve; head = tip - 0.5 * sw * np.array([0.72, 0, 0.75])  # the head starts thin inside the body and fills as it comes out
        c = bd.Spline(*[tuple(p) for p in (head - (0.2 * sw, 0, -0.12 * sw), head + (0.42 * sw, 0, -0.5 * sw), tip + (0.3 * sw, -0.02 * ln, -0.55 * ln), tip + (0.22 * sw, -0.1 * ln, -ln))])
        fi = np.linspace(0, 2 * np.pi, 25)
        def ring(t, r=1.0):
            T = np.array(tuple(c % t)); e2 = unit(np.cross((0, 1, 0), T)); e1 = np.cross(T, e2)
            a = sw / 2 * (1 - 0.25 * t) * r; b = a * (0.14 + 0.36 * ease(t / 0.22))
            dent = sum(h * np.exp(-((t - k - 0.03 * np.sin(fi + p)) / 0.022) ** 2) * (0.55 + 0.45 * np.cos(fi - p)) for k, h, p in ((0.3, 0.08, 0.4), (0.43, 0.15, 0.2), (0.52, 0.2, 5.7), (0.62, 0.11, 0.9), (0.72, 0.08, 2.6), (0.83, 0.13, 5.4)))
            p = np.array(tuple(c @ t)) + (a * (1 - dent) * np.cos(fi))[:, None] * e2 + (b * (1 - dent) * np.sin(fi))[:, None] * e1
            return p * (m, 1, 1), T * (m, 1, 1)
        end, tag = 1 - hem / ln, "l" if m < 0 else "r"
        parts.append(cloth(lambda v: ring(v * end, 1 - 0.3 * ease((v - 0.78) / 0.24))[0], max(60, int(ln / step)), "sleeve_" + tag))
        if hem > 0:
            b, T = ring(end - 0.004, 0.70)
            parts.append(knit(b, np.tile(T, (25, 1)), unit(b - b[:-1].mean(0)), hem, "cuff_" + tag))
    return parts

def slumped_bag(width, height, depth, slump=0.5, lean=0.15, mouth=0.15, handle=(450.0, 30.0), levels=16):
    """[body, handle, handle] of a soft bag that stands on z = 0. slump 0-1 lowers and widens it, lean tips it
    toward +y, mouth = top depth / base depth, handle = (strap length, strap width) or None. Sizes in mm."""
    if not (150 <= width <= 1200 and 0.4 * width <= height <= 3 * width and 0.15 * width <= depth <= width and 0 <= slump <= 1 and 0 <= lean <= 0.3 and 0.1 <= mouth <= 1):
        raise ValueError("width 150-1200, height 0.4-3 x width, depth 0.15-1 x width, slump 0-1, lean 0-0.3, mouth 0.1-1")
    h = height * (1 - 0.3 * slump)
    def sec(t, th):
        belly = np.sin(np.pi * t ** 0.6); buckle = 1 + 0.04 * slump * np.sin(5 * np.pi * t + 2 * th) * np.sin(np.pi * t)
        a = width / 2 * (1 + 0.08 * slump * belly) * buckle
        b = depth / 2 * (1 + 0.3 * slump * belly) * (1 - (1 - mouth) * t * t * (3 - 2 * t)) * buckle
        c, s = np.cos(th), np.sin(th); x, y = a * np.sign(c) * abs(c) ** 0.5, b * np.sign(s) * abs(s) ** 0.5  # rounded rectangle
        return np.array([x, y * np.cos(lean * t * t) + lean * h * t * t, h * t - y * np.sin(lean * t * t)])  # every section stays plane
    ths = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    body = bd.Solid.make_loft([bd.Wire(bd.Spline(*[tuple(sec(t, th)) for th in ths], periodic=True)) for t in np.linspace(0, 1, levels)])
    if not (body.is_valid and 0.3 < body.volume / (width * depth * h) < 1.3 and body.bounding_box().size.Z < 1.05 * h + depth * lean): raise ValueError("these sizes do not give a sound bag body: use less slump or lean")
    body.label, parts = "body", [body]
    for side in (-1, 1) if handle else ():
        rim = sec(0.96, side * np.pi / 2)
        low = np.array([sec(t, side * th) for t in np.linspace(0.1, 0.9, 33) for th in np.linspace(1.1, 2.05, 9)]) + (0, side * 6.0, 0)
        e = max(((0, *(p - rim)[1:]) / np.hypot(*(p - rim)[1:]) for p in low), key=lambda d: side * d[1])  # the loop hangs from the rim over the point that stands out most
        reach, half = handle[0] / 2 - 0.06 * width, 0.2 * width
        if reach < 0.1 * width or rim[2] + reach * e[2] < 5: raise ValueError("handle length must be 0.35 x width or more, and short enough to stay above the floor")
        nrm = np.cross((1, 0, 0), e); nrm = nrm * np.sign(nrm[1] * side)
        pts = [rim + 3 * nrm - half * np.cos(np.pi * s) * np.array((1, 0, 0)) + reach * np.sin(np.pi * s) * e for s in np.linspace(0, 1, 13)]
        strap = rod(pts, 0, nrm, bd.Rectangle(3.0, handle[1]))
        if any(body.is_inside(tuple(p + k * nrm)) for p in pts for k in (-1.5, 1.5)): raise ValueError("the handle enters the bag: use a smaller mouth or a shorter handle")
        strap.label = f"handle_{'front' if side < 0 else 'back'}"; parts.append(strap)
    return parts

@glb("out.glb", tolerance=1.0)  # mm
def garment_bag_demo():
    wool = textile("wool", (30, 37, 82), (20, 25, 60), (580, 680), rough=0.5)
    knit_cloth = textile("knit", (26, 30, 60), (232, 230, 224), (64, 600), tile_mm=64, rib="y", stripes=[(0.1, 0.17), (0.25, 0.32)])
    leather, dark, cream = mat("leather", "#e9e6df", 0.42, sheen=0.3, side=2), mat("metal", "#2a2a2c", 0.35), mat("cream", "#efece4", 0.7)
    at, kids = bd.Pos(0, -60, 1150), []
    def add(part, label, material):
        part.label, part.material = label, material; kids.append(part)
    jacket = {p.label: p for p in hanging_garment(580, 680, 430, open_front=60, sleeve=(620, 170), gather=0.12)}
    for label, p in jacket.items():
        add(at * p, label, leather if "sleeve" in label else knit_cloth if label[:3] in ("hem", "col", "cuf") else wool)
    snaps = [bd.Plane(jacket["front_l"].position_at(0.96, v), z_dir=(0, -1, 0)) * bd.Pos(0, 0, 1) * bd.extrude(bd.RegularPolygon(7, 10), 4) for v in np.linspace(0.1, 0.94, 6)]
    add(at * bd.Compound(snaps), "snaps", cream)
    xs = np.linspace(-185, 185, 7)
    for i, r in enumerate((at * rod(np.c_[xs, 0 * xs, -0.3 * np.abs(xs) - 18], 14, (0, 1, 0)), at * rod([(0, 0, -18), (0, 0, 45), (16, 0, 72), (40, 0, 70), (48, 0, 48)], 5, (0, 1, 0)),
                           bd.Pos(0, 40, 625) * bd.Cylinder(14, 1250), bd.Pos(0, 40, 10) * bd.Cylinder(170, 20), rod([(26, 40, 1206), (26, -20, 1208), (26, -80, 1214)], 10, (1, 0, 0)))):
        add(r, f"stand_{i}", dark)
    canvas = textile("canvas", (198, 180, 150), (176, 158, 128), (420, 300), tile_mm=24)
    for p in slumped_bag(420, 360, 160):
        add(bd.Pos(560, -260, 0) * bd.Rot(0, 0, 25) * p, p.label, canvas if p.label == "body" else mat("webbing", "#3a3f52", 0.8))
    assert all(k.volume > 0 for k in kids if isinstance(k, bd.Solid)), "rods, bag and handles must have a positive volume"
    return bd.Compound(label="garment_bag", children=kids)

if __name__ == "__main__":
    garment_bag_demo()
