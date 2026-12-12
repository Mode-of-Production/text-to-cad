"""Leaves on tapered, branching stems: a potted broad-leaf plant.

Use it for any foliage: change the outline numbers for a broad, narrow or strap leaf (`stalk=0` for a strap).
What makes it look real:
- The blade is a loft through cross-sections that already follow the outline. Each section is two
  splines (upper and lower skin) that meet at the margin, so the solid has two smooth faces whose own
  UV is the leaf (across, base to tip): one picture fits, and the underside is painted paler and matte.
- Fold along the midrib, arch to the tip, twist and a wavy margin are in the sections; veins are a normal map.
- Stems and leaves come from rules, not from a table: `shoots` grows a trunk and shoots a golden angle apart,
  `round_stem` sets leaves a golden angle apart, old ones large and drooping, the youngest small and upright.
- Leaves are a few shapes placed many times (placements share geometry). Triangles follow curvature: count
  them before you add leaves (here 750 to 2,100 a blade, 260 a stalk).
Limits: one outline lobe (no palmate or toothed leaves), no translucency, old leaves may pass through each
other, and with five shapes a close look finds copies. Tested: plants 0.4 to 3 m, 2 to 9 shoots, blades 60 to 600 long.
"""
import base64, io, math
import numpy as np
from PIL import Image, ImageFilter
import build123d as bd
from cad import glb
from cad.build123d import paint
from bd_materials import FinishedMaterial, wood
from threejs_materials import PbrProperties

GOLDEN = 137.508  # degrees between successive leaves


def data_uri(a):
    buf = io.BytesIO(); Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def finish(name, color="#ffffff", col=None, nrm=None, **kw):
    pbr = PbrProperties.create(name, color=color, metalness=0.0, **kw)
    if col is not None:
        pbr.maps.color, pbr.maps.normal = data_uri(col), data_uri(nrm)
    pbr.normalize_uvs = True  # the picture spans each face once
    return FinishedMaterial(wood.oak().material, pbr=pbr)


def leaf_maps(base, tip, rib, veins=40, rise=0.12, relief=1.5, mottle=0.3, size=(256, 512), seed=1):
    """Colour and normal pictures of a blade: x across (midrib at the centre), y from base (top row) to tip."""
    w, h = size
    y, x = np.mgrid[0:h, 0:w]
    a, t = np.abs(x / (w - 1) - 0.5) * 2, y / (h - 1)           # a: 0 midrib .. 1 margin; t: 0 base .. 1 tip
    mid = np.exp(-(a / (0.045 * (1.1 - t))) ** 2)                 # midrib, thinner to the tip
    lat = (0.5 + 0.5 * np.cos(2 * np.pi * veins * (t - rise * a))) ** 8 * (1 - mid) * (1 - a ** 4)
    blotch = np.asarray(Image.fromarray(np.random.default_rng(seed).integers(0, 255, (h, w), np.uint8))
                        .filter(ImageFilter.GaussianBlur(14)), float)
    blotch = (blotch - blotch.mean()) / (6 * blotch.std())      # about -0.5 .. 0.5
    rgb = lambda c: np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float)
    col = rgb(base) + (rgb(tip) - rgb(base)) * t[..., None]
    col = col * (1 + mottle * blotch[..., None]) * (1 + 0.25 * (a[..., None] ** 6))   # mottling, paler rim
    k = np.clip(0.85 * mid + 0.05 * lat, 0, 1)[..., None]
    col = col * (1 - k) + rgb(rib) * k
    height = 0.8 * mid + 0.3 * lat + 0.3 * blotch                # veins stand above the cells between them
    dx, dy = np.gradient(height, axis=1) * relief, np.gradient(height, axis=0) * relief
    n = np.dstack([-dx, dy, np.ones_like(dx)])
    return col, (n / np.linalg.norm(n, axis=2, keepdims=True) * 0.5 + 0.5) * 255


def leaf_blade(length, width, base=0.5, tip=1.0, fold=0.15, arch=0.1, wave=0.03, waves=2.0,
               twist=0.0, thickness=0.6, phase=0.0, nu=21, nv=9):
    """Solid blade: stalk end at the origin, length along +X, upper side +Z. mm, twist in degrees.

    Outline: half width = u**base * (1-u)**tip, scaled to `width`. base/tip 0.5 is round, 1 pointed,
    above 1 drawn out; the widest point is at base/(base+tip). fold = rise of the margin per mm from
    the midrib; arch = drop of the tip per mm of length; wave = margin ripple as a part of the width.
    """
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(-1, 1, nv), indexing="ij")
    um = base / (base + tip)
    half = width / 2 * np.maximum(u ** base * (1 - u) ** tip / (um ** base * (1 - um) ** tip), 0.006)
    y = v * half
    z = fold * np.sqrt(y ** 2 + (0.1 * width) ** 2) + wave * width * np.sin(2 * np.pi * waves * u + phase) * v ** 2 * np.sin(np.pi * u)
    c, s = np.cos(np.radians(twist) * u), np.sin(np.radians(twist) * u)
    x, y, z = u * length, y * c - z * s, y * s + z * c - arch * length * u ** 2
    belly = thickness * half / half.max() * (1 - v ** 2)          # two skins that meet in a sharp margin, thin at the ends
    skin = lambda i, d: bd.Spline(*[(x[i, j], y[i, j], z[i, j] - d * belly[i, j]) for j in range(nv)])
    return bd.Solid.make_loft([bd.Wire([skin(i, 0), skin(i, 1)]) for i in range(nu)])


def tapered_stem(points, r0, r1, sections=5, ruled=False):
    """Round stem through `points`, radius r0 at the start to r1 at the end. Returns (solid, path).
    ruled=True joins the sections with straight cones: use it for short pieces, it meshes 20 times lighter."""
    path = bd.Spline(*points)
    ref = (path % 0).cross(path % 1)  # square to the bend: every ring starts on the same side, so the loft has no twist
    ref = ref if ref.length > 1e-3 else (path % 0).cross(bd.Vector(1, 0, 0) if abs((path % 0).X) < 0.9 else bd.Vector(0, 1, 0))
    rings = [bd.Plane(path @ t, x_dir=ref.cross(path % t), z_dir=path % t) * bd.Circle(r0 + (r1 - r0) * t) for t in np.linspace(0, 1, sections)]
    return bd.loft(rings, ruled=ruled), path


def leaf(top, under, stalk_mat, stalk=40.0, hang=8.0, **blade):
    """Blade on its stalk (petiole). The stalk foot is at the origin; the leaf points along +X."""
    r = max(1.2, blade["width"] * 0.018)
    b = bd.Pos(max(stalk - r, 0), 0, stalk * 0.2 + r * 0.3) * bd.Rot(Y=hang) * leaf_blade(**blade)
    big = b.faces().sort_by(bd.SortBy.AREA)[-2:].sort_by(bd.Axis.Z)
    assert b.is_valid and b.volume > 0
    b.material, b.label = top, "blade"
    paint(b, big[:1], under)
    if stalk <= 0:
        return bd.Compound(children=[b], label="leaf")
    stem, _ = tapered_stem([(0, 0, 0), (stalk * 0.5, 0, stalk * 0.16), (stalk, 0, stalk * 0.2)], r * 1.3, r, ruled=True)
    stem.material, stem.label = stalk_mat, "stalk"
    return bd.Compound(children=[b, stem], label="leaf")


def round_stem(path, n, t0=0.2, droop=(-0.25, 0.6), forward=0.3, start=0.0, seed=0):
    """Yield (Location, age 0 old .. 1 young) for n leaves from t0 to the tip of `path`, golden angle apart.
    droop = how much the leaf direction points up (+) or down (-) for the oldest and the youngest leaf."""
    rng, up = np.random.default_rng(seed), bd.Vector(0, 0, 1)
    for i in range(n):
        t, age = t0 + (1 - t0) * (i + 0.5) / n, i / max(n - 1, 1)
        tan, a = path.tangent_at(t), math.radians(start + i * GOLDEN)
        p = tan.cross(up) if tan.cross(up).length > 1e-6 else bd.Vector(1, 0, 0)   # a square frame for any stem direction
        p = p.normalized()
        side = p * math.cos(a) + tan.cross(p) * math.sin(a)
        out = (side + tan * forward + up * (droop[0] + (droop[1] - droop[0]) * age ** 2 + rng.uniform(-0.2, 0.2))).normalized()
        z = up - out * up.dot(out)
        loc = bd.Plane(origin=path.position_at(t), x_dir=out, z_dir=z if z.length > 1e-6 else p).location
        yield loc * bd.Rot(X=rng.uniform(-20, 20)), age


def shoots(count, base, fork, height, spread, trunk_r=12.0, gap=70.0, seed=0):
    """Stem paths by rule. A trunk rises from `base` to `fork`; `count` shoots leave its upper third a golden
    angle apart: the first climbs to `height`, each later one starts lower, leans out further (up to `spread`)
    and ends lower. Returns [(points, r0, r1, leaves)], trunk first, one leaf for every `gap` mm of shoot."""
    rng = np.random.default_rng(seed)
    lean = rng.uniform(-0.05, 0.05, 2) * (fork - base)
    at = lambda f: (lean[0] * f * f, lean[1] * f * f, base + (fork - base) * f)
    out = [([at(f) for f in (0, 0.35, 0.7, 1)], trunk_r, trunk_r * 0.75, 0)]
    for i in range(count):
        k, a = (i + 0.4) / count, math.radians(i * GOLDEN + rng.uniform(-20, 20))
        x0, y0, z0 = at(1 - 0.3 * i / count)
        reach, rise = spread * k ** 0.7, (height - z0) * (1 - 0.6 * k)
        pts = [(x0 + reach * g ** 1.3 * math.cos(a + 0.5 * g), y0 + reach * g ** 1.3 * math.sin(a + 0.5 * g), z0 + rise * g ** 0.8)
               for g in (0, 0.3, 0.65, 1)]
        out.append((pts, trunk_r * (0.6 - 0.25 * k), trunk_r * (0.27 - 0.1 * k), max(2, round(math.hypot(reach, rise) / gap))))
    return out


def pot(r, h, foot=0.8, wall=6.0, ribs=0, fill=0.9):
    """Turned pot on z=0: radius r at the rim and r*foot at the base, `ribs` rings on the wall, filled to h*fill."""
    n = max(2 * ribs, 1)
    side = [(r * (foot + (1 - foot) * i / n) + (wall * 0.4 if i % 2 else 0) * (ribs > 0), h * i / n) for i in range(n + 1)]
    return bd.revolve(bd.Plane.XZ * bd.Polygon((0, 0), *side, (r - wall, h), (r - wall, h * fill), (0, h * fill), align=None), bd.Axis.Z)


@glb("out.glb")
def plant():
    col, nrm = leaf_maps("#1b3320", "#2a4a2a", "#a9b08a")
    ucol, _ = leaf_maps("#688558", "#7a9463", "#b4bf95", mottle=0.08)
    ycol, _ = leaf_maps("#5d6b2c", "#7d6a34", "#b85a44")
    top = finish("leaf", col=col, nrm=nrm, roughness=0.4, clearcoat=0.25, clearcoat_roughness=0.3, specular_intensity=0.5)
    under = finish("leaf-under", col=ucol, nrm=nrm, roughness=0.75)
    young = finish("leaf-young", col=ycol, nrm=nrm, roughness=0.4, clearcoat=0.25, clearcoat_roughness=0.3, specular_intensity=0.5)
    bark, red = finish("bark", "#8f8676", roughness=0.8), finish("sheath", "#a83a40", roughness=0.4, clearcoat=0.6)
    green = finish("stalk", "#6c8050", roughness=0.5)
    old = [leaf(top, under, green, length=L, width=L * w, fold=f, arch=a, twist=tw, phase=L, base=0.55, tip=0.6)
           for L, w, f, a, tw in [(350, 0.52, 0.10, 0.10, 8), (315, 0.56, 0.14, 0.16, -10), (280, 0.6, 0.08, 0.2, 5), (240, 0.55, 0.16, 0.12, -6)]]
    new = leaf(young, under, red, stalk=25, hang=5, length=170, width=80, fold=0.35, arch=0.03, wave=0.01, base=0.55, tip=0.6)
    parts = []
    for k, (pts, r0, r1, n) in enumerate(shoots(count=7, base=420, fork=1100, height=2070, spread=620)):
        stem, path = tapered_stem(pts, r0, r1, sections=10, ruled=True)
        stem.material, stem.label = bark, f"stem_{k}"
        parts.append(stem)
        for i, (loc, age) in enumerate(round_stem(path, n, start=k * 77, seed=k)):
            parts.append(loc * (new if i == n - 1 else old[(i + k) % 4 if age > 0.3 else (i + k) % 2]))
            parts[-1].label = f"leaf_{k}_{i}"
        if n:
            tipc, _ = tapered_stem([path @ 1, path @ 1 + path % 1 * 50], 4.5, 0.5, sections=2, ruled=True)
            tipc.material, tipc.label = red, f"sheath_{k}"
            parts.append(tipc)
    planter, inner = pot(150, 320, foot=0.7, ribs=13, fill=0.95), bd.Pos(0, 0, 300) * pot(112, 135, foot=0.87)
    for p, name, c, kw in [(planter, "planter", "#eeede8", dict(roughness=0.35, clearcoat=0.3)), (inner, "pot", "#18181a", dict(roughness=0.45))]:
        p.material, p.label = finish(name, c, **kw), name
    return bd.Compound(children=parts + [planter, inner], label="plant")


if __name__ == "__main__":
    plant()
