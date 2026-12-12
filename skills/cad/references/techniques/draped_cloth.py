"""Draped cloth: a rectangular sheet laid over a block, bed or table top, hanging on any of its four sides,
with cone folds at the corners, thick hem tapes and a weave that follows the folds.

Use it for tablecloths, bed covers, throws, blankets, towels, runners. The overhang is a parameter per side:
positive hangs down, negative stops short of that edge (a runner or a throw that hangs on two sides only).
What makes it look real:
1. The cloth is a flat rectangle mapped onto the support by distance from the top's outline: flat on top,
   rolled over the edge, then straight down. Lengths along the drop are kept, so a corner hangs lower than a side.
2. At a corner the flat cloth is wider than the path round the corner. The surplus goes into folds whose depth
   is computed from that surplus: zero at the top edge, deepest at the free edge. They push outward only.
3. One B-spline face through the whole grid with a two-sided material: no seam. `bd.thicken` of a folded
   point-grid face fails or turns inside out at many sizes, so the cloth has no thickness of its own.
   The hems are solid tapes (ruled lofts) that stand out from the cloth and give the edge its body.
4. The weave is mapped in the cloth's own flat coordinates, so yarns bend with every fold.
Tested: block 660 x 530 x 430, bed 1500 x 2000 x 550, table 1400 x 800 x 740 (edge 5 and 30), side table
400 x 300 x 450, round table d 800 (corner_r = half the width), a runner with two negative overhangs.
Limits: one rectangular cloth over one convex rounded-rectangle top. Folds do not touch or overlap themselves.
The cloth must end above the floor (ValueError otherwise): it does not pool or pile up.
The hem tapes are valid solids but fail the strict boolean check (is_sound): do not cut or fuse them.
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


def woven(name, warp, weft, size_mm, tile_mm=40, yarns=16, n=512):
    """Plain weave, seamless, two-sided. size_mm = flat size of the face it covers: UVs span the face once."""
    y, x = np.mgrid[0:n, 0:n] * (2 * np.pi * yarns / n)
    over = (np.floor(x / np.pi) + np.floor(y / np.pi)) % 2  # 1 where the warp yarn is on top
    h = np.where(over > 0, np.abs(np.sin(x)) * (0.6 + 0.4 * np.abs(np.sin(y / 2))), np.abs(np.sin(y)) * (0.6 + 0.4 * np.abs(np.sin(x / 2))))
    col = np.where(over[..., None] > 0, np.array(warp), np.array(weft)) * (0.72 + 0.28 * h[..., None])
    stripe = (np.mgrid[0:n, 0:n][1] * yarns // n) % (yarns // 2) == 0  # a lighter warp yarn, twice per tile
    col = np.where((stripe & (over > 0))[..., None], col * 0.7 + 45, col)
    dx, dy = np.roll(h, -1, 1) - np.roll(h, 1, 1), np.roll(h, -1, 0) - np.roll(h, 1, 0)
    nrm = np.dstack([-dx * 3, dy * 3, np.ones_like(h)]); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    q = PbrProperties.create(name, color="#ffffff", metalness=0.0, roughness=0.95, side=2)
    q.maps.color, q.maps.normal = uri(col), uri(nrm * 127.5 + 127.5)
    q.normalize_uvs = True; q.texture_repeat = (size_mm[0] / tile_mm, size_mm[1] / tile_mm)
    return FinishedMaterial(metals.aluminum().material, pbr=q)


def draped_cloth(top_w, top_d, top_z, hang, corner_r=0.0, edge_r=30.0, thick=3.0, corner_folds=1, fullness=0.5,
                 side_fold=55.0, side_pitch=150.0, fold_grow=250.0, hem=25.0, floor=0.0, step=None, seed=1):
    """Returns ([cloth face, 4 hem solids], flat size). Top is top_w x top_d at height top_z, centred on the origin.
    hang = (-x, +x, -y, +y) overhang in mm. corner_r = plan radius of the top, edge_r = roll of its edge.
    thick = how far the hem tapes stand out; the cloth lies thick / 2 above the support."""
    flat = (top_w + hang[0] + hang[1] - 2 * edge_r, top_d + hang[2] + hang[3] - 2 * edge_r)
    step = step or max(8.0, max(flat) / 110)
    if not (0 < edge_r <= min(top_w, top_d) / 2 and 0 <= corner_r <= min(top_w, top_d) / 2 and top_z > floor):
        raise ValueError("edge_r and corner_r must fit in half the smaller side of the top, and the top must be above the floor")
    if min(flat) < 6 * step or hem < 0 or thick <= 0:
        raise ValueError(f"cloth of {flat[0]:.0f} x {flat[1]:.0f} mm is too small for a grid step of {step:.0f} mm")
    er = edge_r + thick / 2  # the cloth clears the support
    rc = max(corner_r - edge_r, 0.0)
    a, b = top_w / 2 - edge_r, top_d / 2 - edge_r  # the flat part of the top
    xs = np.linspace(-a - hang[0], a + hang[1], int(flat[0] / step) + 1)
    ys = np.linspace(-b - hang[2], b + hang[3], int(flat[1] / step) + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")  # the flat cloth; the overhang is measured from the flat part
    qx, qy = np.abs(X) - (a - rc), np.abs(Y) - (b - rc)
    px, py = np.maximum(qx, 0), np.maximum(qy, 0)
    sd = np.hypot(px, py) - rc + np.minimum(np.maximum(qx, qy), 0)  # distance outside the flat top
    corner = (px > 0) & (py > 0)
    r = np.where(corner, np.hypot(px, py), 1.0)
    nx = np.where(corner, px / r, (qx > qy) * 1.0) * np.sign(X)
    ny = np.where(corner, py / r, (qx <= qy) * 1.0) * np.sign(Y)
    s = np.maximum(sd, 0)
    th = np.minimum(s / er, np.pi / 2)
    g = np.maximum(s - er * np.pi / 2, 0)  # length that hangs free
    reach, drop = er * np.sin(th), er * (1 - np.cos(th)) + g
    # corner folds: depth from the surplus between the flat arc (rc + s) and the arc the cloth hangs on
    lobes = max(corner_folds, round((rc + er) * np.pi / 2 / side_pitch))  # a round top needs more than one
    ang = np.where(corner, np.arctan2(py, px), 0.0)
    amp = np.zeros_like(s)
    for _ in range(3):
        amp = fullness * 1.414 * np.sqrt(np.maximum((rc + s) ** 2 - (rc + reach + amp) ** 2, 0)) / (4 * lobes)
    cone = amp * (1 - np.cos(4 * lobes * ang))  # zero value and slope where the corner meets a side
    # side folds: grow with the drop, fade out toward the corners where the cone folds take over
    rnd = np.random.default_rng(seed)
    along = np.where(qx > qy, Y, X)
    half = np.where(qx > qy, b - rc, a - rc)
    fade = np.clip((half - np.abs(along)) / side_pitch, 0, 1) ** 2 * (~corner)
    ph = 2 * np.pi * along / side_pitch + np.where(qx > qy, np.sign(X), 2 * np.sign(Y)) * rnd.random() * 6 + 0.5 * np.sin(g / 90)
    side = side_fold * (0.5 + 0.5 * np.cos(ph)) ** 1.5 * (0.6 + 0.4 * np.sin(0.37 * ph)) * fade * np.clip(g / fold_grow, 0, 1) ** 1.2
    lie = 0.02 * side_fold * (2 + np.sin(X / 37 + Y / 53) + np.sin(X / 61 - Y / 29 + 2))  # slack everywhere
    Z = top_z + thick / 2 - drop + lie
    if Z.min() < floor + thick:
        raise ValueError(f"the cloth reaches the floor by {floor + thick - Z.min():.0f} mm (a corner hangs lower than a side): shorten the overhang")
    h = np.where(s > 0, reach + cone + side - s, 0)
    P = np.dstack([X + nx * h, Y + ny * h, Z])
    cloth = bd.Face.make_surface_from_array_of_points([[tuple(p) for p in row] for row in P], tol=0.5)
    if not (cloth.is_valid and 0.5 < cloth.area / (flat[0] * flat[1]) < 2.0):
        raise ValueError("these sizes do not give a sound cloth: use a larger edge_r or step, or less fullness")
    cloth.label = "cloth"
    # hem tapes: a ruled loft of 4-point sections from the edge row to row k, standing `thick` out from the cloth
    N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)); N /= np.linalg.norm(N, axis=2, keepdims=True)
    k, parts = max(1, round(hem / step)), [cloth]
    for i, (Q, M) in enumerate(((P, N), (P[::-1], N[::-1]), (P.swapaxes(0, 1), N.swapaxes(0, 1)), (P.swapaxes(0, 1)[::-1], N.swapaxes(0, 1)[::-1]))):
        turn = np.dot(np.cross(Q[k, 0] - Q[0, 0], M[0, 0]), Q[0, 1] - Q[0, 0]) < 0  # keep the loft the right way out
        ring = lambda j: [Q[0, j] - 0.2 * M[0, j], Q[0, j] + thick * M[0, j], Q[k, j] + thick * M[0, j], Q[k, j] - 0.2 * M[0, j]][::-1 if turn else 1]
        tape = bd.Solid.make_loft([bd.Wire(bd.Polyline(*[tuple(p) for p in ring(j)], close=True).edges()) for j in range(Q.shape[1])], ruled=True)
        tape.label = f"hem_{i}"; parts.append(tape)
    return parts, flat


@glb("out.glb", tolerance=1.0)  # mm
def draped_cloth_demo():
    block = bd.Pos(0, 0, 215) * bd.fillet(bd.Box(660, 530, 430).edges(), 40)
    block.label = "support"
    q = PbrProperties.create("support", color="#17171a", metalness=0.0, roughness=0.6)
    block.material = FinishedMaterial(metals.aluminum().material, pbr=q)
    # a strip over two edges only: hang=(-60, -60, 330, 180)
    parts, size = draped_cloth(660, 530, 430, hang=(250, 250, 330, 200), corner_r=40, edge_r=40, thick=3.0)
    assert all(p.is_valid and p.volume > 0 for p in parts[1:]), "hem tapes must be solids with a positive volume"
    parts[0].material = woven("wool", (38, 48, 96), (24, 30, 66), size)
    tape = PbrProperties.create("binding", color="#1b2247", metalness=0.0, roughness=0.55)
    for h in parts[1:]:
        h.material = FinishedMaterial(metals.aluminum().material, pbr=tape)
    return bd.Compound(label="draped_cloth", children=[block] + parts)


if __name__ == "__main__":
    draped_cloth_demo()
