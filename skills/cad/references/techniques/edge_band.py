"""Board panel with edge bands: the core and every band are separate bodies. Shown on three sample panels.

When to use: every part cut from faced board (melamine or laminate on particle board, MDF or plywood): cabinet
sides, shelves, doors, drawer fronts, worktops.

What makes it look real
1. The finished size is what you ask for. The core has square edges and is smaller by the band thickness on each
   banded side; the cut list takes its sizes from this square core, never from the rounded shape.
2. Bands go on as in the workshop: two opposite ones first, as long as the core, then the other two over their ends.
   Here left and right go first, and front and back cover their ends, so the front edge shows no joint.
3. Only the two long outer edges of a band are rounded, by a radius up to the band thickness (2 mm band: R2,
   1 mm band: R1). A 0.4 mm band is too thin to profile and stays square. Rounding is for the look only.
4. An edge without band shows the core. Its picture is one tile exactly as high as the board, so plies and the
   coarse middle of particle board sit at the right height on every edge.

Limits: the face decor is paint on the core faces (no own thickness). Band ends are square (no corner rounding).
Keep the panel lying in XY while you build it and stand it up with a location: the core picture needs own z = 0..T.
"""
import base64, io
import numpy as np
import build123d as bd
from PIL import Image
from cad import glb
from cad.build123d import paint
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties

# side -> (axis the band runs along, axis that points out of the panel, which end of that axis)
SIDES = {"left": (bd.Axis.Y, bd.Axis.X, 0), "right": (bd.Axis.Y, bd.Axis.X, -1),
         "front": (bd.Axis.X, bd.Axis.Y, 0), "back": (bd.Axis.X, bd.Axis.Y, -1)}


def noise(h, w, sx, sy, seed):
    """Smooth noise in -1..1 that repeats at the picture edges; sx, sy = size of a blob in pixels."""
    f = np.fft.rfft2(np.random.default_rng(seed).standard_normal((h, w)))
    ky, kx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    n = np.fft.irfft2(f * np.exp(-20 * ((kx * sx) ** 2 + (ky * sy) ** 2)), s=(h, w))
    return n / np.abs(n).max()


def plain(color, roughness=0.5):
    return FinishedMaterial(metals.aluminum().material, pbr=PbrProperties.create(f"plain-{color}", color=color, metalness=0.0, roughness=roughness))


def core_edge(kind, T, px=8, length=160.0):
    """Material for the raw edge of a board T mm thick: 'particle', 'mdf' or 'plywood' (one ply per 1.5 mm)."""
    h, w = round(T * px), round(length * px)
    z = (np.arange(h)[:, None] + 0.5) / h                             # 0 at one face, 1 at the other
    if kind == "particle":                                            # fine dense skins, coarse chips between
        coarse = np.clip((np.minimum(z, 1 - z) - 0.12) * 12, 0, 1)
        v = 0.10 * noise(h, w, 1.5, 1, 1) + coarse * (0.30 * noise(h, w, 5, 1.2, 2) + 0.15 * noise(h, w, 2, 0.8, 3))
        col = np.array([186, 150, 104.0]) * (1 + v - 0.08 * coarse)[..., None]
    elif kind == "mdf":
        col = np.array([150, 116, 84.0]) * (1 + 0.05 * noise(h, w, 1.5, 1.5, 4) + 0.04 * np.cos(z * 6.283))[..., None]
    else:
        n = max(3, round(T / 1.5) // 2 * 2 + 1); k = np.floor(z * n)  # odd count: both outer plies run the same way
        cross = (k % 2 == 1) * 1.0                                    # every second ply shows end grain: darker
        v = 0.10 * noise(h, w, 30, 1.5, 5) + cross * 0.12 * noise(h, w, 1.5, 1.5, 6)
        glue = np.abs((z * n) % 1.0 - 0.5) > 0.44                     # dark glue line between plies
        col = np.array([214, 184, 140.0]) * ((1 - 0.22 * cross) * (1 + v) * (1 - 0.35 * glue))[..., None]
    b = io.BytesIO(); Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)).save(b, format="PNG")
    q = PbrProperties.create(f"core-{kind}-{T:g}", color="#ffffff", metalness=0.0, roughness=0.85)
    q.maps.color = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
    q.normalize_uvs = False; q.texture_repeat = (1000 / length, 1000 / T)   # one tile = the board thickness
    return FinishedMaterial(metals.aluminum().material, pbr=q)


def banded_panel(label, L, W, T=18.0, bands=None, radius=None, core="particle", face="#e9e7e2", band_color=None):
    """Panel of finished size L x W x T mm lying in XY. bands: side -> thickness in mm (0.4, 1, 2; 0 = raw edge).
    radius: rounding of the band's long outer edges; None = the band thickness, 0 = square."""
    b = {**dict.fromkeys(SIDES, 0.0), **(bands or {})}
    if set(b) != set(SIDES): raise ValueError(f"unknown side {sorted(set(b) - set(SIDES))}: use {', '.join(SIDES)}")
    if not all(0 <= t < T / 2 for t in b.values()): raise ValueError("a band must be 0 (raw edge) or thinner than half the board")
    if radius is not None and not 0 <= radius <= max(b.values()): raise ValueError("radius must be 0 (square) to the band thickness")
    cl, cw = L - b["left"] - b["right"], W - b["front"] - b["back"]   # cut size of the core
    core_part = bd.Solid.make_box(cl, cw, T, bd.Plane(origin=(b["left"], b["front"], 0)))
    core_part.label = "core"; core_part.material = core_edge(core, T)
    paint(core_part, core_part.faces().filter_by(bd.Axis.Z), plain(face, 0.45))
    spans = {"left": (0, b["front"], b["left"], cw), "right": (L - b["right"], b["front"], b["right"], cw),
             "front": (0, 0, L, b["front"]), "back": (0, W - b["back"], L, b["back"])}
    parts = [core_part]
    for side, (x, y, dx, dy) in spans.items():
        t = b[side]
        if not t: continue
        s = bd.Solid.make_box(dx, dy, T, bd.Plane(origin=(x, y, 0)))
        along, out, end = SIDES[side]
        r = t if radius is None else min(radius, t)
        if t >= 1.0 and r >= 0.1:   # 0.02 less than the thickness: a radius equal to it leaves the kernel no flat to keep
            s = bd.fillet(s.edges().filter_by(along).group_by(out)[end], min(r, t - 0.02))
        s.label = f"band-{side}"; s.material = plain(band_color or face)
        parts.append(s)
    return bd.Compound(label=label, children=parts)


@glb("out.glb", tolerance=0.02)
def samples(L=500.0, W=320.0, T=18.0):
    a = banded_panel("white-particle-2mm", L, W, T, {"front": 2, "right": 2, "back": 2}, core="particle")
    b = banded_panel("grey-mdf-1mm", L, W, T, {"front": 1, "right": 1}, core="mdf", face="#7d848b")
    c = banded_panel("birch-plywood-0.4mm", L, W, T, {"front": 0.4, "right": 0.4}, core="plywood", face="#d8c19a", band_color="#1d1d1f")
    for p in (a, b, c):                                               # self-check: finished size is the asked size
        if any(abs(got - want) > 1e-6 for got, want in zip(p.bounding_box().size, (L, W, T))): raise ValueError(f"{p.label} has the wrong size")
    return bd.Compound(label="edge-band-samples", children=[bd.Pos(60 * i, 50 * i, T * i) * p for i, p in enumerate((a, b, c))])


if __name__ == "__main__":
    samples()
