"""Surfaces that give light: a display with a picture on it and a sign with lit letters on a dark housing.

When to use it: screens, backlit signs, indicator panels, light boxes; any face where a picture glows and the
rest of the object stays unlit. The light is in the emissive map, so the object reads correctly in a dark scene.

What makes it look real
1. The base colour of a lit face is near black and the picture goes into the emissive map only. A picture in the
   colour map as well is lit twice and washes out when room light falls on it.
2. The unlit border is part of the same picture (black pixels), so border and picture are one flush sheet of glass:
   low roughness and a clear coat give the reflection of a real panel in front of the light.
3. A sign diffuser spreads light: add a blurred copy of the letters under the sharp ones, and keep its face matt
   (`glass=False`): a clear coat turns the unlit part grey. Screen pixels do not spread.
4. Emissive strength: about 1 for a screen in a dim room, 2.5 to 4 for a sign that must dominate; the housing is 0.

Limits: an emissive face does not light the room or other parts; the scene needs a real light for that. Glow around
the face (bloom) belongs to the viewer. One picture per face: `lit()` sizes nothing, the picture must have the aspect
of the face (`face_size`). Build the part upright and turn it with a location: the picture turns with it. JPEG suits
photo-like screens. Tested: sign faces from 40x40 to 2000x300 mm with 1 to 22 letters, screens from 240x170 to
1600x900 mm, on faces that stand, lean, roll or lie level, turned by any angle.
"""
import base64, io, random
import build123d as bd
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from cad import glb
from cad.build123d import paint
from bd_materials import FinishedMaterial, metals
from threejs_materials import PbrProperties

MONO, SANS = "LiberationMono-Regular.ttf", "LiberationSans-Bold.ttf"


def uri(im, kind="PNG"):
    b = io.BytesIO(); im.save(b, format=kind, quality=92)
    return f"data:image/{kind.lower()};base64," + base64.b64encode(b.getvalue()).decode()


def mat(name, color, **kw):
    return FinishedMaterial(metals.aluminum().material, pbr=PbrProperties.create(name, **{"color": color, "metalness": 0.0, "roughness": 0.5, **kw}))


def face_size(part, face):
    """Width and height in mm of a planar face of `part` as its picture sees it. The exporter stands the picture upright
    in the part's own frame (before its location): up is own +Z, or own +Y on a face that is level there."""
    own = part.location.inverse() * face
    n = own.normal_at(own.center())
    up = bd.Vector(0, 1, 0) if abs(n.Z) > 1 - 1e-9 else bd.Vector(0, 0, 1)
    s = bd.Plane(own.center(), x_dir=up.cross(n), z_dir=n).to_local_coords(own).bounding_box().size
    return s.X, s.Y


def lit(part, face, picture, name, strength=1.0, kind="PNG", glass=True):
    """Make planar `face` of `part` show `picture` by its own light. Black pixels stay unlit.
    glass=True: a display sheet with a mirror-like coat. False: a matt diffuser, which stays black from every side."""
    coat = dict(roughness=0.18, clearcoat=0.6, clearcoat_roughness=0.08) if glass else dict(roughness=0.6)
    m = mat(name, "#050506", emissive="#ffffff", emissive_intensity=strength, **coat)
    m.pbr.maps.emissive = uri(picture, kind); m.pbr.normalize_uvs = True
    return paint(part, face, m)


def sign_picture(w, h, text, color, px_mm=8, margin=0.2):
    """Lit letters on black for a w x h mm sign face; the soft copy is the light spread inside the diffuser.
    The text is sized from the width and the height, so a long word on a narrow face gets smaller, never clipped."""
    im = Image.new("RGB", (round(w * px_mm), round(h * px_mm)), "black")
    pad = margin * min(im.size)
    l, t, r, b = ImageFont.truetype(SANS, 100).getbbox(text)
    size = 100 * min((im.width - 2 * pad) / (r - l), (im.height - 2 * pad) / (b - t))
    ImageDraw.Draw(im).text((im.width / 2, im.height / 2), text, font=ImageFont.truetype(SANS, size), fill=color, anchor="mm")
    soft = im.filter(ImageFilter.GaussianBlur(size * 0.08)).point(lambda v: v * 0.45)
    return Image.fromarray(np.maximum(np.asarray(im), np.asarray(soft)))


def screen_picture(w, h, border, px_mm=4.2, seed=5):
    """A desktop with windows for a w x h mm glass; border = (left, top, right, bottom) unlit margins in mm."""
    rng = random.Random(seed); W, H = round(w * px_mm), round(h * px_mm)
    l, t, r, b = (round(v * px_mm) for v in border)
    sw, sh = W - l - r, H - t - b
    yy, xx = np.mgrid[0:sh, 0:sw] / sh
    wall = np.stack([20 + 40 * yy + 25 * np.sin(3 * xx), 60 + 70 * yy, 150 + 60 * np.cos(2 * xx + yy)], -1)  # wallpaper
    scr = Image.fromarray(wall.clip(0, 255).astype(np.uint8)); d = ImageDraw.Draw(scr)
    font, small, lh = ImageFont.truetype(MONO, sh / 62), ImageFont.truetype(SANS, sh / 70), sh / 48
    words = "def return for in if else import self value index width height points face solid make".split()
    inks = ["#d6deeb", "#c792ea", "#82aaff", "#c3e88d", "#f78c6c", "#7f8c98"]

    def window(x0, y0, x1, y1, title, ground):
        x0, y0, x1, y1 = (round(v) for v in (x0 * sw, y0 * sh, x1 * sw, y1 * sh))
        d.rounded_rectangle([x0, y0, x1, y1], lh * 0.5, fill=ground, outline="#3a4254")
        d.rounded_rectangle([x0, y0, x1, y0 + lh * 1.5], lh * 0.5, fill="#2a3040")
        d.text((x0 + lh, y0 + lh * 0.75), title, font=small, fill="#cfd6e4", anchor="lm")
        return x0 + lh, y0 + lh * 2.2, x1 - lh, y1 - lh

    x0, y0, x1, y1 = window(0.02, 0.04, 0.56, 0.9, "model.py", "#0f1420")  # editor: lines of coloured words
    for i in range(int((y1 - y0) / lh)):
        x = x0 + lh * 2.4 + rng.choice([0, 0, 2, 2, 4]) * lh
        d.text((x0, y0 + i * lh), f"{i + 1:3d}", font=font, fill="#4b5565")
        for _ in range(rng.randint(0, 7)):
            word = rng.choice(words) + rng.choice(["", "(", " =", ":", ")"])
            if x + d.textlength(word, font=font) > x1: break
            d.text((x, y0 + i * lh), word, font=font, fill=rng.choice(inks)); x += d.textlength(word + " ", font=font)
    x0, y0, x1, y1 = window(0.58, 0.04, 0.98, 0.5, "report", "#f3f1ea")  # a light page with a bar chart
    for i in range(9):
        v = rng.uniform(0.2, 1.0); bw = (x1 - x0) / 9
        d.rectangle([x0 + i * bw + bw * 0.15, y1 - v * (y1 - y0), x0 + (i + 1) * bw - bw * 0.15, y1], fill=("#2f6fde", "#f0a030")[i % 2])
    x0, y0, x1, y1 = window(0.58, 0.54, 0.98, 0.9, "terminal", "#06080c")
    for i in range(int((y1 - y0) / lh)):
        d.text((x0, y0 + i * lh), "$ " + " ".join(rng.choice(words) for _ in range(rng.randint(1, 5))), font=font, fill=("#9be28f", "#c8ccd4")[i % 3 > 0])
    d.rectangle([0, sh * 0.95, sw, sh], fill="#141a28")  # task bar
    for i in range(8): d.rounded_rectangle([sw * (0.36 + i * 0.035), sh * 0.957, sw * (0.36 + i * 0.035) + sh * 0.034, sh * 0.991], sh * 0.008, fill=inks[i % 6])
    out = Image.new("RGB", (W, H), "black"); out.paste(scr, (l, t))
    return out


@glb("out.glb")
def display_with_sign(W=610.4, H=427.8, rim=12.0, chin=23.0):
    housing = bd.Pos(0, rim / 2, H / 2) * bd.Box(W, rim, H)
    housing = bd.fillet(housing.edges().filter_by(bd.Axis.Y), 8)
    back = bd.Pos(0, rim + 20, H / 2) * bd.Box(W * 0.78, 40, H * 0.72)
    back = bd.fillet(back.edges().group_by(bd.Axis.Y)[-1], 18)
    boss = bd.Pos(0, rim + 40, H / 2) * bd.Rot(-90, 0, 0) * bd.Cylinder(118, 15, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    for p, n in ((housing, "housing"), (back, "rear-cover"), (boss, "mount-boss")): p.label = n; p.material = mat(n, "#c9cbce", roughness=0.4, metalness=0.2)
    glass = bd.Pos(0, -0.5, chin + (H - chin - 2) / 2) * bd.Box(W - 4, 1, H - chin - 2)
    glass.label = "screen-glass"; glass.material = mat("bezel", "#0a0a0b", roughness=0.3)
    front = glass.faces().sort_by(bd.Axis.Y)[0]
    lit(glass, front, screen_picture(*face_size(glass, front), border=(5, 5, 5, 5)), "screen", 1.05, "JPEG")

    parts = [housing, back, boss, glass]
    # three signs: a long text on a face turned about the vertical, a short one facing front, a word on a tall leaning face
    for k, (text, (w, h), place) in enumerate((("OPEN 24 HOURS", (300, 80), bd.Pos(-250, 60, H + 60) * bd.Rot(0, 0, -30)),
                                               ("ON AIR", (220, 80), bd.Pos(30, 34, H + 60)),
                                               ("EXIT", (80, 150), bd.Pos(260, 50, H + 95) * bd.Rot(-15, 0, 25)))):
        box = place * bd.fillet(bd.Box(w, 50, h).edges(), 6)
        box.label = f"sign-housing-{k}"; box.material = mat("sign-housing", "#101012", roughness=0.55)
        face = box.faces().filter_by(bd.GeomType.PLANE).sort_by(bd.SortBy.AREA)[-2:].sort_by(bd.Axis.Y)[0]
        lit(box, face, sign_picture(*face_size(box, face), text, "#ff2a1a"), f"sign-face-{k}", 3.0, glass=False)
        parts.append(box)
    return bd.Compound(label="display-with-sign", children=parts)


if __name__ == "__main__":
    display_with_sign()
