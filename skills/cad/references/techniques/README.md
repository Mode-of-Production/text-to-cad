# Techniques for parts that must look real

Each file is one working model that shows a class of shape or surface. Find the row for your part, read that one file, copy the functions you
need into your project and pass your own sizes. Do not read all of them: a file is 100-190 lines. Do not import them from here.

Each docstring gives when to use it, what makes it look real, the sizes that were tested and what it cannot do. A function raises `ValueError`
outside its tested sizes. The object at the end of a file is only a demonstration: take dimensions, colours and patterns from your own source.

## Which file

| The part | File | Main functions |
| --- | --- | --- |
| **Wood and panels** | | |
| Solid wood: legs, rails, tops, staves; end grain that matches the face | [wood_grain.py](wood_grain.py) | `stock`, `board` |
| A thick slab with a natural edge; grain that runs over a corner and down the side | [waterfall_grain.py](waterfall_grain.py) | `board`, `fold`, `waterfall` |
| Fronts or panels cut from one veneer sheet: the figure continues over doors and drawers | [veneer_match.py](veneer_match.py) | `veneer`, `front` |
| Panels with glued edge bands; the core shows where there is no band | [edge_band.py](edge_band.py) | `banded_panel` |
| Doors and drawer fronts with even gaps; edge radius for each finish; mitres | [gaps_edges.py](gaps_edges.py) | `reveal_cells`, `slab`, `banded`, `carcass_board` |
| Moulded plywood, bent seats and backs, trays: a thin sheet curved in two directions, layers on its edge | [curved_shell.py](curved_shell.py) | `curved_shell`, `plywood` |
| Windows and glazed doors: mouldings, bars, bevelled glass | [sash_window.py](sash_window.py) | `opening`, `moulding`, `sash`, `window` |
| **Soft things** | | |
| Buttoned upholstery: seat pads, stools, headboards | [tufted_cushion.py](tufted_cushion.py) | `leather`, `tufted_cushion` |
| Pillows and loose cushions with piping | [pillow.py](pillow.py) | `fabric`, `pillow` |
| Cloth that hangs over an edge: tablecloths, throws, bed covers, towels | [draped_cloth.py](draped_cloth.py) | `woven`, `draped_cloth` |
| Clothes on a hanger or stand, soft bags with straps | [garment_bag.py](garment_bag.py) | `textile`, `hanging_garment`, `slumped_bag` |
| Shrink wrap and clear plastic film around goods | [clear_film.py](clear_film.py) | `film_material`, `shrink_film` |
| Paper, card and foil with creases; rugs and mats on the floor | [crumpled_sheet.py](crumpled_sheet.py) | `sheet`, `rug` |
| Woven, striped, checked and printed cloth; patterned rugs; pictures in frames | [drawn_patterns.py](drawn_patterns.py) | `weave`, `upholster`, `rug_picture` |
| **Open, thin and tubular** | | |
| Mesh, cane, net and perforated sheet | [see_through_weave.py](see_through_weave.py) | `see_through`, `framed_membrane`, `perforate` |
| Tubes that taper or bend, handles, hoses, neon letters | [variable_tube.py](variable_tube.py) | `var_tube`, `round_tube`, `sign` |
| **Light and graphics** | | |
| Screens, backlit signs, indicator panels | [lit_screen.py](lit_screen.py) | `face_size`, `lit` |
| Light through cloth or paper: lamp shades, light panels | [softbox.py](softbox.py) | `lit_fabric`, `drum_lamp`, `softbox` |
| Text on a part: printed legends, stickers, raised letters | [lettering.py](lettering.py) | `printed`, `sticker`, `raised` |
| **Organic** | | |
| Leaves and plants | [leaf.py](leaf.py) | `leaf_blade`, `tapered_stem`, `round_stem` |
| Figures, toys, jugs, grips: limbs that blend into a body | [organic_body.py](organic_body.py) | `limb`, `blend` |
| Feathers, scales, shingles: rows of small overlapping cards on a curved body | [feather_cards.py](feather_cards.py) | `feather_material`, `card`, `Skin` (`rows`) |

## Facts that hold for all of them

**Surfaces**
- For a thin shell fit the surface once, cut it to the outline, then push the trimmed face with `Solid.extrude`. `bd.thicken` of a fitted face
  can give a null shape or a negative volume while `is_valid` is True. Cloth under 2 mm is one face with a two-sided material (`side=2`).
- Keep loft sections even and dense. Give section planes a fixed reference direction (`bd.Plane(origin, x_dir=..., z_dir=...)`). Dense sections
  beside sparse ones make a dent or a surface that crosses itself.
- For a soft surface loft spline wires through even stations and give every wire the same `parameters`. A fit on a point grid waves by
  millimetres. Some station counts swing near the ends: measure between the stations and try another count.
- `bd.sweep(..., transition=bd.Transition.RIGHT)` gives true mitres. Start a closed path in the middle of a side.
- Let solids overlap before a fuse. Two that only touch do not join well.
- After you change a station table or a size, check the solid with `cad.build123d.is_sound`, its volume and its bounding box.

**Pictures**
- `normalize_uvs = True` with `texture_repeat = face size / tile size` follows a curved or lofted face. `normalize_uvs = False` is metres, and is
  right for flat faces only.
- A picture lies in the part's own frame, before its location: up is own +Z, or own +Y on a level face. Its aspect must equal the face's.
  On a loft the first picture row is at the last section.
- Keep one picture under 6 million pixels and a whole GLB under about 15 MB. Photographic colour is JPEG. A normal map is written as PNG, about
  2 MB for each million pixels, so keep it small and let it repeat.
- Relief below about 1 mm belongs in the normal map, larger folds in the geometry.

**Looks**
- A cut-out picture (RGBA) needs `alpha_test` for hard edges or `opacity=0.999` for soft ones.
- glTF has no displacement: the export leaves that map out.
- A lit part needs a black base colour and an `emissive_intensity` that fits its job: a screen 1, a lamp shade 3 to 4, a studio light or a
  neon core 5 to 8. A viewer that tone maps the frame turns strong colours pale, so a coloured light needs two parts: a pale bright core, and
  the full colour at 0.3 to 1 in the glass and in the light on the wall.

**Triangles**
- `tolerance` and `angle` (1 to 28.5 degrees) of `@glb` only make a mesh finer than the default, a quarter per cent of each part's size.
  Lofted free-form faces need about `tolerance=0.3`, creased sheets `0.1`.
- To save triangles, join small solids of one material into one part, and use flat and ruled faces. A ruled loft through octagons replaces a
  swept thin tube with a sixth of the triangles.
