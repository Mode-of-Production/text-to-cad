# Proposal: GLB export writes texture maps, UVs and repeat

Status: draft for the user to approve. Nothing is posted to GitHub.
Base: upstream `5b6f37af` (cad 0.11.22). Fork branch: `mop/078-texture-export` (commits `1f067127`, `f708247b`, `00df9810`).

## Problem

A part whose material has texture maps (color, normal, roughness) exports to a GLB with no images, no `TEXCOORD_0`, and no repeat.
Any glTF viewer shows a flat color. The export code says so in its docstring: "a texture map needs UVs the mesh has none of".

## Cause

| Where (upstream `5b6f37af`) | What happens |
|---|---|
| `packages/cad/src/cad/engine/mesh.py:712-716` (`_read_dump`) | The reader sees `has_uv` and skips `16 * nodes` bytes. A `Mesh` never holds UVs. |
| `packages/cad/src/cad/engine/export/glb.py:198-209` (`_material`) | A look is built from `scalar_pbr(given["pbr"])`. The map slots are dropped before `to_gltf()`. |
| `packages/cad/src/cad/engine/export/glb.py` (primitive writer) | No `TEXCOORD_0` attribute is written, so a map has nothing to sample. |

## Patch summary

| Commit | Change |
|---|---|
| `1f067127` | `mesh_shape(uvs=True)` keeps the kernel's UVs as `Mesh.uvs`. New `uv.py` names the UV rules. New `uv_cases.json` is the case table. |
| `f708247b` | A prototype whose materials carry maps is meshed with UVs. A look with maps uses the full `PbrProperties.to_gltf` (images in the binary chunk, textures, samplers, `KHR_texture_transform` for repeat and rotation). `TEXCOORD_0` follows `normalizeUvs`. Parts without maps are written as before. |
| `00df9810` | A plane face takes UVs from its 3D points: up is +Z (or +Y on a horizontal face), right is up x normal, v is -up. A curved face negates V. The image top edge is up on a wall and far on a floor. |

Scope: 9 files. Untextured parts export byte-for-byte as before.

## Case table

Source of truth: `packages/cad/src/cad/engine/uv_cases.json`. Runner: `tests/python/packages/cad/engine/test_texture_export.py`.

| Case | Kind | Expected |
|---|---|---|
| untextured | glb | no `TEXCOORD_0`, 0 images, 0 texture slots |
| color-on-plane | glb | `TEXCOORD_0`, 1 image, `baseColorTexture` |
| color-normal-roughness | glb | `TEXCOORD_0`, 3 images, color, metallicRoughness and normal slots |
| repeat-2-3 | glb | `KHR_texture_transform` scale [2, 3] |
| rotation-90 | glb | `KHR_texture_transform` rotation pi/2 |
| normalize-true | uv | [[0,1],[1,1],[1,0],[0,0]] |
| normalize-false | uv | [[0,0],[1,0],[1,-0.6],[0,-0.6]] |
| wall-top-edge-up | uv | [[0,0],[0.5,0],[0.5,-0.2],[0,-0.2]] |
| floor-top-edge-far | uv | [[0,0],[0.5,0],[0.5,-0.3],[0,-0.3]] |
| cylinder-seam | uv | [[0,0],[0.5,0],[1,0],[1,-0.1]] |

Test evidence: red before the fix, green after, and a mutation (UVs skipped again in `_read_dump`) turns it red again. See the MoP report `_runs/078-room-cad/reports/T012-texture-tests.md`.

## Open points for upstream

- The `uv.py` orientation rule (up = +Z) assumes a Z-up model. A Y-up host may want a parameter.
- Repeat and rotation stay out of the UVs and live in `KHR_texture_transform`, so a viewer without the extension shows one tile.

## Known limit: color factor of a textured look

build123d's material setter writes the preview color (pbr color times the color-map mean) into `part.color`.
A GLB multiplies the map by `baseColorFactor`, so the exporter must not use that value. It separates the preview from a color the model set by value equality (`_own_color` in `export/mesh.py`) and writes the look's own color (white when the look has no tint).
Limit: a model that re-sets `part.color` to exactly the preview value after the material is replaced reads as the preview and gets the look's own color.
Fix lives on branch `mop/078-texture-on-ranges` (the rebased line). A cause fix would mark the setter's color as derived in build123d.
