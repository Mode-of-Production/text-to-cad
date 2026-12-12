"""A GLB carries its materials' texture maps: UVs, images and the maps' transform (cad/engine/uv_cases.json)."""
from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path

import build123d as bd
import numpy as np
from bd_materials import FinishedMaterial, metals
from PIL import Image
from threejs_materials import PbrProperties

import cad.engine.uv as uv
from cad.engine import document, export

TABLE = json.loads((Path(uv.__file__).with_name("uv_cases.json")).read_text())
SLOTS = ("baseColorTexture", "metallicRoughnessTexture", "normalTexture", "occlusionTexture", "emissiveTexture")


def _png(name: str) -> str:
    data = io.BytesIO()
    # one image per map: equal ones are written once
    Image.new("RGB", (2, 2), (len(name) * 20, 0, 0)).save(data, format="PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()


def _material(maps: list[str], repeat=None, rotation=None, normalize=True) -> FinishedMaterial:
    pbr = PbrProperties.create("Tex", color="#808080", metalness=0.0, roughness=0.5)
    for name in maps:
        setattr(pbr.maps, name, _png(name))
    pbr.texture_repeat = None if repeat is None else tuple(repeat)
    pbr.texture_rotation = rotation
    pbr.normalize_uvs = normalize
    return FinishedMaterial(metals.aluminum().material, pbr=pbr)


def _gltf(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    size = int.from_bytes(data[12:16], "little")
    return json.loads(data[20:20 + size]), data[28 + size:]


class TextureExportTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="texture-export-")
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def export(self, shape, told=None) -> tuple[dict, bytes]:
        tree = document.collect(shape, "test")
        document.save(document.to_xcaf(tree), self.folder / "test.xbf", compare=False, tree=tree)
        export.translate(export.Source.read(self.folder / "test.xbf"), "glb", self.folder / "test.glb",
                         told=told.append if told is not None else None)
        return _gltf(self.folder / "test.glb")

    def box(self, **look) -> bd.Shape:
        shape = bd.Box(20, 10, 4)
        shape.material = _material(**look)
        shape.label = "board"
        return shape

    def test_the_glb_rows_of_the_case_table(self):
        for case in (c for c in TABLE["cases"] if c["kind"] == "glb"):
            with self.subTest(case["id"]):
                told: list[str] = []
                gltf, _ = self.export(self.box(maps=case["maps"], repeat=case.get("repeat"),
                                               rotation=case.get("rotation")), told)
                want = case["expect"]
                primitives = [p for m in gltf["meshes"] for p in m["primitives"]]
                if "texcoord" in want:
                    self.assertEqual(all("TEXCOORD_0" in p["attributes"] for p in primitives), want["texcoord"])
                    self.assertEqual(any("TEXCOORD_0" in p["attributes"] for p in primitives), want["texcoord"])
                if "images" in want:
                    self.assertEqual(len(gltf.get("images", [])), want["images"])
                entry = gltf["materials"][0]
                found = sorted(slot for slot in SLOTS if slot in entry or slot in entry["pbrMetallicRoughness"])
                if "slots" in want:
                    self.assertEqual(found, want["slots"])
                for key, value in want.get("transform", {}).items():
                    extension = entry["pbrMetallicRoughness"]["baseColorTexture"]["extensions"]["KHR_texture_transform"]
                    self.assertEqual(extension[key], value)
                self.assertEqual([t for t in told if "map" in t], [], "no texture map is left out of a GLB")

    def test_the_uv_rows_of_the_case_table(self):
        self.assertEqual(TABLE["repeatBy"], "KHR_texture_transform")
        for case in (c for c in TABLE["cases"] if c["kind"] == "uv"):
            with self.subTest(case["id"]):
                found = (uv.planar(case["points"], case["normal"]) if case["face"] == "plane"
                         else uv.metric(case["face"], np.array(case["uv"])))
                if case["normalize"]:
                    count = len(found)
                    found = uv.normalized(found, np.arange(count), np.array([[1, 0, count]]))
                found = uv.effective(found, case["repeat"])
                np.testing.assert_allclose(found, case["expect"], atol=1e-9)

    def test_images_are_in_the_file_and_each_vertex_has_its_uv(self):
        gltf, blob = self.export(self.box(maps=["color"]))
        (image,) = gltf["images"]
        view = gltf["bufferViews"][image["bufferView"]]
        self.assertEqual(blob[view["byteOffset"]:view["byteOffset"] + 8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(image["mimeType"], "image/png")
        (primitive,) = gltf["meshes"][0]["primitives"]
        counts = [gltf["accessors"][primitive["attributes"][name]]["count"] for name in ("POSITION", "TEXCOORD_0")]
        self.assertEqual(counts[0], counts[1])
        self.assertEqual(gltf["accessors"][primitive["attributes"]["TEXCOORD_0"]]["type"], "VEC2")

    def test_an_image_two_materials_hold_is_in_the_file_once(self):
        one, two = self.box(maps=["color"], repeat=(1, 1)), self.box(maps=["color", "normal"], repeat=(3, 3))
        two.label = "second"
        gltf, _ = self.export(bd.Compound(label="pair", children=[one, bd.Pos(50, 0, 0) * two]))
        self.assertEqual((len(gltf["materials"]), len(gltf["images"])), (2, 2))
        slots = [gltf["images"][gltf["textures"][m["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]] for m in gltf["materials"]]
        self.assertEqual(slots[0], slots[1])

    def test_a_cylinder_s_uvs_turn_once_around(self):
        for normalize in (True, False):
            shape = bd.Cylinder(5, 12)
            shape.material = _material(["color"], normalize=normalize)
            gltf, blob = self.export(shape)
            (primitive,) = gltf["meshes"][0]["primitives"]
            accessor = gltf["accessors"][primitive["attributes"]["TEXCOORD_0"]]
            view = gltf["bufferViews"][accessor["bufferView"]]
            found = np.frombuffer(blob, "<f4", accessor["count"] * 2, view["byteOffset"]).reshape(-1, 2)
            if normalize:
                self.assertGreaterEqual(found.min(), -1e-6)
                self.assertLessEqual(found.max(), 1 + 1e-6)
            self.assertAlmostEqual(float(found[:, 0].max()), 1.0, places=5, msg="its seam closes at 1")

    def test_a_box_s_top_face_has_the_image_s_top_edge_at_its_far_side(self):
        shape = bd.Box(20, 10, 4)
        shape.material = _material(["color"], normalize=False)
        gltf, blob = self.export(shape)

        def read(name, width):
            accessor = gltf["accessors"][gltf["meshes"][0]["primitives"][0]["attributes"][name]]
            view = gltf["bufferViews"][accessor["bufferView"]]
            return np.frombuffer(blob, "<f4", accessor["count"] * width, view["byteOffset"]).reshape(-1, width)

        positions, uvs = read("POSITION", 3), read("TEXCOORD_0", 2)
        top = positions[:, 2] > 1.9
        top &= np.abs(read("NORMAL", 3)[:, 2] - 1) < 1e-3
        far, near = uvs[top & (positions[:, 1] > 4.9)], uvs[top & (positions[:, 1] < -4.9)]
        self.assertLess(far[:, 1].max(), near[:, 1].min(), "V runs down the image: the far edge is its top")

    def test_a_part_with_no_texture_is_written_as_before(self):
        shape = bd.Box(20, 10, 4)
        shape.material = metals.copper()
        gltf, _ = self.export(shape)
        self.assertFalse({"images", "textures", "samplers"} & set(gltf))
        self.assertNotIn("TEXCOORD_0", gltf["meshes"][0]["primitives"][0]["attributes"])
        self.assertNotIn("baseColorTexture", gltf["materials"][0]["pbrMetallicRoughness"])

    def _factor(self, tint, maps, after=None):
        pbr = PbrProperties.create("Tint", **({"color": tint} if tint else {}), metalness=0.0, roughness=0.5)
        for name in maps:
            setattr(pbr.maps, name, _png(name))
        shape = bd.Box(20, 10, 4)
        shape.material = FinishedMaterial(metals.aluminum().material, pbr=pbr)
        if after is not None:
            shape.color = after
        gltf, _ = self.export(shape)
        return gltf["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]

    def test_a_textured_part_s_color_factor_is_the_look_s_color_not_its_preview_mean(self):
        want = self._factor("#c04020", [])
        self.assertAlmostEqual(want[0], 0.527, places=3, msg="untextured: the look's color, as before")
        for found, expected in zip(self._factor("#c04020", ["color"]), want):
            self.assertAlmostEqual(found, expected, places=3)

    def test_a_color_map_with_no_color_tint_has_a_white_factor(self):
        for found in self._factor(None, ["color"])[:3]:
            self.assertAlmostEqual(found, 1.0, places=4, msg="no tint is the identity, not the preview's 0.8 gray")

    def test_a_color_set_after_the_material_still_wins_on_a_textured_part(self):
        found = self._factor("#c04020", ["color"], after="#ffffff")
        for channel in found[:3]:
            self.assertAlmostEqual(channel, 1.0, places=4)

    def test_a_cut_out_look_stays_a_cut_out(self):
        pbr = PbrProperties.create("Cut", color="#ffffff", alpha_test=0.4)
        pbr.maps.color = _png("color")
        shape = bd.Box(20, 10, 4)
        shape.material = FinishedMaterial(metals.aluminum().material, pbr=pbr)
        entry = self.export(shape)[0]["materials"][0]
        self.assertEqual((entry["alphaMode"], entry["alphaCutoff"]), ("MASK", 0.4))

    def test_a_map_gltf_has_no_place_for_is_left_out(self):
        gltf, _ = self.export(self.box(maps=["displacement"]))
        self.assertFalse(gltf.get("images"))


if __name__ == "__main__":
    unittest.main()
