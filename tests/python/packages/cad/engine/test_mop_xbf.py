"""MoP fork (061-1 D5): ``cad.mop_xbf`` reads a built XBF's structure and per-prototype facts.

MoP 062-2 T10: a GLB's placement nodes carry ``extras.mop`` with the in-file ``ref`` (the contract
rule, ``cad.mop_ref_path``), and its meshes carry the definition's value.
"""
from __future__ import annotations

import json
import struct
import tempfile
import textwrap
import unittest
from pathlib import Path

from cad import mop_xbf
from cad.engine import build as engine_build

SOURCE = '''
import build123d as bd
from cad import xbf

@xbf("pair.xbf")
def pair():
    a = bd.Box(10, 20, 30)
    a.label = "a"
    b = bd.Box(10, 20, 30).moved(bd.Location((100, 0, 0)))
    b.label = "b"
    return bd.Compound(children=[a, b], label="pair")
'''


class MopXbfTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = Path(tempfile.mkdtemp(prefix="mop-xbf-"))
        script = cls.folder / "pair.py"
        script.write_text(textwrap.dedent(SOURCE), encoding="utf-8")
        engine_build.build(script)
        cls.path = cls.folder / "pair.xbf"

    def test_read_gives_structure_and_prototype_facts(self) -> None:
        found = mop_xbf.read(self.path)
        structure = found["structure"]
        self.assertIn("tree", structure)
        self.assertEqual(len(found["prototypes"]), len(structure["prototypes"]))
        self.assertAlmostEqual(found["prototypes"][0]["volume"], 6000.0, places=3)
        self.assertTrue(all("matrix" in item for item in structure["instances"]))

    def test_placed_moves_the_box_by_the_matrix(self) -> None:
        found = mop_xbf.read(self.path)
        boxes = sorted(mop_xbf.placed(found["prototypes"][item.get("prototype", 0)], item["matrix"])["box"]["min"][0]
                       for item in found["structure"]["instances"])
        self.assertAlmostEqual(boxes[-1] - boxes[0], 100.0, places=6)


# The contract's case table is not copied here (062-2 decision C, 2026-11-21): Modules
# ``tools/fork_wheels/behaviour/check.py`` runs every contract case against the built wheel.

# One definition placed three times under two parents (``frame/slab_1``, ``frame/slab_2``, ``top``),
# names that differ only by a number, and a grandchild (``frame/door/knob``).
NEST_SOURCE = '''
import build123d as bd
from cad import glb

@glb("nest.glb")
def stack():
    slab = bd.Box(600, 300, 18)
    s1 = slab.moved(bd.Location((0, 0, 100)))
    s1.label = "slab_1"
    s2 = slab.moved(bd.Location((0, 0, 400)))
    s2.label = "slab_2"
    side = bd.Box(18, 300, 800).moved(bd.Location((-300, 0, 400)))
    side.label = "side"
    knob = bd.Cylinder(10, 20).moved(bd.Location((0, -160, 400)))
    knob.label = "knob"
    door = bd.Compound(children=[knob], label="door")
    frame = bd.Compound(children=[s1, s2, side, door], label="frame")
    back = bd.Box(600, 4, 800).moved(bd.Location((0, 150, 400)))
    back.label = "back"
    top = slab.moved(bd.Location((0, 0, 800)))
    top.label = "top"
    return bd.Compound(children=[frame, back, top], label="stack")
'''

# 062-2 decisions 2026-11-21, option (ga): a part and the reserved ``sketches`` branch with two
# sketches, one of them with a name the ref rule quotes.
SKETCH_SOURCE = '''
import build123d as bd
from cad import glb

@glb("plan.glb")
def plan():
    block = bd.Box(1000, 100, 2400)
    block.label = "block"
    path_a = bd.Wire([bd.Line((0, 0), (2400, 0)), bd.Line((2400, 0), (2400, 2400))])
    path_a.label = "path_a"
    path_b = bd.Wire([bd.Line((0, 500), (1200, 500))])
    path_b.label = "plan a/b"
    sketches = bd.Compound(children=[path_a, path_b], label="sketches")
    return bd.Compound(children=[block, sketches], label="plan")
'''


def _glb_json(path: Path) -> dict:
    raw = path.read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    return json.loads(raw[20:20 + size])


class MopRefTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        folder = Path(tempfile.mkdtemp(prefix="mop-ref-"))
        script = folder / "nest.py"
        script.write_text(textwrap.dedent(NEST_SOURCE), encoding="utf-8")
        engine_build.build(script)
        cls.gltf = _glb_json(folder / "nest.glb")

    def test_ref_glb_nodes_carry_distinct_refs(self) -> None:
        from cad import mop_ref_path

        placed = [node for node in self.gltf["nodes"] if "mesh" in node]
        for node in placed:
            with self.subTest(node["name"]):
                self.assertEqual(mop_ref_path.extras_valid(node.get("extras"), "node"), {"ok": True, "error": None})
        mops = {node["extras"]["mop"]["ref"]: node["extras"]["mop"] for node in placed}
        self.assertEqual(len(mops), len(placed))
        self.assertEqual(sorted(mops), sorted(["frame/slab_1", "frame/slab_2", "frame/side", "frame/door/knob",
                                               "back", "top"]))
        slabs = [mops[ref] for ref in ("frame/slab_1", "frame/slab_2", "top")]
        self.assertEqual({mop["kind"] for mop in slabs}, {"instance"})
        self.assertEqual(len({mop["definition_chain"] for mop in slabs}), 1)
        self.assertEqual(mops["frame/side"]["kind"], "unique")
        self.assertNotIn("extras", self.gltf["nodes"][0])

    def test_ref_meshes_are_definitions(self) -> None:
        from cad import mop_ref_path

        meshes = self.gltf["meshes"]
        self.assertEqual(len(meshes), 4)  # one mesh per definition: slab, side, knob, back
        for mesh in meshes:
            with self.subTest(mesh["name"]):
                self.assertEqual(mop_ref_path.extras_valid(mesh.get("extras"), "mesh"), {"ok": True, "error": None})
        slab = self.gltf["nodes"][[node["name"] for node in self.gltf["nodes"]].index("top")]
        self.assertEqual(meshes[slab["mesh"]]["extras"]["mop"]["label_chain"],
                         slab["extras"]["mop"]["definition_chain"])


class MopSketchTest(unittest.TestCase):
    """062-2 decisions 2026-11-21, option (ga): each sketch node carries the contract's
    ``sketch_marks`` value under ``extras.mop``; a viewer keys it ``Sketches/<name>`` by the
    contract's ``selectable_ref``."""

    @classmethod
    def setUpClass(cls) -> None:
        folder = Path(tempfile.mkdtemp(prefix="mop-sketch-"))
        script = folder / "plan.py"
        script.write_text(textwrap.dedent(SKETCH_SOURCE), encoding="utf-8")
        engine_build.build(script)
        cls.gltf = _glb_json(folder / "plan.glb")
        cls.by_name = {node.get("name"): node for node in cls.gltf["nodes"]}

    def test_sketch_nodes_carry_sketch_marks(self) -> None:
        from cad import mop_ref_path

        refs = {}
        for name in ("sketches/path_a", "sketches/plan a/b"):
            with self.subTest(name):
                extras = self.by_name[name].get("extras")
                self.assertEqual(mop_ref_path.extras_valid(extras, "node"), {"ok": True, "error": None})
                self.assertEqual(extras["mop"]["kind"], "sketch")
                refs[name] = mop_ref_path.selectable_ref(mop_ref_path.SKETCH_KIND, extras)
        self.assertEqual(refs, {"sketches/path_a": "Sketches/path_a", "sketches/plan a/b": 'Sketches/"plan a/b"'})

    def test_sketch_node_is_not_a_part_of_the_model_root(self) -> None:
        from cad import mop_ref_path

        block = self.by_name["block"]["extras"]
        self.assertEqual(block["mop"]["ref"], "block")
        self.assertEqual(block["mop"]["kind"], "unique")
        self.assertEqual(mop_ref_path.selectable_ref("plan", self.by_name["sketches/path_a"]["extras"]), "")
        self.assertEqual(mop_ref_path.selectable_ref(mop_ref_path.SKETCH_KIND, block), "")


if __name__ == "__main__":
    unittest.main()
