"""MoP fork: a transmissive look's KHR_materials_volume thickness is its own where given, else the part's wall."""
from __future__ import annotations

import json
import struct
import tempfile
import textwrap
import unittest
from pathlib import Path

from cad.engine import build as engine_build

SOURCE = '''
import build123d as bd
from bd_materials import FinishedMaterial, glass
from threejs_materials import PbrProperties
from cad import glb


def look(name, **extra):
    pbr = PbrProperties.create(name, color="#ffffff", roughness=0.05, transmission=1.0, ior=1.5, **extra)
    return FinishedMaterial(glass.soda_lime().material, pbr=pbr)


@glb("glass.glb")
def assembly():
    shell = bd.Sphere(80) - bd.Sphere(76)  # hollow, 4 mm wall, 160 mm box
    shell.label = "shell"
    shell.material = look("shell_glass")
    pane = bd.Box(100, 100, 20)
    pane.label = "pane"
    pane.material = look("pane_glass", thickness=2.5)
    pane.position = (300, 0, 0)
    return bd.Compound(label="assembly", children=[shell, pane])
'''


class GlbVolumeThickness(unittest.TestCase):
    def test_hollow_shell_is_as_thick_as_its_wall_and_a_given_thickness_stays(self):
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "model.py"
            script.write_text(textwrap.dedent(SOURCE), encoding="utf-8")
            report = engine_build.build(script, ["assembly"], cwd=Path(folder))[0]
            self.assertTrue(report["ok"], report.get("error"))
            raw = (Path(folder) / "glass.glb").read_bytes()
        length = struct.unpack_from("<I", raw, 12)[0]
        gltf = json.loads(raw[20:20 + length])
        thickness = {m["name"]: m["extensions"]["KHR_materials_volume"]["thicknessFactor"] for m in gltf["materials"]}
        self.assertAlmostEqual(thickness["shell_glass"], 4.0, delta=0.3)  # the wall, not the 160 mm box
        self.assertEqual(thickness["pane_glass"], 2.5)  # the look's own


if __name__ == "__main__":
    unittest.main()
