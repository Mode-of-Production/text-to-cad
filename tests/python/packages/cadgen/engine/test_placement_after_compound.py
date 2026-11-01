"""A child moved after the compound holding it was made -- by ``connect_to`` or by setting its
``location`` -- is collected where it stands now. build123d makes a compound's OCCT shape once,
from its children as they stood, and does not make it again when a child moves; the document
places each component at its child's own placement, so the moved child is not left where it
stood. A copy of such a compound -- ``moved``, ``copy.copy`` or ``copy.deepcopy`` and then placed
-- holds the same stale shape, and its children stand where the copied children stood: each copy's
moved child is collected where its own child stands. Shapes here are generic boxes."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[5] / "packages" / "cadgen" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cadgen.engine import document  # noqa: E402


def nested(move):
    """``outer`` holding ``inner`` holding boxes ``a`` and ``b``, both compounds made before
    ``move(a, b)`` places ``b``."""
    import build123d as bd

    a = bd.Box(1, 1, 1)
    a.label = "a"
    b = bd.Box(2, 2, 2)
    b.label = "b"
    bd.RigidJoint("mount", a, bd.Location((10, 0, 0)))
    bd.RigidJoint("mount", b, bd.Location())
    inner = bd.Compound(children=[a, b], label="inner")
    outer = bd.Compound(children=[inner], label="outer")
    move(a, b)
    return outer, a, b


def by_connect(a, b):
    a.joints["mount"].connect_to(b.joints["mount"])


def by_location(a, b):
    import build123d as bd

    b.location = bd.Location((0, 20, 0))


def component(tree, name):
    stack = [tree.root]
    while stack:
        node = stack.pop()
        for found in getattr(node, "components", ()):
            if found.name == name:
                return found
            stack.append(found.prototype)
    raise AssertionError(f"no component {name}")


def world_bounds(loaded):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.gp import gp_Trsf
    from OCP.TopLoc import TopLoc_Location

    box = Bnd_Box()
    for instance in loaded.instances:
        m = instance.matrix  # column-major 4x4
        trsf = gp_Trsf()
        trsf.SetValues(m[0], m[4], m[8], m[12], m[1], m[5], m[9], m[13], m[2], m[6], m[10], m[14])
        shape = loaded.prototypes[instance.prototype].shape
        BRepBndLib.Add_s(shape.Moved(TopLoc_Location(trsf)), box, False)
    low, high = box.CornerMin(), box.CornerMax()
    return (low.X(), low.Y(), low.Z()), (high.X(), high.Y(), high.Z())


class PlacementAfterCompoundTest(unittest.TestCase):
    def check(self, move, expected_low, expected_high):
        outer, _a, b = nested(move)
        tree = document.collect(outer, "outer")
        placed = component(tree, "b")
        self.assertEqual(document._location_key(placed.location), document._location_key(b.location.wrapped))
        loaded = document.Loaded(Path("placed.xbf"), document.to_xcaf(tree))
        (instance,) = [i for i in loaded.instances if i.path[-1] == "b"]
        self.assertEqual([round(v, 9) for v in instance.matrix[12:15]],
                         [round(v, 9) for v in (b.location.position.X, b.location.position.Y, b.location.position.Z)])
        low, high = world_bounds(loaded)
        for got, want in zip(low + high, expected_low + expected_high):
            self.assertAlmostEqual(got, want, places=6)

    def test_a_child_moved_by_connect_to_after_its_compound_is_collected_where_it_stands(self):
        self.check(by_connect, (-0.5, -1.0, -1.0), (11.0, 1.0, 1.0))

    def test_a_child_moved_by_location_after_its_compound_is_collected_where_it_stands(self):
        self.check(by_location, (-1.0, -0.5, -1.0), (1.0, 21.0, 1.0))

    def test_copies_of_a_part_share_its_prototype(self):
        """``copy.copy`` of a part shares its TShape: one prototype placed twice. (A copy of a
        compound is other: build123d copies the compound's children with it, each its own
        TShape, so the copy's parts are prototypes of their own.)"""
        import copy

        import build123d as bd

        a = bd.Box(1, 1, 1)
        a.label = "a"
        twice = bd.Compound(children=[copy.copy(a), copy.copy(a).locate(bd.Location((5, 0, 0)))], label="twice")
        tree = document.collect(twice, "twice")
        self.assertEqual(len(tree.parts), 1)


def stale(levels=1):
    """``top`` holding boxes ``a`` and ``b`` (wrapped in ``levels - 1`` more compounds), all made
    before ``b`` is placed at X=10."""
    import build123d as bd

    a = bd.Box(1, 1, 1)
    a.label = "a"
    b = bd.Box(2, 2, 2)
    b.label = "b"
    top = bd.Compound(children=[a, b], label="inner")
    for level in range(1, levels):
        top = bd.Compound(children=[top], label=f"level{level}")
    b.location = bd.Location((10, 0, 0))
    return top


def placed_b(root):
    """Where each ``b`` of ``root`` stands in the saved document, sorted."""
    tree = document.collect(root, "root")
    loaded = document.Loaded(Path("placed.xbf"), document.to_xcaf(tree))
    return sorted(tuple(round(v, 9) for v in i.matrix[12:15]) for i in loaded.instances if i.path[-1] == "b")


class CopiedAfterMoveTest(unittest.TestCase):
    """A compound whose child moved after it was made, copied and placed at Y=50: both the
    compound and its copy hold ``b`` where it stands now (X=10)."""

    def twice(self, copy_of, levels=1):
        import build123d as bd

        top = stale(levels)
        root = bd.Compound(children=[top, copy_of(top, bd.Location((0, 50, 0)))], label="root")
        self.assertEqual(placed_b(root), [(10.0, 0.0, 0.0), (10.0, 50.0, 0.0)])

    def test_a_moved_copy_holds_the_moved_child_where_it_stands(self):
        self.twice(lambda top, at: top.moved(at))

    def test_a_shallow_copy_located_holds_the_moved_child_where_it_stands(self):
        import copy

        self.twice(lambda top, at: copy.copy(top).locate(at))

    def test_a_deep_copy_located_holds_the_moved_child_where_it_stands(self):
        import copy

        self.twice(lambda top, at: copy.deepcopy(top).locate(at))

    def test_a_grandchild_moved_after_three_levels_were_made_stands_where_it_was_moved(self):
        self.assertEqual(placed_b(stale(levels=3)), [(10.0, 0.0, 0.0)])

    def test_a_copy_of_three_levels_holds_the_moved_grandchild_where_it_stands(self):
        self.twice(lambda top, at: top.moved(at), levels=3)


if __name__ == "__main__":
    unittest.main()
