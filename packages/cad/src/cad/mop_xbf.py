"""MoP fork (061-1 D5): a stored XBF's structure, read for a program outside the engine.

One marked file. It reads only. It changes no upstream file. A consumer (the InFill server) calls
``read`` and ``placed`` here and nothing under ``cad.engine``, so an upstream release that moves the
engine's internals changes this file alone. It leaves the fork when upstream ships a public reader.

``read(path)`` gives:

- ``structure``: the document's structure (``tree``, ``prototypes``, ``instances`` with their
  4x4 column-major placement ``matrix``), as ``cad inspect --query structure`` prints it.
- ``prototypes``: per prototype, in structure order, its whole-shape facts measured in its own
  frame (``volume``, ``area``, ``box``, ``centroid``, ``solids``).

``placed(facts, matrix)`` gives one prototype's facts where an occurrence stands.

``siblings_differ(tree)`` (MoP 062-2 R12) refuses a built tree in which two children of one parent
have the same name. The build calls it before it writes the document.

``mark_glb(...)`` (MoP 062-2 R5 R6 R8) writes ``extras.mop`` into a GLB being written: each placement
node gets its in-file ``ref``, its label chain, its kind (``instance`` when its definition has more
than one placement, else ``unique``) and an instance's definition label; each mesh gets its
definition's label. Each sketch node gets ``{"ref": <sketch name>, "kind": "sketch"}`` and its label
chain (MoP 062-2, decisions 2026-11-21). The ``ref`` rule is the contract's: ``cad.mop_ref_path`` is a byte copy of
Modules ``CONTRACT/ref/ref_path.py``. ``glb.write`` calls it once, after it places the nodes.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

__all__ = ["read", "placed", "siblings_differ", "glb_marks", "mark_glb"]


def read(path: str | Path) -> dict[str, Any]:
    """The structure and the per-prototype facts of the XBF at ``path``."""
    from cad.engine import document, mesh

    loaded = document.Loaded(Path(path))
    return {"structure": loaded.structure(),
            "prototypes": [mesh._whole(prototype.shape) for prototype in loaded.prototypes]}


def placed(facts: dict[str, Any], matrix: list[float]) -> dict[str, Any]:
    """``facts`` (a prototype's, from ``read``) with their points moved by ``matrix``."""
    from cad.engine import refs

    return refs.placed_facts(facts, matrix)


def siblings_differ(tree: Any) -> None:
    """Raise ``ValueError`` (``duplicate_sibling``) when two children of one parent in ``tree``
    (``document.collect``) have the same name. A child's name follows ``tree_structure``: its
    component's label, else its prototype's name, else its parent's name and its place."""
    seen: set[tuple[int, str]] = set()

    def walk(prototype: Any, path: list[str]) -> None:
        components = getattr(prototype, "components", None)
        if components is None or (id(prototype), path[-1]) in seen:
            return
        seen.add((id(prototype), path[-1]))
        names: set[str] = set()
        for at, component in enumerate(components, 1):
            held = component.prototype
            name = component.name or held.name or f"{path[-1]}.{at}"
            if name in names:
                raise ValueError(
                    f"duplicate_sibling: two children of {'/'.join(path)!r} are both named {name!r}. "
                    "Under one parent, part names (labels) must differ: give each child its own label.")
            names.add(name)
            walk(held, [*path, name])

    walk(tree.root, [tree.root.name])


def glb_marks(view: Any) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    """The ``extras.mop`` values of an export ``view``: (instance index -> node value, prototype
    index -> mesh value).

    Refs come from the contract's ``structure_parts`` over the view's structure tree: no root
    segment, the root itself "", no sibling number, the reserved ``sketches`` branch left out. Each
    sketch node (a child of that branch) gets the contract's ``sketch_marks`` value instead. Label
    chains are the document's label entries (``document.Loaded``), the root's left out. A view with
    no XCAF document (a mesh file's) has no labels, and a tree the contract refuses has no refs:
    both give no values.
    """
    from cad import mop_ref_path
    from cad.engine import document

    doc = getattr(view.source, "xcaf", None)
    if doc is None:
        return {}, {}
    found = mop_ref_path.structure_parts(view.tree)
    if found["error"] is not None:
        return {}, {}
    loaded = document.Loaded(Path(view.name), doc=doc)
    chains = {occurrence: "/".join(key.split("/")[1:]) for key, occurrence in loaded.occurrences.items()}
    parts = [part for part in found["parts"] if part["instance"] is not None]
    uses = Counter(part["prototype"] for part in parts)
    definitions = {prototype: loaded.prototypes[prototype].entry for prototype in uses}
    nodes: dict[int, dict[str, Any]] = {}
    for part in parts:
        mop: dict[str, Any] = {"ref": part["ref"]}
        chain = chains[loaded.instance_paths[part["instance"]]]
        if chain:
            mop["label_chain"] = chain
        if uses[part["prototype"]] > 1:
            mop["kind"] = "instance"
            mop["definition_chain"] = definitions[part["prototype"]]
        else:
            mop["kind"] = "unique"
        nodes[part["instance"]] = mop
    sketches = mop_ref_path.sketch_marks(view.tree)  # MoP 062-2 (decisions 2026-11-21): sketch nodes
    for mark in sketches["marks"]:
        if mark["instance"] is not None:
            mop = dict(mark["mop"])
            chain = chains[loaded.instance_paths[mark["instance"]]]
            if chain:
                mop["label_chain"] = chain
            nodes[mark["instance"]] = mop
    meshes ={prototype: {"kind": "definition", "label_chain": entry} for prototype, entry in definitions.items()}
    return nodes, meshes


def mark_glb(view: Any, nodes: list[dict], node_of: dict[int, int], meshes: list[dict],
             mesh_at: dict[tuple, int | None]) -> None:
    """Put ``glb_marks(view)`` under ``extras.mop`` of the GLB's ``nodes`` (``node_of``: instance ->
    node) and ``meshes`` (``mesh_at``: (prototype, colour) -> mesh). Other ``extras`` keys stay."""
    marks, definitions = glb_marks(view)
    for instance, at in node_of.items():
        if instance in marks:
            nodes[at].setdefault("extras", {})["mop"] = marks[instance]
    for (prototype, _color), at in mesh_at.items():
        if at is not None and prototype in definitions:
            meshes[at].setdefault("extras", {})["mop"] = dict(definitions[prototype])
