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
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["read", "placed", "siblings_differ"]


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
