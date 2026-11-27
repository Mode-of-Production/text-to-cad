#!/usr/bin/env python3
"""Ref path rule -- executable reference (062-2 T06, global rule 10, decisions R1-R7 R10 R12 D13).

The ``ref`` rule is owned by this module plus ``ref_path_cases.json``; the CONTRACT ``REF_PATH.md``
document describes and points here. Standard library only. Every public function is pure over
JSON-shaped data: inputs are never mutated, results are new objects, nothing raises.

Grammar of a ``ref``:
  - Segments joined by "/". The first segment is one of ``KINDS``.
  - A segment is a name. Under the sibling rule ``unique`` (the default, every furniture tree)
    siblings under one parent have unique names (R12); a tree with two siblings of the same name is
    refused with "duplicate_sibling". Under the sibling rule ``indexed`` (the room path: a room glb
    names its parts after Three.js object names, which may repeat) the first sibling of a name keeps
    the plain segment and each later one gets ``INDEX_MARK`` and its number in document order:
    ``casing``, ``casing#2``, ``casing#3``. ``#`` has no other meaning in the grammar; an indexed
    segment that equals a sibling's own segment is still "duplicate_sibling".
  - A name is written as a JSON string (``json.dumps``, ``ensure_ascii=False``) when it is empty,
    contains "/" or '"', or starts or ends with a character of ``SPACE``. Any other name is written
    as itself. Every name has exactly one spelling, so equal refs are equal strings.
  - Display name = the last segment. Kind = the first segment.
  - ``segment(name)`` writes one name as a segment. A caller that builds a ref prefix from a name
    (the room of ``Spaces/<room>``) quotes it with ``segment``.

An in-file ref (``file_refs``, glb ``extras.mop.ref``) is the path below the file root, without the
root segment and without a kind; the root itself is "". A full ref = model root + "/" + in-file ref.

The root child named ``sketches`` (SPACE_INPUT.md C57) is reserved: its branch holds sketches, not
parts. ``file_refs`` leaves it out and ``sketch_refs`` turns its children into ``Sketches/<name>``.
The same name deeper in the tree is an ordinary node. The reservation is a furniture-path rule: under the sibling rule
``indexed`` (room glb trees) ``sketches`` is an ordinary node.

Sketch nodes (decisions 2026-11-21, option (ga)): ``sketch_marks`` gives the glb ``extras.mop`` value
of each sketch node, {"ref": <sketch name>, "kind": "sketch"}. The server gives the sketch model the
ref root ``Sketches``; ``selectable_ref`` turns a node's ``extras`` into the full ref a viewer keys
it by, and keeps a sketch node only under that root.

Consumer functions (062-2 T118, T119): ``structure_parts`` (parts with their instance and
prototype), ``part_tree`` (every node by in-file ref), ``located_root``, ``resolve_ref`` (a query
to one node) and ``detect_glb_collision`` read the same tree under the same rules as ``file_refs``.
They replace the retired ``part_ref.py`` functions of the same names. Each takes the sibling rule as
its last argument (``SIBLING_RULES``, default ``unique``); any other value -> "bad_siblings".

Run the cases:
  python CONTRACT/ref/ref_path.py --cases CONTRACT/ref/ref_path_cases.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from typing import Any

KINDS = ("Furnitures", "Spaces", "Sketches")
# kind -> number of segments in a model root prefix (Spaces/<room>). Sketches have no model root:
# their refs come from ``sketch_refs``.
PREFIX_DEPTH = {"Furnitures": 1, "Spaces": 2}
SKETCH_KIND = "Sketches"
SKETCHES = "sketches"
MAX_DEPTH = 64
# Unicode White_Space (25 code points) plus U+FEFF. A fixed list, not str.strip, so that every port
# quotes the same names.
SPACE = "".join(chr(c) for c in (
    0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B),
    0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF))
SELECTION_KEYS = ("ref", "base_commit_id")
NODE_KEYS = ("ref", "label_chain", "kind", "definition_chain")
MESH_KEYS = ("kind", "label_chain")
SKETCH_NODE_KIND = "sketch"
NODE_KINDS = ("instance", "unique", SKETCH_NODE_KIND)
# The sibling rule of a tree (R12): ``unique`` refuses two siblings of one name, ``indexed`` (room glb trees) numbers
# the later ones ``<name>#<n>`` from 2 in document order; the numbered name is then written as a segment (quoted when
# the name needs quotes, so a ref stays parseable).
SIBLING_RULES = ("unique", "indexed")
INDEX_MARK = "#"


def _needs_quote(name: str) -> bool:
    return name == "" or "/" in name or '"' in name or name[0] in SPACE or name[-1] in SPACE


def segment(name: Any) -> str:
    """One name as it is written as a ``ref`` segment: a JSON string when it needs quotes, else itself.

    Callers that build a prefix from a name (``Spaces/<room>`` for ``model_roots``) quote the name
    with this function. A non-string input -> "" (never a valid segment).
    """
    if not isinstance(name, str):
        return ""
    return json.dumps(name, ensure_ascii=False) if _needs_quote(name) else name


def _duplicate(parent: str, names: list[str]) -> dict[str, str] | None:
    """The first name that two siblings share, as {"parent", "name"}, or None (R12)."""
    seen: set[str] = set()
    for name in names:
        if name in seen:
            return {"parent": parent, "name": name}
        seen.add(name)
    return None


def _segments(parent: str, names: list[str], siblings: str) -> tuple[list[str], dict[str, str] | None]:
    """The segments of sibling ``names`` under the sibling rule, or the duplicate {"parent", "name"} (R12)."""
    if siblings == "unique":
        duplicate = _duplicate(parent, names)
        return ([], duplicate) if duplicate is not None else ([segment(n) for n in names], None)
    count: dict[str, int] = {}
    found: list[str] = []
    for name in names:
        count[name] = count.get(name, 0) + 1
        found.append(segment(name if count[name] == 1 else f"{name}{INDEX_MARK}{count[name]}"))
    seen: set[str] = set()
    for name, seg in zip(names, found):
        if seg in seen:
            return [], {"parent": parent, "name": name}
        seen.add(seg)
    return found, None


def _refused(key: str, duplicate: dict[str, str]) -> dict[str, Any]:
    return {key: [], "error": "duplicate_sibling", "duplicate": duplicate}


def _kids(node: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
    """A node's children, or the error code of a bad ``children`` value or child name."""
    kids = node.get("children")
    if kids is None:
        return [], None
    if not isinstance(kids, list) or not all(isinstance(k, dict) for k in kids):
        return [], "bad_children"
    if not all(isinstance(k.get("name"), str) for k in kids):
        return [], "bad_name"
    return kids, None


def _sketch_branch(kids: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The reserved root child ``sketches``, or None. Siblings are already unique."""
    found = [k for k in kids if k["name"] == SKETCHES]
    return found[0] if found else None


def _parse(text: str) -> tuple[list[str], str | None]:
    """Segment names of a path, or the error code of the first bad segment."""
    segments: list[str] = []
    at, size = 0, len(text)
    while True:
        if at < size and text[at] == '"':
            try:
                name, end = json.JSONDecoder().raw_decode(text, at)
            except ValueError:
                return [], "unclosed_quote"
            if text[at:end] != json.dumps(name, ensure_ascii=False) or not _needs_quote(name):
                return [], "bad_segment"
            if end < size and text[end] != "/":
                return [], "bad_segment"
        else:
            end = text.find("/", at)
            end = size if end < 0 else end
            name = text[at:end]
            if name == "":
                return [], "empty_segment"
            if _needs_quote(name):
                return [], "bad_segment"
        segments.append(name)
        if end >= size:
            return segments, None
        at = end + 1
        if at == size:
            return [], "empty_segment"


def _file_ref_error(file_ref: Any) -> str | None:
    """The error code of an in-file ref ("" is the file root), or None."""
    if not isinstance(file_ref, str):
        return "ref_invalid"
    if file_ref == "":
        return None
    return _parse(file_ref)[1]


def _siblings_error(siblings: Any) -> str | None:
    return None if isinstance(siblings, str) and siblings in SIBLING_RULES else "bad_siblings"


def _tree_error(tree: Any) -> str | None:
    if not isinstance(tree, dict):
        return "not_object"
    if not isinstance(tree.get("name"), str):
        return "bad_name"
    return None


def file_refs(tree: Any, siblings: Any = "unique") -> dict[str, Any]:
    """In-file refs of every part in a structure ``tree`` (``cad.mop_xbf.read(p)['structure']['tree']``).

    A part is a node with a ``prototype`` or without children. The root segment is left out; a
    root that is itself a part has the ref "". The reserved root child ``sketches`` and its branch
    are left out. Order: depth first, children in order. Returns {"refs": [str], "error": None} or
    {"refs": [], "error": code}. Two siblings with the same name -> "duplicate_sibling" with
    {"parent": in-file ref of the parent, "name": name} under the sibling rule ``unique``; under
    ``indexed`` the later siblings of a name get ``#<n>``. Paths deeper than ``MAX_DEPTH`` segments
    -> "too_deep".
    """
    error = _tree_error(tree) or _siblings_error(siblings)
    if error is not None:
        return {"refs": [], "error": error}
    found: list[str] = []
    stack: list[tuple[dict[str, Any], str | None, int]] = [(tree, None, 0)]
    while stack:
        node, path, depth = stack.pop()
        kids, error = _kids(node)
        if error is not None:
            return {"refs": [], "error": error}
        segs, duplicate = _segments(path or "", [k["name"] for k in kids], siblings)
        if duplicate is not None:
            return _refused("refs", duplicate)
        if "prototype" in node or not kids:
            found.append(path or "")
        if path is None and siblings == "unique":  # the sketches branch is a furniture-path rule
            branch = _sketch_branch(kids)
            segs = [g for k, g in zip(kids, segs) if k is not branch]
            kids = [k for k in kids if k is not branch]
        if kids and depth + 1 > MAX_DEPTH:
            return {"refs": [], "error": "too_deep"}
        for kid, name in reversed(list(zip(kids, segs))):
            stack.append((kid, name if path is None else f"{path}/{name}", depth + 1))
    return {"refs": found, "error": None}


def sketch_refs(tree: Any) -> dict[str, Any]:
    """Full refs ``Sketches/<name>`` of the sketches in one structure tree: the project's sketch model.

    A sketch is a child of the reserved root child ``sketches``. The file root and ``sketches``
    segments are not part of the ref. Two sketches with the same name -> "duplicate_sibling". The
    ``sketches`` branch under another model root is a copy and is never read for sketches; the
    caller picks the sketch model. Returns {"refs": [str], "error": None} or {"refs": [], "error": code}.
    """
    sketches, refused = _sketches(tree)
    if refused is not None:
        return {"refs": [], **refused}
    return {"refs": [f"{SKETCH_KIND}/{segment(k['name'])}" for k in sketches], "error": None}


def _sketches(tree: Any) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """The sketch nodes (children of the reserved root child ``sketches``) of a tree, or the refusal
    {"error": code} plus "duplicate" for "duplicate_sibling"."""
    error = _tree_error(tree)
    if error is not None:
        return [], {"error": error}
    kids, error = _kids(tree)
    if error is not None:
        return [], {"error": error}
    duplicate = _duplicate("", [k["name"] for k in kids])
    if duplicate is not None:
        return [], {"error": "duplicate_sibling", "duplicate": duplicate}
    branch = _sketch_branch(kids)
    sketches, error = _kids(branch) if branch is not None else ([], None)
    if error is not None:
        return [], {"error": error}
    duplicate = _duplicate(SKETCHES, [k["name"] for k in sketches])
    if duplicate is not None:
        return [], {"error": "duplicate_sibling", "duplicate": duplicate}
    return sketches, None


def sketch_marks(tree: Any) -> dict[str, Any]:
    """The glb ``extras.mop`` value of every sketch node of one structure tree (decisions 2026-11-21).

    Same sketches, same order and same refusals as ``sketch_refs``. One sketch is one glb node; its
    lines have no identity of their own. Each mark is {"mop": {"ref": the sketch name as one
    segment, "kind": "sketch"}, "instance", "prototype"}; a missing field is None. The writer may
    add ``label_chain`` to ``mop``. ``SKETCH_KIND`` + "/" + ``mop.ref`` equals the ``sketch_refs``
    string. The engine marks every tree, also the copy branch of another model; ``selectable_ref``
    keeps a sketch node only under the root ``Sketches``. Returns {"marks": [...], "error": None}
    or {"marks": [], "error": code} (plus "duplicate" for "duplicate_sibling").
    """
    sketches, refused = _sketches(tree)
    if refused is not None:
        return {"marks": [], **refused}
    marks = [{"mop": {"ref": segment(k["name"]), "kind": SKETCH_NODE_KIND},
              "instance": k.get("instance"), "prototype": k.get("prototype")} for k in sketches]
    return {"marks": marks, "error": None}


def selectable_ref(root: Any, extras: Any) -> str:
    """The full ref a viewer gives one glb node of a model with the ref root ``root``, or "".

    "" means the node is not selectable: its ``extras`` fail ``extras_valid(extras, "node")``
    (R-76), ``root`` is not a non-empty string, or the node kind and the root do not match: a
    ``sketch`` node only under ``SKETCH_KIND`` (elsewhere it is a copy of the sketches branch), a part
    node only under another root. Any other node -> ``full_ref(root, mop.ref)``.
    """
    if not isinstance(root, str) or root == "" or not extras_valid(extras, "node")["ok"]:
        return ""
    mop = extras["mop"]
    if (mop["kind"] == SKETCH_NODE_KIND) != (root == SKETCH_KIND):
        return ""
    return full_ref(root, mop["ref"])


def model_roots(models: Any) -> dict[str, Any]:
    """The ref root of every model, in model order.

    ``models`` = [{"prefix": str, "root": str}]. ``prefix`` is ``Furnitures`` or ``Spaces/<room>``;
    ``root`` is the file root name. Two models with the same prefix and root name ->
    "duplicate_sibling" with {"parent": prefix, "name": root}. Any bad model -> {"roots": [],
    "error": code}. Sketches have no model root (``sketch_refs``).
    """
    if not isinstance(models, list):
        return {"roots": [], "error": "bad_model"}
    pairs: list[tuple[str, str]] = []
    for model in models:
        if (not isinstance(model, dict) or set(model) != {"prefix", "root"}
                or not isinstance(model["prefix"], str) or not isinstance(model["root"], str)):
            return {"roots": [], "error": "bad_model"}
        segments, error = _parse(model["prefix"])
        if error is not None:
            return {"roots": [], "error": error}
        if segments[0] not in KINDS:
            return {"roots": [], "error": "first_segment"}
        if len(segments) != PREFIX_DEPTH.get(segments[0]):
            return {"roots": [], "error": "bad_prefix"}
        pairs.append((model["prefix"], model["root"]))
    for prefix in dict.fromkeys(p for p, _ in pairs):
        duplicate = _duplicate(prefix, [root for p, root in pairs if p == prefix])
        if duplicate is not None:
            return _refused("roots", duplicate)
    return {"roots": [f"{prefix}/{segment(root)}" for prefix, root in pairs], "error": None}


def full_ref(root: Any, file_ref: Any) -> str:
    """Model root + "/" + in-file ref; the root itself when the in-file ref is "".

    A non-string input -> "" (never a valid full ref).
    """
    if not isinstance(root, str) or not isinstance(file_ref, str):
        return ""
    return root if file_ref == "" else f"{root}/{file_ref}"


def split_ref(ref: Any) -> dict[str, Any]:
    """{"kind", "segments": [name], "display"} of a full ref, or {"error": code}."""
    if not isinstance(ref, str):
        return {"error": "not_string"}
    segments, error = _parse(ref)
    if error is not None:
        return {"error": error}
    if segments[0] not in KINDS:
        return {"error": "first_segment"}
    if len(segments) < 2:
        return {"error": "kind_only"}
    return {"kind": segments[0], "segments": segments, "display": segments[-1]}


def selection_element(value: Any) -> dict[str, Any]:
    """Whether ``value`` is a selection element: exactly ``ref`` and ``base_commit_id``."""
    if not isinstance(value, dict):
        return {"ok": False, "error": "not_object"}
    if any(key not in SELECTION_KEYS for key in value):
        return {"ok": False, "error": "extra_field"}
    if "ref" not in value:
        return {"ok": False, "error": "ref_missing"}
    split = split_ref(value["ref"])
    if "error" in split:
        return {"ok": False, "error": split["error"]}
    if "base_commit_id" not in value:
        return {"ok": False, "error": "base_commit_missing"}
    commit = value["base_commit_id"]
    if not isinstance(commit, str) or commit == "":
        return {"ok": False, "error": "base_commit_invalid"}
    return {"ok": True, "error": None}


def extras_valid(extras: Any, place: Any) -> dict[str, Any]:
    """Whether a glb ``extras`` object carries a valid ``mop`` value for a node or a mesh.

    Other ``extras`` keys are left alone. ``label_chain`` is optional and only a reference value.
    """
    if place not in ("node", "mesh"):
        return {"ok": False, "error": "bad_place"}
    if not isinstance(extras, dict):
        return {"ok": False, "error": "not_object"}
    if "mop" not in extras:
        return {"ok": False, "error": "mop_missing"}
    mop = extras["mop"]
    if not isinstance(mop, dict):
        return {"ok": False, "error": "not_object"}
    allowed = NODE_KEYS if place == "node" else MESH_KEYS
    if any(key not in allowed for key in mop):
        return {"ok": False, "error": "extra_field"}
    if "label_chain" in mop and not isinstance(mop["label_chain"], str):
        return {"ok": False, "error": "label_chain_invalid"}
    if place == "mesh":
        if mop.get("kind") != "definition":
            return {"ok": False, "error": "bad_kind"}
        return {"ok": True, "error": None}
    if "ref" not in mop:
        return {"ok": False, "error": "ref_missing"}
    error = _file_ref_error(mop["ref"])
    if error is not None:
        return {"ok": False, "error": error}
    kind = mop.get("kind")
    if kind not in NODE_KINDS:
        return {"ok": False, "error": "bad_kind"}
    chain = mop.get("definition_chain")
    if kind == "instance" and (not isinstance(chain, str) or chain == ""):
        return {"ok": False, "error": "definition_chain_missing"}
    if kind != "instance" and "definition_chain" in mop:
        return {"ok": False, "error": "definition_chain_unexpected"}
    if kind == SKETCH_NODE_KIND and (mop["ref"] == "" or len(_parse(mop["ref"])[0]) != 1):
        return {"ok": False, "error": "bad_sketch_ref"}
    return {"ok": True, "error": None}


def carry_selection(selection: Any, commit_id: Any, refs: Any) -> dict[str, Any]:
    """The selection kept on a new commit (D13).

    An element stays when ``selection_element`` accepts it and its ``ref`` is in ``refs`` (the full
    refs of the new commit) or is a group above one of them (a ref in ``refs`` starts with it +
    "/"). Kept elements get ``base_commit_id`` = ``commit_id``; the others are dropped. Order is
    kept and a ref is kept once. Returns {"selection": [...], "error": None} or
    {"selection": [], "error": code}.
    """
    if not isinstance(selection, list) or not isinstance(refs, list):
        return {"selection": [], "error": "not_list"}
    if not all(isinstance(r, str) for r in refs):
        return {"selection": [], "error": "not_list"}
    if not isinstance(commit_id, str) or commit_id == "":
        return {"selection": [], "error": "bad_commit"}
    present = set(refs)
    kept: list[dict[str, Any]] = []
    done: set[str] = set()
    for element in selection:
        if not selection_element(element)["ok"] or element["ref"] in done:
            continue
        ref = element["ref"]
        if ref in present or any(r.startswith(ref + "/") for r in present):
            kept.append({"ref": ref, "base_commit_id": commit_id})
            done.add(ref)
    return {"selection": kept, "error": None}


def _walk(tree: Any, siblings: Any = "unique") -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Every node of a structure ``tree`` under the ``file_refs`` rules, or the refusal.

    Entries are depth first, children in order: {"ref", "node", "parent", "children", "part"}.
    ``parent`` is None for the root. ``children`` are in-file refs. The reserved root child
    ``sketches`` and its branch are left out. The refusal is {"error": code} plus "duplicate" for
    "duplicate_sibling". ``siblings`` is the sibling rule (``SIBLING_RULES``).
    """
    error = _tree_error(tree) or _siblings_error(siblings)
    if error is not None:
        return [], {"error": error}
    found: list[dict[str, Any]] = []
    stack: list[tuple[dict[str, Any], str | None, str | None, int]] = [(tree, None, None, 0)]
    while stack:
        node, path, parent, depth = stack.pop()
        kids, error = _kids(node)
        if error is not None:
            return [], {"error": error}
        segs, duplicate = _segments(path or "", [k["name"] for k in kids], siblings)
        if duplicate is not None:
            return [], {"error": "duplicate_sibling", "duplicate": duplicate}
        part = "prototype" in node or not kids
        if path is None and siblings == "unique":  # the sketches branch is a furniture-path rule
            branch = _sketch_branch(kids)
            segs = [g for k, g in zip(kids, segs) if k is not branch]
            kids = [k for k in kids if k is not branch]
        if kids and depth + 1 > MAX_DEPTH:
            return [], {"error": "too_deep"}
        ref = path or ""
        refs = [g if path is None else f"{path}/{g}" for g in segs]
        found.append({"ref": ref, "node": node, "parent": parent, "children": refs, "part": part})
        for kid, kid_ref in reversed(list(zip(kids, refs))):
            stack.append((kid, kid_ref, ref, depth + 1))
    return found, None


def structure_parts(tree: Any, siblings: Any = "unique") -> dict[str, Any]:
    """The parts of a structure ``tree`` with their occurrence fields (062-2 T118).

    Same parts, refs and order as ``file_refs``. Each part is {"ref": in-file ref, "instance",
    "prototype"}; a missing field is None. Returns {"parts": [...], "error": None} or
    {"parts": [], "error": code} (plus "duplicate" for "duplicate_sibling").
    """
    entries, refused = _walk(tree, siblings)
    if refused is not None:
        return {"parts": [], **refused}
    parts = [{"ref": e["ref"], "instance": e["node"].get("instance"), "prototype": e["node"].get("prototype")}
             for e in entries if e["part"]]
    return {"parts": parts, "error": None}


def part_tree(tree: Any, siblings: Any = "unique") -> dict[str, Any]:
    """Every node of a structure ``tree`` keyed by its in-file ref; the root is "" (062-2 T118).

    Value: {"kind": "part" | "group", "parent": ref or None, "children": [ref], "instance",
    "prototype"}. A part is what ``file_refs`` lists; every other node is a group. The reserved
    root child ``sketches`` and its branch are left out. Returns {"tree": {...}, "error": None} or
    {"tree": {}, "error": code} (plus "duplicate" for "duplicate_sibling").
    """
    entries, refused = _walk(tree, siblings)
    if refused is not None:
        return {"tree": {}, **refused}
    nodes = {e["ref"]: {"kind": "part" if e["part"] else "group", "parent": e["parent"],
                        "children": e["children"], "instance": e["node"].get("instance"),
                        "prototype": e["node"].get("prototype")} for e in entries}
    return {"tree": nodes, "error": None}


def located_root(tree: Any) -> bool:
    """Whether the root is cad's holder of a located result compound (062-2 T118).

    cad ``collect`` puts a result compound that has a location under one extra node with the same
    name: the root then has exactly one child, and that child has the root's name. The result
    compound carries no location (SPACE_INPUT.md C57). Any other input -> False.
    """
    if not isinstance(tree, dict):
        return False
    kids = tree.get("children")
    return (isinstance(kids, list) and len(kids) == 1 and isinstance(kids[0], dict)
            and isinstance(tree.get("name"), str) and kids[0].get("name") == tree.get("name"))


def resolve_ref(tree: Any, query: Any, siblings: Any = "unique") -> dict[str, Any]:
    """The one node of a structure ``tree`` that ``query`` names (062-2 T118).

    ``query`` uses the in-file ref grammar; "" is the root. An exact in-file ref names its node.
    Otherwise the query names every node whose ref ends with the query's segments. One node ->
    {"ok": True, "ref", "kind": "part" | "group", "instance", "prototype"}. More -> {"ok": False,
    "error": "ambiguous", "matches": [ref]}. None -> {"ok": False, "error": "not_found"}. A bad
    query or a refused tree -> {"ok": False, "error": code} (plus "duplicate").
    """
    error = _file_ref_error(query)
    if error is not None:
        return {"ok": False, "error": error}
    entries, refused = _walk(tree, siblings)
    if refused is not None:
        return {"ok": False, **refused}
    matches = [e for e in entries if e["ref"] == query]
    if not matches:
        want = _parse(query)[0]
        matches = [e for e in entries if e["ref"] != "" and _parse(e["ref"])[0][-len(want):] == want]
    if len(matches) > 1:
        return {"ok": False, "error": "ambiguous", "matches": [e["ref"] for e in matches]}
    if not matches:
        return {"ok": False, "error": "not_found"}
    e = matches[0]
    return {"ok": True, "ref": e["ref"], "kind": "part" if e["part"] else "group",
            "instance": e["node"].get("instance"), "prototype": e["node"].get("prototype")}


def detect_glb_collision(glb_nodes: Any) -> dict[str, Any]:
    """Whether glb node names repeat or leak OCCT entry tags ("=>[") (062-2 T118).

    glb node names are not identity: names repeat across parents and OCCT tags leak. Identity is
    ``extras.mop.ref`` (R5). ``collisions`` maps a non-empty name that two or more nodes share to
    their indices; ``occt_leaks`` lists {"index", "name"}. A missing name is "". Returns {"ok",
    "collisions", "occt_leaks", "error": None}, or ok False with empty lists and an error code.
    """
    def refused(code: str) -> dict[str, Any]:
        return {"ok": False, "collisions": {}, "occt_leaks": [], "error": code}

    if not isinstance(glb_nodes, list):
        return refused("not_list")
    names: list[str] = []
    for node in glb_nodes:
        if not isinstance(node, dict):
            return refused("not_object")
        name = node.get("name", "")
        if not isinstance(name, str):
            return refused("bad_name")
        names.append(name)
    at: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        at.setdefault(name, []).append(index)
    collisions = {name: found for name, found in at.items() if name and len(found) > 1}
    leaks = [{"index": index, "name": name} for index, name in enumerate(names) if "=>[" in name]
    return {"ok": not collisions and not leaks, "collisions": collisions, "occt_leaks": leaks, "error": None}


FUNCS = {
    "structure_parts": structure_parts,
    "part_tree": part_tree,
    "located_root": located_root,
    "resolve_ref": resolve_ref,
    "detect_glb_collision": detect_glb_collision,
    "file_refs": file_refs,
    "sketch_refs": sketch_refs,
    "sketch_marks": sketch_marks,
    "selectable_ref": selectable_ref,
    "model_roots": model_roots,
    "full_ref": full_ref,
    "split_ref": split_ref,
    "selection_element": selection_element,
    "extras_valid": extras_valid,
    "carry_selection": carry_selection,
    "segment": segment,
}


def _resolve(value: Any, fixtures: dict[str, Any]) -> Any:
    if isinstance(value, str) and value.startswith("@"):
        return copy.deepcopy(fixtures[value[1:]])
    if isinstance(value, list):
        return [_resolve(item, fixtures) for item in value]
    if isinstance(value, dict):
        return {k: _resolve(v, fixtures) for k, v in value.items()}
    return value


def run_case(case: dict[str, Any], spec: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    fails: list[tuple[str, Any, Any]] = []
    args = _resolve(case["args"], spec.get("fixtures", {}))
    before = copy.deepcopy(args)
    fn = FUNCS.get(case["fn"])
    if fn is None:
        return [("unknown fn", "a function in FUNCS", case["fn"])]
    try:
        actual = fn(*args)
    except Exception as e:  # a contract function never raises: a raise fails the case
        return [("raised", "no exception", f"{type(e).__name__}: {e}")]
    if args != before:
        fails.append(("input mutated", before, args))
    expected = _resolve(case["expect"], spec.get("fixtures", {}))
    if actual != expected:
        fails.append(("mismatch", expected, actual))
    return fails


def main(argv: list[str] | None = None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Run the ref path case table.")
    parser.add_argument("--cases", default=os.path.join(here, "ref_path_cases.json"))
    args = parser.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    with open(args.cases, encoding="utf-8-sig") as fh:
        spec = json.load(fh)
    cases = spec.get("cases") if isinstance(spec, dict) else None
    if not isinstance(cases, list) or not cases:
        print("FAIL: cases file contains 0 cases (minimum 1 required)", file=sys.stderr)
        return 1
    unsourced = sorted(set(spec.get("fixtures", {})) - set(spec.get("fixture_sources", {})))
    if unsourced:
        print(f"FAIL: fixtures without a fixture_sources entry: {unsourced}", file=sys.stderr)
        return 1
    print("id | PASS/FAIL | expect | actual")
    print("---|---|---|---")
    failed = 0
    for case in cases:
        fails = run_case(case, spec)
        if not fails:
            print(f"{case['id']} | PASS | ok | ok")
        else:
            failed += 1
            for label, exp, act in fails:
                print(f"{case['id']} | FAIL | {label}: {json.dumps(exp, ensure_ascii=False)} | {json.dumps(act, ensure_ascii=False)}")
    print(f"\n{len(cases)} cases, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
