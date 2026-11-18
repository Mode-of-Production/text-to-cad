"""MoP fork (061 UV47, UV95): ``cad run`` installs a script's declared packages into ``CAD_RUN_PKGS_DIR``.

When ``CAD_RUN_PKGS_DIR`` is set, ``settle`` installs the declared packages that are not distributions of the
base environment into that folder with one ``uv pip install --target`` (uv reads this process's environment:
its index, its date cutoff). The base distributions are excluded from the install, also as dependencies, so
one run imports one version of each. A declared base distribution is not installed; a version of it that
excludes the base's is refused in one line. The folder goes first on ``PYTHONPATH`` only when a package that
is not a base distribution is declared, so a run without one starts as a run without the variable. The
per-program spec is cleared, so ``cad run`` makes no virtual environment. A failed install raises
``base.Refused`` with one line that names the package and says what to do next.
"""

from __future__ import annotations

import base64
import dataclasses
import http.client
import importlib
import importlib.metadata
import os
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from cad_server._internal import base, extras

__all__ = ["ENV", "settle"]

ENV = "CAD_RUN_PKGS_DIR"
LICENCES = "MIT, BSD, Apache-2.0, ISC, PSF, MPL-2.0, Zlib, Unlicense, 0BSD, LGPL"
INDEX_SETTINGS = ("UV_DEFAULT_INDEX", "UV_INDEX_URL")
CUTOFF = re.compile(r"exclude-newer|was published at", re.I)
FETCHED = re.compile(r"Failed to fetch:\s*`?(?P<url>[^\s`]+)")


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def _base_paths(env: base.Environment, pkgs_dir: str) -> list[str]:
    if env.own:
        found = [item for item in sys.path if item]
    elif env.path:
        found = [item for item in env.path if item]
    else:
        prefix = Path(env.prefix)
        candidates = [prefix / "Lib" / "site-packages", *prefix.glob("lib/python*/site-packages")]
        found = [str(path) for path in candidates if path.is_dir()]
    inside = os.path.normcase(pkgs_dir)
    return [item for item in found
            if os.path.normcase(os.path.abspath(item)) != inside
            and not os.path.normcase(os.path.abspath(item)).startswith(inside + os.sep)]


def _base_versions(env: base.Environment, pkgs_dir: str) -> dict[str, str]:
    importlib.invalidate_caches()
    found: dict[str, str] = {}
    for dist in importlib.metadata.distributions(path=_base_paths(env, pkgs_dir)):
        name = dist.metadata["Name"]
        if name:
            found.setdefault(_norm(name), dist.version)
    return found


def _specifier(requirement: str) -> str:
    found = extras._NAMED.fullmatch(requirement.strip())
    return found["rest"].split(";", 1)[0].strip() if found else ""


def _admits(specifier: str, version: str) -> bool:
    try:
        from packaging.specifiers import InvalidSpecifier, SpecifierSet
    except ImportError:
        return bool(extras.admits(specifier, version))
    try:
        return SpecifierSet(specifier).contains(version, prereleases=True)
    except InvalidSpecifier:
        return False


def _guard(requirement: str, name: str, version: str) -> None:
    """A declared base distribution: refused in one line when its version excludes the base's."""
    specifier = _specifier(requirement)
    if not specifier or (not specifier.startswith("@") and _admits(specifier.replace(" ", ""), version)):
        return
    raise base.Refused(f"{requirement.strip()}: the platform has {name} {version}; drop the version or use {version}")


def _index() -> str:
    for setting in INDEX_SETTINGS:
        value = os.environ.get(setting, "").strip()
        if value:
            return value
    return ""


def _shown(index: str) -> str:
    """The index URL without its user info (a name or token in it never reaches a message)."""
    parts = urllib.parse.urlsplit(index)
    return urllib.parse.urlunsplit(parts._replace(netloc=parts.netloc.rpartition("@")[2]))


def _page(index: str, name: str) -> tuple[int | None, bytes]:
    """The status and body of the index's page of ``name``: None when the index does not answer, 0 when its
    answer does not read. User info in the index URL is sent as basic authentication, the way uv sends it."""
    parts = urllib.parse.urlsplit(index)
    headers = {"Accept": "text/plain, */*"}
    if parts.username is not None:
        pair = f"{urllib.parse.unquote(parts.username)}:{urllib.parse.unquote(parts.password or '')}"
        headers["Authorization"] = "Basic " + base64.b64encode(pair.encode()).decode()
    request = urllib.request.Request(f"{_shown(index).rstrip('/')}/{name}/", headers=headers)
    try:
        try:
            with urllib.request.urlopen(request, timeout=10) as answer:
                return answer.status, b""
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.read(4096)
    except urllib.error.URLError:
        return None, b""
    except (http.client.HTTPException, OSError, ValueError):
        return 0, b""


def _reason(body: bytes) -> str:
    for line in body.decode("utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:200]
    return "no reason given"


def _label(requirement: str) -> str:
    return extras._name(requirement) or os.path.basename(requirement.rstrip("/\\")) or requirement


def _why(said: str, wanted: list[str]) -> str:
    """One line for a failed install: the package, the cause, what to do next. uv's own text only picks the
    cause (a date cutoff, the URL of a refused page); it is never part of the line."""
    text = " ".join(said.split())
    if CUTOFF.search(text):
        date = os.environ.get("UV_EXCLUDE_NEWER", "").strip() or "set by UV_EXCLUDE_NEWER"
        for requirement in wanted:
            name = extras._name(requirement)
            if name and re.search(rf"(?<![a-z0-9-]){re.escape(name)}(?![a-z0-9-])", _norm(text)):
                if _specifier(requirement):
                    return f"{requirement} is newer than the platform's package date {date}; drop the version"
                return (f"{requirement}: every version is newer than the platform's package date {date}; "
                        "use another package")
    index = _index()
    if index.startswith(("http://", "https://")):
        fetched = FETCHED.search(text)
        names = [_norm(fetched["url"].rstrip("/").rsplit("/", 1)[-1])] if fetched else []
        names += [name for name in map(extras._name, wanted) if name]
        for name in dict.fromkeys(names):
            if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", name):
                continue
            status, body = _page(index, name)
            if status in (403, 451):
                return (f"{name}: refused by the package cache: {_reason(body)}. Only packages with a permissive "
                        f"licence ({LICENCES}) can be installed; use another package")
            if status == 404:
                return f"{name}: no package of this name on the package index; check the name or use another package"
            if status is None:
                return f"the package index {_shown(index)} does not answer; extra packages cannot be installed now"
    return f"could not install {', '.join(map(_label, wanted))}; check the names and versions"


def _install(env: base.Environment, pkgs_dir: str, wanted: list[str], base_names: list[str]) -> None:
    os.makedirs(pkgs_dir, exist_ok=True)
    handle, excludes = tempfile.mkstemp(prefix="mop-excludes-", suffix=".txt")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write("".join(f"{name}\n" for name in sorted(base_names)))
        step = [base.find_uv(), "pip", "install", "--target", pkgs_dir, "--no-build", "--python", env.python,
                "--cache-dir", os.path.join(pkgs_dir, ".uv-cache"), "--excludes", excludes, "-q", *wanted]
        done = base._uv(step, Path(pkgs_dir))
    finally:
        try:
            os.unlink(excludes)
        except OSError:
            pass
    if done.returncode != 0:
        raise base.Refused(_why(done.stderr or "", wanted))


def settle(
    installation: base.Installation,
    prepared: Any,
    spec: extras.Spec,
    *,
    told: Callable[[str], None] | None = None,
) -> tuple[Any, extras.Spec]:
    raw = os.environ.get(ENV, "").strip()
    if not raw:
        return prepared, spec
    pkgs_dir = os.path.abspath(raw)
    env = base.ensure(installation, told=told, engine=True)
    assert env is not None

    wanted: list[str] = []
    if spec.requirements:
        base_versions = _base_versions(env, pkgs_dir)
        for requirement in spec.requirements:
            name = extras._name(requirement)
            if name is not None and name in base_versions:
                _guard(requirement, name, base_versions[name])
                continue
            local = extras.local_package(requirement) if name is None else None
            wanted.append(os.path.abspath(local) if local is not None and extras._path_like(requirement)
                          else requirement)
        if wanted:
            _install(env, pkgs_dir, wanted, list(base_versions))

    if wanted:
        current = [item for item in os.environ.get("PYTHONPATH", "").split(os.pathsep) if item and item != pkgs_dir]
        os.environ["PYTHONPATH"] = os.pathsep.join([pkgs_dir, *current])
    base_spec = extras.Spec()
    return dataclasses.replace(prepared, spec=base_spec, given=[], script=None, declared=[], line=None), base_spec
