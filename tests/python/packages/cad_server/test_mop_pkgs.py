"""MoP fork (061 UV47, UV95): ``CAD_RUN_PKGS_DIR`` makes ``cad run`` install a script's declared packages there.

The package index is a loopback server of this test (PEP 691 JSON pages, wheels made here): no other host."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import importlib.metadata
import io
import json
import os
import shutil
import sys
import tempfile
import textwrap
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import cad_server
from cad_server.cli import run as cli_run
from tests.python.support import engine_daemon
from tests.python.support.paths import add_sources

SRC = add_sources()

# A distribution of the base environment the tests run in (the kernel's own dependency).
BASE_DIST = "numpy"
# Index pages that refuse, as the package cache refuses a licence: name -> (status, body).
REFUSED = {
    "deniedpkg": (451, b"license check failed: denied: GPL-3.0-only\n"),
    "badbytes-pkg": (451, b"\xff\xfe odd \x80 reason\n"),
    "empty-pkg": (451, b""),
    "multi-pkg": (403, b"\n  first reason  \nsecond line\nthird\n"),
}
# Index pages whose answer does not read: no status line, a refusal whose body breaks off.
UNREADABLE = {
    "garbage-pkg": b"garbage\r\n\r\n",
    "broken-pkg": b"HTTP/1.1 451 Unavailable\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\nbroken",
}
# Uv's settings of the caller's environment that would point it at another index.
UV_INDEX_VARIABLES = ("UV_OFFLINE", "UV_INDEX", "UV_INDEX_URL", "UV_EXTRA_INDEX_URL", "UV_FIND_LINKS",
                      "UV_NO_INDEX", "UV_EXCLUDE_NEWER", "PIP_INDEX_URL")


def _wheel(folder: Path, name: str, version: str, requires: tuple[str, ...] = (), extras: tuple[str, ...] = ()) -> Path:
    dist = f"{name}-{version}.dist-info"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    metadata += "".join(f"Provides-Extra: {item}\n" for item in extras)
    metadata += "".join(f"Requires-Dist: {item}\n" for item in requires)
    files = {
        f"{name}/__init__.py": f'MARKER = "{name}-ok"\n'.encode(),
        f"{dist}/METADATA": metadata.encode(),
        f"{dist}/WHEEL": b"Wheel-Version: 1.0\nGenerator: mop-test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    record = ""
    for path, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        record += f"{path},sha256={digest},{len(data)}\n"
    files[f"{dist}/RECORD"] = (record + f"{dist}/RECORD,,\n").encode()
    target = folder / f"{name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(target, "w") as archive:
        for path, data in files.items():
            archive.writestr(path, data)
    return target


def _index(wheels: dict[str, Path]) -> ThreadingHTTPServer:
    """A PEP 691 index at ``/simple/``: a page per wheel's name, the wheel at ``/files/``, the ``REFUSED``
    pages with their status and body, else 404."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def _answer(self) -> tuple[int, str, bytes]:
            parts = [part for part in self.path.split("?", 1)[0].split("/") if part]
            if len(parts) == 2 and parts[0] == "simple":
                name = parts[1]
                if name in REFUSED:
                    status, body = REFUSED[name]
                    return status, "text/plain; charset=utf-8", body
                if name in wheels:
                    data = wheels[name].read_bytes()
                    page = {"meta": {"api-version": "1.0"}, "name": name, "files": [{
                        "filename": wheels[name].name,
                        "url": f"http://127.0.0.1:{self.server.server_address[1]}/files/{wheels[name].name}",
                        "hashes": {"sha256": hashlib.sha256(data).hexdigest()},
                    }]}
                    return 200, "application/vnd.pypi.simple.v1+json", json.dumps(page).encode()
            if len(parts) == 2 and parts[0] == "files":
                for wheel in wheels.values():
                    if wheel.name == parts[1]:
                        return 200, "application/octet-stream", wheel.read_bytes()
            return 404, "text/plain", b"not found\n"

        def _send(self, body: bool) -> None:
            self.server.seen.append(self.headers.get("Authorization"))
            raw = UNREADABLE.get(self.path.strip("/").rsplit("/", 1)[-1])
            if raw is not None:
                self.wfile.write(raw)
                self.close_connection = True
                return
            status, kind, data = self._answer()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if body:
                self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            self._send(True)

        def do_HEAD(self) -> None:  # noqa: N802
            self._send(False)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.seen = []
    return server


class _ForbiddenMopPkgs:
    def __getattr__(self, name: str):
        raise AssertionError(f"mop_pkgs.{name} must not be accessed when CAD_RUN_PKGS_DIR is unset")


class MopPkgsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = Path(os.path.realpath(tempfile.mkdtemp(prefix="mop-pkgs-")))
        cls.addClassCleanup(shutil.rmtree, cls.folder, True)
        engine = Path(tempfile.mkdtemp(prefix="eng-", dir="/tmp" if os.name != "nt" else None)).resolve()
        cls.addClassCleanup(shutil.rmtree, engine, True)
        cls.base_env = engine_daemon.watched(
            {
                **os.environ,
                "PYTHONPATH": SRC,
                "CAD_ENGINE_DIR": str(engine),
                "CAD_STATE_DIR": str(cls.folder / "state"),
                "CAD_ENGINE_MESH": "inline",
                "UV_OFFLINE": "1",
            },
            cls.addClassCleanup,
        )
        cls.base_env.pop("CAD_RUN_PKGS_DIR", None)
        cls.addClassCleanup(engine_daemon.run, [sys.executable, "-m", "cad_server.engine", "stop"], env=cls.base_env)
        wheels_dir = cls.folder / "wheels"
        wheels_dir.mkdir()
        cls.wheels = {
            "tinypkg": _wheel(wheels_dir, "tinypkg", "1.0"),
            "needsbase": _wheel(wheels_dir, "needsbase", "1.0", (BASE_DIST,)),
            BASE_DIST: _wheel(wheels_dir, BASE_DIST, "99.0"),
            "extrapkg": _wheel(wheels_dir, "extrapkg", "1.0", ('tinypkg2; extra == "x"',), ("x",)),
            "tinypkg2": _wheel(wheels_dir, "tinypkg2", "1.0"),
        }
        cls.index = _index(cls.wheels)
        threading.Thread(target=cls.index.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.index.server_close)
        cls.addClassCleanup(cls.index.shutdown)
        cls.index_url = f"http://127.0.0.1:{cls.index.server_address[1]}/simple/"

    def _case_dirs(self, label: str) -> tuple[Path, Path]:
        work = self.folder / f"work-{label}"
        cache = self.folder / f"cache-{label}"
        work.mkdir(parents=True, exist_ok=True)
        cache.mkdir(parents=True, exist_ok=True)
        return work, cache

    def run_cli(self, *args: str, cwd: Path, cache: Path, pkgs_dir: Path | None = None, index: bool = False):
        env = {**self.base_env, "CAD_CACHE_DIR": str(cache)}
        if pkgs_dir is not None:
            env["CAD_RUN_PKGS_DIR"] = str(pkgs_dir)
        else:
            env.pop("CAD_RUN_PKGS_DIR", None)
        if index:
            for name in UV_INDEX_VARIABLES:
                env.pop(name, None)
            env["UV_DEFAULT_INDEX"] = self.index_url
        return engine_daemon.run([sys.executable, "-m", "cad_server.cli", "run", *args], cwd=cwd, env=env)

    def _script(self, work: Path, name: str, dependency: str, body: str = 'print("unreachable")') -> str:
        dependencies = ", ".join(json.dumps(item) for item in dependency.split("|"))
        (work / name).write_text(f'# /// script\n# dependencies = [{dependencies}]\n# ///\n{body}\n', encoding="utf-8")
        return name

    def _one_line(self, done) -> str:
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertNotIn("Traceback", done.stderr)
        lines = [line for line in done.stderr.splitlines() if line.strip()]
        self.assertEqual(len(lines), 1, done.stderr)
        return lines[0]

    def test_a_pkgs_dir_runs_script_and_creates_no_env_folder(self) -> None:
        work, cache = self._case_dirs("a")
        pkgs = work / "pkgs"
        envs_dir = cache / "base"
        before = set(envs_dir.iterdir()) if envs_dir.exists() else set()
        script = self._script(work, "use_tiny.py", "tinypkg", "import tinypkg\nprint(tinypkg.MARKER)")
        for _ in range(2):  # the second run of a lease finds the package in the folder; uv leaves it as it is
            done = self.run_cli(script, cwd=work, cache=cache, pkgs_dir=pkgs, index=True)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertIn("tinypkg-ok", done.stdout)
        after = set(envs_dir.iterdir()) if envs_dir.exists() else set()
        self.assertEqual(after, before)

    def test_b_absent_package_exits_one_with_single_line(self) -> None:
        work, cache = self._case_dirs("b")
        pkgs = work / "pkgs"
        pkgs.mkdir()
        done = self.run_cli(self._script(work, "need_missing.py", "Missing_Pkg>=1.0"), cwd=work, cache=cache,
                            pkgs_dir=pkgs, index=True)
        line = self._one_line(done)
        self.assertIn("missing-pkg", line)
        self.assertIn("no package of this name on the package index", line)

    def test_c_unset_variable_does_not_call_mop_pkgs(self) -> None:
        work, cache = self._case_dirs("c")
        plain = work / "plain.py"
        plain.write_text(
            textwrap.dedent(
                """\
                def _unused():
                    import build123d  # scanned as default integration


                print("plain-ok")
                """
            ),
            encoding="utf-8",
        )
        forbidden = _ForbiddenMopPkgs()
        env = {**self.base_env, "CAD_CACHE_DIR": str(cache)}
        env.pop("CAD_RUN_PKGS_DIR", None)
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.dict(sys.modules, {"cad_server.mop_pkgs": forbidden}),
            mock.patch.object(cad_server, "mop_pkgs", forbidden, create=True),
            contextlib.chdir(work),
        ):
            rc = cli_run.main(["plain.py"])
        self.assertEqual(rc, 0)

    def test_d_odd_refusal_bodies_give_one_line_and_no_traceback(self) -> None:
        work, cache = self._case_dirs("d")
        pkgs = work / "pkgs"
        pkgs.mkdir()
        cases = {"badbytes-pkg": "odd", "empty-pkg": "no reason given", "multi-pkg": "first reason"}
        for name, expected in cases.items():
            with self.subTest(name=name):
                done = self.run_cli(self._script(work, f"need_{name}.py", name), cwd=work, cache=cache,
                                    pkgs_dir=pkgs, index=True)
                line = self._one_line(done)
                self.assertIn(name, line)
                self.assertIn(expected, line)
                self.assertNotIn("second line", line)

    def test_e_declared_package_installs_from_index(self) -> None:
        work, cache = self._case_dirs("e")
        pkgs = work / "pkgs"
        pkgs.mkdir()
        envs_dir = cache / "base"
        before = set(envs_dir.iterdir()) if envs_dir.exists() else set()
        done = self.run_cli(self._script(work, "use_tiny.py", "tinypkg", "import tinypkg\nprint(tinypkg.MARKER)"),
                            cwd=work, cache=cache, pkgs_dir=pkgs, index=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("tinypkg-ok", done.stdout)
        self.assertTrue(list(pkgs.glob("tinypkg-*.dist-info")), sorted(os.listdir(pkgs)))
        after = set(envs_dir.iterdir()) if envs_dir.exists() else set()
        self.assertEqual(after, before)

    def test_f_refusal_line_carries_the_cache_reason(self) -> None:
        work, cache = self._case_dirs("f")
        pkgs = work / "pkgs"
        pkgs.mkdir()
        done = self.run_cli(self._script(work, "need_denied.py", "deniedpkg"), cwd=work, cache=cache,
                            pkgs_dir=pkgs, index=True)
        line = self._one_line(done)
        self.assertIn("deniedpkg", line)
        self.assertIn("refused by the package cache", line)
        self.assertIn("license check failed: denied: GPL-3.0-only", line)

    def test_g_base_distribution_is_not_installed_again(self) -> None:
        importlib.metadata.distribution(BASE_DIST)  # the test's base environment carries it
        work, cache = self._case_dirs("g")
        pkgs = work / "pkgs"
        pkgs.mkdir()
        done = self.run_cli(self._script(work, "use_needsbase.py", "needsbase", "import needsbase\nprint(needsbase.MARKER)"),
                            cwd=work, cache=cache, pkgs_dir=pkgs, index=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("needsbase-ok", done.stdout)
        self.assertTrue(list(pkgs.glob("needsbase-*.dist-info")), sorted(os.listdir(pkgs)))
        self.assertEqual(list(pkgs.glob(f"{BASE_DIST}*")), [])

    def test_h_no_declared_package_keeps_the_pythonpath(self) -> None:
        work, cache = self._case_dirs("h")
        pkgs = work / "pkgs"
        pkgs.mkdir()
        (work / "plain.py").write_text('print("plain-ok")\n', encoding="utf-8")
        seen: list[str | None] = []

        def child(*args, **kwargs):
            seen.append(os.environ.get("PYTHONPATH"))
            return 0

        for given in (None, pkgs):
            env = {**self.base_env, "CAD_CACHE_DIR": str(cache)}
            env.pop("CAD_RUN_PKGS_DIR", None)
            if given is not None:
                env["CAD_RUN_PKGS_DIR"] = str(given)
            with (
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch("subprocess.call", child),
                mock.patch.object(os, "execv", child),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.chdir(work),
            ):
                self.assertEqual(cli_run.main(["plain.py"]), 0)
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[1], seen[0])

    def test_i_failed_install_line_names_the_packages_and_no_uv_text(self) -> None:
        work, cache = self._case_dirs("i")
        pkgs = work / "pkgs"
        pkgs.mkdir()
        done = self.run_cli(self._script(work, "need_new.py", "tinypkg>=99|needsbase"), cwd=work, cache=cache,
                            pkgs_dir=pkgs, index=True)
        self.assertEqual(self._one_line(done),
                         "cad run: could not install needsbase, tinypkg; check the names and versions")

    def test_j_extras_are_installed_when_the_package_is_already_there(self) -> None:
        work, cache = self._case_dirs("j")
        pkgs = work / "pkgs"
        done = self.run_cli(self._script(work, "plain_extra.py", "extrapkg", "import extrapkg"), cwd=work,
                            cache=cache, pkgs_dir=pkgs, index=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(list(pkgs.glob("tinypkg2*")), [])
        done = self.run_cli(self._script(work, "with_extra.py", "extrapkg[x]", "import tinypkg2\nprint(tinypkg2.MARKER)"),
                            cwd=work, cache=cache, pkgs_dir=pkgs, index=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("tinypkg2-ok", done.stdout)

    def test_k_index_user_info_never_reaches_the_line(self) -> None:
        from cad_server import mop_pkgs

        secret = "S3CRETTOKEN"
        port = self.index.server_address[1]
        live = f"http://user:{secret}@127.0.0.1:{port}/simple/"
        cases = {
            live: f"Failed to fetch: `{live}deniedpkg/`",
            f"http://user:{secret}@127.0.0.1:9/simple/": "",
        }
        lines = []
        for index, said in cases.items():
            with mock.patch.dict(os.environ, {"UV_DEFAULT_INDEX": index}):
                lines.append(mop_pkgs._why(said, ["deniedpkg"]))
        self.assertNotIn(secret, " ".join(lines))
        self.assertIn("refused by the package cache: license check failed: denied: GPL-3.0-only", lines[0])
        self.assertIn(f"Basic {base64.b64encode(f'user:{secret}'.encode()).decode()}", self.index.seen)
        self.assertIn("the package index http://127.0.0.1:9/simple/ does not answer", lines[1])

    def test_l_unreadable_index_answer_gives_the_install_line(self) -> None:
        from cad_server import mop_pkgs

        with mock.patch.dict(os.environ, {"UV_DEFAULT_INDEX": self.index_url}):
            for name in UNREADABLE:
                with self.subTest(name=name):
                    self.assertEqual(mop_pkgs._why("", [name]),
                                     f"could not install {name}; check the names and versions")


if __name__ == "__main__":
    unittest.main()
