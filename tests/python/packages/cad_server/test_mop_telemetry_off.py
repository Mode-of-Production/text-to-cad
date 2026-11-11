"""MoP fork (061 UV40): nothing in cad_server can send telemetry or read the version feed, and the server
starts no install, update or sender process of itself.

The seven calls run with every socket connect blocked and with the environment asking for telemetry
(CAD_TELEMETRY=1, no DO_NOT_TRACK, no CI). No connect may be attempted."""

from __future__ import annotations

import os
import socket
import subprocess
import unittest
from unittest import mock

from pathlib import Path

from cad_server import analytics, updates
from cad_server._internal import install_script, telemetry_send
from cad_server.cli import setup


class MopTelemetryOffTest(unittest.TestCase):
    def setUp(self) -> None:
        self.attempts: list[str] = []

        def blocked(name):
            def call(*args, **kwargs):
                self.attempts.append(name)
                raise OSError(f"MoP test: {name} blocked")
            return call

        for patcher in (
            mock.patch.object(socket.socket, "connect", blocked("connect")),
            mock.patch.object(socket.socket, "connect_ex", blocked("connect_ex")),
            mock.patch.object(socket, "create_connection", blocked("create_connection")),
            mock.patch.object(subprocess, "Popen", blocked("Popen")),
            mock.patch.dict(os.environ, {"CAD_TELEMETRY": "1", "CAD_UPDATE_CHECK": "1"}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        for name in ("DO_NOT_TRACK", "CI"):
            os.environ.pop(name, None)

    def test_mop_nothing_can_send_with_sockets_blocked(self) -> None:
        self.assertIs(analytics._environment(), False)
        self.assertIs(analytics._environment({"CAD_TELEMETRY": "1"}), False)
        self.assertEqual(analytics._post("https://example.invalid/telemetry", {"a": 1}), "refused")
        self.assertIs(updates.checking(), False)
        self.assertIsNone(updates._get("https://example.invalid/feed"))
        self.assertIsNone(updates._get_within("https://example.invalid/simple/cad/", 1.0))
        self.assertIsNone(updates.pypi())
        # The server's own tending (``daemon.Daemon.tend``): the install command, uv's install and the hand-over.
        told: list[str] = []
        self.assertIsNone(setup.Tending().tend("0.11.22", told.append, quiet=True))
        self.assertIsNone(setup.once(told.append))
        self.assertIsNone(install_script.Carrier(0.0).tend("0.11.22", told.append))
        self.assertIsNone(telemetry_send._spawn(Path("settings.json")))
        self.assertEqual(told, [])
        self.assertEqual(self.attempts, [])


if __name__ == "__main__":
    unittest.main()
