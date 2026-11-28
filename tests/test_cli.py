#!/usr/bin/env python3
"""Unit tests for VeriCompile zero-dependency CLI (`demo`, `verify`, `replay`, `prompt`)."""
from __future__ import annotations

import contextlib
import io
import json
import unittest

from vericompile.cli import main


class CliTests(unittest.TestCase):
    def test_cli_demo_runs_cleanly(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["demo"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("status=ANSWER | value=46092", out)
        self.assertIn("status=REJECTED", out)
        self.assertIn("status=ABSENT", out)

    def test_cli_verify_strict_exit_codes_and_replay(self) -> None:
        doc = "FY2024 Revenue: 85,430 million."
        buf_ok = io.StringIO()
        with contextlib.redirect_stdout(buf_ok):
            rc_ok = main(["verify", "--doc", doc, "--raw", '{"op":"VALUE","args":[{"quote":"85,430"}]}', "--strict"])
        self.assertEqual(rc_ok, 0)
        self.assertEqual(json.loads(buf_ok.getvalue())["value"], "85430")

        buf_bad = io.StringIO()
        with contextlib.redirect_stdout(buf_bad):
            rc_bad = main(["verify", "--doc", doc, "--raw", '{"op":"VALUE","args":[{"quote":"99,999"}]}', "--strict"])
        self.assertEqual(rc_bad, 1)
        self.assertEqual(json.loads(buf_bad.getvalue())["status"], "REJECTED")

        buf_rep = io.StringIO()
        with contextlib.redirect_stdout(buf_rep):
            rc_rep = main(["replay", "--doc", doc, "--program", '{"op":"VALUE","args":[{"quote":"85,430"}]}'])
        self.assertEqual(rc_rep, 0)
        self.assertEqual(json.loads(buf_rep.getvalue())["value"], "85430")


if __name__ == "__main__":
    unittest.main()
