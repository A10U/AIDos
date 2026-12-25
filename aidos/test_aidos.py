"""Checks aidos with a fake model. Run: python3 test_aidos.py"""

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import aidos
import step
import test_bench
from test_bench import FakeModel

BROKEN = "def total(prices):\n    return sum(prices) + 1\n"
WORSE = "def total(prices):\n    return None\n"
FIXED = "def total(prices):\n    return sum(prices)\n"
TESTS = """import tempfile, unittest
from cart import total

class CartTest(unittest.TestCase):
    def test_total(self):
        with tempfile.TemporaryFile() as file:  # real tests need a place to write
            file.write(b"x")
        self.assertEqual(total([1, 2]), 3)
"""

# stands in for the claude command: saves how it was called, then gives the prepared answer
FAKE_CLAUDE = """#!{python}
import json, os, sys, time
from pathlib import Path
here = Path(__file__).parent
call = {{"args": sys.argv[1:], "prompt": sys.stdin.read(), "files": os.listdir(), "nested": "CLAUDECODE" in os.environ}}
(here / "call.json").write_text(json.dumps(call))
reply = json.loads((here / "reply.json").read_text())
time.sleep(reply["sleep"])
print(reply["out"])
sys.exit(reply["exit"])
"""


class AidosTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
        cls.server.daemon_threads = True
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.outside = Path(folder.name).resolve()
        self.root = self.outside / "project"
        (self.root / "tests").mkdir(parents=True)
        (self.root / "tests" / "__init__.py").touch()
        (self.root / "tests" / "test_cart.py").write_text(TESTS)
        self.cart = self.root / "cart.py"
        self.cart.write_text(BROKEN)
        patch = mock.patch.object(aidos, "STATE", self.outside / "state")
        patch.start()
        self.addCleanup(patch.stop)

    def fix(self, replies, answer="y", file="cart.py", rounds=3, seconds=30, model=None):
        """Returns (exit code, what was printed)."""
        FakeModel.replies, FakeModel.calls, FakeModel.reuse, FakeModel.prompts = replies, 0, [], []
        out = io.StringIO()
        ask = mock.Mock(side_effect=answer) if callable(answer) else mock.Mock(return_value=answer)
        with contextlib.redirect_stdout(out), mock.patch("builtins.input", ask):
            model = model or aidos.local_model(contextlib.nullcontext(self.url))
            code = aidos.fix(self.root, file, "python3 -m unittest", rounds, seconds, model)
        return code, out.getvalue()

    def fix_with_claude(self, out, sleep=0, exit=0, **options):
        """Returns (exit code, how claude was called)."""
        bin = self.outside / "bin"
        bin.mkdir(exist_ok=True)
        (bin / "claude").write_text(FAKE_CLAUDE.format(python=sys.executable))
        (bin / "claude").chmod(0o755)
        (bin / "reply.json").write_text(json.dumps({"out": out, "sleep": sleep, "exit": exit}))
        env = {"PATH": f"{bin}:{os.environ['PATH']}", "CLAUDECODE": "1"}
        with mock.patch.dict(os.environ, env):
            code, _ = self.fix([], model=contextlib.nullcontext(aidos.ask_claude), **options)
        return code, json.loads((bin / "call.json").read_text())

    def left_over(self):
        return list(aidos.STATE.glob("*")) if aidos.STATE.exists() else []

    def test_fixes_the_file_after_a_yes(self):
        self.cart.chmod(0o755)
        code, out = self.fix([WORSE, FIXED])
        self.assertEqual((code, self.cart.read_text(), FakeModel.calls), (0, FIXED, 2), out)
        self.assertIn("-    return sum(prices) + 1\n+    return sum(prices)\n", out)
        self.assertEqual(self.cart.stat().st_mode & 0o777, 0o755)
        self.assertEqual(self.left_over(), [])
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["cart.py", "tests"])

    def test_the_model_sees_the_failing_test_file(self):
        self.fix([FIXED])
        self.assertIn("self.assertEqual(total([1, 2]), 3)", FakeModel.prompts[0])
        self.assertIn("tests/test_cart.py:\n", FakeModel.prompts[0])
        self.assertIn(BROKEN, FakeModel.prompts[0])

    def test_anything_but_yes_leaves_the_file_alone(self):
        for answer in ("", "n", "what"):
            code, _ = self.fix([FIXED], answer)
            self.assertEqual((code, self.cart.read_text()), (1, BROKEN))

    def test_gives_up_when_the_rounds_or_the_time_are_used_up(self):
        for replies, options in (([WORSE], {}), ([30], {"seconds": 1})):
            code, _ = self.fix(replies, **options)
            self.assertEqual((code, self.cart.read_text(), self.left_over()), (1, BROKEN, []))

    def test_does_not_call_the_model_when_the_tests_pass(self):
        self.cart.write_text(FIXED)
        self.assertEqual((self.fix([WORSE])[0], FakeModel.calls), (0, 0))

    def test_continues_after_an_interruption(self):
        real, calls = step.ask_model, []

        def interrupted(*args, **options):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return real(*args, **options)

        with mock.patch.object(step, "ask_model", interrupted), self.assertRaises(KeyboardInterrupt):
            self.fix([WORSE])
        self.assertEqual(self.cart.read_text(), BROKEN)
        code, _ = self.fix([WORSE])  # 2 of the 3 rounds are used
        self.assertEqual((code, FakeModel.calls), (1, 1))
        self.assertIn("return None", FakeModel.prompts[0])

    def test_a_found_fix_survives_an_interrupted_question(self):
        def stop(_):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.fix([FIXED], stop)
        self.assertEqual(self.cart.read_text(), BROKEN)
        self.assertEqual((self.fix([WORSE])[0], FakeModel.calls), (0, 0))
        self.assertEqual(self.cart.read_text(), FIXED)

    def test_does_not_overwrite_edits_made_meanwhile(self):
        def edit_then_yes(_):
            self.cart.write_text("# mine\n")
            return "y"

        code, _ = self.fix([FIXED], edit_then_yes)
        self.assertEqual((code, self.cart.read_text()), (1, "# mine\n"))

    def test_refuses_files_it_cannot_handle(self):
        secret = self.outside / "secret.py"
        secret.write_text(BROKEN)
        os.symlink(secret, self.root / "link.py")
        (self.root / "big.py").write_text("x = 1\n" * 5000)
        for file in ("missing.py", "../secret.py", "link.py", "big.py", "tests"):
            with self.subTest(file), self.assertRaises(SystemExit):
                self.fix([FIXED], file=file)
        self.assertEqual((secret.read_text(), FakeModel.calls), (BROKEN, 0))

    def test_keeps_windows_line_endings(self):
        self.cart.write_bytes(BROKEN.replace("\n", "\r\n").encode())
        self.fix([FIXED])
        self.assertEqual(self.cart.read_bytes(), FIXED.replace("\n", "\r\n").encode())

    def test_stops_when_no_test_runs(self):
        (self.root / "tests" / "test_cart.py").write_text("")
        with self.assertRaises(SystemExit):
            self.fix([FIXED])
        self.assertEqual(FakeModel.calls, 0)

    def test_claude_fixes_the_file(self):
        answer = json.dumps({"is_error": False, "result": f"Done:\n```python\n{FIXED}```"})
        code, call = self.fix_with_claude(answer)
        self.assertEqual((code, self.cart.read_text()), (0, FIXED))
        self.assertIn(BROKEN, call["prompt"])

    def test_claude_gets_no_tools_and_no_project_folder(self):
        _, call = self.fix_with_claude(json.dumps({"is_error": False, "result": f"```python\n{FIXED}```"}))
        self.assertEqual(call["args"][call["args"].index("--tools") + 1], "")
        self.assertEqual((call["files"], call["nested"]), ([], False))

    def test_shows_why_claude_failed(self):
        failures = ((json.dumps({"is_error": True, "result": "Please log in"}), "Please log in"), ("broken", "broken"))
        for out, reason in failures:
            with self.subTest(out), self.assertRaisesRegex(SystemExit, reason):
                self.fix_with_claude(out, exit=1)
        self.assertEqual(self.cart.read_text(), BROKEN)

    def test_stops_waiting_for_claude_when_the_time_is_up(self):
        code, _ = self.fix_with_claude("", sleep=20, seconds=1)
        self.assertEqual((code, self.cart.read_text()), (1, BROKEN))


if __name__ == "__main__":
    unittest.main()
