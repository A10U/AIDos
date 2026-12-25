"""Checks the bench itself with a fake model. Run: python3 test_bench.py"""

import json
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import bench
import step

GOOD = """
def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
"""
BAD = "def merge_intervals(intervals):\n    return None\n"


class FakeModel(BaseHTTPRequestHandler):
    replies = []  # one per call, the last one repeats; a number means hang that many seconds
    calls = 0
    reuse = []  # cache_prompt of every call
    prompts = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeModel.reuse.append(body["cache_prompt"])
        FakeModel.prompts.append(body["messages"][0]["content"])
        reply = self.replies[min(FakeModel.calls, len(self.replies) - 1)]
        FakeModel.calls += 1
        if isinstance(reply, tuple):  # slow, then an answer
            time.sleep(reply[0])
            reply = reply[1]
        if isinstance(reply, (int, float)):
            time.sleep(reply)
            return
        content = f"Here is the fix:\n```python\n{reply}```\n"
        body = {
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10},
        }
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def log_message(self, *args):
        pass


class BenchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bench.build_kernel()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
        cls.server.daemon_threads = True
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def run_one(self, arm, replies, max_steps=3, timeout_ms=20_000, crash_at=None):
        FakeModel.replies, FakeModel.calls, FakeModel.reuse, FakeModel.prompts = replies, 0, [], []
        return bench.run(
            "merge_intervals", arm, 1, "fake", self.url, max_steps, timeout_ms, crash_at, crash_after_s=0.4
        )

    def run_all(self, replies, **options):
        for arm in bench.ARMS:
            yield self.run_one(arm, replies, **options)

    def test_passes_once_the_model_gets_it_right(self):
        for result in self.run_all([BAD, GOOD]):
            self.assertEqual((result["outcome"], result["steps"]), ("passed", 2))
            self.assertEqual((result["tokens_in"], result["tokens_out"]), (200, 20))

    def test_stops_at_max_steps(self):
        for result in self.run_all([BAD]):
            self.assertEqual((result["outcome"], result["steps"]), ("max_steps", 3))
            self.assertEqual(FakeModel.calls, 3)
            # a run may reuse its own prompts, but not those of the other arm
            self.assertEqual(FakeModel.reuse, [False, True, True])

    def test_kills_a_hung_model_call_at_the_timeout(self):
        for result in self.run_all([30], timeout_ms=1000):
            self.assertEqual((result["outcome"], result["steps"]), ("timeout", 0))
            self.assertLess(result["seconds"], 3)

    def test_after_a_crash_plain_starts_over(self):
        result = self.run_one("plain", [BAD, 30, BAD, GOOD], crash_at=2)
        self.assertEqual((result["outcome"], result["steps"], result["crashes"]), ("passed", 3, 1))
        self.assertIn("intervals.sort()", FakeModel.prompts[2])  # the original code

    def test_after_a_crash_the_others_continue_with_the_saved_code(self):
        for arm in ("host", "kernel"):
            with self.subTest(arm):
                result = self.run_one(arm, [BAD, 30, GOOD], crash_at=2)
                self.assertEqual((result["outcome"], result["steps"], result["crashes"]), ("passed", 2, 1))
                self.assertIn("return None", FakeModel.prompts[2])  # the code after step 1
                self.assertEqual(FakeModel.reuse, [False, True, False])

    def test_a_crashed_step_uses_up_budget(self):
        for arm in ("host", "kernel"):
            with self.subTest(arm):
                result = self.run_one(arm, [BAD, 30, GOOD], max_steps=2, crash_at=2)
                self.assertEqual((result["outcome"], result["steps"]), ("max_steps", 1))

    def test_time_before_a_crash_counts(self):
        for arm in ("host", "kernel"):
            with self.subTest(arm):
                # step 1 takes 1.5 s, so after the crash less than 1.5 s of the 3 s are left
                result = self.run_one(arm, [(1.5, BAD), 30, 30], timeout_ms=3000, crash_at=2)
                self.assertEqual(result["outcome"], "timeout")
                self.assertLess(result["seconds"], 4)

    def test_a_crash_leaves_no_process_behind(self):
        for arm in bench.ARMS:
            self.run_one(arm, [30, GOOD], crash_at=1)
        left = subprocess.run(["pgrep", "-fl", f"step.py.*{self.url}|qemu-system-aarch64.*kernel-rs"], capture_output=True)
        self.assertEqual(left.stdout, b"")

    def test_a_broken_model_server_is_not_scored_as_a_model_failure(self):
        for arm in bench.ARMS:
            with self.subTest(arm), self.assertRaises(RuntimeError):
                bench.run("merge_intervals", arm, 1, "fake", "http://127.0.0.1:1", 3, 20_000)


class TasksTest(unittest.TestCase):
    def test_every_task_starts_broken(self):
        for task in bench.TASKS:
            with self.subTest(task), tempfile.TemporaryDirectory() as tmp:
                workdir = Path(tmp).resolve()
                shutil.copytree(bench.HERE / "tasks" / task, workdir, dirs_exist_ok=True)
                passed, output = step.run_tests(workdir)
                self.assertFalse(passed)
                self.assertIn("FAILED", output)

    def test_output_for_the_model_is_short_but_says_what_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp).resolve()
            shutil.copytree(bench.HERE / "tasks" / "merge_intervals", workdir, dirs_exist_ok=True)
            _, output = step.run_tests(workdir)
            for useful in (
                "FAIL: test_contained",
                "merge_intervals([[1, 10], [2, 3]]), [[1, 10]])",
                "AssertionError: Lists differ: [[1, 3]] != [[1, 10]]",
                "FAILED (failures=3)",
            ):
                self.assertIn(useful, output)
            for noise in ("Traceback", "^^^", "=====", "-----", "First differing", "\n\n"):
                self.assertNotIn(noise, output)

            (workdir / "solution.py").write_text("def merge_intervals(intervals):\n    print('hi')\n    return 1 / 0\n")
            _, output = step.run_tests(workdir)
            for useful in ("hi", 'File "solution.py", line 3', "return 1 / 0", "ZeroDivisionError"):
                self.assertIn(useful, output)


class SandboxTest(unittest.TestCase):
    def run_code(self, code):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp).resolve()
            (workdir / "test_solution.py").write_text(
                "import unittest\nfrom solution import go\n"
                "class T(unittest.TestCase):\n    def test(self): go()\n"
            )
            (workdir / "solution.py").write_text(code)
            result = step.run_tests(workdir)
            self.assertFalse((workdir / "planted").exists())
            return result

    def test_harmless_code_runs(self):
        passed, output = self.run_code("def go(): pass\n")
        self.assertTrue(passed, output)

    def test_blocks_writes_network_home_and_child_processes(self):
        for code in (
            "open('planted', 'w')",
            "__import__('socket').create_connection(('127.0.0.1', 11434), 2)",
            "__import__('os').listdir(%r)" % str(Path.home()),
            "__import__('subprocess').run(['/usr/bin/true'])",
        ):
            with self.subTest(code):
                passed, output = self.run_code(f"def go(): {code}\n")
                self.assertFalse(passed)
                self.assertIn("Operation not permitted", output)

    def test_exiting_early_is_not_a_pass(self):
        self.assertFalse(self.run_code("__import__('os')._exit(0)\n")[0])

    def test_endless_loop_is_cut_off(self):
        passed, output = self.run_code("while True: pass\n")
        self.assertFalse(passed)
        self.assertIn("timed out", output)


if __name__ == "__main__":
    unittest.main()
