"""Boots the real kernel in QEMU and talks NDJSON to it over the serial port.

Run: python3 test_kernel.py
"""

import json
import queue
import subprocess
import threading
import unittest
from pathlib import Path

HERE = Path(__file__).parent


class Vm:
    def __init__(self):
        # cargo execs QEMU, so killing this process kills the VM
        self.proc = subprocess.Popen(
            ["cargo", "run", "-q"], cwd=HERE, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line)

    def recv(self, timeout=5):
        try:
            return json.loads(self.lines.get(timeout=timeout))
        except queue.Empty:
            raise AssertionError(f"kernel sent nothing for {timeout}s") from None

    def send_raw(self, data: bytes):
        self.proc.stdin.write(data + b"\n")
        self.proc.stdin.flush()

    def ask(self, **msg):
        self.send_raw(json.dumps(msg, ensure_ascii=False).encode())
        return self.recv()

    def kill(self):
        self.proc.kill()
        self.proc.wait()
        self.proc.stdin.close()
        self.reader.join()
        self.proc.stdout.close()


def start(vm, task_id="t1", max_steps=10, timeout_ms=60_000, **extra):
    budget = {"max_steps": max_steps, "timeout_ms": timeout_ms}
    return vm.ask(task_id=task_id, event="start", budget=budget, **extra)


class KernelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["cargo", "build", "-q"], cwd=HERE, check=True)

    def boot(self):
        vm = Vm()
        self.addCleanup(vm.kill)
        self.assertEqual(vm.recv(), {"event": "ready"})
        return vm

    def assertReply(self, reply, **expected):
        elapsed = reply.pop("elapsed_ms", None)
        self.assertEqual(reply, expected)
        return elapsed

    def test_boots_and_reports_ready(self):
        self.boot()

    def test_steps_checkpoint_until_finish(self):
        vm = self.boot()
        self.assertReply(start(vm), task_id="t1", event="started", checkpoint_id=0)
        for n in (1, 2):
            reply = vm.ask(task_id="t1", event="step", payload={"tool": "ls", "n": [1, None]})
            self.assertReply(reply, task_id="t1", event="checkpoint", checkpoint_id=n)
        reply = vm.ask(task_id="t1", event="finish")
        self.assertReply(reply, task_id="t1", event="finished", checkpoint_id=2)
        # the slot is free again
        self.assertReply(start(vm, "t2"), task_id="t2", event="started", checkpoint_id=0)

    def test_stops_runaway_loop_at_max_steps(self):
        vm = self.boot()
        start(vm, max_steps=2)
        vm.ask(task_id="t1", event="step")
        vm.ask(task_id="t1", event="step")
        reply = vm.ask(task_id="t1", event="step")
        self.assertReply(
            reply, task_id="t1", event="stopped", reason="max_steps", checkpoint_id=2
        )
        reply = vm.ask(task_id="t1", event="step")
        self.assertReply(reply, task_id="t1", event="error", reason="unknown_task")

    def test_stops_silent_task_at_timeout(self):
        vm = self.boot()
        start(vm, timeout_ms=300)
        elapsed = self.assertReply(
            vm.recv(), task_id="t1", event="stopped", reason="timeout", checkpoint_id=0
        )
        self.assertGreaterEqual(elapsed, 300)
        self.assertLess(elapsed, 1000)

    def test_resumes_from_checkpoint_after_kill(self):
        vm = self.boot()
        start(vm)
        last = vm.ask(task_id="t1", event="step")["checkpoint_id"]
        vm.kill()

        vm = self.boot()
        reply = start(vm, checkpoint_id=last)
        self.assertReply(reply, task_id="t1", event="started", checkpoint_id=1)
        reply = vm.ask(task_id="t1", event="step")
        self.assertReply(reply, task_id="t1", event="checkpoint", checkpoint_id=2)

    def test_second_start_does_not_disturb_running_task(self):
        vm = self.boot()
        start(vm)
        self.assertReply(start(vm, "t2"), task_id="t2", event="error", reason="busy")
        reply = vm.ask(task_id="t1", event="step")
        self.assertReply(reply, task_id="t1", event="checkpoint", checkpoint_id=1)

    def test_start_without_budget_is_refused(self):
        vm = self.boot()
        reply = vm.ask(task_id="t1", event="start")
        self.assertReply(reply, task_id="t1", event="error", reason="no_budget")

    def test_bad_input_is_reported_and_survived(self):
        vm = self.boot()
        start(vm)
        bad = {
            "not json": b"hello",
            "cut off": b'{"task_id":"t1","ev',
            "trailing junk": b'{"task_id":"t1","event":"step"} x',
            "unknown event": b'{"task_id":"t1","event":"dance"}',
            "missing task_id": b'{"event":"step"}',
            "task_id too long": b'{"task_id":"%s","event":"step"}' % (b"x" * 65),
            "not utf-8": b'{"task_id":"\xff\xfe","event":"step"}',
        }
        for name, line in bad.items():
            with self.subTest(name):
                vm.send_raw(line)
                self.assertReply(vm.recv(), event="error", reason="bad_message")
        vm.send_raw(b'{"task_id":"t1","event":"step","payload":"%s"}' % (b"x" * 5000))
        self.assertReply(vm.recv(), event="error", reason="line_too_long")
        # none of it cost the running task a step
        reply = vm.ask(task_id="t1", event="step")
        self.assertReply(reply, task_id="t1", event="checkpoint", checkpoint_id=1)

    def test_deeply_nested_payload_does_not_overflow_the_stack(self):
        vm = self.boot()
        start(vm)
        vm.send_raw(b'{"task_id":"t1","event":"step","payload":' + b"[" * 4000)
        self.assertReply(vm.recv(), event="error", reason="bad_message")
        reply = vm.ask(task_id="t1", event="step")
        self.assertReply(reply, task_id="t1", event="checkpoint", checkpoint_id=1)

    def test_longest_task_id_fits_the_reply(self):
        vm = self.boot()
        task_id = "\x01" * 64
        reply = start(vm, task_id, checkpoint_id=2**32 - 1)
        self.assertReply(reply, task_id=task_id, event="started", checkpoint_id=2**32 - 1)

    def test_crlf_counts_as_one_line_end(self):
        vm = self.boot()
        start(vm)
        vm.send_raw(b'{"task_id":"t1","event":"step"}\r')
        self.assertReply(vm.recv(), task_id="t1", event="checkpoint", checkpoint_id=1)
        reply = vm.ask(task_id="t1", event="step")
        self.assertReply(reply, task_id="t1", event="checkpoint", checkpoint_id=2)

    def test_text_round_trips(self):
        vm = self.boot()
        task_id = 'งาน "1"\\\n'
        reply = start(vm, task_id, payload='เส้นทาง "C:\\tmp"\n')
        self.assertReply(reply, task_id=task_id, event="started", checkpoint_id=0)


if __name__ == "__main__":
    unittest.main()
