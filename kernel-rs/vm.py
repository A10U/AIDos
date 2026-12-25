"""Boots the kernel in QEMU and exchanges NDJSON with it over the serial port."""

import json
import queue
import subprocess
import threading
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
