"""Compares an AI agent run by a plain loop with the same agent policed by the kernel.

Run: python3 bench.py [runs per arm]    Appends every run to results.jsonl.
"""

import contextlib
import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
KERNEL = HERE.parent / "kernel-rs"
sys.path.append(str(KERNEL))
from vm import Vm  # noqa: E402

TASKS = sorted(path.name for path in (HERE / "tasks").iterdir())
MODEL = "qwen2.5-coder:7b"
DRAFT = "qwen2.5-coder:0.5b"
MAX_STEPS = 5
TIMEOUT_MS = 120_000


@contextlib.contextmanager
def model_server():
    """Runs MODEL in llama.cpp and yields its address.

    Speculative decoding: guess the next words by copying from the prompt or asking the small DRAFT
    model, and let MODEL check many guesses at once. It decides every word, only 2 to 4 times faster.
    """

    def file(name):  # the models Ollama downloaded
        text = subprocess.check_output(["ollama", "show", "--modelfile", name], text=True)
        return next(line[5:] for line in text.splitlines() if line.startswith("FROM /"))

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = str(probe.getsockname()[1])
    command = ["llama-server", "-m", file(MODEL), "-c", "8192", "-np", "1", "-ngl", "99", "--port", port]
    command += ["--cache-ram", "0"]
    command += ["--spec-type", "ngram-simple,draft-simple", "-md", file(DRAFT), "--spec-draft-n-max", "4"]
    command += ["--spec-ngram-simple-size-n", "6", "--spec-ngram-simple-size-m", "24"]
    url = f"http://127.0.0.1:{port}"
    with open(HERE / "server.log", "w") as log:
        server = subprocess.Popen(command, stdout=log, stderr=log)
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                urllib.request.urlopen(f"{url}/health", timeout=1).close()
                break
            except OSError:
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"the model did not start, see {HERE / 'server.log'}") from None
                time.sleep(0.2)
        yield url
    finally:
        server.kill()
        server.wait()


class Plain:
    """Arm A: the host counts steps and watches the clock."""

    def __init__(self, max_steps, timeout_ms):
        self.steps_left = max_steps
        self.deadline = time.monotonic() + timeout_ms / 1000

    def refuse_step(self):
        if time.monotonic() >= self.deadline:
            return "timeout"
        if self.steps_left == 0:
            return "max_steps"
        self.steps_left -= 1

    def wait(self, proc):
        try:
            proc.wait(max(0, self.deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            return "timeout"

    def close(self):
        pass


class Kernel:
    """Arm C: the kernel decides, the host only obeys."""

    def __init__(self, max_steps, timeout_ms):
        self.vm = Vm()
        try:
            self.vm.recv()  # ready
            budget = {"max_steps": max_steps, "timeout_ms": timeout_ms}
            reply = self.vm.ask(task_id="bench", event="start", budget=budget)
            if reply["event"] != "started":
                raise RuntimeError(f"kernel refused the task: {reply}")
        except BaseException:
            self.vm.kill()
            raise
        # only reached if the kernel dies without a word
        self.backstop_s = timeout_ms / 1000 + 5

    def refuse_step(self):
        reply = self.vm.ask(task_id="bench", event="step")
        return None if reply["event"] == "checkpoint" else reply["reason"]

    def wait(self, proc):
        def report_exit():
            proc.wait()
            self.vm.lines.put(b'{"event":"exited"}')

        threading.Thread(target=report_exit, daemon=True).start()
        return self.vm.recv(self.backstop_s).get("reason")

    def close(self):
        self.vm.kill()


ARMS = {"plain": Plain, "kernel": Kernel}


def build_kernel():
    subprocess.run(["cargo", "build", "-q"], cwd=KERNEL, check=True)


def kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def run(task, arm, seed, model, url, max_steps, timeout_ms):
    result = {"task": task, "arm": arm, "seed": seed, "model": model, "steps": 0}
    result |= {"unanswered": 0, "tokens_in": 0, "tokens_out": 0}
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp).resolve()
        shutil.copytree(HERE / "tasks" / task, workdir, dirs_exist_ok=True)
        booting = time.monotonic()
        governor = ARMS[arm](max_steps, timeout_ms)
        started = time.monotonic()
        try:
            while not (outcome := governor.refuse_step()):
                # both arms get the same seed for the same step, so runs can be compared in pairs
                step_seed = seed * 1000 + result["steps"]
                command = [sys.executable, HERE / "step.py", workdir, url, model, str(step_seed)]
                command.append("later" if result["steps"] else "first")
                with subprocess.Popen(
                    command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True
                ) as proc:
                    try:
                        outcome = governor.wait(proc)
                    finally:
                        kill_group(proc)
                    if outcome:
                        break
                    if proc.returncode != 0:
                        raise RuntimeError(f"step failed: {proc.stderr.read().decode()}")
                    step = json.load(proc.stdout)
                # shortcut: tokens of a killed step are lost, stream the reply to count them
                result["steps"] += 1
                result["unanswered"] += not step["answered"]
                result["tokens_in"] += step["tokens_in"]
                result["tokens_out"] += step["tokens_out"]
                if step["passed"]:
                    outcome = "passed"
                    break
            result["outcome"] = outcome
            result["seconds"] = round(time.monotonic() - started, 3)
            result["startup_seconds"] = round(started - booting, 3)
        finally:
            governor.close()
    return result


def main():
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    build_kernel()
    results = []
    with model_server() as url, open(HERE / "results.jsonl", "a") as log:
        # the first call is slow, do not let the first run pay for it
        run(TASKS[0], "plain", 0, MODEL, url, 1, TIMEOUT_MS)
        for task in TASKS:
            for seed in range(1, runs + 1):
                # swap the order every run, in case going second helps
                for arm in sorted(ARMS, reverse=seed % 2 == 0):
                    result = run(task, arm, seed, f"{MODEL} + {DRAFT}", url, MAX_STEPS, TIMEOUT_MS)
                    result["at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                    print(json.dumps(result), file=log, flush=True)
                    print(f"{task} seed={seed} {arm:6} {result['outcome']} steps={result['steps']}"
                          f" {result['seconds']}s", flush=True)
                    results.append(result)
    for arm in ARMS:
        mine = [r for r in results if r["arm"] == arm]
        print(
            f"{arm:6} passed {sum(r['outcome'] == 'passed' for r in mine)}/{len(mine)}"
            f"  median {statistics.median(r['seconds'] for r in mine):.2f}s"
            f" + {statistics.median(r['startup_seconds'] for r in mine):.2f}s startup"
            f"  tokens {sum(r['tokens_in'] + r['tokens_out'] for r in mine)}"
        )


if __name__ == "__main__":
    main()
