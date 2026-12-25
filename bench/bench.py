"""Compares three ways to run the same AI agent, also when everything is killed halfway.

plain   a loop that starts over after a crash
host    the same loop with checkpoints on disk
kernel  checkpoints on disk, and kernel-rs counts the steps and watches the clock

python3 bench.py [--runs 2] [--crash-at STEP] [--task NAME]    Appends every run to results.jsonl.
"""

import argparse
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
MAX_STEPS = 8
TIMEOUT_MS = 120_000


@contextlib.contextmanager
def model_server(context=8192):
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
    command = ["llama-server", "-m", file(MODEL), "-c", str(context), "-np", "1", "-ngl", "99", "--port", port]
    # jobs that share a long context read it once, in any order; step.py keeps the arms apart
    command += ["--cache-ram", "2048"]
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


class Host:
    """Counts the steps and watches the clock in this process."""

    def __init__(self, max_steps, timeout_ms, allowed):
        self.max_steps = max_steps
        self.allowed = allowed
        self.deadline = time.monotonic() + timeout_ms / 1000

    def refuse_step(self):
        if time.monotonic() >= self.deadline:
            return "timeout"
        if self.allowed == self.max_steps:
            return "max_steps"
        self.allowed += 1

    def wait(self, proc):
        try:
            proc.wait(max(0, self.deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            return "timeout"

    def close(self):
        pass


class Kernel:
    """The kernel decides, this process only obeys."""

    def __init__(self, max_steps, timeout_ms, allowed):
        self.vm = Vm()
        try:
            self.vm.recv()  # ready
            budget = {"max_steps": max_steps, "timeout_ms": timeout_ms}
            reply = self.vm.ask(task_id="bench", event="start", budget=budget, checkpoint_id=allowed)
            if reply["event"] != "started":
                raise RuntimeError(f"kernel refused the task: {reply}")
        except BaseException:
            self.vm.kill()
            raise
        # only reached if the kernel dies without a word
        self.backstop_s = timeout_ms / 1000 + 5

    def refuse_step(self):
        reply = self.vm.ask(task_id="bench", event="step")
        if reply["event"] != "checkpoint":
            return reply["reason"]
        self.allowed = reply["checkpoint_id"]

    def wait(self, proc):
        def report_exit():
            proc.wait()
            self.vm.lines.put(b'{"event":"exited"}')

        threading.Thread(target=report_exit, daemon=True).start()
        return self.vm.recv(self.backstop_s).get("reason")

    def close(self):
        self.vm.kill()


ARMS = {"plain": Host, "host": Host, "kernel": Kernel}


def build_kernel():
    subprocess.run(["cargo", "build", "-q"], cwd=KERNEL, check=True)


def kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def save(path, checkpoint):
    """A crash at any moment leaves either the old or the new checkpoint."""
    part = path.with_suffix(".part")
    with open(part, "w") as file:
        json.dump(checkpoint, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(part, path)


def work(folder, task, arm, seed, model, url, max_steps, timeout_ms):
    """Runs the agent in its own process, so that it can be killed. Reports in JSON lines."""
    folder = Path(folder)
    path = folder / "checkpoint.json"
    workdir = folder / "work"
    shutil.copytree(HERE / "tasks" / task, workdir, dirs_exist_ok=True)
    # allowed: steps the budget has paid for. done: steps that finished, a crashed one did not
    state = {"allowed": 0, "done": 0, "elapsed_ms": 0}
    if arm != "plain" and path.exists():
        state = json.loads(path.read_text())
        (workdir / "solution.py").write_text(state["solution"])
    used_ms, started = state["elapsed_ms"], time.monotonic()
    governor = ARMS[arm](max_steps, max(0, timeout_ms - used_ms), state["allowed"])
    first = "first"
    try:
        while not (outcome := governor.refuse_step()):
            state["allowed"] = governor.allowed
            state["elapsed_ms"] = used_ms + int((time.monotonic() - started) * 1000)
            state["solution"] = (workdir / "solution.py").read_text()
            if arm != "plain":
                save(path, state)
            # every arm gets the same seed for the same step, so runs can be compared
            step_seed = seed * 1000 + state["done"]
            command = [sys.executable, HERE / "step.py", workdir, url, model, str(step_seed), first]
            with subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True
            ) as proc:
                try:
                    print(json.dumps({"started": state["done"] + 1}), flush=True)
                    outcome = governor.wait(proc)
                finally:
                    kill_group(proc)
                if outcome:
                    break
                if proc.returncode != 0:
                    raise RuntimeError(f"step failed: {proc.stderr.read().decode()}")
                step = json.load(proc.stdout)
            first = "later"
            state["done"] += 1
            print(json.dumps({"step": step}), flush=True)
            if step["passed"]:
                outcome = "passed"
                break
        print(json.dumps({"outcome": outcome}), flush=True)
    finally:
        governor.close()


def kill_tree(proc):
    """Kills a process and everything it started, like a power cut."""
    children = {}
    for line in subprocess.check_output(["ps", "-axo", "pid=,ppid="], text=True).splitlines():
        pid, parent = map(int, line.split())
        children.setdefault(parent, []).append(pid)
    doomed = [proc.pid]
    for pid in doomed:
        doomed += children.get(pid, [])
    for pid in doomed:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    proc.wait()


def run(task, arm, seed, model, url, max_steps, timeout_ms, crash_at=None, crash_after_s=2):
    """Runs one agent until it stops. With crash_at, everything is killed once, during that step."""
    result = {"task": task, "arm": arm, "seed": seed, "model": model, "crash_at": crash_at}
    result |= {"crashes": 0, "steps": 0, "unanswered": 0, "tokens_in": 0, "tokens_out": 0}
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        folder = str(Path(folder).resolve())
        arguments = json.dumps([folder, task, arm, seed, model, url, max_steps, timeout_ms])
        while "outcome" not in result:
            command = [sys.executable, HERE / "bench.py", "--work", arguments]
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as worker:
                try:
                    for line in worker.stdout:
                        report = json.loads(line)
                        if "outcome" in report:
                            result["outcome"] = report["outcome"]
                        elif step := report.get("step"):
                            # shortcut: tokens of a killed step are lost, stream the reply to count them
                            result["steps"] += 1
                            result["unanswered"] += not step["answered"]
                            result["tokens_in"] += step["tokens_in"]
                            result["tokens_out"] += step["tokens_out"]
                        elif report["started"] == crash_at and not result["crashes"]:
                            time.sleep(crash_after_s)
                            result["crashes"] = 1
                            break
                    else:
                        worker.wait()
                finally:
                    kill_tree(worker)
                if "outcome" not in result and not result["crashes"] or worker.returncode > 0:
                    raise RuntimeError(worker.stderr.read().decode())
    result["seconds"] = round(time.monotonic() - started, 3)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--crash-at", type=int)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--work", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.work:
        return work(*json.loads(options.work))
    build_kernel()
    tasks = [options.task] if options.task else TASKS
    results = []
    with model_server() as url, open(HERE / "results.jsonl", "a") as log:
        # the first call is slow, do not let the first run pay for it
        run(tasks[0], "plain", 0, MODEL, url, 1, TIMEOUT_MS)
        for task in tasks:
            for seed in range(1, options.runs + 1):
                # swap the order every run, in case going second helps
                for arm in sorted(ARMS, reverse=seed % 2 == 0):
                    model = f"{MODEL} + {DRAFT}"
                    result = run(task, arm, seed, model, url, MAX_STEPS, TIMEOUT_MS, options.crash_at)
                    result["at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                    print(json.dumps(result), file=log, flush=True)
                    print(f"{task} seed={seed} {arm:6} {result['outcome']} crashes={result['crashes']}"
                          f" steps={result['steps']} {result['seconds']}s", flush=True)
                    results.append(result)
    for arm in ARMS:
        mine = [r for r in results if r["arm"] == arm]
        print(
            f"{arm:6} passed {sum(r['outcome'] == 'passed' for r in mine)}/{len(mine)}"
            f"  mean {statistics.mean(r['seconds'] for r in mine):.1f}s"
            f"  steps {sum(r['steps'] for r in mine)}"
            f"  tokens {sum(r['tokens_in'] + r['tokens_out'] for r in mine)}"
        )


if __name__ == "__main__":
    main()
