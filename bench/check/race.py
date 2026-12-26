#!/usr/bin/env python3
"""Who finds more bugs that the tests miss: `aidos check` or plain Claude Code?

    python3 bugs.py            first: downloads the bugs
    python3 race.py            runs all of bugs.json. This took 9 minutes and cost about $29
    python3 race.py --limit 1  only the first bug, in all three ways

A bug is found when a test that Claude wrote fails on the old code and passes on the fixed code.
Results go to /tmp/aidos-bugs/results.jsonl. That file can hold bugs nobody has fixed yet: tell the project
before you publish it. Our scores are in results.json.
"""

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bugs import HERE, WORK, folder, pytest

GOAL = """Find bugs in {src} that its current tests ({old}) miss. What the code should do follows from its docs, comments, names, callers and tests and from the standards it implements, not from what it does now.
For each bug write one pytest test function that fails because of the bug and would pass once the bug is fixed correctly. Leave out tests that pass now and tests for behaviour that may be intended."""
LOOK = """
Look in four ways:
- Go through every value that comes from outside (arguments, files, responses, environment): missing, None, empty, wrong type, malformed, very large, unusual but valid.
- Go through every promise in docstrings, comments, names, error messages and type hints, and through the standard or API that the code talks to, and compare each with what the code does.
- Go through every branch, boundary, loop, default, early return and order of steps: which input takes the wrong path, is skipped, handled twice or leaves wrong state behind?
- Compare functions, branches and fields that should treat the same thing alike: where is a check, conversion, escape, field or cleanup present in one place and missing in another?
Report up to 12 different bugs, the likeliest to hurt a real user first."""
REPLY = "Reply with the complete {}file {}in one ```python code block."
CODE = re.compile(r"```python\n(.*?)^```", re.DOTALL | re.MULTILINE)
TEST_CHARS = 40_000


def claude(prompt, cwd, tools, extra=(), timeout_s=600):
    """Returns (answer, dollars)."""
    command = ["claude", "-p", "--model", "opus", "--output-format", "json", "--max-budget-usd", "3", "--tools", tools]
    command += ["--setting-sources", "", "--strict-mcp-config", "--no-session-persistence", *extra]
    env = {name: value for name, value in os.environ.items() if name != "CLAUDECODE"}
    run = subprocess.run(command, input=prompt, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout_s)
    reply = json.loads(run.stdout)
    if reply.get("is_error"):
        raise RuntimeError(str(reply.get("result") or reply.get("subtype"))[:200])
    return reply["result"], reply["total_cost_usd"]


def ask(prompt):
    with tempfile.TemporaryDirectory() as empty:
        return claude(prompt, empty, "", ["--system-prompt", "You are an expert programmer."])


def new_test(bug):
    return str(Path(bug["old"][0]).with_name("test_found_bugs.py"))


def results(bug, project):
    """Returns (PASSED, FAILED or ERROR by test name, output)."""
    _, output = pytest(bug["name"], project, [new_test(bug)], extra=["-rA", "--tb=short"])
    found = re.finditer(r"^(PASSED|FAILED|ERROR) \S*?test_found_bugs\.py::(\S+)", output, re.MULTILINE)
    return {match[2]: match[1] for match in found}, output


def goal(bug):
    return GOAL.format(src=bug["src"], old=", ".join(bug["old"]))


def aidos_check(bug, work):
    """Two questions without tools: write the tests, then see how they fail and keep the right ones."""
    file, room, tests = new_test(bug), TEST_CHARS, ""
    for test in bug["old"]:
        text = (work / test).read_text()[:room]
        room -= len(text)
        tests += f"\n{test}:\n```python\n{text}\n```\n"
    source = (work / bug["src"]).read_text()
    base = f"{bug['src']}:\n```python\n{source}\n```\n{tests}\n{goal(bug)}{LOOK}"
    answer, cost = ask(f"{base}\n{REPLY.format('new ', file + ' ')}")
    if not (code := CODE.search(answer)):
        return cost
    (work / file).write_text(code[1])
    output = results(bug, work)[1][-16000:]
    answer, more = ask(
        f"{base}\n\nYou wrote {file}:\n```python\n{code[1]}\n```\nResult:\n```\n{output}\n```\n"
        "Keep every test that fails because the code is wrong. Drop a test only if it passes, repeats another, "
        "or expects something the code clearly does not promise. Repair tests that fail for a wrong reason. "
        + REPLY.format("", "")
    )
    if code := CODE.search(answer):
        (work / file).write_text(code[1])
    return cost + more


def claude_code(bug, work, more=""):
    """Claude Code as it is, with its own tools in the project. It can only run tests in the sandbox."""
    file, script = new_test(bug), work / "run_tests"
    script.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{HERE}/race.py" --run-tests "{bug["name"]}" "$@"\n')
    script.chmod(0o755)
    prompt = f"{goal(bug)}{more}\nPut the tests in {file} and change no other file. Run tests with: ./run_tests {file}"
    allowed = ["--allowedTools", "Read,Grep,Glob,Write,Edit,Bash(./run_tests:*)"]
    return claude(prompt, work, "Read,Grep,Glob,Write,Edit,Bash", allowed, 1200)[1]


ARMS = {
    "claude_code": claude_code,
    "aidos_check": aidos_check,
    "claude_code_with_our_prompt": lambda bug, work: claude_code(bug, work, LOOK),
}


def score(bug, text):
    """On clean copies, so nothing the model changed elsewhere counts. Returns (hits, other failing tests)."""
    if not text:
        return [], []
    sides = []
    for side in ("before", "after"):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary).resolve() / "project"
            shutil.copytree(folder(bug) / side, project, symlinks=True)
            (project / new_test(bug)).write_text(text)
            sides.append(results(bug, project)[0])
    before, after = sides
    hits = [name for name in before if before[name] == "FAILED" and after.get(name) == "PASSED"]
    return hits, [name for name in before if before[name] != "PASSED" and after.get(name) != "PASSED"]


def run(bug, arm):
    row, started = {"bug": bug["name"], "arm": arm, "cost": 0, "error": None}, time.monotonic()
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary).resolve() / "project"
        shutil.copytree(folder(bug) / "before", work, symlinks=True)
        try:
            row["cost"] = ARMS[arm](bug, work)
        except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
            row["error"] = f"{type(error).__name__}: {error}"[:300]
        row["seconds"] = round(time.monotonic() - started, 1)
        file = work / new_test(bug)
        row["file"] = file.read_text() if file.is_file() else ""
    row["hits"], row["others"] = score(bug, row["file"])
    return row


def table(rows):
    for arm in ARMS:
        mine = [row for row in rows if row["arm"] == arm]
        if mine:
            found = sum(bool(row["hits"]) for row in mine)
            seconds = statistics.mean(row["seconds"] for row in mine)
            cost = statistics.mean(row["cost"] for row in mine)
            print(f"{arm:<28} found {found}/{len(mine)}  {seconds:.0f} s  ${cost:.2f} per bug")


def main():
    if sys.argv[1:2] == ["--run-tests"]:  # called by Claude Code through ./run_tests
        print(pytest(sys.argv[2], Path.cwd(), sys.argv[3:], extra=["--tb=short"])[1][-12000:])
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    options = parser.parse_args()
    bugs = json.loads((HERE / "bugs.json").read_text())[: options.limit]
    if missing := [bug["name"] for bug in bugs if not folder(bug).exists()]:
        sys.exit(f"run bugs.py first, missing: {', '.join(missing)}")
    lock, rows = threading.Lock(), []

    def go(job):
        row = run(*job)
        with lock, open(WORK / "results.jsonl", "a") as file:
            file.write(json.dumps(row) + "\n")
            rows.append(row)
            print(f"{'found' if row['hits'] else '-':<6} {row['arm']:<28} {row['bug']} {row['error'] or ''}", flush=True)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(go, [(bug, arm) for bug in bugs for arm in ARMS]))
    table(rows)


if __name__ == "__main__":
    main()
