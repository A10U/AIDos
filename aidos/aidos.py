#!/usr/bin/env python3
"""AIDos: an AI fixes one Python or Rust file until your tests pass.

Run it in the project folder:  aidos.py run --file cart.py --test "python3 -m unittest"
                               aidos.py run --file src/cart.rs --test "cargo test"

It works on a copy. Your file changes only after you have seen the difference and typed y.
Claude Opus does the work, so the file and its failing tests are sent to Anthropic. With --local
a small model on this computer does it and nothing is sent, but it is wrong far more often.
"""

import argparse
import contextlib
import difflib
import hashlib
import json
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "bench"))
import bench  # noqa: E402
import step  # noqa: E402

STATE = Path.home() / ".aidos"  # work that was interrupted
TEST_TIMEOUT_S = 30
CARGO_TIMEOUT_S = 300  # the first run compiles all dependencies
# shortcut: the model rewrites the whole file, let it send only the changes to go beyond this size
MAX_CHARS = 40_000
LOCAL_MAX_CHARS = 12_000  # the local model has a small memory
MAX_TOKENS = 5_000
CONTEXT = 16_384


def failing_tests(work, file, output, max_chars):
    """The test files that the output mentions, by name."""
    tests, room = {}, max_chars
    names = re.findall(r"[\w./-]*test[\w./-]*\.py|(?<=panicked at )[\w./-]+\.rs|(?<=--> )[\w./-]+\.rs", output)
    for name in dict.fromkeys(names):
        path = (work / name).resolve()
        if name != file and path.is_relative_to(work) and path.is_file():
            text = path.read_text()
            if len(text) <= room:
                tests[name] = text
                room -= len(text)
    return tests


def summary(output):
    failed = sum(int(a or b) for a, b in re.findall(r"(?:failures|errors)=(\d+)|(\d+) (?:failed|error)", output))
    return f"ไม่ผ่าน {failed} เทสต์" if failed else "ไม่ผ่าน: " + (output.strip().rpartition("\n")[2] or "ไม่มีข้อความ")


def replace(path, code):
    """Keeps the permissions and line endings, and never leaves half a file."""
    part = path.with_name(f".{path.name}.aidos")
    newline = "\r\n" if b"\r\n" in path.read_bytes() else "\n"
    with open(part, "w", newline=newline) as file:
        file.write(code)
    shutil.copymode(path, part)
    os.replace(part, path)


def ask_claude(prompt, seconds):
    """Returns Claude's answer. Raises TimeoutError when the time is up."""
    command = ["claude", "-p", "--model", "opus", "--output-format", "json", "--max-budget-usd", "1"]
    # only text in and text out: no tools, no settings or plugins of the user, nothing saved
    command += ["--tools", "", "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence"]
    command += ["--system-prompt", "You are an expert programmer."]
    env = {name: value for name, value in os.environ.items() if name != "CLAUDECODE"}
    with tempfile.TemporaryDirectory() as empty:
        try:
            run = subprocess.run(command, input=prompt, cwd=empty, env=env, capture_output=True, text=True, timeout=seconds)
        except subprocess.TimeoutExpired:
            raise TimeoutError from None
    try:
        reply = json.loads(run.stdout)
        if not reply["is_error"]:
            return reply["result"]
        reason = reply.get("result") or reply.get("subtype")
    except (ValueError, KeyError):
        reason = (run.stderr or run.stdout).strip()[-500:]
    raise SystemExit(f"เรียก Claude ไม่สำเร็จ ไฟล์ของคุณไม่ถูกแก้: {reason}")


@contextlib.contextmanager
def local_model(server):
    def ask(prompt, seconds):
        # a new seed every time, or a second run would repeat the first one's mistakes
        seed = random.getrandbits(31)
        return step.answer(step.ask_model(url, bench.MODEL, seed, prompt, False, MAX_TOKENS, seconds))

    with server as url:
        yield ask


def keep_tests(original, code):
    """Rust files often end with their own tests. Puts them back in case the model changed them."""
    # shortcut: code below the tests cannot be fixed, parse the file if that turns out to be common
    tests = r"^#\[cfg\(test\)\]\nmod \w+ \{.*"
    kept = re.search(tests, original, re.DOTALL | re.MULTILINE)
    return re.sub(tests, "", code, flags=re.DOTALL | re.MULTILINE).rstrip("\n") + "\n\n" + kept[0] if kept else code


def check_tests_ran(command, passed, output):
    """Stops when the command is wrong, which no change of the code can fix."""
    if step.is_cargo(command):
        none = passed and not re.search(r"\b[1-9]\d* passed", output)
        broken = not passed and not re.search(r"^test result: |^error.*\n +--> |test failed, to rerun|^timed out", output, re.MULTILINE)
    else:
        none = re.search(r"^(Ran 0 tests|NO TESTS RAN|.*no tests ran)", output, re.MULTILINE)
        broken = re.search(r"No module named (unittest|pytest)$", output, re.MULTILINE)
    if none or broken:
        hint = "\nถ้าขาด dependency ให้รัน cargo fetch ก่อน" if broken and step.is_cargo(command) else ""
        raise SystemExit(f"คำสั่งเทสต์ไม่ได้รันเทสต์เลย:\n{output[-1000:]}{hint}")


def search(work, file, command, original, state, checkpoint, max_rounds, max_seconds, model, max_chars):
    """Lets the model try until the tests pass. The result is in state["code"]."""
    copy = work / file
    copy.write_text(state["code"])
    timeout = CARGO_TIMEOUT_S if step.is_cargo(command) else TEST_TIMEOUT_S
    passed, output = step.run_command(work, command, timeout)
    check_tests_ran(command, passed, output)
    if passed:
        return True
    print(f"เริ่ม    {summary(output)}", flush=True)
    started = time.monotonic() - state["seconds"]
    with model as ask:
        while not passed:
            left = max_seconds - (time.monotonic() - started)
            if state["rounds"] >= max_rounds or left <= 0:
                return False
            # paid for before it runs, so a crash cannot make it endless
            state["rounds"] += 1
            state["seconds"] = max_seconds - left
            bench.save(checkpoint, state)
            tests = failing_tests(work, file, output, max_chars)
            prompt = step.make_prompt(file, state["code"], tests, step.shorten(output))
            try:
                code = step.read_code(ask(prompt, left))
            except TimeoutError:
                continue
            if not code:
                print(f"รอบ {state['rounds']}  AI ไม่ได้ส่งโค้ดที่ใช้ได้", flush=True)
                continue
            if file.endswith(".rs"):
                code = keep_tests(original, code)
            copy.write_text(code)
            state["code"] = code
            passed, output = step.run_command(work, command, timeout)
            bench.save(checkpoint, state)
            print(f"รอบ {state['rounds']}  {'ผ่านหมด ✓' if passed else summary(output)}", flush=True)
    return True


def fix(root, file, test, max_rounds, max_seconds, model, max_chars=LOCAL_MAX_CHARS):
    """Returns 0 if the tests pass with the file as it is now on disk."""
    target = (root / file).resolve()
    if not target.is_file() or not target.is_relative_to(root):
        raise SystemExit(f"ไม่พบไฟล์ {file} ในโฟลเดอร์นี้")
    original = target.read_text()
    if len(original) > max_chars or re.search("^```", original, re.MULTILINE):
        raise SystemExit(f"{file} ยาวเกิน {max_chars:,} ตัวอักษร หรือมีบรรทัดที่ขึ้นต้นด้วย ``` เวอร์ชันนี้ยังแก้ไม่ได้")
    command = shlex.split(test)
    file = str(target.relative_to(root))
    STATE.mkdir(mode=0o700, exist_ok=True)
    key = hashlib.sha256(json.dumps([str(target), test, original]).encode()).hexdigest()[:16]
    checkpoint = STATE / f"{key}.json"
    state = {"rounds": 0, "seconds": 0, "code": original}
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        print(f"ทำต่อจากที่ค้างไว้ (ใช้ไปแล้ว {state['rounds']} รอบ)")
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder).resolve() / "work"
        # -c: the copy shares its data with the original until one changes, -p: cargo compares times
        subprocess.run(["cp", "-Rcp", root, work], check=True)
        passed = search(work, file, command, original, state, checkpoint, max_rounds, max_seconds, model, max_chars)
    if not passed:
        checkpoint.unlink(missing_ok=True)
        print(f"ยังแก้ไม่สำเร็จใน {state['rounds']} รอบ ไฟล์ของคุณไม่ถูกแก้")
        return 1
    if state["code"] == original:
        print("เทสต์ผ่านหมดอยู่แล้ว ไม่มีอะไรให้แก้")
        return 0
    lines = [text.splitlines(keepends=True) for text in (original, state["code"])]
    print("".join(difflib.unified_diff(*lines, file, file)))
    try:
        answer = input("ใช้การแก้ไขนี้ไหม? [y/N] ")
    except EOFError:
        print("\nไม่มีใครตอบ ไฟล์ของคุณไม่ถูกแก้ สั่งคำสั่งเดิมอีกครั้งเพื่อดูการแก้ไขนี้")
        return 1
    checkpoint.unlink(missing_ok=True)
    if answer.strip().lower() != "y":
        print("ไม่ได้แก้ไฟล์")
        return 1
    if target.read_text() != original:
        print(f"{file} ถูกแก้ระหว่างที่ AIDos ทำงาน จึงไม่เขียนทับ")
        return 1
    replace(target, state["code"])
    print(f"แก้ {file} แล้ว")
    return 0


def main():
    parser = argparse.ArgumentParser(prog="aidos")
    run = parser.add_subparsers(dest="command", required=True).add_parser("run", help="แก้ไฟล์จนเทสต์ผ่าน")
    run.add_argument("--file", required=True, help="ไฟล์ Python หรือ Rust ที่มีบั๊ก")
    run.add_argument("--test", required=True, help='คำสั่งเทสต์ เช่น "python3 -m unittest" หรือ "cargo test"')
    run.add_argument("--rounds", type=int, default=8)
    run.add_argument("--seconds", type=int, default=300)
    run.add_argument("--local", action="store_true", help="ใช้โมเดลในเครื่อง โค้ดไม่ออกนอกเครื่อง แต่ผิดบ่อยกว่ามาก")
    options = parser.parse_args()
    root, home = Path.cwd().resolve(), Path.home().resolve()
    if home.is_relative_to(root):
        raise SystemExit("ให้รันในโฟลเดอร์โปรเจกต์ ไม่ใช่โฟลเดอร์ home")
    for tool in ("sandbox-exec", *(("llama-server", "ollama") if options.local else ("claude",))):
        if not shutil.which(tool):
            raise SystemExit(f"ไม่พบ {tool} ในเครื่อง")
    tool = shlex.split(options.test)[0]
    if not step.is_cargo([tool]) and Path(shutil.which(tool) or root / tool).resolve().is_relative_to(home):
        raise SystemExit(f"{tool} อยู่ในโฟลเดอร์ home ซึ่ง sandbox ไม่ให้อ่าน ใช้ Python ของ Homebrew แทน")
    print("AIDos โดย Barbatos")
    if options.local:
        model, max_chars = local_model(bench.model_server(CONTEXT)), LOCAL_MAX_CHARS
    else:
        model, max_chars = contextlib.nullcontext(ask_claude), MAX_CHARS
        print(f"ใช้ Claude Opus: {options.file} กับเทสต์ที่ไม่ผ่านจะถูกส่งไปที่ Anthropic (ไม่อยากส่งให้ใส่ --local)")
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # do not leave the model running
    try:
        sys.exit(fix(root, options.file, options.test, options.rounds, options.seconds, model, max_chars))
    except KeyboardInterrupt:
        sys.exit("\nหยุดแล้ว ไฟล์ของคุณไม่ถูกแก้ สั่งคำสั่งเดิมอีกครั้งเพื่อทำต่อ")


if __name__ == "__main__":
    main()
