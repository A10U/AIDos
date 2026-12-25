"""One agent step: show the model the code and the failing tests, save its fix, run the tests.

All state is in the work directory, so a step can be killed at any point.
"""

import contextlib
import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

TEST_TIMEOUT_S = 10

# The code under test was written by a model: it may read the system's Python, but
# not the home folder, and may not write, use the network or start processes.
SANDBOX = f"""
(version 1)
(deny default)
(allow file-read* sysctl-read process-exec*)
(deny file-read* (subpath "{Path.home()}") (subpath "/Volumes"))
(allow file-write-data (literal "/dev/null"))
"""

# cargo starts the compiler and the tests, reads its own folders and writes only target and Cargo.lock
CARGO_HOME = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")).resolve()
RUSTUP_HOME = Path(os.environ.get("RUSTUP_HOME", Path.home() / ".rustup")).resolve()
CARGO_SANDBOX = f"""
(allow process-fork)
(allow file-read* (subpath "{CARGO_HOME}") (subpath "{RUSTUP_HOME}"))
; cargo asks where its folder really is, which needs a look at every folder above it, not in them
(allow file-read-metadata {" ".join(f'(literal "{folder}")' for folder in CARGO_HOME.parents)})
(deny file-read* (literal "{CARGO_HOME}/credentials.toml") (literal "{CARGO_HOME}/credentials"))
"""

# What stays the same comes first: the server only reads a prompt from its first change on.
PROMPT = """Fix the bug in {file} so that all tests pass.
Reply with the complete new {file} in one ```{language} code block.

{tests}

{file}:
```{language}
{code}
```

Test output:
```
{output}
```
"""


# Reading the prompt takes about as long as writing a short answer, so leave out what the model
# does not need: rulers, markers, the test's own line numbers and unittest's long explanations.
DIFF = re.compile(r"\n\nFirst differing .*?(?=\n(?:={70}|-{70})\n)", re.DOTALL)
NOISE = re.compile(r'^(?:={70}|-{70}|Traceback .*|  File "(?:\S*/)?test_\w+\.py".*|[ ~^]*)\n', re.MULTILINE)

# the last line of unittest, pytest or cargo test
PASSED = re.compile(r"^OK\b|\b\d+ passed\b")


# shortcut: memory is not limited (macOS ignores RLIMIT_AS), run in a VM before using untrusted tasks
def limit_resources():
    resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000, 1_000_000))


def limit_cargo():
    resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000_000, 1_000_000_000))  # programs are large


def is_cargo(command):
    return Path(command[0]).name == "cargo"


def run_command(workdir, command, timeout_s=TEST_TIMEOUT_S):
    """Runs unittest, pytest or cargo test in the sandbox. Returns (passed, output)."""
    with tempfile.TemporaryDirectory() as scratch, tempfile.TemporaryFile() as out:
        # tests may write temporary files, but not in the project
        sandbox = f'{SANDBOX}(allow file-write* (subpath "{Path(scratch).resolve()}"))'
        env = {"PATH": os.environ["PATH"], "TMPDIR": scratch}
        env |= {"PYTHONDONTWRITEBYTECODE": "1", "PYTEST_ADDOPTS": "-p no:cacheprovider"}
        cargo = is_cargo(command)
        if cargo:
            target = Path(workdir).resolve() / "target"
            target.mkdir(exist_ok=True)
            lock = target.with_name("Cargo.lock")
            sandbox += f'{CARGO_SANDBOX}(allow file-write* (subpath "{target}") (literal "{lock}"))'
            env |= {"CARGO_HOME": str(CARGO_HOME), "RUSTUP_HOME": str(RUSTUP_HOME)}
            env |= {"CARGO_TARGET_DIR": str(target), "CARGO_NET_OFFLINE": "true"}
            command = [shutil.which(command[0]) or command[0], *command[1:]]
        proc = subprocess.Popen(
            ["sandbox-exec", "-p", sandbox, *command], cwd=workdir, env=env,
            stdin=subprocess.DEVNULL, stdout=out, stderr=out,
            preexec_fn=limit_cargo if cargo else limit_resources, start_new_session=cargo,
        )
        try:
            code = proc.wait(timeout_s)
        except subprocess.TimeoutExpired:
            return False, f"timed out after {timeout_s}s"
        finally:
            if cargo:  # the tests are children of cargo and would live on
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
            proc.kill()
            proc.wait()
        out.seek(0)
        output = out.read().decode(errors="replace")
    # the exit code alone can be faked by code that exits early
    passed = code == 0 and PASSED.search(output.rstrip().rpartition("\n")[2]) is not None
    # paths and timings differ per run and would give the arms different prompts
    return passed, re.sub(r" in \d+\.\d+s", "", output.replace(f"{workdir}/", ""))


def shorten(output):
    return NOISE.sub("", DIFF.sub("", output))[-4000:]


def run_tests(workdir):
    """Returns (passed, output for the model)."""
    passed, output = run_command(workdir, [sys.executable, "-m", "unittest", "test_solution"])
    return passed, shorten(output)


def make_prompt(file, code, tests, output):
    """tests: the text of each test file by its name."""
    language = "rust" if file.endswith(".rs") else "python"
    blocks = "\n\n".join(f"{name}:\n```{language}\n{text}\n```" for name, text in tests.items())
    return PROMPT.format(file=file, language=language, code=code, tests=blocks, output=output)


def answer(reply):
    return reply["choices"][0]["message"]["content"]


def read_code(text):
    """The code in the model's answer, or None."""
    match = re.search(r"```(?:python|rust)\n(.*?)^```", text, re.DOTALL | re.MULTILINE)
    return match and match[1]


def ask_model(url, model, seed, prompt, first, max_tokens=2048, timeout_s=None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "seed": seed,
        "temperature": 0.7,
        "max_tokens": max_tokens,
        # a run may reuse its own prompts, but not those of the other arm
        "cache_prompt": not first,
    }
    request = urllib.request.Request(
        f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return json.load(response)


def main():
    workdir, url, model, seed = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
    first = sys.argv[5] == "first"
    solution = workdir / "solution.py"
    # shortcut: the model never sees its earlier attempts, add them if it keeps repeating a mistake
    tests = {"test_solution.py": (workdir / "test_solution.py").read_text()}
    prompt = make_prompt("solution.py", solution.read_text(), tests, run_tests(workdir)[1])
    reply = ask_model(url, model, seed, prompt, first)
    if code := read_code(answer(reply)):
        solution.write_text(code)
    passed, _ = run_tests(workdir)
    result = {
        "passed": passed,
        "answered": bool(code),
        "tokens_in": reply["usage"]["prompt_tokens"],
        "tokens_out": reply["usage"]["completion_tokens"],
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
