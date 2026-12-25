"""One agent step: show the model the code and the failing tests, save its fix, run the tests.

All state is in the work directory, so a step can be killed at any point.
"""

import json
import os
import re
import resource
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

# What stays the same comes first: the server only reads a prompt from its first change on.
PROMPT = """Fix the bug in {file} so that all tests pass.
Reply with the complete new {file} in one ```python code block.

{tests}

{file}:
```python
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

# the last line of unittest or pytest
PASSED = re.compile(r"^OK\b|\b\d+ passed\b")


# shortcut: memory is not limited (macOS ignores RLIMIT_AS), run in a VM before using untrusted tasks
def limit_resources():
    resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000, 1_000_000))


def run_command(workdir, command, timeout_s=TEST_TIMEOUT_S):
    """Runs unittest or pytest in the sandbox. Returns (passed, output)."""
    with tempfile.TemporaryDirectory() as scratch, tempfile.TemporaryFile() as out:
        # tests may write temporary files, but not in the project
        sandbox = f'{SANDBOX}(allow file-write* (subpath "{Path(scratch).resolve()}"))'
        env = {"PATH": os.environ["PATH"], "TMPDIR": scratch}
        env |= {"PYTHONDONTWRITEBYTECODE": "1", "PYTEST_ADDOPTS": "-p no:cacheprovider"}
        try:
            code = subprocess.run(
                ["sandbox-exec", "-p", sandbox, *command], cwd=workdir, env=env,
                stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                timeout=timeout_s, preexec_fn=limit_resources,
            ).returncode
        except subprocess.TimeoutExpired:
            return False, f"timed out after {timeout_s}s"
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
    blocks = "\n\n".join(f"{name}:\n```python\n{text}\n```" for name, text in tests.items())
    return PROMPT.format(file=file, code=code, tests=blocks, output=output)


def answer(reply):
    return reply["choices"][0]["message"]["content"]


def read_code(text):
    """The code in the model's answer, or None."""
    match = re.search(r"```python\n(.*?)```", text, re.DOTALL)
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
