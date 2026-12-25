"""One agent step: show the model the code and the failing tests, save its fix, run the tests.

All state is in the work directory, so a step can be killed at any point.
"""

import json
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
PROMPT = """Fix the bug in solution.py so that all tests pass.
Reply with the complete new solution.py in one ```python code block.

test_solution.py:
```python
{tests}
```

solution.py:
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
NOISE = re.compile(r'^(?:={70}|-{70}|Traceback .*|  File "test_solution\.py".*|[ ~^]*)\n', re.MULTILINE)


# shortcut: memory is not limited (macOS ignores RLIMIT_AS), run in a VM before using untrusted tasks
def limit_resources():
    resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000, 1_000_000))


def run_tests(workdir):
    """Returns (passed, output)."""
    command = ["sandbox-exec", "-p", SANDBOX, sys.executable, "-B", "-m", "unittest", "test_solution"]
    with tempfile.TemporaryFile() as out:
        try:
            code = subprocess.run(
                command, cwd=workdir, env={}, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                timeout=TEST_TIMEOUT_S, preexec_fn=limit_resources,
            ).returncode
        except subprocess.TimeoutExpired:
            return False, f"timed out after {TEST_TIMEOUT_S}s"
        out.seek(0)
        output = out.read().decode(errors="replace")
    # the exit code alone can be faked by code that exits early
    passed = code == 0 and output.rstrip().endswith("OK")
    # paths and timings differ per run and would give the arms different prompts
    output = output.replace(f"{workdir}/", "")
    output = re.sub(r" in \d+\.\d+s", "", output)
    return passed, NOISE.sub("", DIFF.sub("", output))[-4000:]


def ask_model(url, model, seed, prompt, first):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "seed": seed,
        "temperature": 0.7,
        "max_tokens": 2048,
        # a run may reuse its own prompts, but not those of the other arm
        "cache_prompt": not first,
    }
    request = urllib.request.Request(
        f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request) as response:
        return json.load(response)


def main():
    workdir, url, model, seed = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
    first = sys.argv[5] == "first"
    solution = workdir / "solution.py"
    # shortcut: the model never sees its earlier attempts, add them if it keeps repeating a mistake
    prompt = PROMPT.format(
        code=solution.read_text(),
        tests=(workdir / "test_solution.py").read_text(),
        output=run_tests(workdir)[1],
    )
    reply = ask_model(url, model, seed, prompt, first)
    if match := re.search(r"```python\n(.*?)```", reply["choices"][0]["message"]["content"], re.DOTALL):
        solution.write_text(match[1])
    passed, _ = run_tests(workdir)
    result = {
        "passed": passed,
        "answered": match is not None,
        "tokens_in": reply["usage"]["prompt_tokens"],
        "tokens_out": reply["usage"]["completion_tokens"],
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
