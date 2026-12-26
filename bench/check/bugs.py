#!/usr/bin/env python3
"""Real bugs that the project's own tests miss, for race.py.

    python3 bugs.py            downloads the bugs in bugs.json into /tmp/aidos-bugs and checks each one
    python3 bugs.py find       searches GitHub for newer ones and writes found.json there

A bug counts when the project's tests pass on the old code, and the fix's tests fail on the old
code and pass on the new code. Code from other projects only runs in the sandbox of step.py.
Needs macOS, `uv`, `gh` (only to find) and a Python outside the home folder, such as Homebrew's.
"""

import collections
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import step  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/aidos-bugs").resolve()  # not in the home folder: the sandbox cannot read that
PYTHON = "/opt/homebrew/bin/python3.13"
MIN_FREE_BYTES = 11e9
MAX_CHARS = 40_000
os.environ["UV_CACHE_DIR"] = str(WORK / "uvcache")  # deleting WORK frees everything

TOOLS = "pytest pytest-asyncio pytest-mock pytest-cov hypothesis responses respx freezegun requests-mock"
TOOLS = [*TOOLS.split(), "pytest-httpx", "syrupy", "inline-snapshot", "dirty-equals"]
# gigabytes of downloads
HEAVY = "torch|jax|tensorflow|numba|vllm|transformers|pyqt|pyside|cupy|triton|spacy|onnx|opencv|scipy|scikit"
HEAVY += "|pyspark|ray|litellm|playwright|moto|polars|pyarrow|duckdb|homeassistant|sentence|gradio|streamlit"

QUERY = """query($q:String!,$c:String){search(type:ISSUE,query:$q,first:50,after:$c){
pageInfo{hasNextPage endCursor} nodes{...on PullRequest{number title mergeCommit{oid}
files(first:12){totalCount nodes{path additions deletions changeType}}
baseRepository{nameWithOwner stargazerCount diskUsage}}}}}"""


def folder(bug):
    return WORK / "bugs" / bug["name"]


def quiet(*command, **options):
    return subprocess.run(command, capture_output=True, timeout=240, **options)


def pytest(name, project, files, timeout_s=60, extra=()):
    """Returns (passed, output)."""
    python = WORK / "envs" / name / "bin" / "python"
    command = ["/usr/bin/env", f"HOME={WORK}/home", str(python), "-m", "pytest", "-q", "-o", "addopts="]
    command += ["-o", "pythonpath=src .", "--no-header", *extra, *files]
    return step.run_command(project, command, timeout_s)


def dependencies(project):
    found = []
    try:
        data = tomllib.loads((project / "pyproject.toml").read_text())
    except (OSError, ValueError):
        data = {}
    found += data.get("project", {}).get("dependencies", [])
    for groups in (data.get("project", {}).get("optional-dependencies", {}), data.get("dependency-groups", {})):
        for name, group in groups.items():
            if re.search("test|dev", name, re.IGNORECASE):
                found += [item for item in group if isinstance(item, str)]
    poetry = data.get("tool", {}).get("poetry", {})
    for group in (poetry, *poetry.get("group", {}).values()):
        found += [name for name in group.get("dependencies", {}) if name != "python"]
    for file in project.glob("*requirements*.txt"):
        lines = file.read_text(errors="replace").splitlines()
        found += [line.split("#")[0].strip() for line in lines if re.match("[A-Za-z]", line) and "://" not in line]
    return [item for item in found if "@" not in item]


def make_environment(name, project):
    """Installs the dependencies, wheels only: then no install script runs. Returns a problem or None."""
    env = WORK / "envs" / name
    if (env / "ok").exists():
        return None
    needed = dependencies(project)
    if any(re.match(HEAVY, item, re.IGNORECASE) for item in needed):
        return "heavy"
    if shutil.disk_usage(WORK).free < MIN_FREE_BYTES:
        return "disk is nearly full"
    quiet("uv", "venv", "-q", "--python", PYTHON, str(env))

    def install(*packages):
        command = ["uv", "pip", "install", "-q", "--python", str(env / "bin/python"), "--only-binary", ":all:"]
        return quiet(*command, *packages).returncode == 0

    install(*TOOLS)
    if needed and not install(*needed):
        for item in needed[:60]:
            install(item)
    (env / "ok").touch()


def download(bug):
    """The project just before and just after the fix, without its history."""
    git = folder(bug) / "git"
    git.mkdir(parents=True)
    quiet("git", "init", "-q", cwd=git)
    url = f"https://github.com/{bug['repo']}.git"
    fetch = ["git", "-c", "core.hooksPath=/dev/null", "fetch", "-q", "--depth", "2", url, bug["sha"]]
    if quiet(*fetch, cwd=git).returncode:
        return "cannot download"
    for side, revision in (("before", bug["sha"] + "^1"), ("after", bug["sha"])):
        (folder(bug) / side).mkdir()
        archive = quiet("git", "archive", revision, cwd=git)
        if archive.returncode or quiet("tar", "-x", "-C", folder(bug) / side, input=archive.stdout).returncode:
            return "cannot unpack"
    shutil.rmtree(git)


def check(bug):
    """Returns "ok", or why the bug cannot be used."""
    bug["name"] = name = f"{bug['repo'].replace('/', '__')}-{bug['n']}"
    shutil.rmtree(folder(bug), ignore_errors=True)
    if problem := download(bug):
        return problem
    before, after, mix = (folder(bug) / side for side in ("before", "after", "mix"))
    source = before / bug["src"]
    if source.is_symlink() or not source.is_file() or not 300 < len(source.read_text()) <= MAX_CHARS:
        return "size"
    bug["old"] = [test for test in bug["tests"] if (before / test).is_file()]
    new = [test for test in bug["tests"] if (after / test).is_file() and re.search(r"(^|/)test_[^/]*$|_test\.py$", test)]
    if not new or not bug["old"]:
        return "no tests"
    if problem := make_environment(name, after):
        return problem
    if not pytest(name, after, new)[0]:
        return "the fixed version fails"
    if not pytest(name, before, bug["old"])[0]:
        return "the old version fails"
    shutil.copytree(after, mix)
    shutil.copy(source, mix / bug["src"])
    passed, output = pytest(name, mix, new)
    shutil.rmtree(mix)
    if passed:
        return "the fix's tests do not show the bug"
    if not re.search(r"\d+ failed", output) or re.search(
        r"\d+ error|ImportError|has no attribute|unexpected keyword|cannot import", output
    ):
        return "the fix adds something new"
    return "ok"


def prepare(bug):
    try:
        result = check(bug)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        result = type(error).__name__
    if result != "ok":
        shutil.rmtree(folder(bug), ignore_errors=True)
        shutil.rmtree(WORK / "envs" / bug["name"], ignore_errors=True)
    print(f"{result:<36} {bug['name']}", flush=True)
    return result


def is_test(path):
    return re.search(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$", path) is not None


def search(day):
    """Merged fixes of one day that change one source file and its tests, in projects with 30 stars or more."""
    found, cursor = [], None
    for _ in range(6):
        query = f"is:pr is:merged language:Python fix in:title merged:{day} sort:reactions-desc"
        command = ["gh", "api", "graphql", "-f", f"query={QUERY}", "-f", f"q={query}"]
        reply = quiet(*command, *(["-f", f"c={cursor}"] if cursor else []))
        if reply.returncode:
            break
        page = json.loads(reply.stdout)["data"]["search"]
        for pull in page["nodes"]:
            if not pull or not pull.get("mergeCommit") or not pull["files"] or pull["files"]["totalCount"] > 8:
                continue
            files, repo = pull["files"]["nodes"], pull["baseRepository"]
            sources = [file for file in files if file["path"].endswith(".py") and not is_test(file["path"])]
            tests = [file["path"] for file in files if file["path"].endswith(".py") and is_test(file["path"])]
            known = (".py", ".md", ".rst", ".txt", ".toml", ".lock", ".yml")
            if len(sources) != 1 or not tests or not all(file["path"].endswith(known) for file in files):
                continue
            source = sources[0]
            if source["changeType"] != "MODIFIED" or source["additions"] + source["deletions"] > 60:
                continue
            if repo["stargazerCount"] >= 30 and repo["diskUsage"] < 80_000:
                bug = {"repo": repo["nameWithOwner"], "n": pull["number"], "title": pull["title"]}
                found.append(bug | {"sha": pull["mergeCommit"]["oid"], "src": source["path"], "tests": tests})
        cursor = page["pageInfo"]["endCursor"]
        if not page["pageInfo"]["hasNextPage"]:
            break
    return found


def main():
    (WORK / "home").mkdir(parents=True, exist_ok=True)
    find = sys.argv[1:] == ["find"]
    if find:
        days = [str(datetime.date.today() - datetime.timedelta(back)) for back in range(55)]
        with ThreadPoolExecutor(5) as pool:
            everything = [bug for day in pool.map(search, days) for bug in day]
        per_repo, bugs = collections.Counter(), []
        for bug in everything:
            per_repo[bug["repo"]] += 1
            if per_repo[bug["repo"]] <= 3:
                bugs.append(bug)
    else:
        bugs = json.loads((HERE / "bugs.json").read_text())
    with ThreadPoolExecutor(6) as pool:
        good = [bug for bug, result in zip(bugs, pool.map(prepare, bugs)) if result == "ok"]
    print(f"{len(good)} of {len(bugs)} can be used")
    if find:
        (WORK / "found.json").write_text(json.dumps(good, indent=1))


if __name__ == "__main__":
    main()
