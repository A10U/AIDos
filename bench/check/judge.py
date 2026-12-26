#!/usr/bin/env python3
"""Are the other findings of race.py worth fixing? Claude Opus judges them without knowing who found them.

    python3 judge.py           reads /tmp/aidos-bugs/results.jsonl, at most 5 findings per bug and way. This cost about $2
"""

import ast
import collections
import json
import random
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bugs import HERE, WORK, folder
from race import ask, new_test, results

ARMS = ("claude_code", "aidos_check")
QUESTION = """Classify each report:
- real: the code breaks something it clearly promises or needs, for an input that can really occur, and you would merge a fix
- minor: true, but the input is so unlikely or the effect so small that you would not bother
- wrong: the test expects something the code never promised, or fails for another reason
Reply with one line per report, nothing else: <number> <real|minor|wrong> <reason in at most 15 words>"""


def only(text, name):
    """The test file without its other tests."""
    parts = []
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test") and node.name != name:
            continue
        first = min([node.lineno, *(decorator.lineno for decorator in getattr(node, "decorator_list", []))])
        parts.append("\n".join(text.splitlines()[first - 1 : node.end_lineno]))
    return "\n".join(parts)


def judge(bug, rows):
    """Returns (arm, verdict) of each finding."""
    pick, reports = random.Random(bug["name"]), []
    for arm in ARMS:
        row = rows[bug["name"], arm]
        names = list(dict.fromkeys(re.split(r"\[|::", name)[0] for name in row["others"]))
        pick.shuffle(names)
        reports += [(arm, only(row["file"], name)) for name in names[:5]]
    if not reports:
        return []
    pick.shuffle(reports)
    blocks = []
    for number, (_, test) in enumerate(reports, 1):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary).resolve() / "project"
            shutil.copytree(folder(bug) / "after", project, symlinks=True)
            (project / new_test(bug)).write_text(test)
            output = results(bug, project)[1][-1800:]
        blocks.append(f"### {number}\n```python\n{test}\n```\nResult:\n```\n{output}\n```")
    source = (folder(bug) / "after" / bug["src"]).read_text()
    prompt = f"You maintain this project and are strict about bug reports.\n\n{bug['src']}:\n```python\n{source}\n```\n\n"
    answer, _ = ask(f"{prompt}Bug reports, each as a failing test:\n\n" + "\n\n".join(blocks) + f"\n\n{QUESTION}")
    verdicts = dict(re.findall(r"^\W*(\d+)\W+(real|minor|wrong)\b", answer, re.MULTILINE))
    return [(arm, verdicts.get(str(number), "no answer")) for number, (arm, _) in enumerate(reports, 1)]


def main():
    rows = {(row["bug"], row["arm"]): row for row in map(json.loads, open(WORK / "results.jsonl"))}
    bugs = [bug for bug in json.loads((HERE / "bugs.json").read_text()) if all((bug["name"], arm) in rows for arm in ARMS)]
    with ThreadPoolExecutor(8) as pool:
        verdicts = [item for found in pool.map(lambda bug: judge(bug, rows), bugs) for item in found]
    for arm in ARMS:
        print(arm, dict(collections.Counter(verdict for who, verdict in verdicts if who == arm)))


if __name__ == "__main__":
    main()
