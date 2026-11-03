#!/usr/bin/env python3
"""End-of-turn drift check: a Claude Code Stop hook (.claude/settings.json).

When a turn ends, this compares the working tree with the tree it saw at its last check and
collects the names whose meaning may have moved: every changed file's name, every identifier
in backticks on a changed line, every function or class a changed Python line sits in, the
quoted names and module-level assignments on a changed Python line, and every YAML key on a
changed line. It then lists each line elsewhere in the repo that names
one of them, and blocks the turn once so that each line is checked against the change.

Search rules, to keep the list short enough to read:

* A file name (`pilot.yaml`) is matched anywhere, commands in code blocks included.
* An identifier with an underscore or a dot (`per_doubling`) is matched as a word outside
  Python files. Any other identifier (`seeds`) is matched only inside backticks.
* In Python files a name is matched only inside backticks or quotes: docstrings, comments and
  string keys such as a table's column or row names, not plain code.
* A name on more than `COMMON` lines is reported by count, not listed.
* Lines the change itself added are not listed.
* A name the edit only carried over from the old line to the new one is not searched; one
  it added or removed is. YAML keys on a changed line are always searched.
* A file name several files share (`README.md`) is matched by the changed file's path.
* A plain identifier shorter than five letters is not searched.

The tree it last saw is kept as a git tree object named in `.git/drift-check.json`, so
commits made during a turn are still compared against the state before it. Standard library
only; run from anywhere inside the repo.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

#: A name on more lines than this is reported by count only.
COMMON = 40
#: At most this many located lines are written out.
MAX_LINES = 60
#: Never searched: generated or binary-like files.
SKIP_FILES = ("uv.lock",)

TICKED = re.compile(r"`([^`\s]{3,80})`")
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
YAML_KEY = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:")
QUOTED = re.compile(r"[\"']([A-Za-z_][A-Za-z0-9]*_[A-Za-z0-9_]*)[\"']")
ASSIGNED = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=]+)?=")
PY_DEF = re.compile(r"^\s*(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def git(*args: str, env: dict | None = None) -> str:
    done = subprocess.run(["git", *args], capture_output=True, text=True, env=env)
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout


def snapshot(git_dir: Path) -> str:
    """The working tree, untracked files included and ignored ones not, as a tree object."""
    index = git_dir / "drift-check.index"
    env = {**os.environ, "GIT_INDEX_FILE": str(index)}
    try:
        git("read-tree", "HEAD", env=env)
        git("add", "-A", env=env)
        return git("write-tree", env=env).strip()
    finally:
        index.unlink(missing_ok=True)


def changes(old: str, new: str) -> dict[str, dict]:
    """Per changed path: the lines added (number and text) and the lines removed (text)."""
    out: dict[str, dict] = {}
    path, line = None, 0
    for raw in git("diff", "-U0", "--no-color", "--no-ext-diff", old, new).splitlines():
        if raw.startswith("diff --git "):
            path = raw.split(" b/", 1)[1]
            out[path] = {"added": {}, "removed": [], "new": False}
        elif raw.startswith("new file") and path:
            out[path]["new"] = True
        elif raw.startswith(
            (
                "+++",
                "---",
                "index ",
                "new file",
                "deleted file",
                "similarity",
                "rename ",
                "Binary files",
            )
        ):
            continue
        elif (m := HUNK.match(raw)) and path:
            line = int(m.group(1))
        elif raw.startswith("+") and path:
            out[path]["added"][line] = raw[1:]
            line += 1
        elif raw.startswith("-") and path:
            out[path]["removed"].append(raw[1:])
    return out


def enclosing_defs(path: str, lines: list[int]) -> set[str]:
    """The function or class each changed line of a Python file sits in."""
    try:
        text = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return set()
    names = set()
    for number in lines:
        for i in range(min(number, len(text)) - 1, -1, -1):
            if m := PY_DEF.match(text[i]):
                names.add(m.group(1))
                break
    return names


def names_from(change: dict[str, dict]) -> dict[str, set[str]]:
    """Each name to search for, with the changed files it came from."""
    found: dict[str, set[str]] = {}

    def add(name: str, source: str) -> None:
        plain = IDENT.fullmatch(name) and "_" not in name
        if len(name) >= (5 if plain else 4) and not name.startswith("__"):
            found.setdefault(name, set()).add(source)

    def tokens(line: str, path: str) -> list[str]:
        out = []
        for token in TICKED.findall(line):
            token = token.rstrip("()").rstrip(",.:;")
            if "/" in token:
                out.append(Path(token).name)
            elif parts := IDENT.findall(token):
                out.append(parts[-1] if "." in token else token)
        if path.endswith(".py"):
            out += QUOTED.findall(line)
        return out

    for path, delta in change.items():
        add(Path(path).name, path)
        if delta["new"]:
            continue  # nothing can name what a new file adds, except the new lines themselves
        added = [t for line in delta["added"].values() for t in tokens(line, path)]
        removed = [t for line in delta["removed"] for t in tokens(line, path)]
        # A name the edit only carried over did not move; one it added or removed may have.
        for token in set(added) | set(removed):
            if added.count(token) != removed.count(token):
                add(token, path)
        for line in list(delta["added"].values()) + delta["removed"]:
            if path.endswith((".yaml", ".yml")) and (m := YAML_KEY.match(line)):
                add(m.group(1), path)
            if path.endswith(".py") and (m := ASSIGNED.match(line)):
                add(m.group(1), path)
        if path.endswith(".py"):
            for name in enclosing_defs(path, list(delta["added"])):
                add(name, path)
    return {n: s for n, s in found.items() if IDENT.fullmatch(n) or "." in n}


def locate(name: str, tracked: list[str], sources: set[str]) -> list[tuple[str, int, str]]:
    """Lines that name `name`, under the search rules of the module docstring."""
    is_file = "." in name and not IDENT.fullmatch(name)
    distinct = is_file or "_" in name
    word = re.escape(name)
    ticked = re.compile(rf"`[^`]*\b{word}\b[^`]*`")
    quoted = re.compile(rf"[\"']{word}[\"']")
    plain = re.compile(rf"\b{word}\b")
    if is_file:
        shared = sum(Path(p).name == name for p in tracked) > 1
        paths = sorted(p for p in sources if Path(p).name == name)
        # A name several files share (`README.md`) is matched by the changed file's path.
        plain = re.compile(
            word
            if not shared or not paths
            else "|".join(rf"(?<![\w/.-]){re.escape(p)}" for p in paths)
        )
    done = subprocess.run(
        ["git", "grep", "--untracked", "-n", "-I", "-F", "-e", name],
        capture_output=True,
        text=True,
    )
    hits = []
    for raw in done.stdout.splitlines():
        path, number, text = raw.split(":", 2)
        if Path(path).name in SKIP_FILES:
            continue
        if path.endswith(".py"):
            if not (ticked.search(text) or quoted.search(text)):
                continue
        elif not distinct:
            if not ticked.search(text):
                continue
        elif not plain.search(text):
            continue
        hits.append((path, int(number), text.strip()))
    return hits


def main() -> int:
    payload = json.loads(sys.stdin.read() or "{}")
    if payload.get("stop_hook_active"):
        return 0
    os.chdir(payload.get("cwd") or os.getcwd())
    root = Path(git("rev-parse", "--show-toplevel").strip())
    os.chdir(root)
    git_dir = Path(git("rev-parse", "--absolute-git-dir").strip())
    state_file = git_dir / "drift-check.json"
    try:
        old = json.loads(state_file.read_text())["tree"]
        git("cat-file", "-e", old)
    except (OSError, ValueError, KeyError, RuntimeError):
        old = git("rev-parse", "HEAD^{tree}").strip()
    new = snapshot(git_dir)
    state_file.write_text(json.dumps({"tree": new}))
    if new == old:
        return 0

    change = changes(old, new)
    fresh = {(p, n) for p, d in change.items() for n in d["added"]}
    listed, common = [], []
    tracked = git("ls-files").splitlines()
    for name, sources in sorted(names_from(change).items()):
        hits = [h for h in locate(name, tracked, sources) if (h[0], h[1]) not in fresh]
        if not hits:
            continue
        if len(hits) > COMMON:
            common.append(f"`{name}` ({len(hits)} lines)")
            continue
        listed.append((name, sorted(sources), hits))
    if not listed and not common:
        return 0

    out = [
        "Drift check. Since the last check these files changed: " + ", ".join(sorted(change)) + ".",
        "Each line below names something the change touched. Check that it still holds, fix "
        "the ones that do not, and say what you checked. Then finish.",
    ]
    shown, unshown = 0, []
    for name, sources, hits in listed:
        if shown >= MAX_LINES:
            unshown.append(f"`{name}` ({len(hits)})")
            continue
        out.append(f"\n`{name}` (changed in {', '.join(sources)}):")
        for path, number, text in hits[: MAX_LINES - shown]:
            out.append(f"  {path}:{number}: {text[:160]}")
        if len(hits) > MAX_LINES - shown:
            out.append(f"  ... {len(hits) - (MAX_LINES - shown)} more")
        shown += min(len(hits), MAX_LINES - shown)
    if unshown:
        out.append("\nNot shown, search for these too: " + ", ".join(unshown) + ".")
    if common:
        out.append("\nToo common to list, search by meaning: " + ", ".join(common) + ".")
    print(json.dumps({"decision": "block", "reason": "\n".join(out)}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # a broken check must not trap the session
        print(json.dumps({"systemMessage": f"drift check failed: {error}"}))
        sys.exit(0)
