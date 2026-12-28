#!/usr/bin/env python3
"""Hold prose to `.claude/rules/writing.md`: three Claude Code hooks (.claude/settings.json).

    writing_check.py remind   UserPromptSubmit: print the guide's rules into the turn
    writing_check.py file     PostToolUse on Edit, Write, MultiEdit: check the text just written
    writing_check.py reply    Stop: check what was said in chat this turn

The rules and the checked words are read from the guide on every call, so the guide is their
only home: the rules are the lines between its `rules:start` and `rules:end` markers, the
words are the first column of the table under its "Words never written" heading, and the paper's
register is the first paragraph under "The manuscript". The em dash has no row in that table
because code type does not exempt it.

`file` checks only the text the tool call wrote, not the rest of the file, and only prose
files inside the repo. A listed word in code type is not reported, so identifiers stay nameable.
Every mode warns and none blocks (Nathan's ruling, 21 December 2026). Standard library only.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[1] / "rules" / "writing.md"
REPO = GUIDE.parents[2]
PROSE_SUFFIXES = {".md", ".markdown", ".txt", ".rst", ".tex", ".html", ".htm"}

EM_DASH = re.compile("\u2014|&mdash;|&#8212;|&#x2014;", re.I)

NOT_PROSE = [
    re.compile(r"```.*?```", re.S),
    re.compile(r"~~~.*?~~~", re.S),
    re.compile(r"<(script|style|code|pre)\b.*?</\1>", re.S | re.I),
    re.compile(r"`[^`\n]*`"),
    re.compile(r"\]\([^)\s]*\)"),
    re.compile(r"https?://\S+"),
    re.compile(r"<[^>\n]+>"),
]


def rules(guide: str) -> str:
    return guide.split("<!-- rules:start -->", 1)[1].split("<!-- rules:end -->", 1)[0].strip()


def section(guide: str, heading: str) -> str:
    return guide.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0].strip()


def never_written(guide: str) -> list[tuple[str, str, str]]:
    """The rows of the guide's table of words never written: word, replacement, ruling."""
    rows = []
    for line in section(guide, "Words never written").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not line.startswith("|") or len(cells) != 3:
            continue
        if cells[0] == "Word" or set(cells[0]) <= {"-", ":"}:
            continue
        rows.append((cells[0], cells[1], cells[2]))
    if not rows:
        raise ValueError(f"no rows under 'Words never written' in {GUIDE}")
    return rows


def prose(text: str) -> str:
    for pattern in NOT_PROSE:
        text = pattern.sub(" ", text)
    return text


def findings(text: str, rows: list[tuple[str, str, str]]) -> list[str]:
    """One entry per row whose word appears in the prose of `text`, with where it appears, and
    one for an em dash anywhere in it."""

    def entry(what: str, matches: Iterator[re.Match[str]], within: str) -> list[str]:
        seen: list[str] = []
        for match in matches:
            start = within.rfind("\n", 0, match.start()) + 1
            end = within.find("\n", match.end())
            line = " ".join(within[start : end if end != -1 else None].split())[:160]
            if line not in seen:
                seen.append(line)
        if not seen:
            return []
        shown = "\n".join(f"    > {line}" for line in seen[:5])
        more = f"\n    ... and {len(seen) - 5} more lines" if len(seen) > 5 else ""
        return [f"  {what}\n{shown}{more}"]

    checked = prose(text)
    out = []
    for word, instead, ruling in rows:
        # The plural counts; a longer word that merely contains this one does not. A phrase
        # may be broken across lines, so the search runs over the text, not line by line.
        pattern = re.compile(
            r"(?<![\w'-])" + r"\s+".join(map(re.escape, word.split())) + r"s?(?![\w-])", re.I
        )
        out += entry(f'"{word}": write {instead}. ({ruling})', pattern.finditer(checked), checked)
    dash = "an em dash: use a comma, a colon, parentheses or a second sentence."
    return out + entry(dash, EM_DASH.finditer(text), text)


def written_text(tool_input: dict) -> str:
    parts = [tool_input.get("content"), tool_input.get("new_string")]
    parts += [edit.get("new_string") for edit in tool_input.get("edits") or []]
    return "\n".join(part for part in parts if isinstance(part, str))


def said_this_turn(payload: dict) -> str:
    """Every text block the assistant wrote since the user's last prompt."""
    said: list[str] = []
    transcript = payload.get("transcript_path")
    if transcript and Path(transcript).is_file():
        for raw in Path(transcript).read_text().splitlines():
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            if row.get("isSidechain") or row.get("type") not in ("user", "assistant"):
                continue
            content = (row.get("message") or {}).get("content")
            blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
            if row["type"] == "user":
                # A user row holding only tool results is the middle of a turn, not a prompt.
                if any(isinstance(b, dict) and b.get("type") == "text" for b in blocks):
                    said = []
                continue
            said += [
                b["text"]
                for b in blocks
                if isinstance(b, dict)
                and b.get("type") == "text"
                and isinstance(b.get("text"), str)
            ]
    # The closing message may not have reached the transcript file when Stop fires.
    last = payload.get("last_assistant_message")
    if isinstance(last, str) and last not in said:
        said.append(last)
    return "\n".join(said)


def main(mode: str) -> int:
    payload = json.loads(sys.stdin.read() or "{}")
    guide = GUIDE.read_text()

    if mode == "remind":
        print(
            "Writing guide for this repo (.claude/rules/writing.md). It governs every sentence "
            "of this turn: the reply, documents, comments and commit messages. In this repo it "
            "outranks any more general instruction about style.\n\n"
            + rules(guide)
            + "\n\nThe manuscript: "
            + section(guide, "The manuscript").split("\n\n", 1)[0]
        )
        return 0

    rows = never_written(guide)

    if mode == "file":
        tool_input = payload.get("tool_input") or {}
        path = Path(tool_input.get("file_path") or "").resolve()
        if path.suffix.lower() not in PROSE_SUFFIXES or path == GUIDE or REPO not in path.parents:
            return 0
        found = findings(written_text(tool_input), rows)
        if found:
            warning = (
                f"Writing check on {path.relative_to(REPO)}. The text just written has something "
                "the guide (.claude/rules/writing.md) says is never written. Rewrite each, "
                "unless the ruling beside it allows this use:\n" + "\n".join(found)
            )
            context = {"hookEventName": "PostToolUse", "additionalContext": warning}
            print(json.dumps({"systemMessage": warning, "hookSpecificOutput": context}))
        return 0

    if mode == "reply":
        if payload.get("stop_hook_active"):
            return 0
        found = findings(said_this_turn(payload), rows)
        if found:
            warning = (
                "Writing check on this turn's replies. They have something the guide "
                "(.claude/rules/writing.md) says is never written:\n" + "\n".join(found)
            )
            print(json.dumps({"systemMessage": warning}))
        return 0

    raise ValueError(f"unknown mode {mode!r}")


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else ""))
    except Exception as error:  # a broken check must not trap the session
        print(json.dumps({"systemMessage": f"writing check failed: {error}"}))
        sys.exit(0)
