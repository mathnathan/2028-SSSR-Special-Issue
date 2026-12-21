#!/usr/bin/env python3
"""Writing check: a Claude Code hook for the words `.claude/rules/writing.md` never writes.

Rebuilt 2026-12-21 from two session summaries. The original script was not recovered, so
the events it runs on, the files it counts as prose and whether it blocks are a proposal,
not a record. Replace this file with the original when the desktop's branch is pushed.

One script serves three events and reads the event's name from its input:

* `Stop`: checks the reply that ends the turn, and blocks the turn once so it is reworded.
* `PostToolUse` on `Write` or `Edit`: checks the text just written to a prose file. It
  checks the new text only, never the rest of the file, so a word that was there before
  the edit is not charged to it.
* `UserPromptSubmit`: prints the guide's five rules as a reminder.

The words and the rules are read from the guide, under "Words never written" and "The five
rules", so the guide and this check cannot disagree. A word is matched whole, in either
case, with or without a final "s". In Markdown and in a reply, text in code type is exempt.
In HTML nothing is exempt.

Standard library only; run from anywhere inside the repo.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[1] / "rules" / "writing.md"
#: Files whose text is checked when written. Everything else is left alone.
PROSE = (".md", ".html", ".htm", ".txt")
#: At most this many located lines are written out.
MAX_LINES = 20

FENCE = re.compile(r"^(```|~~~).*?^\1[^\n]*$", re.S | re.M)
TICKED = re.compile(r"`[^`\n]*`")


def section(heading: str) -> str:
    """The guide's text under one `## ` heading, comments left out."""
    text = re.sub(r"<!--.*?-->", "", GUIDE.read_text(encoding="utf-8"), flags=re.S)
    found = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    if not found:
        raise RuntimeError(f'{GUIDE.name} has no "{heading}" section')
    return found.group(1).strip()


def never_written() -> re.Pattern[str]:
    words = [w.strip() for w in re.split(r"[,\n]", section("Words never written")) if w.strip()]
    if not words:
        raise RuntimeError(f'{GUIDE.name} lists no words under "Words never written"')
    return re.compile("|".join(rf"\b{re.escape(w)}s?\b" for w in words), re.I)


def blank(match: re.Match[str]) -> str:
    """The same text with every character but the line breaks blanked, to keep line numbers."""
    return re.sub(r"[^\n]", " ", match.group(0))


def hits(text: str, markdown: bool) -> list[tuple[int, str, str]]:
    """Each use of a word never written: line number, the word, the line."""
    checked = TICKED.sub(blank, FENCE.sub(blank, text)) if markdown else text
    pattern, lines, out = never_written(), text.splitlines(), []
    for number, line in enumerate(checked.splitlines(), 1):
        for found in pattern.finditer(line):
            out.append((number, found.group(0), lines[number - 1].strip()))
    return out


def last_reply(payload: dict) -> str:
    """The reply that ends the turn: from the hook's input, or else from the transcript."""
    if isinstance(payload.get("last_assistant_message"), str):
        return payload["last_assistant_message"]
    reply = ""
    try:
        with open(payload["transcript_path"], encoding="utf-8") as transcript:
            for raw in transcript:
                entry = json.loads(raw)
                if entry.get("type") != "assistant":
                    continue
                parts = entry.get("message", {}).get("content", [])
                text = "\n".join(p.get("text", "") for p in parts if p.get("type") == "text")
                reply = text or reply
    except (OSError, KeyError, ValueError):
        return ""
    return reply


def report(found: list[tuple[int, str, str]], where: str) -> str:
    out = [
        f"Writing check. {where} uses a word the writing guide never writes "
        "(.claude/rules/writing.md). Reword each line below, or put the word in code type "
        "if it names something in the code."
    ]
    for number, word, line in found[:MAX_LINES]:
        out.append(f'  line {number}: "{word}": {line[:140]}')
    if len(found) > MAX_LINES:
        out.append(f"  ... {len(found) - MAX_LINES} more")
    return "\n".join(out)


def main() -> int:
    payload = json.loads(sys.stdin.read() or "{}")
    event = payload.get("hook_event_name")

    if event == "UserPromptSubmit":
        print("Writing guide (.claude/rules/writing.md). " + section("The five rules"))
        return 0

    if event == "Stop":
        if payload.get("stop_hook_active"):
            return 0
        found, where = hits(last_reply(payload), markdown=True), "The reply"
    elif event == "PostToolUse":
        given = payload.get("tool_input", {})
        path = str(given.get("file_path", ""))
        if not path.lower().endswith(PROSE):
            return 0
        text = given.get("content") or given.get("new_string") or ""
        found, where = (
            hits(text, markdown=path.lower().endswith(".md")),
            f"The text written to {path}",
        )
    else:
        return 0

    if found:
        print(json.dumps({"decision": "block", "reason": report(found, where)}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # a broken check must not trap the session
        print(json.dumps({"systemMessage": f"writing check failed: {error}"}))
        sys.exit(0)
