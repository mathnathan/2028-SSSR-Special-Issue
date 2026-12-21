#!/usr/bin/env python3
"""Writing check: a Claude Code hook for what this repo's writing rules never write.

Rebuilt 2026-12-21 from two session summaries. The original script was not recovered, so
the events it runs on and the files it counts as prose are the owner's choices of that
day, not a record. Replace this file with the original when the desktop's branch is pushed.

It warns and never blocks. One script serves three events and reads the event's name
from its input (.claude/settings.json registers all three):

* `Stop`: checks the reply that ends the turn. The owner sees the warning.
* `PostToolUse` on `Write` or `Edit`: checks the text just written to a prose file. It
  checks the new text only, never the rest of the file, so a word that was there before
  the edit is not charged to it. The owner and the session both see the warning.
* `UserPromptSubmit`: gives the session the guide's five rules as a reminder, and the
  first paragraph of "The manuscript" in `.claude/rules/style.md`.

Two things are checked. The words come from `.claude/rules/writing.md`, under "Words
never written", and the five rules from "The five rules", so the guide and this check
cannot disagree. A word is matched whole, in either case, with or without a final "s".
In Markdown and in a reply, a word in code type is exempt. In HTML nothing is exempt.
The em dash is the rule of `.claude/rules/style.md` and is exempt nowhere.

Standard library only; run from anywhere inside the repo.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[1] / "rules" / "writing.md"
STYLE = GUIDE.with_name("style.md")
#: Files whose text is checked when written. Everything else is left alone.
PROSE = (".md", ".html", ".htm", ".txt")
#: At most this many located lines are written out.
MAX_LINES = 20
EM_DASH = "\u2014"

FENCE = re.compile(r"^(```|~~~).*?^\1[^\n]*$", re.S | re.M)
TICKED = re.compile(r"`[^`\n]*`")


def section(heading: str, source: Path = GUIDE) -> str:
    """A rules file's text under one `## ` heading, comments left out."""
    text = re.sub(r"<!--.*?-->", "", source.read_text(encoding="utf-8"), flags=re.S)
    found = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    if not found:
        raise RuntimeError(f'{source.name} has no "{heading}" section')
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
    """Each thing never written: line number, what it is, the line."""
    outside_code = TICKED.sub(blank, FENCE.sub(blank, text)) if markdown else text
    pattern, out = never_written(), []
    for number, (line, checked) in enumerate(
        zip(text.splitlines(), outside_code.splitlines(), strict=True), 1
    ):
        found = [f'"{m.group(0)}"' for m in pattern.finditer(checked)]
        found += ["an em dash"] * line.count(EM_DASH)
        out += [(number, what, line.strip()) for what in found]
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
        f"Writing check. {where} has something this repo's writing rules never write "
        "(.claude/rules/writing.md, .claude/rules/style.md). Reword each line below. A word "
        "that names something in the code may stand in code type."
    ]
    for number, what, line in found[:MAX_LINES]:
        out.append(f"  line {number}: {what}: {line[:140]}")
    if len(found) > MAX_LINES:
        out.append(f"  ... {len(found) - MAX_LINES} more")
    return "\n".join(out)


def main() -> int:
    payload = json.loads(sys.stdin.read() or "{}")
    event = payload.get("hook_event_name")

    if event == "UserPromptSubmit":
        print("Writing guide (.claude/rules/writing.md). " + section("The five rules"))
        paper = section("The manuscript", STYLE).split("\n\n")[0].replace("\n", " ")
        print("The paper's prose (.claude/rules/style.md, The manuscript). " + paper)
    elif event == "Stop":
        if found := hits(last_reply(payload), markdown=True):
            print(json.dumps({"systemMessage": report(found, "The reply")}))
    elif event == "PostToolUse":
        given = payload.get("tool_input", {})
        path = str(given.get("file_path", ""))
        if not path.lower().endswith(PROSE):
            return 0
        text = given.get("content") or given.get("new_string") or ""
        if found := hits(text, markdown=path.lower().endswith(".md")):
            warning = report(found, f"The text written to {path}")
            context = {"hookEventName": "PostToolUse", "additionalContext": warning}
            print(json.dumps({"systemMessage": warning, "hookSpecificOutput": context}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # a broken check must not trap the session
        print(json.dumps({"systemMessage": f"writing check failed: {error}"}))
        sys.exit(0)
