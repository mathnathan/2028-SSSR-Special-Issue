"""Count the words of the local working copy, paper/manuscript.md, part by part.

A probe: it decides how much must be cut, and no number from it goes into the paper except
the word count on the title page.

The rule is the paper's own, from its title page: "main text and figure captions, excluding
abstract, references and tables". An appendix, if the paper has one, is counted: the appendix
of earlier drafts became Supplement S4 on 21 December 2026. SSR_guide.html, rules 1 to 3, gives the journal's
side. A word is anything between two spaces, as in Word's own count, once the Markdown
markup is taken off. Displayed equations are left out and counted separately.

    python3 -I probes/manuscript/word_count.py [paper/manuscript.md]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

LIMIT = 5000
#: Each part, whether the paper's rule counts it, and the line that starts it.
PARTS = [
    ("Title page", False, None),
    ("Abstract and keywords", False, re.compile(r"^# Abstract\s*$")),
    ("Main text", True, None),  # starts at the title repeated after the keywords
    ("Data availability statement", None, re.compile(r"^# Data Availability Statement")),
    ("List of supplements", None, re.compile(r"^# Supplemental Material")),
    ("References", False, re.compile(r"^# References")),
    ("Appendix A", True, re.compile(r"^# Appendix")),
    ("Tables, with titles and notes", False, re.compile(r"^\*\*Table 1\*\*")),
    ("Figure captions", True, re.compile(r"^# Figure Captions")),
]


def plain(line: str) -> str:
    """One line of pandoc Markdown as the text a reader sees."""
    line = re.sub(r"\[[^\]]*\]\{\.comment-start[^}]*\}", "", line, flags=re.S)  # a comment
    line = re.sub(r"\[\]\{\.comment-end[^}]*\}", "", line)
    line = re.sub(r"!\[[^\]]*\]\([^)]*\)(\{[^}]*\})?", "", line)  # a picture
    line = re.sub(r"\]\([^)]*\)", "]", line)  # a link keeps its text
    line = re.sub(r"\{[.#][^}]*\}", "", line)  # pandoc attributes
    line = re.sub(r"<[^>]+>", " ", line)  # html of a table
    line = re.sub(r"\$[^$]*\$", "x", line)  # inline mathematics reads as one word
    line = re.sub(r"\\([\\\[\]|<>_@*$])", r"\1", line)  # escapes
    line = re.sub(r"[*~^\[\]]|^#+ |^> ", "", line)  # emphasis, sub and superscript, headings
    return line.strip()


def count(path: Path) -> list[tuple[str, bool | None, int, int]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    title = lines[0].strip()
    starts, keywords_seen = {}, False
    for number, line in enumerate(lines):
        keywords_seen = keywords_seen or line.startswith("**Keywords")
        if keywords_seen and line.strip() == title and "Main text" not in starts:
            starts["Main text"] = number
        for name, _, marker in PARTS:
            if marker is not None and name not in starts and marker.match(line):
                starts[name] = number
    starts["Title page"] = 0
    missing = [name for name, _, _ in PARTS if name not in starts and name != "Appendix A"]
    if missing:
        raise SystemExit(f"cannot find the start of: {', '.join(missing)}")
    order = sorted(starts.items(), key=lambda item: item[1])
    counted = dict((name, rule) for name, rule, _ in PARTS)
    out = []
    for (name, first), (_, last) in zip(order, order[1:] + [("", len(lines))], strict=True):
        body = lines[first:last]
        if name == "Main text":
            body = body[1:]  # the repeated title is not text
        equations = sum(1 for line in body if line.lstrip().startswith("$"))
        words = sum(len(plain(line).split()) for line in body if not line.lstrip().startswith("$"))
        out.append((name, counted[name], words, equations))
    return out


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "paper/manuscript.md")
    rows = count(path)
    mark = {True: "counted", False: "left out", None: "unsettled"}
    print(f"{path}\n")
    for name, rule, words, equations in rows:
        note = f"  (+{equations} displayed equations, not counted)" if equations else ""
        print(f"  {name:<32}{words:>7}  {mark[rule]}{note}")
    total = sum(words for _, rule, words, _ in rows if rule)
    unsettled = sum(words for _, rule, words, _ in rows if rule is None)
    print(f"\n  Counted by the paper's rule     {total:>7}")
    print(f"  Limit                           {LIMIT:>7}")
    print(f"  Over the limit by               {total - LIMIT:>7}")
    print(f"  With the unsettled parts too    {total + unsettled:>7}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
