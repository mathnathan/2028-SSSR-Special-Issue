"""Turn a list of proposed edits into a clean copy and a marked copy of the paper.

A probe. The paper itself, paper/manuscript.md, is never written. The edits are in
edits.py beside this file, each one a stretch of the paper, the text that would replace it,
and the reason. Two files come out, in paper/drafts/:

    phase4_clean.md    the paper as it would read with every edit accepted
    phase4_marked.md   the paper with every edit as a tracked change and its reason as a
                       comment, in the span syntax pandoc turns into Word's tracked changes

    python3 -I probes/manuscript/phase4/build.py            # build, count, report
"""

from __future__ import annotations

import difflib
import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PAPER = ROOT / "paper" / "manuscript.md"
OUT = ROOT / "paper" / "drafts"
AUTHOR = "Claude"
DATE = "2026-12-21T12:00:00Z"
ATTR = f'author="{AUTHOR}" date="{DATE}"'


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def norm(text: str) -> str:
    """The text with typographic apostrophes made plain, the same length as before."""
    return text.replace("\u2019", "'")


def locate(text: str, start: str, end: str | None) -> tuple[int, int]:
    plain = norm(text)
    first = plain.find(norm(start))
    if first < 0:
        raise SystemExit(f"not found: {start[:70]!r}")
    if plain.find(norm(start), first + 1) >= 0:
        raise SystemExit(f"found more than once: {start[:70]!r}")
    if end is None:
        return first, first + len(start)
    last = plain.find(norm(end), first)
    if last < 0:
        raise SystemExit(f"end not found after its start: {end[:70]!r}")
    return first, last + len(end)


def words(text: str) -> int:
    return len(text.split())


def span(text: str, kind: str) -> str:
    """`text` as one tracked deletion or insertion, with the spaces around it kept outside."""
    if not text.strip():
        return text
    lead = text[: len(text) - len(text.lstrip())]
    trail = text[len(text.rstrip()) :]
    core = text.strip()
    # A space at either end belongs inside the span, so that accepting or rejecting the
    # change leaves the right spacing. Pandoc drops a plain space at the edge of a span
    # and keeps one written as an entity.
    lead, trail = lead.replace(" ", "&#32;"), trail.replace(" ", "&#32;")
    return f"[{lead}{core}{trail}]{{.{kind} {ATTR}}}"


def diff(old: str, new: str) -> str:
    """One paragraph's stretch as tracked changes, marking as little as will do."""
    a, b = re.findall(r"\s+|\S+", old), re.findall(r"\s+|\S+", new)
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    # Short runs of unchanged words between two changes are folded into the change, so
    # that a reworded sentence shows as one change and not as a dozen.
    merged: list[list] = []
    for tag, i1, i2, j1, j2 in ops:
        kept = sum(1 for t in a[i1:i2] if t.strip())
        if tag == "equal" and merged and kept < 4 and (i2 < len(a) or j2 < len(b)):
            tag = "fold"
        if merged and tag != "equal" and merged[-1][0] != "equal":
            merged[-1][2], merged[-1][4] = i2, j2
        else:
            merged.append([("change" if tag != "equal" else "equal"), i1, i2, j1, j2])
    # A fold at the very end with nothing after it is unchanged text.
    out = []
    for tag, i1, i2, j1, j2 in merged:
        gone, come = "".join(a[i1:i2]), "".join(b[j1:j2])
        if tag == "equal":
            out.append(gone)
            continue
        # Words the two sides share at either end stay unmarked.
        while gone and come and gone[0] == come[0] and gone[0].isspace():
            out.append(gone[0])
            gone, come = gone[1:], come[1:]
        tail = ""
        while gone and come and gone[-1] == come[-1] and gone[-1].isspace():
            tail = gone[-1] + tail
            gone, come = gone[:-1], come[:-1]
        out.append(span(gone, "deletion") + span(come, "insertion") + tail)
    return "".join(out)


# The count on the title page sits inside a co-author's comment. Both comments are made
# to reach the next words, which stay.
NOTE_END = ']{.mark}[]{.comment-end id="0"} (main text'
NOTE_END_MOVED = ']{.mark} (main text[]{.comment-end id="0"}'


def kept_words(body: str) -> bool:
    """Whether a marked stretch holds any text that is neither struck out nor new."""
    rest = re.sub(r"\[[^\[\]]*\]\{\.(?:comment-start|comment-end)[^}]*\}", "", body)
    rest = re.sub(r"\[(?:[^\[\]]|\[[^\]]*\])*\]\{\.(?:deletion|insertion)[^}]*\}", "", rest)
    return bool(re.search(r"[A-Za-z0-9]", re.sub(r"(?m)^#+ ", "", rest)))


def span_end(text: str, at: int) -> tuple[int, str] | None:
    """Where the bracketed span opening at `at` ends, and its class; None if it is not one."""
    depth = 0
    for place in range(at, len(text)):
        if text[place] == "[":
            depth += 1
        elif text[place] == "]":
            depth -= 1
            if depth == 0:
                found = re.match(r"\{\.([a-z-]+)[^}]*\}", text[place + 1 :])
                return (place + 1 + found.end(), found.group(1)) if found else None
    return None


def reach_kept_word(marked: str, number: int) -> str:
    """Move a comment's end past the changes that follow it, to after the next word that stays.

    Google Docs drops a comment whose stretch holds nothing but suggested text.
    """
    end_tag = f'[]{{.comment-end id="{number}"}}'
    at = home = marked.index(end_tag)
    marked = marked[:at] + marked[at + len(end_tag) :]
    while at < len(marked):
        if marked.startswith(NOTE_END, at):
            stop = at + len(NOTE_END)
            return marked[:at] + NOTE_END_MOVED + end_tag + marked[stop:]
        char = marked[at]
        heading = re.match(r"#+ ", marked[at:]) if marked[at - 1] == "\n" else None
        if char.isspace():
            at += 1
        elif heading:
            at += heading.end()
        elif marked.startswith("**", at):
            at += 2
        elif char == "[":
            found = span_end(marked, at)
            if not found or found[1] not in (
                "deletion",
                "insertion",
                "comment-start",
                "comment-end",
            ):
                break
            at = found[0]
        elif char.isalnum() or char == "(":
            at += re.match(r"[^\s\[\]]+", marked[at:]).end()
            return marked[:at] + end_tag + marked[at:]
        else:
            break
    # Nothing stays after it, so the comment opens one word earlier.
    marked = marked[:home] + end_tag + marked[home:]
    opening = re.search(rf'\[[^\[\]]*\]\{{\.comment-start id="{number}"[^}}]*\}}', marked)
    behind = re.search(r"([A-Za-z0-9(][^\s\[\]{}=\"]*)(\s*)$", marked[: opening.start()])
    if not behind:
        raise SystemExit(f"no word that stays beside edit {number}")
    return (
        marked[: behind.start(1)]
        + opening.group(0)
        + marked[behind.start(1) : opening.start()]
        + marked[opening.end() :]
    )


def mark_block(block: str) -> str:
    """A whole block (paragraph, heading or displayed equation) as one tracked deletion."""
    heading = re.match(r"^(#+ )(.*)$", block, flags=re.S)
    if heading:
        return heading.group(1) + span(heading.group(2), "deletion")
    return span(block, "deletion")


def build() -> dict:
    edits = load("phase4_edits", HERE / "edits.py").EDITS
    text = PAPER.read_text(encoding="utf-8")
    placed = []
    for number, (start, end, new, why) in enumerate(edits, 1):
        first, last = locate(text, start, end)
        old = text[first:last]
        if not new:
            # A deleted sentence takes one of the spaces beside it.
            if first > 0 and text[first - 1] == " ":
                first -= 1
            elif last < len(text) and text[last] == " ":
                last += 1
            old = text[first:last]
        placed.append((first, last, old, new, why, number))
    placed.sort()
    for (_, last, *_), (first, *_rest) in zip(placed, placed[1:], strict=False):
        if first < last:
            raise SystemExit(f"two edits overlap near: {text[first : first + 60]!r}")
    clean, marked, log, bare = text, text, [], []
    for first, last, old, new, why, number in reversed(placed):
        delta = words(new) - words(old)
        note = f"{why} ({delta:+d} words)".replace("+0 words", "no change in length")
        start_tag = f'[{note}]{{.comment-start id="{number}" {ATTR}}}'
        end_tag = f'[]{{.comment-end id="{number}"}}'
        if "\n\n" in old or old.lstrip().startswith(("#", "$")):
            blocks = [mark_block(b) if b.strip() else b for b in re.split(r"(\n\n+)", old)]
            body = "".join(blocks)
            if new:
                body = span(new + " ", "insertion") + body
            # The comment opens inside the first block and closes inside the last.
            head = re.match(r"^(#+ )?", body).group(0)
            body = head + start_tag + body[len(head) :] + end_tag
        else:
            body = start_tag + diff(old, new) + end_tag
        if not kept_words(body):
            bare.append(number)
        marked = marked[:first] + body + marked[last:]
        clean = clean[:first] + new + clean[last:]
        log.append((number, delta, why, old, new))
    for number in bare:
        marked = reach_kept_word(marked, number)
    clean = re.sub(r"\n{3,}", "\n\n", clean)
    clean = re.sub(r"(?m)^#+ *\n\n", "", clean)
    return {"clean": clean, "marked": marked, "log": sorted(log)}


SECTIONS = ["Introduction", "Method", "Results", "Discussion"]


def by_section(path: Path, counter) -> dict[str, int]:
    """Words of the main text in each of its four parts, counted as the counter counts."""
    lines = path.read_text(encoding="utf-8").splitlines()
    title = lines[0].strip()
    seen, start = False, 0
    for number, line in enumerate(lines):
        seen = seen or line.startswith("**Keywords")
        if seen and line.strip() == title:
            start = number + 1
            break
    stop = next(i for i, line in enumerate(lines) if line.startswith("# Data Availability"))
    name, totals = "Introduction", dict.fromkeys(SECTIONS, 0)
    for line in lines[start:stop]:
        for section in SECTIONS[1:]:
            if re.match(rf"^# {section}\s*$", line):
                name = section
        if not line.lstrip().startswith("$"):
            totals[name] += len(counter.plain(line).split())
    return totals


def abstract_words(path: Path, counter) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("# Abstract"))
    last = next(i for i, line in enumerate(lines) if line.startswith("**Keywords"))
    return sum(len(counter.plain(line).split()) for line in lines[first + 1 : last])


def main() -> None:
    counter = load("word_count", HERE.parent / "word_count.py")
    made = build()
    OUT.mkdir(exist_ok=True)
    clean_path, marked_path = OUT / "phase4_clean.md", OUT / "phase4_marked.md"
    clean_path.write_text(made["clean"], encoding="utf-8")
    parts = dict((name, n) for name, _, n, _ in counter.count(clean_path))
    total = parts["Main text"] + parts["Figure captions"] + parts.get("Appendix A", 0)
    made["clean"] = made["clean"].replace("{COUNT}", f"{total:,}")
    made["marked"] = made["marked"].replace("{COUNT}", f"{total:,}")
    clean_path.write_text(made["clean"], encoding="utf-8")
    marked_path.write_text(made["marked"], encoding="utf-8")
    before = dict((name, n) for name, _, n, _ in counter.count(PAPER))
    print(f"edits: {len(made['log'])}")
    old_sections, new_sections = by_section(PAPER, counter), by_section(clean_path, counter)
    for section in SECTIONS:
        print(f"  {section:<16}{old_sections[section]:>6} -> {new_sections[section]:>5}")
    print(
        f"  {'Figure captions':<16}{before['Figure captions']:>6} -> {parts['Figure captions']:>5}"
    )
    print(
        f"  counted by the paper's rule: {before['Main text'] + before['Figure captions']} -> {total}"
    )
    print(f"  abstract: {abstract_words(PAPER, counter)} -> {abstract_words(clean_path, counter)}")
    if "--log" in sys.argv:
        for number, delta, why, old, _new in made["log"]:
            print(f"{number:>3} {delta:>5}  {why[:60]:<60}  {old.strip()[:50]!r}")


if __name__ == "__main__":
    main()
