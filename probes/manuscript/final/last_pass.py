"""Put the last corrections into a copy of the live file, once its suggestions were accepted.

A probe. IN.docx is `SSR_2028_manuscript_final.docx` as downloaded from Drive on 21 December
2026. Nothing but the faults listed in TEXT and in `main` is touched.

    uv run --no-project --with lxml python -I probes/manuscript/final/last_pass.py IN.docx OUT.docx
"""

from __future__ import annotations

import copy
import re
import sys
import zipfile

from lxml import etree

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
# (start of the paragraph, old words, new words). Each must be found once, inside one run.
TEXT = [
    ("Word count.", "4,998", "5,000"),
    ("To overcome these", "spelling-sound regularities", "spelling\u2013sound regularities"),
    ("These findings also have", "Steacy et al., 2021a", "Steacy, Edwards, et al., 2021"),
    (
        "As predicted, spelling\u2013sound consistency was associated",
        "Steacy et al., 2021b",
        "Steacy, Petscher, et al., 2021",
    ),
    ("Steacy, L. M., Edwards", "(2021a)", "(2021)"),
    ("Steacy, L. M., Petscher", "(2021b)", "(2021)"),
    ("Schmalz, X.", "(1). https", "(1), Article 45. https"),
    (
        "Note. Acquisition point: in doublings",
        "The standard deviation of one training run",
        "The root-mean-square interaction effect has chance variation removed. "
        "The standard deviation of one training run",
    ),
]
# (start of the paragraph, pattern): the letters or words that APA style sets in italics.
ITALIC = [
    ("Four characteristics", r"\b(?:mint|mints|hint|mist|pint)\b", 8),
    ("Overall word difficulty", r"(?<=conventional )F(?= test)", 1),
    ("The word scores of the first", r"(?<=\|)r(?=\|)", 2),
]


def words(node) -> str:
    return "".join(t.text or "" for t in node.iter(W + "t"))


def child(parent, name, first=False):
    found = parent.find(W + name)
    if found is None:
        found = etree.Element(W + name)
        if first:
            parent.insert(0, found)
        else:
            parent.append(found)
    return found


def italicize(run, pattern: str) -> int:
    """Split one run so that what the pattern matches stands in italics."""
    text = run.find(W + "t")
    if text is None or not re.search(pattern, text.text or ""):
        return 0
    pieces, done, count = [], 0, 0
    for match in re.finditer(pattern, text.text):
        pieces += [(text.text[done : match.start()], False), (match.group(0), True)]
        done, count = match.end(), count + 1
    pieces.append((text.text[done:], False))
    for piece, slanted in pieces:
        if not piece:
            continue
        new = copy.deepcopy(run)
        new.find(W + "t").text = piece
        new.find(W + "t").set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        if slanted:
            rpr = child(new, "rPr", first=True)
            fonts = rpr.find(W + "rFonts")
            marks = [etree.Element(W + "i"), etree.Element(W + "iCs")]
            at = 0 if fonts is None else rpr.index(fonts) + 1
            for k, mark in enumerate(marks):
                mark.set(W + "val", "1")
                rpr.insert(at + k, mark)
        run.addprevious(new)
    run.getparent().remove(run)
    return count


def main(source: str, out: str) -> None:
    package = zipfile.ZipFile(source)
    root = etree.fromstring(package.read("word/document.xml"))
    body = root.find(W + "body")
    log = []

    for start, old, new in TEXT:
        hits = [
            t
            for p in root.iter(W + "p")
            if words(p).startswith(start)
            for t in p.iter(W + "t")
            if old in (t.text or "")
        ]
        if len(hits) != 1 or hits[0].text.count(old) != 1:
            raise SystemExit(f"found {len(hits)} times: {old}")
        hits[0].text = hits[0].text.replace(old, new)
        log.append(f"{old} -> {new}")
    curly = 0
    for t in root.iter(W + "t"):
        curly += (t.text or "").count("'")
        t.text = (t.text or "").replace("'", "\u2019")
    log.append(f"{curly} straight apostrophes")

    for start, pattern, expected in ITALIC:
        found = sum(
            italicize(run, pattern)
            for p in list(root.iter(W + "p"))
            if words(p).startswith(start)
            for run in list(p.iter(W + "r"))
        )
        if found != expected:
            raise SystemExit(f"{found} matches, not {expected}: {pattern}")
        log.append(f"{found} in italics: {pattern}")

    # Equation 1: tab stops for a centered equation and a number at the right margin were
    # already set, but the tabs themselves were missing.
    equation = next(p for p in root.iter(W + "p") if words(p).strip() == "(1)")
    equation.find(W + "pPr/" + W + "jc").set(W + "val", "left")
    for before in (
        equation.find("{*}oMath"),
        next(r for r in equation.iter(W + "r") if words(r) == "(1)"),
    ):
        run = etree.Element(W + "r")
        run.append(etree.Element(W + "tab"))
        before.addprevious(run)
    log.append("Equation 1 centered, its number at the right margin")

    # A page break on a line of its own leaves a blank page when the page before it is full.
    for p in [q for q in body.findall(W + "p") if not words(q).strip()]:
        if p.find(".//" + W + "br") is None or p.find(".//" + W + "drawing") is not None:
            continue
        after = p.getnext()
        if words(after).strip() != "Supplement S1. The learners, the words, and the training.":
            breaker = etree.Element(W + "pageBreakBefore")
            breaker.set(W + "val", "1")
            ppr = child(after, "pPr", first=True)
            at = sum(ppr.find(W + name) is not None for name in ("pStyle", "keepNext", "keepLines"))
            ppr.insert(at, breaker)
            log.append(f"page break moved into: {words(after)[:30]}")
        else:
            log.append("page break under Supplemental Material removed")
        body.remove(p)

    paragraphs = [p for p in body.iter(W + "p") if p.getparent().tag != W + "tc"]
    texts = [words(p).strip() for p in paragraphs]
    start, refs = texts.index("Abstract"), texts.index("References")
    tables = texts.index("Table 1")
    intro = next(i for i, t in enumerate(texts) if t.startswith("The English orthography"))
    for i, (p, text) in enumerate(zip(paragraphs, texts, strict=True)):
        ppr = child(p, "pPr", first=True)
        has_break = p.find(".//" + W + "br") is not None
        if intro < i < refs and not text:
            if has_break:
                raise SystemExit(f"unexpected page break at {i}")
            p.getparent().remove(p)
            log.append("empty line")
            continue
        spacing = ppr.find(W + "spacing")
        if (
            intro <= i < refs
            and spacing is not None
            and spacing.get(W + "before") == "240"
            and p.find(".//{*}oMathPara") is None
            and not text.startswith("(1)")
        ):
            spacing.set(W + "before", "0")
            spacing.set(W + "after", "0")
            log.append(f"space around: {text[:30]}")
        if text.startswith("Consistency was not, however"):
            ppr.find(W + "ind").set(W + "firstLine", "720")
            log.append("first-line indent")
        if text == "Discussion":
            model = next(q for q, t in zip(paragraphs, texts, strict=True) if t == "Results")
            p.replace(ppr, copy.deepcopy(model.find(W + "pPr")))
            log.append("Discussion is a level 1 heading")
        if text == "References":
            breaker = etree.Element(W + "pageBreakBefore")
            breaker.set(W + "val", "1")
            style = ppr.find(W + "pStyle")
            style.addnext(breaker)
            log.append("References on a new page")
        if refs < i < tables and text:
            ind = ppr.find(W + "ind")
            if ind.get(W + "hanging") != "720":
                ind.attrib.pop(W + "firstLine", None)
                ind.set(W + "hanging", "720")
                log.append(f"hanging indent: {text[:20]}")
            for rpr in p.iter(W + "rPr"):
                for name in ("color", "u"):
                    mark = rpr.find(W + name)
                    if mark is not None:
                        rpr.remove(mark)
                        log.append(f"blue link style: {text[:20]}")
    fonts = 0
    for rfonts in root.iter(W + "rFonts"):
        if rfonts.get(W + "ascii") in ("Cardo", "Gungsuh"):
            for key in list(rfonts.attrib):
                rfonts.set(key, "Times New Roman")
            fonts += 1
    log.append(f"{fonts} runs in a stray font")
    if start > intro:
        raise SystemExit("the parts are out of order")

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as target:
        for item in package.infolist():
            data = package.read(item.filename)
            if item.filename == "word/document.xml":
                data = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
            target.writestr(item, data)
    print("\n".join(dict.fromkeys(log)))


if __name__ == "__main__":
    main(*sys.argv[1:])
