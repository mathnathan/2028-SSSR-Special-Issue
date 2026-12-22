"""Write the accepted paper into a copy of the official Word file as tracked changes.

A probe. The official document is a Word file kept in Google Drive. This reads the copy of it
in paper/source/, compares it with paper/manuscript.md paragraph by paragraph and table cell by
table cell, and writes paper/drafts/official_with_changes.docx: the official file with every
difference as a tracked change under the owner's name. What does not change is not touched, so
the tables, styles, page breaks and the comment stay as they are. Symbols written `$...$` in the
manuscript become Word equation objects.

    uv run --no-project --with pypandoc-binary --with lxml python -I \
        probes/manuscript/final/official_docx.py
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
import re
import struct
import sys
import tempfile
import zipfile
from collections import Counter
from functools import partial
from pathlib import Path

import pypandoc
from lxml import etree

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "paper" / "manuscript.md"
OFFICIAL = ROOT / "paper" / "source" / "SSR_2028_manuscript_2026-12-21.docx"
OUT = ROOT / "paper" / "drafts" / "official_with_changes.docx"
AUTHOR = "Nathan Crock"
DATE = "2026-12-21T12:00:00Z"
# The pictures that take the place of an earlier one, by the name of the earlier file.
REDRAWN = {
    "image3.png": "figure2_measures.png",
    "image4.png": "figure4_learner_weights.png",
    "image1.png": "figure5_consistency.png",
}

# "Total presentations" is wider than "Total exposures" was. The table keeps its full width.
TABLE_1_WIDTHS = (
    ["1020", "1110", "1065", "1425", "915", "1200", "1680", "1230"],
    ["1020", "1110", "1065", "1425", "915", "1560", "1470", "1080"],
)

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
}
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"


def q(name: str) -> str:
    prefix, local = name.split(":")
    return f"{{{NS[prefix]}}}{local}"


class Atom:
    """One character, equation or picture, with its formatting and where it came from."""

    __slots__ = ("fmt", "key", "kind", "link", "node", "rpr", "text")

    def __init__(self, kind, text, fmt="", rpr=None, node=None, link=None):
        self.kind, self.text, self.fmt = kind, text, fmt
        self.rpr, self.node, self.link = rpr, node, link
        plain = text.replace("\u2019", "'").replace("\u2018", "'")
        self.key = (kind, plain.replace("\u201c", '"').replace("\u201d", '"'))


def math_text(node) -> str:
    return re.sub(r"\s", "", "".join(t.text or "" for t in node.iter(q("m:t"))))


def fmt_of(rpr) -> str:
    if rpr is None:
        return ""
    on = lambda tag: (  # noqa: E731
        (e := rpr.find(q(tag))) is not None and e.get(q("w:val"), "1") not in ("0", "false")
    )
    out = ("b" if on("w:b") else "") + ("i" if on("w:i") else "")
    lift = rpr.find(q("w:vertAlign"))
    kind = lift.get(q("w:val")) if lift is not None else ""
    return out + {"subscript": "_", "superscript": "^"}.get(kind, "")


class Old:
    """A paragraph of the official file: its atoms, and the marks that sit between them."""

    def __init__(self, node, media):
        self.node, self.atoms, self.marks = node, [], []
        self.base = None
        for child in node:
            self.take(child, media, None)
        self.text = "".join(a.text for a in self.atoms)

    def take(self, child, media, link):
        if child.tag == q("w:pPr"):
            return
        if child.tag == q("w:sdt"):
            for inner in child.find(q("w:sdtContent")):
                self.take(inner, media, link)
        elif child.tag == q("w:hyperlink"):
            for inner in child:
                self.take(inner, media, child)
        elif child.tag == q("m:oMath"):
            self.atoms.append(Atom("math", math_text(child), node=child))
        elif child.tag == q("w:r"):
            rpr = child.find(q("w:rPr"))
            for part in child:
                if part.tag == q("w:rPr"):
                    continue
                if part.tag == q("w:t"):
                    if self.base is None and (part.text or "").strip():
                        self.base = rpr
                    for char in part.text or "":
                        self.atoms.append(Atom("char", char, fmt_of(rpr), rpr, link=link))
                elif part.tag == q("w:drawing"):
                    blip = part.find(".//" + q("a:blip"))
                    name = media[blip.get(q("r:embed"))]
                    self.atoms.append(Atom("image", name, rpr=rpr, node=part))
                else:  # a tab, a page break or the mark of a comment stays where it is
                    run = etree.Element(q("w:r"))
                    if rpr is not None:
                        run.append(copy.deepcopy(rpr))
                    run.append(copy.deepcopy(part))
                    self.marks.append((len(self.atoms), run))
        else:
            self.marks.append((len(self.atoms), copy.deepcopy(child)))

    def breaks(self) -> bool:
        return not self.text.strip() and self.node.find(".//" + q("w:br")) is not None


class New:
    """A paragraph of the manuscript."""

    def __init__(self, kind, atoms):
        self.kind, self.atoms = kind, atoms
        self.text = "".join(a.text for a in atoms)


def flat(inlines, maths, fmt="") -> list[Atom]:
    out: list[Atom] = []
    add = lambda extra, items: out.extend(  # noqa: E731
        flat(items, maths, "".join(sorted(set(fmt + extra), key="bi_^".index)))
    )
    for item in inlines:
        kind, body = item["t"], item.get("c")
        if kind == "Str":
            out += [Atom("char", c, fmt) for c in body]
        elif kind in ("Space", "SoftBreak", "LineBreak"):
            out.append(Atom("char", " ", fmt))
        elif kind in ("Emph", "Strong", "Subscript", "Superscript"):
            add({"Emph": "i", "Strong": "b", "Subscript": "_", "Superscript": "^"}[kind], body)
        elif kind == "Quoted":
            left, right = ("\u2018", "\u2019") if body[0]["t"] == "SingleQuote" else "\u201c\u201d"
            out.append(Atom("char", left, fmt))
            add("", body[1])
            out.append(Atom("char", right, fmt))
        elif kind == "Math":
            node = maths[body[1]]
            out.append(Atom("math", math_text(node), node=node))
        elif kind == "Image":
            out.append(Atom("image", Path(body[2][0]).name, fmt))
        elif kind == "Link":
            add("", body[1])
        elif kind == "Span":
            if "comment-start" not in body[0][1]:
                add("", body[1])
        else:
            raise SystemExit(f"an inline this does not know: {kind}")
    return out


def omml(formulas: list[str]) -> dict:
    """Each formula as the equation object pandoc writes for Word."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "maths.docx"
        text = "\n\n".join(f"x ${f}$" for f in formulas)
        pypandoc.convert_text(text, "docx", format="markdown", outputfile=str(path))
        root = etree.fromstring(zipfile.ZipFile(path).read("word/document.xml"))
    found = root.findall(".//" + q("m:oMath"))
    if len(found) != len(formulas):
        raise SystemExit("a formula did not become an equation")
    return dict(zip(formulas, found, strict=True))


def every_math(node) -> list[str]:
    if isinstance(node, dict):
        own = [node["c"][1]] if node.get("t") == "Math" else []
        return own + every_math(node.get("c"))
    if isinstance(node, list):
        return [f for part in node for f in every_math(part)]
    return []


def cells(table) -> list[list[list[Atom]]]:
    """A pandoc table as rows of cells, before its formulas are looked up."""
    head, bodies = table["c"][3], table["c"][4]
    rows = head[1] + [r for body in bodies for r in body[2] + body[3]]
    return [[cell[4] for cell in row[1]] for row in rows]


def read_new() -> list:
    doc = json.loads(pypandoc.convert_file(str(PAPER), "json", format="markdown"))
    blocks = []
    html = ""
    for block in doc["blocks"]:  # Table 3 is written in HTML
        if block["t"] == "RawBlock":
            html += block["c"][1]
        elif html and block["t"] == "Plain":
            html += pypandoc.convert_text(
                json.dumps({**doc, "meta": {}, "blocks": [block]}), "html", format="json"
            )
        else:
            blocks.append(block)
        if "</table>" in html:
            blocks += json.loads(pypandoc.convert_text(html, "json", format="html"))["blocks"]
            html = ""
    maths = omml(sorted(set(every_math(blocks))))
    out = []
    for block in blocks:
        kind = block["t"]
        if kind == "Header":
            out.append(New(f"Heading{block['c'][0]}", flat(block["c"][2], maths)))
        elif kind in ("Para", "Plain"):
            out.append(New("body", flat(block["c"], maths)))
        elif kind == "Table":
            rows = cells(block)
            out.append(
                [[New("cell", flat(c[0]["c"], maths) if c else []) for c in row] for row in rows]
            )
        elif kind == "LineBlock":
            out += [New("body", flat(line, maths)) for line in block["c"]]
        else:
            raise SystemExit(f"a block this does not know: {kind} {str(block)[:200]}")
    return out


def tokens(atoms) -> list[tuple]:
    """Runs of atoms compared as one: a word in one format, a space, an equation, a picture."""
    out, at = [], 0
    while at < len(atoms):
        end = at + 1
        first = atoms[at]
        if first.kind == "char" and not first.text.isspace():
            while (
                end < len(atoms)
                and atoms[end].kind == "char"
                and not atoms[end].text.isspace()
                and atoms[end].fmt == first.fmt
            ):
                end += 1
            key = ("word", "".join(a.key[1] for a in atoms[at:end]), first.fmt)
        elif first.kind == "char":
            key = ("space",)
        else:
            key = first.key
        out.append((key, at, end))
        at = end
    return out


def changes(old, new) -> list[tuple]:
    """(equal or change, old range, new range) in atoms, short equal stretches folded in."""
    a, b = tokens(old), tokens(new)
    ops = difflib.SequenceMatcher(
        None, [t[0] for t in a], [t[0] for t in b], autojunk=False
    ).get_opcodes()
    merged: list[list] = []
    for place, (tag, i1, i2, j1, j2) in enumerate(ops):
        inside = 0 < place < len(ops) - 1
        kept = [t[0] for t in a[i1:i2]]
        short = sum(k[0] == "word" for k in kept) < 3 and all(
            k[0] in ("word", "space") for k in kept
        )
        change = tag != "equal" or (inside and short)
        if merged and change and merged[-1][0]:
            merged[-1][2], merged[-1][4] = i2, j2
        else:
            merged.append([change, i1, i2, j1, j2])
    place_of = lambda toks, i, atoms: toks[i][1] if i < len(toks) else len(atoms)  # noqa: E731
    out = []
    for change, i1, i2, j1, j2 in merged:
        # What the two sides share at either end of a change is not marked.
        while change and i1 < i2 and j1 < j2 and a[i1][0] == b[j1][0]:
            i1, j1 = i1 + 1, j1 + 1
            out.append((False, a[i1 - 1][1], a[i1 - 1][2], 0, 0))
        tail = []
        while change and i1 < i2 and j1 < j2 and a[i2 - 1][0] == b[j2 - 1][0]:
            i2, j2 = i2 - 1, j2 - 1
            tail.insert(0, (False, a[i2][1], a[i2][2], 0, 0))
        spans = [place_of(a, i, old) for i in (i1, i2)] + [place_of(b, j, new) for j in (j1, j2)]
        out.append((change, *spans))
        out += tail
    return out


class Writer:
    def __init__(self, parts, rels):
        self.parts, self.rels, self.number, self.tally = parts, rels, 9000, Counter()

    def track(self, kind):
        self.number += 1
        self.tally[kind] += 1
        node = etree.Element(q(f"w:{kind}"))
        node.set(q("w:id"), str(self.number))
        node.set(q("w:author"), AUTHOR)
        node.set(q("w:date"), DATE)
        return node

    def run(self, text, rpr, gone=False):
        run = etree.Element(q("w:r"))
        if rpr is not None:
            run.append(copy.deepcopy(rpr))
        node = etree.SubElement(run, q("w:delText" if gone else "w:t"))
        node.text = text
        node.set(XML_SPACE, "preserve")
        return run

    def dress(self, base, fmt):
        """The paragraph's own run formatting, with bold, italic and lift set by `fmt`."""
        rpr = etree.Element(q("w:rPr"))
        put = lambda tag, val: etree.SubElement(rpr, q(tag)).set(q("w:val"), val)  # noqa: E731
        for part in base if base is not None else ():
            if part.tag in (q("w:rFonts"), q("w:rStyle")):
                rpr.append(copy.deepcopy(part))
        if "b" in fmt:
            put("w:b", "1"), put("w:bCs", "1")
        if "i" in fmt:
            put("w:i", "1"), put("w:iCs", "1")
        put("w:spacing", "0")
        for part in base if base is not None else ():
            if part.tag in (q("w:sz"), q("w:szCs")):
                rpr.append(copy.deepcopy(part))
        if "_" in fmt or "^" in fmt:
            put("w:vertAlign", "subscript" if "_" in fmt else "superscript")
        put("w:rtl", "0")
        return rpr

    def pictured(self, name):
        """A run holding one picture from paper/media, as wide as the text."""
        path = ROOT / "paper" / "media" / name
        data = path.read_bytes()
        wide, high = struct.unpack(">II", data[16:24])
        cx, cy = 5943600, round(5943600 * high / wide)
        rid = f"rIdNew{len(self.rels) + 1}"
        self.rels[rid] = name
        self.parts[f"word/media/{name}"] = data
        self.number += 1
        spaces = " ".join(f'xmlns:{k}="{v}"' for k, v in NS.items())
        return etree.fromstring(
            f'<w:r {spaces}><w:drawing><wp:inline distB="114300" distT="114300" distL="114300" '
            f'distR="114300"><wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent b="0" l="0" r="0" '
            f't="0"/><wp:docPr id="{self.number}" name="{name}"/><a:graphic><a:graphicData '
            f'uri="{NS["pic"]}"><pic:pic><pic:nvPicPr><pic:cNvPr id="0" name="{name}"/>'
            '<pic:cNvPicPr preferRelativeResize="0"/></pic:nvPicPr><pic:blipFill>'
            f'<a:blip r:embed="{rid}"/><a:srcRect b="0" l="0" r="0" t="0"/><a:stretch>'
            '<a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/>'
            f'<a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"/><a:ln/></pic:spPr>'
            "</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>"
        )

    def old_nodes(self, atoms, gone):
        """The official file's own runs for these atoms, with their own formatting."""
        out, at = [], 0
        while at < len(atoms):
            atom, end = atoms[at], at + 1
            if atom.kind == "math":
                out.append((copy.deepcopy(atom.node), None))
            elif atom.kind == "image":
                run = etree.Element(q("w:r"))
                run.append(copy.deepcopy(atom.node))
                out.append((run, None))
            else:
                while (
                    end < len(atoms)
                    and atoms[end].kind == "char"
                    and atoms[end].rpr is atom.rpr
                    and atoms[end].link is atom.link
                ):
                    end += 1
                text = "".join(a.text for a in atoms[at:end])
                out.append((self.run(text, atom.rpr, gone), atom.link))
            at = end
        return out

    def new_nodes(self, atoms, base):
        out, at = [], 0
        while at < len(atoms):
            atom, end = atoms[at], at + 1
            if atom.kind == "math":
                out.append(copy.deepcopy(atom.node))
            elif atom.kind == "image":
                out.append(self.pictured(atom.text))
            else:
                while end < len(atoms) and atoms[end].kind == "char" and atoms[end].fmt == atom.fmt:
                    end += 1
                out.append(
                    self.run("".join(a.text for a in atoms[at:end]), self.dress(base, atom.fmt))
                )
            at = end
        return out

    def paragraph(self, old: Old, new_atoms) -> None:
        """Rewrite one paragraph in place, its differences tracked."""
        ops = changes(old.atoms, new_atoms)
        if not any(op[0] for op in ops):
            return
        node, marks = old.node, list(old.marks)
        for child in list(node):
            if child.tag != q("w:pPr"):
                node.remove(child)
        shelf = lambda upto: [  # noqa: E731
            node.append(marks.pop(0)[1]) for _ in range(sum(m[0] <= upto for m in marks))
        ]

        def put(first, last, gone):
            at = first
            while at < last:
                shelf(at)
                stop = min([last] + [m[0] for m in marks if at < m[0] < last])
                holder = None
                for made, link in self.old_nodes(old.atoms[at:stop], gone):
                    if gone and link is None and holder is not None:
                        holder.append(made)
                        continue
                    holder = None
                    if gone:
                        struck = self.track("del")
                        struck.append(made)
                        made = struck
                        holder = struck if link is None else None
                    if link is not None:
                        wrap = etree.SubElement(node, link.tag, link.attrib)
                        wrap.append(made)
                    else:
                        node.append(made)
                at = stop

        for change, i1, i2, j1, j2 in ops:
            holder = None
            if change and j1 < j2:
                holder = self.track("ins")
                holder.extend(self.new_nodes(new_atoms[j1:j2], old.base))
            # Google sets a new equation in the size of the text before it. One that takes the
            # place of a subscript therefore goes in ahead of what it replaces.
            ahead = holder is not None and i1 < i2 and new_atoms[j1].kind == "math"
            ahead = ahead and old.atoms[i2 - 1].fmt[-1:] in ("_", "^")
            if ahead:
                shelf(i1)
                node.append(holder)
            put(i1, i2, change)
            if holder is not None and not ahead:
                node.append(holder)
        shelf(len(old.atoms))

    def strike(self, old: Old, mark=True) -> None:
        self.paragraph(old, [])
        if mark:
            self.mark_end(old.node, "del")

    def strike_break(self, old: Old) -> None:
        for run in old.node.findall(q("w:r")):
            holder = self.track("del")
            run.addprevious(holder)
            holder.append(run)
        self.mark_end(old.node, "del")

    def mark_end(self, node, kind) -> None:
        """Track the paragraph itself, not only its words."""
        ppr = node.find(q("w:pPr"))
        if ppr is None:
            ppr = etree.Element(q("w:pPr"))
            node.insert(0, ppr)
        rpr = ppr.find(q("w:rPr"))
        if rpr is None:
            rpr = etree.SubElement(ppr, q("w:rPr"))
        rpr.insert(0, self.track(kind))

    def fresh(self, new: New, like: Old):
        """A new paragraph, laid out like `like`."""
        node = etree.Element(q("w:p"))
        ppr = like.node.find(q("w:pPr"))
        if ppr is not None:
            ppr = copy.deepcopy(ppr)
            for stale in ppr.findall(q("w:rPr") + "/*"):
                if stale.tag in (q("w:ins"), q("w:del")):
                    stale.getparent().remove(stale)
            node.append(ppr)
        self.mark_end(node, "ins")
        if new.atoms:
            holder = self.track("ins")
            holder.extend(self.new_nodes(new.atoms, like.base))
            node.append(holder)
        return node

    def table(self, node, rows, media) -> None:
        for column in node.iter(q("w:tblGrid")):
            grid = column.findall(q("w:gridCol"))
            if [c.get(q("w:w")) for c in grid] == TABLE_1_WIDTHS[0]:
                for cell, width in zip(grid, TABLE_1_WIDTHS[1], strict=True):
                    cell.set(q("w:w"), width)
        old_rows = node.findall(q("w:tr"))
        # Only the first row is a header to repeat when a table runs onto a second page.
        for row in old_rows[1:]:
            for flag in row.iter(q("w:tblHeader")):
                flag.set(q("w:val"), "0")
        first = lambda row: "".join(row).strip()  # noqa: E731
        old_text = [
            [Old(c.find(q("w:p")), media).text.strip() for c in r.findall(q("w:tc"))]
            for r in old_rows
        ]
        new_text = [[c.text.strip() for c in r] for r in rows]
        # Rows are matched by the numbers they hold, so a renamed row is the same row.
        pairs, at = {}, 0
        for j, row in enumerate(new_text):
            hits = [
                i
                for i in range(at, len(old_rows))
                if old_text[i][1:] == row[1:] and (any(row[1:]) or old_text[i][0] == row[0])
            ]
            if j == 0:
                hits = [0]
            if hits:
                pairs[j], at = hits[0], hits[0] + 1
            elif first(row) and any(row[1:]):
                near = max(
                    range(at, len(old_rows)),
                    key=lambda i: sum(x == y for x, y in zip(old_text[i], row, strict=False)),
                )
                pairs[j], at = near, near + 1
        if set(pairs.values()) != set(range(len(old_rows))):
            raise SystemExit(
                f"rows of a table left over: {set(range(len(old_rows))) - set(pairs.values())}"
            )
        last = old_rows[0]
        for j, row in enumerate(rows):
            if j in pairs:
                last = old_rows[pairs[j]]
                olds = [Old(c.find(q("w:p")), media) for c in last.findall(q("w:tc"))]
                if len(olds) != len(row):
                    raise SystemExit(f"a row of another shape: {new_text[j]}")
                for old, new in zip(olds, row, strict=True):
                    lead = old.atoms[: len(old.text) - len(old.text.lstrip())]
                    trail = old.atoms[len(old.text.rstrip()) :] if old.text.strip() else []
                    atoms = new.atoms
                    if lead and not new.text[:1].isspace():
                        atoms = lead + atoms
                    self.paragraph(old, atoms + trail)
                continue
            made = copy.deepcopy(old_rows[pairs[min(k for k in pairs if k > j)]])
            for cell, new in zip(made.findall(q("w:tc")), row, strict=True):
                old = cell.find(q("w:p"))
                cell.replace(old, self.fresh(new, Old(old, media)))
            # The rule under the header stays above the new row, not below it as well.
            for edge in old_rows[pairs[min(k for k in pairs if k > j)]].iter(q("w:top")):
                edge.set(q("w:sz"), "0")
                edge.set(q("w:val"), "nil")
            props = made.find(q("w:trPr"))
            props.append(self.track("ins"))
            last.addnext(made)
            last = made


def likeness(old, new) -> float:
    if isinstance(new, list) or not isinstance(old, Old):
        return 1.0 if isinstance(new, list) and not isinstance(old, Old) else -1
    pics = (
        [a.text for a in old.atoms if a.kind == "image"],
        [a.text for a in new.atoms if a.kind == "image"],
    )
    if pics[0] or pics[1]:
        return 1.0 if [REDRAWN.get(p, p) for p in pics[0]] == pics[1] else -1
    a, b = old.text.split(), new.text.split()
    if not a or not b:
        return -1
    if new.text.startswith("Supplement S"):  # a new list, not a rewording of the old one
        return -1
    if (old.kind.startswith("Heading")) != new.kind.startswith("Heading") and old.text != new.text:
        return -1
    if old.text == new.text:
        return 1.5
    label = re.match(r"(Figure|Table|Supplement) \S+", new.text)
    if label and old.text.startswith(label.group(1)) and new.kind == "body" and len(a) < 130:
        # Captions and titles are matched by what they describe, since numbers moved.
        a, b = a[2:], b[2:]
    shared = sum((Counter(a) & Counter(b)).values())
    score = shared / max(1, min(len(a), len(b))) * 0.5 + shared / max(len(a), len(b), 1) * 0.5
    return score if score > 0.38 else -1


def is_supplement(new) -> bool:
    return isinstance(new, New) and new.text.startswith("Supplement S")


def align(olds, news) -> list[tuple]:
    n, m = len(olds), len(news)
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    score = [[likeness(o, w) for w in news] for o in olds]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best[i][j] = max(best[i + 1][j], best[i][j + 1], score[i][j] + best[i + 1][j + 1])
    i = j = 0
    out = []
    while i < n or j < m:
        if i < n and j < m and score[i][j] > 0 and best[i][j] == score[i][j] + best[i + 1][j + 1]:
            out.append((i, j))
            i, j = i + 1, j + 1
        elif (
            i < n
            and best[i][j] == best[i + 1][j]
            # Where both are possible the new paragraph goes in first, so that it follows
            # the text it belongs to; a new list goes in after the old one.
            and (j == m or best[i][j] != best[i][j + 1] or is_supplement(news[j]))
        ):
            out.append((i, None))
            i += 1
        else:
            out.append((None, j))
            j += 1
    return out


def main() -> None:
    source = zipfile.ZipFile(OFFICIAL)
    parts = {name: source.read(name) for name in source.namelist()}
    rels = etree.fromstring(parts["word/_rels/document.xml.rels"])
    media = {r.get("Id"): Path(r.get("Target")).name for r in rels}
    # A picture the manuscript also has keeps its name; the names are checked by content.
    for name in ("image2.png",):
        ours = (ROOT / "paper" / "media" / name).read_bytes()
        if hashlib.sha256(ours).digest() != hashlib.sha256(parts[f"word/media/{name}"]).digest():
            raise SystemExit(f"{name} differs between the manuscript and the official file")
    root = etree.fromstring(parts["word/document.xml"])
    body = root.find(q("w:body"))
    olds = []
    for node in body:
        if node.tag == q("w:p"):
            old = Old(node, media)
            style = node.find(q("w:pPr") + "/" + q("w:pStyle"))
            old.kind = style.get(q("w:val")) if style is not None else "body"
            olds.append(old)
        elif node.tag == q("w:tbl"):
            olds.append(node)
    news = read_new()
    # The heading over the tables belongs to the manuscript file only.
    news = [n for n in news if not (isinstance(n, New) and n.text == "Tables")]
    # In the official file the picture of Figure 2 and its caption are one paragraph.
    for place, new in enumerate(news):
        if isinstance(new, New) and [a.text for a in new.atoms] == ["figure2_measures.png"]:
            new.atoms += news[place + 1].atoms
            new.text = "".join(a.text for a in new.atoms)
            del news[place + 1]
            break
    writer, new_rels = Writer(parts, rel_names := {}), rel_names
    report, after = [], None
    pairs = align(olds, news)
    last_text = max(i for i, o in enumerate(olds) if isinstance(o, Old))
    template = {
        "body": next(
            o for o in olds if isinstance(o, Old) and o.text.startswith("The English orth")
        )
    }
    for o in olds:
        if isinstance(o, Old) and o.text and o.kind.startswith("Heading"):
            template.setdefault(o.kind, o)
    template = copy.deepcopy({k: None for k in template}) | {
        k: Old(copy.deepcopy(v.node), media) for k, v in template.items()
    }
    reference = Old(
        copy.deepcopy(
            next(o.node for o in olds if isinstance(o, Old) and o.text.startswith("Baayen"))
        ),
        media,
    )
    caption = Old(
        copy.deepcopy(
            next(o.node for o in olds if isinstance(o, Old) and o.text.startswith("Figure 1."))
        ),
        media,
    )
    picture = Old(
        copy.deepcopy(
            next(
                o.node
                for o in olds
                if isinstance(o, Old) and o.atoms and o.atoms[0].kind == "image"
            )
        ),
        media,
    )
    in_references = struck_page = False
    for i, j in pairs:
        if i is not None and isinstance(olds[i], Old) and olds[i].kind.startswith("Heading"):
            in_references = olds[i].text.startswith("References") or (
                in_references and not olds[i].text
            )
        if i is not None and j is not None:
            if isinstance(news[j], list):
                writer.table(olds[i], news[j], media)
                after = olds[i]
            else:
                writer.paragraph(olds[i], news[j].atoms)
                after = olds[i].node
        elif i is not None:
            old = olds[i]
            if not isinstance(old, Old):
                raise SystemExit("a table of the official file has no match")
            if old.text.strip() or old.kind.startswith("Heading"):
                report.append(f"struck   {old.kind:<9}{old.text[:90]!r}")
                writer.strike(old, mark=i != last_text)
                struck_page = struck_page or old.kind == "Heading1"
            elif struck_page and old.breaks():
                # The page struck above it is gone, so its page break goes too.
                report.append("struck   the page break after it")
                writer.strike_break(old)
                struck_page = False
            after = old.node
        else:
            new = news[j]
            if new.atoms and new.atoms[0].kind == "image":
                like = picture
            elif re.match(r"(Figure|Supplement) S?\d", new.text):
                like = caption
            elif new.kind == "body" and in_references:
                like = reference
            else:
                like = template[new.kind]
            report.append(f"added    {new.kind:<9}{new.text[:90]!r}")
            made = writer.fresh(new, like)
            after.addnext(made)
            after = made
    for rid, name in new_rels.items():
        etree.SubElement(
            rels,
            "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship",
            Id=rid,
            Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
            Target=f"media/{name}",
        )
    save = partial(etree.tostring, xml_declaration=True, encoding="UTF-8", standalone=True)
    parts["word/document.xml"], parts["word/_rels/document.xml.rels"] = save(root), save(rels)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as made:
        for name in sorted(parts, key=lambda n: (n != "[Content_Types].xml", n)):
            made.writestr(name, parts[name])
    print(f"wrote {OUT.relative_to(ROOT)}: {dict(writer.tally)}")
    if "--log" in sys.argv:
        print("\n".join(report))


if __name__ == "__main__":
    main()
