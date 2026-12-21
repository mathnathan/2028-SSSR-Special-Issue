"""Turn the marked copy of the paper into a Word file with tracked changes and comments.

A probe. Reads paper/drafts/phase4_marked.md, which build.py writes, and writes
paper/drafts/phase4_proposed_cut.docx. Pandoc turns each deletion and insertion span into a
tracked change and each comment span into a Word comment.

    uv run --no-project --with pypandoc-binary --with lxml python -I \
        probes/manuscript/phase4/to_docx.py

Three things pandoc does not do by itself are done here:

1. Table 3 is raw HTML in the paper, because it has cells that span columns. It is read
   apart, as HTML, and set in the place of a marker paragraph.
2. Equation 2, which the cut moves to a supplement, is shown as plain text, so that the
   tracked deletion holds nothing but text.
3. A paragraph that is deleted whole also has its paragraph mark deleted, so that accepting
   the changes leaves no empty paragraph behind.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import pypandoc
from lxml import etree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MARKED = ROOT / "paper" / "drafts" / "phase4_marked.md"
OUT = ROOT / "paper" / "drafts" / "phase4_proposed_cut.docx"
REFERENCE = ROOT / "paper" / "source" / "SSR_2028_manuscript_2026-12-21.docx"
MARKER = "TABLETHREEGOESHERE"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
EQUATION_2 = re.compile(r"\[\$\\widehat\{\\rho\}[^\n]*?\(2\)\]")
EQUATION_2_TEXT = "[ρ̂ = 1 − mean ‖*N*‖*~F~*^2^ / ‖Ĥ‖*~F~*^2^   (2)]"


def to_json(text: str, source: str) -> dict:
    return json.loads(pypandoc.convert_text(text, "json", format=source))


def blocks_with_table(text: str) -> dict:
    first, last = text.index("<table"), text.index("</table>") + len("</table>")
    table = to_json(text[first:last], "html")["blocks"]
    doc = to_json(text[:first] + MARKER + text[last:], "markdown")
    for place, block in enumerate(doc["blocks"]):
        if block["t"] == "Para" and block["c"] == [{"t": "Str", "c": MARKER}]:
            doc["blocks"][place : place + 1] = table
            return doc
    raise SystemExit("the marker for Table 3 was not found after conversion")


def delete_paragraph_marks(path: Path) -> int:
    """Mark the paragraph mark deleted wherever a paragraph holds only deleted text."""
    scratch = path.with_suffix(".tmp.docx")
    count = 0
    with (
        zipfile.ZipFile(path) as source,
        zipfile.ZipFile(scratch, "w", zipfile.ZIP_DEFLATED) as target,
    ):
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename == "word/document.xml":
                tree = etree.fromstring(data)
                for para in tree.iter(f"{{{W}}}p"):
                    deleted = para.findall(f"{{{W}}}del")
                    if not deleted:
                        continue
                    # Any run outside a deletion means the paragraph stays.
                    runs = [
                        run
                        for run in para.findall(f"{{{W}}}r")
                        if run.find(f"{{{W}}}commentReference") is None
                    ]
                    if runs or para.findall(f"{{{W}}}ins"):
                        continue
                    if para.findall(f"{{{W}}}hyperlink"):
                        continue
                    props = para.find(f"{{{W}}}pPr")
                    if props is None:
                        props = etree.SubElement(para, f"{{{W}}}pPr")
                        para.remove(props)
                        para.insert(0, props)
                    run_props = props.find(f"{{{W}}}rPr")
                    if run_props is None:
                        run_props = etree.SubElement(props, f"{{{W}}}rPr")
                    mark = etree.SubElement(run_props, f"{{{W}}}del")
                    mark.set(f"{{{W}}}id", str(90000 + count))
                    mark.set(f"{{{W}}}author", deleted[0].get(f"{{{W}}}author"))
                    mark.set(f"{{{W}}}date", deleted[0].get(f"{{{W}}}date"))
                    count += 1
                data = etree.tostring(tree, xml_declaration=True, encoding="UTF-8", standalone=True)
            target.writestr(item, data)
    shutil.move(scratch, path)
    return count


def main() -> None:
    text = MARKED.read_text(encoding="utf-8")
    text, swapped = EQUATION_2.subn(lambda _: EQUATION_2_TEXT, text)
    if swapped != 1:
        raise SystemExit(f"Equation 2 was found {swapped} times, not once")
    doc = blocks_with_table(text)
    pypandoc.convert_text(
        json.dumps(doc),
        "docx",
        format="json",
        outputfile=str(OUT),
        extra_args=[f"--reference-doc={REFERENCE}", f"--resource-path={ROOT}"],
    )
    marks = delete_paragraph_marks(OUT)
    with zipfile.ZipFile(OUT) as built:
        body = built.read("word/document.xml").decode("utf-8")
        notes = (
            built.read("word/comments.xml").decode("utf-8")
            if "word/comments.xml" in built.namelist()
            else ""
        )
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"  tracked deletions: {body.count('<w:del ')}")
    print(f"  tracked insertions: {body.count('<w:ins ')}")
    print(f"  comments: {notes.count('<w:comment ')}")
    print(f"  paragraphs deleted whole: {marks}")
    print(f"  pictures: {body.count('<pic:pic')}, tables: {body.count('<w:tbl>')}")


if __name__ == "__main__":
    sys.exit(main())
