"""Build the supplement: one PDF for the journal and one Word file for the co-authors.

    python paper/supplement/build.py [folder that `lexlearn supplement` wrote]

Given the folder, it first copies the printed tables, their sidecars and Figure S3 from it,
so that what is printed here is what the study's code wrote. Then it reads `supplement.md`,
puts each table where a line `@@ file | number | title | note` asks for it, and runs pandoc.
A heading `Group: name` in a table becomes a heading over the columns that share the group, and
a first column headed `Measure` becomes a heading over its rows. Every mention of a table, a
figure, an equation or a part of this document becomes a link to it; "Table 1" and "Equation 1",
without the S, belong to the article and stay plain.

Needs pandoc, xelatex and the TeX Gyre Termes fonts. Standard library only.
"""

from __future__ import annotations

import csv
import io
import re
import shutil
import subprocess
import sys
import zipfile
from itertools import groupby
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
TITLE = "Supplemental Material"
SUBTITLE = (
    "Which Words Are Hard for Whom? Using Artificial Learners to Investigate "
    "Individual Differences in Word Reading"
)
#: Width of the first column, as a share of the page, where the default does not suit.
FIRST = {
    "settings": 0.6,
    "word_selection": 0.7,
    "background_selection": 0.75,
    "exposure": 0.55,
    "definitions": 0.24,
    "contrasts": 0.24,
    "learner_weights": 0.3,
    "characteristic_groups": 0.28,
    "testing_occasions": 0.3,
    "analysis_of_variance": 0.3,
    "word_side": 0.17,
    "simulated_correlation": 0.14,
}
#: Columns set as running text, by table.
TEXT = {
    "characteristic_groups": {2: 0.56},
    "word_side": {1: 0.24},
    "simulated_correlation": {1: 0.25},
}
#: Offered as data in the repository; not printed here.
DATA_FILES = ("word_list", "word_scores", "learner_weights_and_sizes")
#: A mention such as "Table S5", "Supplement S4.3" or "Supplements S1 to S3".
MENTION = re.compile(
    r"\b(Table|Figure|Equation|Supplement)(s?) (S\d+(?:\.\d+)?)((?:(?:, and | and | to |, )S\d+(?:\.\d+)?)*)"
)
#: The colour of every link, as red, green and blue in hexadecimal.
LINK = "1F3F77"
PREAMBLE = (
    rf"\definecolor{{linkblue}}{{HTML}}{{{LINK}}}"
    + r"""
\usepackage{graphicx,booktabs,array,longtable,float,placeins,needspace,caption,microtype}
\usepackage{unicode-math}
\setmainfont{TeX Gyre Termes}
\setmathfont{TeX Gyre Termes Math}
% Not titlesec: loaded after hyperref it leaves unnumbered headings without a link target, and
% every entry of the contents then opens at the table before its section.
\makeatletter
\renewcommand{\section}{\@startsection{section}{1}{\z@}%
  {-3.5ex plus -1ex minus -.2ex}{2.3ex plus .2ex}{\normalfont\large\bfseries}}
\renewcommand{\subsection}{\@startsection{subsection}{2}{\z@}%
  {-3.25ex plus -1ex minus -.2ex}{1.5ex plus .2ex}{\normalfont\normalsize\bfseries}}
\makeatother
\setlength{\parskip}{0.5em}\setlength{\parindent}{0pt}
\newcolumntype{C}[1]{>{\centering\arraybackslash}p{#1}}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\setlength{\tabcolsep}{3pt}
\usepackage{fancyhdr}\pagestyle{fancy}\fancyhf{}
\renewcommand{\headrulewidth}{0pt}
\fancyhead[L]{\small SUPPLEMENTAL MATERIAL: FOR REVIEW}\fancyhead[R]{\small\thepage}
\urlstyle{same}
% The link target of a figure sits at its top edge, so that the whole figure comes into view.
\newsavebox{\figurebox}
\newcommand{\figureat}[3]{\sbox{\figurebox}{\includegraphics[width=#2]{#3}}%
  \raisebox{\ht\figurebox}[0pt][0pt]{\hypertarget{#1}{}}\usebox{\figurebox}}
\setcounter{tocdepth}{2}
\makeatletter\setlength{\@fptop}{0pt}\setlength{\@fpbot}{0pt plus 1fil}\makeatother
"""
)


def tex(text: str) -> str:
    text = text.replace("&", r"\&").replace("%", r"\%")
    text = text.replace("ρ", r"$\rho$").replace("×", r"$\times$").replace("−", r"$-$")
    return text.replace("<", r"$<$")


def heads(text: str) -> str:
    """Statistical symbols in italics, as the article sets them."""
    text = tex(text)
    if text in {"M", "SD", "df", "F", "r"}:
        return rf"\textit{{{text}}}"
    text = re.sub(r"^r with", r"\\textit{r} with", text)
    return re.sub(r"^p(,|$)", r"\\textit{p}\1", text)


def widths(name: str, n: int) -> list[float]:
    """Each column's share of the page, the same in the PDF and in the Word file."""
    first = FIRST.get(name, 0.2 if n > 4 else 0.3)
    fixed = TEXT.get(name, {})
    rest = (0.97 - first - sum(fixed.values()) - 0.012 * n) / max(1, n - 1 - len(fixed))
    return [first, *(fixed.get(i, rest) for i in range(1, n))]


def as_tex(name: str, rows: list[list[str]], number: str, title: str, note: str) -> str:
    head, body = rows[0], rows[1:]
    grouped = head[0] == "Measure"
    if grouped:
        head, sections = (
            head[1:],
            [(k, [r[1:] for r in g]) for k, g in groupby(body, key=lambda r: r[0])],
        )
    else:
        sections = [("", body)]
    n = len(head)
    spec = "".join(
        f"{'L' if i == 0 or i in TEXT.get(name, {}) else 'C'}{{{share:.4f}\\linewidth}}"
        for i, share in enumerate(widths(name, n))
    )
    spans = [h.split(": ", 1) if ": " in h else ["", h] for h in head]
    lines = []
    if any(s for s, _ in spans):
        cells, rules, at = [], [], 1
        for label, run in groupby(spans, key=lambda s: s[0]):
            width = len(list(run))
            cells.append(
                rf"\multicolumn{{{width}}}{{c}}{{{tex(label)}}}"
                if label
                else " & ".join([""] * width)
            )
            if label:
                rules.append(rf"\cmidrule(lr){{{at}-{at + width - 1}}}")
            at += width
        lines += [" & ".join(cells) + r" \\", "".join(rules)]
    lines.append(
        " & ".join(heads(h[:1].upper() + h[1:] if s and len(h) > 2 else h) for s, h in spans)
        + r" \\"
    )
    lines.append(r"\midrule")
    for k, (label, part) in enumerate(sections):
        if label:
            lines.append(
                (r"\addlinespace " if k else "")
                + rf"\multicolumn{{{n}}}{{l}}{{\textit{{{tex(label)}}}}} \\"
            )
        previous = None
        for row in part:
            cells = [heads(c) if i == 0 else tex(c) for i, c in enumerate(row)]
            if name == "word_side":
                if previous == row[0]:
                    cells[0] = ""
                elif previous is not None:
                    cells[0] = r"\addlinespace[2pt] " + cells[0]
                previous = row[0]
            elif name == "characteristic_groups" and row is not part[0]:
                cells[0] = r"\addlinespace[2pt] " + cells[0]
            lines.append(" & ".join(cells) + r" \\")
    size = r"\footnotesize" if n > 5 or len(body) > 24 else r"\small"
    noted = rf"\par\smallskip{{\footnotesize\raggedright \textit{{Note.}} {inline(note)}\par}}"
    return "\n".join(
        [
            r"\begin{table}[htbp]",
            rf"\hypertarget{{{anchor(number)}}}{{}}%",
            r"\raggedright",
            rf"\textbf{{{number}}}\par\smallskip",
            rf"\textit{{{tex(title)}}}\par\smallskip",
            size,
            rf"\begin{{tabular}}{{{spec}}}",
            r"\toprule",
            *lines,
            r"\bottomrule",
            r"\end{tabular}",
            noted if note else "",
            r"\end{table}",
        ]
    )


def inline(note: str) -> str:
    done = subprocess.run(
        ["pandoc", "-f", "markdown", "-t", "latex"],
        input=note,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def as_markdown(name: str, rows: list[list[str]], number: str, title: str, note: str) -> str:
    def cell(text: str) -> str:
        if text.startswith("**"):
            return text
        return re.sub(r"([*_|<$])", r"\\\1", text) or "\u00a0"

    if rows[0][0] == "Measure":
        # The measure is a row of its own, as in the PDF, and not a column.
        body = []
        for label, part in groupby(rows[1:], key=lambda row: row[0]):
            body += [[f"**{label}**", *[""] * (len(rows[0]) - 2)], *(row[1:] for row in part)]
        rows = [rows[0][1:], *body]
    n = len(rows[0])
    # Pandoc reads a column's width off its dashes once a row is longer than --columns.
    rule = [
        ":" + "-" * round(200 * share) + ("" if i == 0 or i in TEXT.get(name, {}) else ":")
        for i, share in enumerate(widths(name, n))
    ]
    # This style holds a caption on the page of its table.
    caption = '::: {custom-style="Table Caption"}'
    out = [caption, f"[**{number}**]{{#{anchor(number)}}}", "", f"*{title}*", ":::", ""]
    out.append("| " + " | ".join(cell(c) for c in rows[0]) + " |")
    out.append("|" + "|".join(rule) + "|")
    out += ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows[1:]]
    return "\n".join([*out, "", f"*Note.* {note}" if note else "", ""])


def anchor(name: str) -> str:
    """The link target of a numbered thing: `table-s5` for Table S5."""
    return re.sub(r"[ .]", "-", name.lower())


def linked(text: str, target: str) -> str:
    """Turn every mention of a numbered part of this document into a link to it."""

    def link(kind: str, number: str, shown: str) -> str:
        name = anchor(f"{kind} {number}")
        if target == "docx":
            return f"[{shown}](#{name})"
        # A heading is reached through its label: the target pandoc sets for it stands before the
        # space above the heading, and can be left behind at the foot of the previous page.
        command = rf"\hyperref[{name}]" if kind == "Supplement" else rf"\hyperlink{{{name}}}"
        return f"`{command}{{{shown}}}`{{=latex}}"

    def mention(match: re.Match[str]) -> str:
        kind, plural, number, more = match.groups()
        first = link(kind, number, f"{kind}{plural} {number}")
        return first + re.sub(r"S[\d.]*\d", lambda m: link(kind, m[0], m[0]), more)

    lines = []
    for line in text.split("\n"):
        if line.startswith("@@ "):
            *fixed, note = line.split(" | ", 3)
            line = " | ".join([*fixed, MENTION.sub(mention, note)])
        elif caption := re.match(r"\*\*Figure S\d+\.\*\*", line):
            line = caption[0] + MENTION.sub(mention, line[caption.end() :])
        elif not line.startswith("#"):
            line = MENTION.sub(mention, line)
        lines.append(line)
    return "\n".join(lines)


def targets(text: str, target: str) -> str:
    """Give every heading, figure and equation the name that `linked` points to."""
    text = re.sub(
        r"^(#+ (?:Supplement )?)(S[\d.]*\d)(.*)$",
        lambda m: f"{m[0]} {{#{anchor('Supplement ' + m[2])}}}",
        text,
        flags=re.M,
    )

    def figure(match: re.Match[str]) -> str:
        name = anchor(f"Figure {match[2]}")
        if target == "docx":
            return f"[]{{#{name}}}{match[0]}"
        return f"`\\figureat{{{name}}}{{{match[3]}}}{{{match[1]}}}`{{=latex}}"

    text = re.sub(r'^!\[\]\((figure(S\d+)_\S+)\)\{width="(\S+)"\}$', figure, text, flags=re.M)

    def equation(match: re.Match[str]) -> str:
        name = anchor(f"Equation {match[2]}")
        if target == "docx":
            return f"[]{{#{name}}}{match[0]}"
        return rf"$$\raisebox{{3ex}}[0pt][0pt]{{\hypertarget{{{name}}}{{}}}}{match[1]}"

    return re.sub(r"^\$\$(.*\\tag\{(S\d+)\}.*)$", equation, text, flags=re.M)


def assemble(text: str, target: str) -> str:
    text = targets(linked(text, target), target)

    def place(match: re.Match[str]) -> str:
        name, number, title, note = (part.strip() for part in match.group(1).split(" | ", 3))
        with open(TABLES / f"{name}.csv", newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        if target == "docx":
            return as_markdown(name, rows, number, title, note)
        return "\n```{=latex}\n" + as_tex(name, rows, number, title, note) + "\n```\n"

    text = re.sub(r"^@@ (.*)$", place, text, flags=re.M)
    if left := re.findall(r"^(?:@@|%%|Table:).*$", text, flags=re.M):
        raise SystemExit(f"not filled in: {left}")
    if target == "docx":
        return re.sub(r"\\tag\{(S\d+)\}", r"\\qquad (\\mathrm{\1})", text)
    text = "```{=latex}\n\\clearpage\n```\n\n" + text
    # Floats stay inside the supplement that asks for them.
    return re.sub(
        r"^# (Supplement|References)",
        "```{=latex}\n\\\\FloatBarrier\n```\n\n# \\1",
        text,
        flags=re.M,
    )


def word_style(path: Path) -> None:
    """Write the style file the Word copy is made with: the paper's typeface, black headings
    and small print in tables, in place of pandoc's own look."""
    made = subprocess.run(
        ["pandoc", "--print-default-data-file", "reference.docx"], capture_output=True, check=True
    ).stdout
    with zipfile.ZipFile(io.BytesIO(made)) as old, zipfile.ZipFile(path, "w") as new:
        for item in old.infolist():
            data = old.read(item)
            if item.filename == "word/styles.xml":
                text = data.decode("utf-8")
                face = '<w:rFonts w:ascii="{0}" w:hAnsi="{0}" w:eastAsia="{0}" w:cs="{0}"/>'
                text = re.sub(r"<w:rFonts[^>]*/>", face.format("Times New Roman"), text)
                text = re.sub(r"<w:color [^>]*/>", '<w:color w:val="000000"/>', text)
                text = re.sub(
                    r'(w:styleId="Hyperlink".*?<w:color w:val=)"000000"',
                    rf'\1"{LINK}"',
                    text,
                    count=1,
                    flags=re.S,
                )
                text = re.sub(
                    r'(w:styleId="Compact".*?</w:pPr>)',
                    r'\1<w:rPr><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr>',
                    text,
                    count=1,
                    flags=re.S,
                )
                text = re.sub(r'(w:styleId="Caption".*?)<w:i />', r"\1", text, count=1, flags=re.S)
                data = text.encode("utf-8")
            new.writestr(item, data)


def main() -> None:
    if len(sys.argv) > 1:
        source = Path(sys.argv[1])
        TABLES.mkdir(exist_ok=True)
        for path in sorted(source.glob("*.csv*")):
            if not path.name.startswith(DATA_FILES):
                shutil.copy2(path, TABLES / path.name)
        for suffix in ("png", "eps"):
            shutil.copy2(
                source / f"figure_dimensions.{suffix}", HERE / f"figureS3_dimensions.{suffix}"
            )
    text = (HERE / "supplement.md").read_text(encoding="utf-8")
    preamble = HERE / "preamble.tmp.tex"
    preamble.write_text(PREAMBLE, encoding="utf-8")
    style = HERE / "style.tmp.docx"
    word_style(style)
    try:
        for target in ("pdf", "docx"):
            extra = (
                [
                    "--pdf-engine=xelatex",
                    "-H",
                    str(preamble),
                    "--toc",
                    "-V",
                    "fontsize=11pt",
                    "-V",
                    "geometry=margin=1in",
                    "-V",
                    "colorlinks=true",
                    "-V",
                    "linkcolor=linkblue",
                    "-V",
                    "urlcolor=linkblue",
                    "-V",
                    "toccolor=black",
                ]
                if target == "pdf"
                else ["--reference-doc", str(style), "--columns=20"]
            )
            subprocess.run(
                [
                    "pandoc",
                    "-f",
                    "markdown-implicit_figures+autolink_bare_uris",
                    "-o",
                    str(HERE / f"supplemental_material.{target}"),
                    "-M",
                    f"title={TITLE}",
                    "-M",
                    f"subtitle={SUBTITLE}",
                    *extra,
                ],
                input=assemble(text, target),
                text=True,
                check=True,
                cwd=HERE,
            )
            print("wrote", HERE / f"supplemental_material.{target}")
    finally:
        preamble.unlink()
        style.unlink()


if __name__ == "__main__":
    main()
