"""Stitch the section reviews and the lead editor's front matter into one review page."""
import base64
import html
import io
import json
import re
import sys
from pathlib import Path

from PIL import Image

W = Path(__file__).parent
REPO = Path("/home/nathan/Code/2028-SSR-Special-Issue")
FIG = REPO / "data" / "derived" / "figures"
OUT = REPO / "SSR_review.html"

sys.path.insert(0, str(W))
import front  # noqa: E402  (the lead editor's own text, beside this file)

ORDER = ["intro", "method", "analytic", "results", "discussion", "audit"]
REPLIES_ALREADY_POSTED = {9, 11, 14, 21}
COMMENTS = {}
for block in re.split(r"\n(?=COMMENT \d+ \|)", (W / "comments.txt").read_text(encoding="utf8")):
    m = re.match(r"COMMENT (\d+) \| ([^|]+) \|", block)
    if m:
        says = re.search(r"says: (.*)", block, re.S)
        text = says.group(1).strip() if says else ""
        text = re.sub(r"\s*@\S+@\S+.*", "", text, flags=re.S).replace(" /  / ", " ").strip()
        COMMENTS[int(m.group(1))] = (m.group(2).strip(), text)

esc = html.escape


def paras(text, cls=""):
    if not text:
        return ""
    return "".join(f'<p class="{cls}">{esc(p.strip())}</p>' for p in re.split(r"\n\s*\n|\n", text) if p.strip())


def image(stem, width=1500):
    im = Image.open(FIG / f"{stem}.png").convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def copybox(label, text, cls="ms"):
    return (f'<div class="box {cls}"><div class="boxhead"><span>{esc(label)}</span>'
            f'<button class="copy" type="button">Copy</button></div><div class="copytext">{paras(text)}</div></div>')


def item_html(it):
    kind, prio = it.get("kind") or "clarity", it.get("priority") or "should"
    cids = [c for c in (it.get("comment_ids") or []) if c in COMMENTS]
    names = sorted({COMMENTS[c][0] for c in cids})
    out = [f'<article class="item p-{esc(prio)} k-{esc(kind)}" id="{esc(it["id"])}" data-prio="{esc(prio)}" '
           f'data-kind="{"comment" if cids else esc(kind)}">']
    out.append('<header><label class="done"><input type="checkbox" data-id="%s"><span>done</span></label>' % esc(it["id"]))
    out.append(f'<span class="iid">{esc(it["id"])}</span><span class="badge b-{esc(prio)}">{esc(prio)}</span>'
               f'<span class="badge b-kind">{esc(front.KIND_NAMES.get(kind, kind))}</span>')
    for n in names:
        out.append(f'<span class="badge b-who">{esc(n)}</span>')
    out.append(f'<span class="where">{esc(it.get("where") or "")}</span></header>')
    if it.get("now"):
        out.append(f'<div class="row"><h5>It now reads</h5><blockquote class="now">{paras(it["now"])}</blockquote></div>')
    for c in cids:
        who, says = COMMENTS[c]
        out.append(f'<div class="row"><h5>{esc(who)} wrote</h5><blockquote class="said">{paras(says)}</blockquote></div>')
    if it.get("problem"):
        out.append(f'<div class="row"><h5>What is wrong</h5>{paras(it["problem"])}</div>')
    if it.get("do"):
        out.append(f'<div class="row do"><h5>What to do</h5>{paras(it["do"])}</div>')
    if it.get("replacement"):
        out.append(copybox("Text to paste", it["replacement"]))
    if it.get("reply"):
        out.append(copybox("Reply to post on the comment", it["reply"], "reply"))
    out.append("</article>")
    return "".join(out)


def revised_html(sec, label):
    rows = []
    for r in sec.get("revised", []):
        if r.get("heading"):
            rows.append(f'<h4 class="mshead">{esc(r["heading"])}</h4>')
        if r.get("text"):
            rows.append(paras(r["text"], "mspara"))
    if not rows:
        return ""
    return (f'<details class="revised"><summary>{esc(label)}</summary>'
            '<div class="box ms"><div class="boxhead"><span>Revised text</span><button class="copy" type="button">Copy all</button></div>'
            f'<div class="copytext">{"".join(rows)}</div></div></details>')


def apply_subs(key, sec):
    for old, new, fields in front.SUBS.get(key, []):
        n = 0
        for it in sec["items"]:
            for f in fields:
                if f != "revised" and it.get(f) and old in it[f]:
                    n += it[f].count(old)
                    it[f] = it[f].replace(old, new)
        if "revised" in fields:
            for r in sec.get("revised", []):
                if r.get("text") and old in r["text"]:
                    n += r["text"].count(old)
                    r["text"] = r["text"].replace(old, new)
        if n == 0:
            print(f"  !! no match in {key}: {old[:70]!r}")
    # Google Docs shows no comment numbers, so an item names the co-author, not a number.
    tidy = ((r" \(comments? \d+(?:(?:,| and| to) \d+)*(?:, on P\d+ and P\d+)?\)", ""),
            (r"(['’]s) comment \d+", r"\1 comment"),
            (r"the answer to comment \d+", "the answer to Jay Rueckl's comment"),
            (r"the turn comment \d+ asks", "the turn Jay Rueckl's comment asks"))
    for it in sec["items"]:
        for f in ("problem", "do", "reply", "replacement"):
            if it.get(f):
                for pattern, repl in tidy:
                    it[f] = re.sub(pattern, repl, it[f])
                if re.search(r"[Cc]omments? \d", it[f]):
                    print("  !! comment number left in", it["id"], f)


sections, nav, total, by_comment = [], [], 0, {}
for key in ORDER:
    sec = json.loads((W / "out" / f"{key}.json").read_text(encoding="utf8"))
    apply_subs(key, sec)
    for it in sec["items"]:
        for (iid, field), value in front.PATCH.get(key, {}).items():
            if it["id"] == iid:
                it[field] = value
    patched = {iid for (iid, _f) in front.PATCH.get(key, {})}
    missing = patched - {it["id"] for it in sec["items"]}
    if missing:
        print("  !! patch targets not found:", missing)
    items = [it for it in sec["items"] if it["id"] not in front.DROP] + front.EXTRA_ITEMS.get(key, [])
    items.sort(key=lambda it: it["id"])
    for it in items:
        for c in it.get("comment_ids") or []:
            by_comment.setdefault(c, []).append(it["id"])
    total += len(items)
    title = front.SECTION_TITLES[key]
    label = ("Reference entries to add or correct" if key == "audit"
             else "The whole section as it would read with every change applied")
    sections.append(
        f'<section id="s-{key}" class="sec"><h2>{esc(title)}</h2><div class="lead">{front.SECTION_LEADS[key]}</div>'
        f'{"".join(item_html(it) for it in items)}{revised_html(sec, label)}</section>')
    nav.append((f"s-{key}", title, len(items)))

for it in front.FIG_ITEMS:
    for c in it.get("comment_ids") or []:
        by_comment.setdefault(c, []).append(it["id"])
total += len(front.FIG_ITEMS)

rows = []
for c in sorted(COMMENTS):
    if c in REPLIES_ALREADY_POSTED:
        continue
    who, says = COMMENTS[c]
    gist = says if len(says) <= 150 else says[:147].rsplit(" ", 1)[0] + " ..."
    links = ", ".join(f'<a href="#{i}">{i}</a>' for i in by_comment.get(c, [])) or "<strong>no item</strong>"
    if c not in by_comment:
        print("  !! comment without an item:", c, who)
    rows.append(f"<tr><td>{esc(who)}</td><td>{esc(gist)}</td><td>{links}</td></tr>")
comments_table = "<table><tr><th>From</th><th>The comment</th><th>Answered in</th></tr>" + "".join(rows) + "</table>"

figs = {name: image(stem) for name, stem in front.FIGURES.items()}
body = front.render(figs, esc, paras, copybox, item_html, comments_table)

nav_html = "".join(f'<a href="#{a}">{esc(t)}</a>' for a, t in front.NAV_TOP)
nav_html += '<div class="navsep">Section by section</div>'
nav_html += "".join(f'<a href="#{a}">{esc(t)} <span class="n" data-sec="{a}">{n}</span></a>' for a, t, n in nav)
nav_html += '<div class="navsep">Across the paper</div>'
nav_html += f'<a href="#figures">Figures <span class="n" data-sec="figures">{len(front.FIG_ITEMS)}</span></a>'
nav_html += "".join(f'<a href="#{a}">{esc(t)}</a>' for a, t in front.NAV_END if a != "figures")

page = (W / "page_template.html").read_text(encoding="utf8")
page = (page.replace("{{NAV}}", nav_html).replace("{{TOP}}", body["top"])
        .replace("{{SECTIONS}}", "".join(sections)).replace("{{END}}", body["end"])
        .replace("{{TOTAL}}", str(total)))

text_only = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "", page)
anchors = set(re.findall(r'id="([^"]+)"', text_only))
dangling = sorted({h for h in re.findall(r'href="#([^"]+)"', text_only) if h not in anchors})
bad = {w: len(re.findall(w, text_only, flags=re.I)) for w in (r"\bclocks?\b", r"\benergy\b", r"\bonsets?\b", r"tipping point", "—")}
for w, n in bad.items():
    if n:
        for m in re.finditer(w, text_only, flags=re.I):
            print("   word never written:", repr(text_only[max(0, m.start() - 80):m.end() + 40]))
print("items", total, "| bytes", len(page), "| dangling links:", dangling)
print("per section:", [(t, n) for _a, t, n in nav])
OUT.write_text(page, encoding="utf8")
(W / "page_text_only.html").write_text(text_only, encoding="utf8")
print("wrote", OUT)
