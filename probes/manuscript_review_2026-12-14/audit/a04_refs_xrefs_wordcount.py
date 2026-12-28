"""Citations against the reference list, cross-references, and the word count.

Reads numbered.txt only. Run: python3 -I a04_refs_xrefs_wordcount.py numbered.txt
Patterns are printed with their results so the bound of each search is on the page.
Detector control: the citation pattern must find 'Brennan, 2001' (known present) and must
report 'Biemiller' as uncited and 'Ziegler' as unlisted (both known from the brief).
"""
import re, sys
text = open(sys.argv[1], encoding="utf-8").read()
paras = dict(re.findall(r"^\[(P\d{3})\] ?(.*)$", text, flags=re.M))
ids = sorted(paras)
body = [p for p in ids if not ("P100" <= p <= "P128")]
refs = [p for p in ids if "P101" <= p <= "P128"]

# ---- citations
YEAR = r"(?:1[89]|20)\d\d[ab]?"
NAME = r"(?:de |De |van |Van )?[A-Z][A-Za-zÀ-ÿ'’\-]+"
CITE = re.compile(rf"({NAME}(?:(?:,? (?:&|and) {NAME})|(?: et al\.))?),? \(?({YEAR}(?:, {YEAR})*)\)?")
print("PATTERN in-text:", CITE.pattern)
found = {}
for p in body:
    for m in CITE.finditer(paras[p]):
        names, years = m.group(1), m.group(2)
        for y in years.split(", "):
            found.setdefault((names.replace(" and ", " & "), y), []).append(p)
print("\nIN-TEXT CITATIONS (name, year -> paragraphs)")
for k in sorted(found): print("  ", k, sorted(set(found[k])))
# years the pattern did not attach to a name (so a miss is visible)
print("\nYEARS IN BODY NOT CAPTURED BY THE PATTERN")
for p in body:
    covered = [m.span() for m in CITE.finditer(paras[p])]
    for m in re.finditer(YEAR, paras[p]):
        if not any(a <= m.start() < b for a, b in covered):
            print("  ", p, "...", paras[p][max(0, m.start() - 50): m.end() + 10].replace("\n", " "))

REF = re.compile(r"^\s*((?:de |De )?[A-Z][^,(]+),.*?\((\d{4})\)")
listed = {}
print("\nREFERENCE LIST (first author, year, n authors marker)")
for p in refs:
    m = REF.match(paras[p])
    if not m: print("  ", p, "NO AUTHOR-YEAR:", paras[p][:60]); continue
    head = paras[p][: paras[p].index("(" + m.group(2))]
    n_auth = head.count("., ") + 1
    listed[p] = (m.group(1).strip(), m.group(2), head.strip())
    print("  ", p, listed[p][:2], "| head:", head.strip()[:90])

def first_author(names): return re.split(r" et al\.|,? & ", names)[0].strip()
print("\nCITED, NOT LISTED")
missing = []
for (names, y) in sorted(found):
    fa = first_author(names); yy = y[:4]
    cands = [p for p, (a, ly, head) in listed.items() if a.lower() == fa.lower() and ly == yy]
    ok = False
    for p in cands:
        head = listed[p][2]
        others = [n for n in re.split(r",? & ", names)[1:]]
        multi = "et al." in names
        n_listed = len(re.findall(r"[A-Z]\.,", head + ",")) and len(re.findall(r", (?:[A-Z]\. ?)+(?:,|$|&)", head + ","))
        if others and all(o in head for o in others) and head.count("&") >= 1 and len(re.findall(r"\.,", head)) <= 2: ok = True
        elif multi and len(re.findall(r"\.,", head)) >= 2: ok = True
        elif not others and not multi and "&" not in head: ok = True
    if y[-1] in "ab": ok = False if not any(("(" + y + ")") in paras[p] for p in refs) else ok
    if not ok:
        missing.append((names, y)); print("  ", names, y, sorted(set(found[(names, y)])), "| same first author and year in list:", cands)
print("\nLISTED, NOT CITED")
for p, (a, y, head) in listed.items():
    hit = [k for k in found if first_author(k[0]).lower() == a.lower() and k[1][:4] == y]
    if not hit: print("  ", p, a, y)
print("\nYEAR DISAGREEMENTS FOR ONE FIRST AUTHOR GROUP")
for k in sorted(found):
    if k[0].startswith("Compton"): print("  ", k, sorted(set(found[k])))

print("\nVISIBLE DEFECTS IN LISTED ENTRIES")
for p in refs:
    t = paras[p]; d = []
    if t != t.strip(): d.append("leading or trailing space")
    if ".." in t.replace("...", ""): d.append("double period")
    if "..." in t: d.append("three dots with ampersand (APA 7: ellipsis, no ampersand, after 19 authors)" if "... &" in t else "three dots")
    if re.search(r"\d-\d", t.split("https://")[0]): d.append("hyphen in page range")
    if "doi.org" not in t and "github" not in t and not re.search(r"Springer|Wiley|Curran", t): d.append("no DOI")
    if re.search(r"\(\d+\)\.\s*(https|$)", t): d.append("no page range or article number")
    if t.startswith("["): d.append("placeholder")
    if "mono-and" in t: d.append("'mono-and' lacks a space")
    if d: print("  ", p, "; ".join(d))
print("\nOTHER PLACEHOLDERS (pattern: text in square brackets)")
for p in ids:
    for m in re.finditer(r"\[[^\]]*\]", paras[p]): print("  ", p, m.group(0))
print("\nSTRAY PUNCTUATION IN CITATIONS (patterns '; )' and ', 20dd, [A-Z]')")
for p in body:
    for m in re.finditer(r"; \)|\d{4}, [A-Z][a-z]+ et al", paras[p]): print("  ", p, paras[p][max(0, m.start() - 40): m.end() + 20])

# ---- cross-references
print("\nCROSS-REFERENCES (pattern -> paragraphs, in order of appearance)")
for label, pat in [("Figure", r"Figure \d[A-C]?"), ("Table", r"Table \d"), ("Supplement", r"Supplement S?\d"), ("Appendix", r"Appendix A"),
                   ("Equation number", r"\((?:A?\d)\)$|[Ee]quation \(?A?\d\)?|Eq\. ?\(?A?\d"), ("Research question", r"research question \d|RQ ?\d")]:
    seq = [(p, m.group(0)) for p in ids for m in re.finditer(pat, paras[p])]
    print(" ", label, "| pattern", pat); print("    ", seq)
print("\nWORD COUNT (whitespace-separated tokens)")
def n(ps): return sum(len(paras[p].split()) for p in ps)
main = [p for p in ids if "P018" <= p <= "P091"]; app = [p for p in ids if "P129" <= p <= "P139"]; cap = [p for p in ids if "P184" <= p <= "P189"]
print("  main text P018-P091:", n(main), "| appendix P129-P139:", n(app), "| captions P184-P189:", n(cap), "| sum:", n(main) + n(app) + n(cap))
print("  main text without headings (paragraphs of 12 words or more):", sum(len(paras[p].split()) for p in main if len(paras[p].split()) >= 12))
print("  abstract P013-P016:", n([p for p in ids if 'P013' <= p <= 'P016']))
print("  printed at P008:", paras["P008"])
