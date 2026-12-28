"""Assemble out/audit.json from the measured records. Run: python3 -I a05_build_audit_json.py
Reads a02_numbers.json and ../numbered.txt; writes ../out/audit.json; refuses to write a
file holding a word the brief forbids or an em dash.
"""
import json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
A = "/tmp/claude-1000/s/003509429840/scratchpad/v3/audit/"
N2 = A + "a02_numbers.py -> " + A + "a02_numbers.out"
N3 = A + "a03_identities_and_words.py -> " + A + "a03_identities_and_words.out"
N4 = A + "a04_refs_xrefs_wordcount.py -> " + A + "a04_refs_xrefs_wordcount.out"
COND = ("Conditions: tables in data/derived as they stood on 13 December 2026 (analysis tables written at commit 3cce0f0 on 7 December, "
        "acquisition and runs at 9af05ff, words at 2a1aaee, all sidecars clean); read only, one thread, CPU.")

checks = json.loads((HERE / "a02_numbers.json").read_text())
checks.append(dict(paragraph="P107", what="BRIDGE version in the reference", printed="32b66a4", source="bridge_sha in every sidecar of data/derived: 32b66a459500c2decc55bd308502f848021f3526",
                   table_value="32b66a4...", table_rounded="", verdict="match"))
for c in checks:  # the column's own name holds a word the brief forbids; describe it instead
    c["source"] = c["source"].replace("spectrum log2 component 3 cross_clock_word", "spectrum table, acquisition point, component 3, the column for agreement of word scores across the two measures (named in a02_numbers.py)")

def tally(prefix): return sum(1 for c in checks if c["verdict"].startswith(prefix))
counts = {
    "numbers_checked": len(checks),
    "matched": sum(1 for c in checks if c["verdict"] == "match"),
    "matched_with_a_qualification": sum(1 for c in checks if c["verdict"].startswith("match ") or c["verdict"] == "context"),
    "label_differs": tally("label differs"),
    "asymmetric": tally("asymmetric"),
    "mismatched": tally("MISMATCH"),
    "not_found": tally("not found"),
    "references_cited_and_missing": 11,
    "references_listed_and_not_cited": 1,
    "cross_reference_faults": 9,
}
assert sum(v for k, v in counts.items() if k in ("matched", "matched_with_a_qualification", "label_differs", "asymmetric", "mismatched", "not_found")) == len(checks), counts

items = []
def item(paragraph, where, kind, priority, now, problem, do, replacement=None):
    items.append(dict(id=f"AUDIT-{len(items)+1:02d}", paragraph=paragraph, where=where, kind=kind, priority=priority, now=now,
                      problem=problem, do=do, replacement=replacement, comment_ids=[], reply=None))

# ------------------------------------------------------------------ Task 1: numbers
item("P061", "Results, Reliability of the Interaction, last sentence of the first paragraph", "error", "must",
     "approximately 77% of the variance remaining after overall word difficulty was removed",
     "The tables give 78.7%, which rounds to 79%. With overall word difficulty set aside, what remains is the learner main effect (`share_alpha` = .00468) and the interaction (`share_h` = .01726), and .01726 / (.01726 + .00468) = .7868. The printed 77% is what the rounded figures give, 1.7 / (1.7 + 0.5) = .773. Measured by " + N2 + " (row P061, summary table, acquisition point). " + COND,
     "Change 77% to 79%.",
     "it accounted for approximately 79% of the variance remaining after overall word difficulty was removed")
item("P075", "Discussion, opening paragraph, the sentence beginning 'Nevertheless'", "error", "must",
     "a difference of approximately 20% in the amount of training experience",
     "The Results (P063) give 19% for the same quantity, and the table supports 19%: the root-mean-square interaction effect is 0.2471 doublings (`interaction_rms`, summary table), and 2 to that power is 1.187, so 18.7% more. Measured by " + N2 + " (rows P063 and P075).",
     "Change 20% to 19%, so that the Discussion repeats the Results.",
     "a difference of approximately 19% in the amount of training experience")
item("P063", "Results, Reliability of the Interaction, second sentence of the last paragraph", "clarity", "should",
     "approximately 19% more or fewer training examples than predicted",
     "The percentage holds in one direction only. An interaction effect of 0.247 doublings is a factor of 1.187: a word acquired late by that much needed 18.7% more presentations than predicted, and a word acquired early by that much needed 15.7% fewer (1 minus 1/1.187), not 19% fewer. Measured by " + N2 + " (row P063, 'fewer presentations than predicted'). The 16% is new to the paper and comes from that script.",
     "State the factor, or give both percentages. Also change 'training examples' to 'presentations', the word the Method uses for the same unit.",
     "corresponding to approximately 19% more presentations than predicted for a word acquired late, or 16% fewer for a word acquired early")
item("P015", "Abstract, Results, second sentence", "error", "should",
     "Three dimensions carried 97% of it",
     "The Results give two values, 97.6% for the acquisition point and 96.6% for the relative acquisition point, and the spectrum table confirms both (the `variance_share` of components 1 to 3 sums to .97597 and .96579). Rounded to a whole number these are 98% and 97%, so the single figure 97% matches only the relative acquisition point. Measured by " + N2 + " (rows P015 and P065).",
     "Write 'about 97%', which is true of both measures, or give both values.",
     "Three dimensions carried about 97% of it")
item("P015", "Abstract, Results, first sentence", "clarity", "consider",
     "(reliability .97)",
     "The value is the acquisition point's, .97295 in the variance table (.973 in P062 and Table 2). The relative acquisition point's reliability is .95122 (.951). The Abstract gives the higher of the two and does not say that there are two measures. Measured by " + N2 + " (rows P015, P062, P162).",
     "Leave .97 if the Abstract is to report the acquisition point only, and say so. Otherwise give both.",
     "(reliability .97 on the acquisition point and .95 on the relative acquisition point)")
item("P036", "Method, Words and Training, last sentence of the fourth paragraph", "error", "should",
     "(|ρ| ≤ .21)",
     "The largest of the three Spearman correlations of OPC with the other characteristics is .2042 (density); the others are .1798 in size (length) and .0741 (frequency). The bound as printed is true, but the value rounds to .20, and the facts measured today give .20. Measured by " + N3 + " (section 'P036 word facts') and by the sidecar of the words table (`feature_correlations`).",
     "Change .21 to .20.",
     "(|ρ| ≤ .20)")
item("P036", "Method, Words and Training, the example in parentheses in the second sentence", "clarity", "consider",
     "(mint has hint, mist, and mints)",
     "Not found: the words and neighbours tables hold the number of each word's neighbors, not which words they are, and mints is not one of the study's words, so the three examples could not be checked against a table. Each is one letter from mint by the rule stated. The words table gives mint 32 neighbors in the model's dictionary, so the sentence as written undercounts. The two OPC values are confirmed: pint 1.75, mint 1.375. Measured by " + N3 + " (section 'P036 word facts').",
     "Mark the three words as examples.",
     "(the neighbors of mint include hint, mist, and mints)")
item("P038", "Method, Human Data and Ethics, second sentence", "error", "should",
     "1,907 U.S. children in Grades 1 through 5, ranging in age from 6 to 13 years",
     "Not found in any derived table: I searched every table and sidecar in data/derived for the size, grades and ages of the d-ELP sample. The only record in the repository is a line of text, data/external/MANIFEST.toml line 129, which reads '1,907 US children in grades 1 to 6, aged 6 to 13'. It agrees with the manuscript on 1,907 and on the ages and disagrees on the grades (1 to 6 against 1 through 5). This is a hypothesis, not a measurement: the manifest is a description, and I did not open the children's file.",
     "Check the grade range against Compton et al. (2026) and correct whichever is wrong. If the manifest is the one in error, correct it in the same change.",
     None)
item("P045", "Method, Design, second sentence", "clarity", "consider",
     "to give the interaction a reliability of at least .90 on both measures",
     "Not found in a table: the pilot, variance and summary tables hold no row for a target of .90, and the pilot table holds no reliability at all. The figure is in the research outline (line 110, the aim; line 112, reliabilities of .947 and .905 after 24 runs per learner). The final reliabilities, .973 and .951, meet it. The rest of the paragraph is confirmed by the design table: 8 learners, 48 runs each, 384 runs, four groups of 12 per learner, and 8 x 6,309 x 48 = 2,422,656 acquisition points. Measured by " + N2 + " (rows P045).",
     "No change to the number. The Data Availability Statement says every statistic is a row of a table; this one is a design aim, so that sentence still holds.",
     None)
item("P069", "Results, RQ3, third and fourth sentences", "error", "must",
     "With word difficulty removed, an alignment of .122 remained. Because a planted component with no relation to consistency read .15 after the same step (Supplement S5), we take the remaining alignment as a check passed, not as an estimate of size.",
     "Both numbers are confirmed (.1224 in the naming table; .1485 as the median of 100 test arrays in the recovery table, plant `link_0`, with a largest value of .158). But the recovery table shows that this check could not have failed. After word difficulty is removed, a first dimension built to have no relation to consistency reads .148, one built with a relation of .10 reads .036, one built with .20 reads .081, and the real dimensions planted as they are read .122. The figure does not rise with the size of the true relation, and the observed .122 is lower than what no relation at all produces. So it cannot support the claim in P028 that consistency is related to the first dimension 'independent of overall word difficulty'. Measured by " + N2 + " (block 'recovery rows used', statistic `link_beyond_median`, acquisition point). The plain correlation behaves as it should: with no relation planted it reads .003 and the test passes in 0 of 100 arrays, and with .10 planted it passes in 100 of 100.",
     "Do not call the check passed. Say what the recovery check showed, and remove 'independent of overall word difficulty' from the hypothesis in P028 and from any sentence that leans on it, or replace this check with one that can fail. The replacement below keeps both numbers.",
     "With word difficulty removed, a correlation of .122 remained. This figure cannot be interpreted: in the recovery checks, a first dimension built to have no relation to consistency gave .15 after the same step (Supplement S5), because that dimension is itself related to word difficulty.")
item("P070", "Results, RQ3, first three sentences; and the note to Table 3 (P181)", "error", "should",
     "For the relative acquisition point the alignment was .101 (same p values).",
     "The value .101 and its two p values are confirmed in the naming table. The recovery table shows what they are worth. With a first dimension built to have no relation to consistency, the relative acquisition point read .108 (5th to 95th percentile over 100 arrays: .102 to .113), and both tests were passed in 100 of 100 arrays. With the real dimensions planted it read .099 (.096 to .102). The observed .101 lies between the two, so on this measure neither the value nor its p values distinguish a relation from none. The paragraph says as much in its second sentence, yet '(same p values)' and the note to Table 3 ('on both measures') still present the p values as evidence. Measured by " + N2 + " (block 'recovery rows used': plants `link_0` and `components_3`, relative measure, statistics `link_p05`, `link_median`, `link_p95`, `link_null_rate`, `link_shuffle_rate`).",
     "Delete '(same p values)' in P070. In the note to Table 3, give the p values for the acquisition point only and say that on the relative acquisition point the same test passes whether or not the first dimension is related to consistency (Supplement S5). The evidence that consistency matters on the relative measure is then the contrast in P071 (r = .10) and the multiple correlation in P073 (.12), and the sentence beginning 'Taken together' should rest on those.",
     "For the relative acquisition point the correlation was .101.")
item("P058", "Method, last sentence of the Analytic Approach", "clarity", "consider",
     "it reports a dimension where none exists at close to the nominal 5% rate and recovers the dimensions that were built in",
     "The first half is confirmed: with nothing planted, a dimension exceeded chance in 3.5% of 200 test arrays on the acquisition point and 4.5% on the relative acquisition point. The second half holds for the acquisition point (the three planted dimensions came back with median agreement .996, .994 and .978) and less well for the relative acquisition point (.63, .57 and .86), because the dimensions were planted on the acquisition point. One more row belongs in Supplement S5: with three dimensions planted, more than three exceeded the 95th percentile of chance in 100 of 100 arrays on both measures, and the extra ones agreed between halves at .05 to .15. The first criterion alone therefore keeps too many once real dimensions are present, and the second criterion is what holds the number at three. Measured by " + N3 + " (section 'P058 / S5 recovery').",
     "Keep the sentence if the lead editor's new Analytic Approach names both criteria. In Supplement S5 report the three rows above. In the sentence, limit 'recovers the dimensions' to the acquisition point or give the range.",
     None)
item("P065", "Results, RQ2, third sentence", "clarity", "consider",
     "Each exceeded its null at least fourfold",
     "Confirmed: the six ratios of a dimension's singular value to the 95th percentile of chance are 8.19, 7.89 and 4.48 (acquisition point) and 6.23, 5.10 and 4.09 (relative acquisition point). The reader should also know that dimensions 4 to 7 exceed that percentile too, by 1.2 to 1.9 times, on both measures: the spectrum table marks all seven as larger than chance. What sets the first three apart is their size and their agreement between halves (.90 to .98, against .56 or less), which the paragraph reports correctly. Measured by " + N2 + " (rows P065) and " + N3 + " (last lines).",
     "Leave the numbers. Make sure the sentence on the remaining dimensions does not imply that they failed the comparison with chance; they failed the second criterion.",
     "The remaining dimensions also exceeded chance, but they were small, each under 2% of the systematic interaction variance, and agreed only partly between halves (.56 or less). We do not interpret them.")
item("P078", "Discussion, Learner Differences and Word Difficulty, first sentence of the second paragraph", "clarity", "consider",
     "differences in word exposure ... accounted for the largest dimension of systematic learner-by-word interaction variance",
     "This holds cleanly for the relative acquisition point, where the first dimension correlates 1.00 with exposure. For the acquisition point the first dimension correlates .81 with exposure and .58 with encoder depth, as P065 says. The claim survives in a form that does not depend on single dimensions: the share of the interaction sum of squares that lies along each design factor is .47 for exposure, .39 for encoder depth and .10 for decoder depth on the acquisition point, and .55, .25 and .14 on the relative acquisition point. Measured by " + N2 + " (row P078; naming table, `projected_sum_squares` over the variance table's `sum_squares_h`).",
     "Say 'the largest share' in place of 'the largest dimension'. The shares above are not in the manuscript; add them only if the authors want the claim quantified.",
     "differences in word exposure, rather than differences in the computational architecture of the artificial learners, accounted for the largest share of systematic learner-by-word interaction variance")
item("P133", "Appendix A, sentence after equation A1", "clarity", "should",
     "its expected noise variance is (L − 1)(W − 1)σ²/S, with σ² the training run variance of an acquisition point",
     "The formula reproduces the split halves only for one reading of σ². With the word-by-run term within learner (σ = 0.305, the value in Table 2) it gives 85.62, against 85.67 from the 1,000 split halves. With the plain variance among a cell's 48 runs (σ = 0.3095) it gives 88.12. The sentence does not say which is meant, and the quantity is a sum of squares, not a variance. Measured by " + N2 + " (row P133; variance table, `ms_error`, `ms_pooled`, `sum_squares_null_mean`).",
     "For the lead editor, who is rewriting Appendix A: define σ² as the variance of one run on one word after the run's own mean is removed, the same σ as in Table 2, and call the quantity a sum of squares.",
     "under independent chance variation the sum of squares it owes to chance is expected to be (L − 1)(W − 1)σ²/S, where σ² is the variance of one training run on one word after that run's own mean is removed (Table 2)")
item("P008", "Title page, word count", "error", "must",
     "Word count. 3,993",
     "Counting whitespace-separated words in the numbered manuscript gives 6,912 for the main text (P018 to P091, headings included), 279 for Appendix A and 302 for the figure captions: 7,493 in all, against the 3,993 printed. The Abstract holds 302 words. Measured by " + N4 + " (section 'WORD COUNT').",
     "Recount after the revision and replace the figure. As it stands the paper is well over the journal's limit.",
     None)
item("P185", "Figure 2 caption, last sentence", "error", "must",
     "The learners now agree except on word 4, the one word that changed its place in the order.",
     "In panel C of the figure two words change place, not one: word 4 moves up to fifth and word 5 moves down to fourth. Read from data/derived/figures/figure_measures.png. The rest of the caption matches the figure (six words, two learners, later lapses moving the acquisition point later).",
     "Correct the sentence. Redrawing the panel cannot rescue it: when one word changes its rank, at least one other must.",
     "The learners now agree except on words 4 and 5, which trade places.")
item("P144", "Table 1, the learner labels in the last four rows (P148 to P151)", "clarity", "consider",
     "e2d2b",
     "The tables name these four learners e2d2b4174, e2d4b4174, e4d2b4174 and e4d4b4174. Every other cell of Table 1 matches the design table: layers, background words, words trained (6,309 and 10,483), passes (762.3 and 593.5, printed as 762 and 594), runs, and the shared settings in the note (width 128, 4 attention heads, one mixing layer, four vectors). Measured by " + N2 + " (rows P144 to P152).",
     "Keep the short labels, and say in the note that the shared data name these learners with the number of background words appended, so that a reader of the data can match them.",
     None)
item("P040", "Method and Results, every number not listed in another item", "clarity", "consider",
     None,
     "Record of what matched. Of " + str(counts["numbers_checked"]) + " printed numbers checked, " + str(counts["matched"]) + " match their table row outright; each is listed under `checks` in this file with its paragraph, the table and row, the table's value and the verdict. Among them, the statements the brief named: 512 and 128 per doubling (the grid rebuilt from the code has 1,638 checkpoints, the number every run recorded, with 16, 32, 64 and 117 in the first four doublings and 128 in each of the other eleven); 99.99% (2,422,515 of 2,422,656 records show a later lapse); .76 to .83 (.762 to .835 over the 384 runs); F = 36.99 and 20.49 with 44,156 and 2,371,808 degrees of freedom; .43 and .29 with one run per learner; 'at least fourfold' (least ratio 4.09); 6% (.249 squared is .062); 48 of 40,320 (p = .00119); 1,784, 261 and 1,523; about 8% (0.108 doublings is a factor of 1.078). Measured by " + N2 + " and " + N3 + ". " + COND,
     "No change.",
     None)
item("P073", "Results, RQ3, second sentence of the last paragraph; and P058, P069, P137 to P139", "clarity", "should",
     "Measured against the three components together, which does not depend on how they rotate, length (.43) and density (.42) aligned more closely than consistency (.27)",
     "Two identities, both confirmed. (a) The figure reported for one characteristic and one dimension is the absolute Pearson correlation between the characteristic and the dimension's word scores: src/lexlearn/naming.py lines 191 to 238 (`centred_unit`, `alignment`), and recomputed from the loadings and words tables, where the largest difference from the naming table over 2 measures, 3 dimensions and 4 characteristics is 2e-16 (consistency with dimension 1: r = +.249413 on the acquisition point). No core word lacks a value on any characteristic, so the identity is exact. (b) The figure reported against the three dimensions together is the multiple correlation R of the characteristic regressed on the three dimensions' word scores: article-verbs:src/lexlearn/summary.py lines 196 to 231 (`_basis`, `space_cosine`), and recomputed by least squares, where R equals the summary table's value to 5e-16 for all four characteristics on both measures (length .428196, density .415240, consistency .268954 on the acquisition point). Because the word scores of different dimensions are uncorrelated, R is also the square root of the sum of the three squared correlations. As a control, putting dimension 4 in place of dimension 3 changed R in every case, so the comparison can detect a difference. Measured by " + N3 + " (sections a and b).",
     "Call (a) a correlation and (b) a multiple correlation, the reader's own words for both, and drop the remark about rotation.",
     "However, consistency was not the strongest correlate of the interaction. The multiple correlation of each word characteristic with the three dimensions together was larger for length (R = .43) and density (R = .42) than for consistency (R = .27) on the acquisition point, and larger for frequency (R = .25) than for consistency (R = .12) on the relative acquisition point (Figure 4C).")

# ------------------------------------------------------------------ Task 2: references
missing = ("Cited and not in the reference list, 11 works: Ziegler and Goswami (2005), P019; Venezky (1999), P019; Seidenberg (2005), P019; Seidenberg (2017), P019; "
           "Rueckl and Seidenberg (2011), P019; Seidenberg et al. (2020), P019; Kearns et al. (2016), P020; Kellenberger et al. (2024), P020; "
           "Harm and Seidenberg (1999), P079; Steacy et al. (2021a), P079; Steacy et al. (2021b), P081. ")
item("P100", "Reference list, entries to add", "error", "must", None,
     missing + "The search found every author-and-year citation in the text outside P100 to P128 (the pattern is printed at the top of the output, and no four-digit year in the body was left unmatched by it), then looked for each first author and year in the list. It found the eleven above and no others. Measured by " + N4 + " (sections 'IN-TEXT CITATIONS' and 'CITED, NOT LISTED').",
     "Add the eleven entries. Four are given in full in `revised` because their details are certain (Harm and Seidenberg, 1999; Seidenberg, 2017; Venezky, 1999; Ziegler and Goswami, 2005). The other seven are marked 'details to be supplied by the authors'. Two candidates, to be confirmed and not taken on trust: for Seidenberg (2005), 'Connectionist models of word reading', Current Directions in Psychological Science, 14(5), 238 to 242; for Seidenberg et al. (2020), 'Lost in translation? Challenges in connecting reading science and educational practice', Reading Research Quarterly, 55(S1).",
     None)
item("P103", "Reference list, Biemiller and Slonim (2001)", "cut", "should",
     "Biemiller, A., & Slonim, N. (2001).",
     "Listed and never cited. It is the only such entry: every other listed work has a citation in the text, Horn (1965) in Appendix A only. Measured by " + N4 + " (section 'LISTED, NOT CITED').",
     "Delete the entry.", None)
item("P093", "Data Availability Statement, last parenthesis", "error", "must",
     "Compton et al., 2025",
     "The same work is Compton et al. (2026) in P020, P022, P033 and P038 and in the reference list (P106). Measured by " + N4 + " (section 'YEAR DISAGREEMENTS'). Which year is right I could not check; the repository's own manifest files the source under a 2025 key.",
     "Make the year the same in all six places. If 2026 is right, change P093.",
     "(Brysbaert & New, 2009; Compton et al., 2026; Korochkina et al., 2024)")
item("P106", "Reference list, visible defects in five entries", "error", "should", None,
     "P106 (Compton et al.): no DOI; the authors are cut short with three dots and an ampersand, where APA style lists up to 20 authors in full; '58(12), 342' should be confirmed as volume, issue and article number. P116 (Petscher et al.): two leading spaces, a double period after the title, a hyphen in the page range, no DOI, and 'Steacy, L.' without the middle initial used elsewhere. P119 (Schmalz et al.): no page range or article number after 33(1). P122 (Steacy, 2020): hyphen in the page range, no DOI. P123 (Steacy et al., 2022): 'mono-and' lacks a space, hyphen in the page range, no DOI, authors cut short as in P106. One entry to look at for fit, not form: P113 (Kim et al., 2026) is a study of rapid automatized naming, cited in P022 for the statement that such models 'can model how a child's responses vary across items'. Also, the project is 'the Developmental English Lexicon Project' in P022 and 'the developmental English Lexicon Project' in P038 and P106. Measured by " + N4 + " (section 'VISIBLE DEFECTS').",
     "Apply the corrections in `revised` for P116, P122 and P123. Supply the missing DOIs, the full author lists for P106 and P123, and the article number for P119: details to be supplied by the authors. Confirm that Kim et al. (2026) is the work meant in P022. Use one capitalization for the d-ELP's full name.",
     None)
item("P128", "Reference list, last entry; with P085 and P093", "error", "must",
     "[Companion paper.]",
     "Three unresolved placeholders stand in the text: '[Companion paper.]' as a reference (P128), 'BRIDGE's correspondence to human readers rests on [link]' (P085), and '[repository DOI; anonymized link for review]' (P093). No citation in the text points to P128. Measured by " + N4 + " (section 'OTHER PLACEHOLDERS', pattern: any text in square brackets).",
     "Delete P128 unless the companion paper can be cited in full, in which case cite it in P024 and P085. Replace '[link]' in P085 with the source the authors settle on (see AUDIT-29 on Supplement 1). Fill the repository link in P093 before submission.",
     None)
item("P020", "Introduction, two citation strings", "error", "should",
     "(e.g., Kearns et al., 2016; Kellenberger et al., 2024, Steacy et al., 2022)",
     "A comma stands where a semicolon belongs in P020, and P022 has a stray semicolon and space before the closing parenthesis: '(Kim et al., 2026; Petscher et al., 2020; Steacy, 2020; )'. Measured by " + N4 + " (section 'STRAY PUNCTUATION').",
     "Correct both. In P022 the stray semicolon may mark a citation that was dropped; check.",
     "P020: (e.g., Kearns et al., 2016; Kellenberger et al., 2024; Steacy et al., 2022). P022: (Kim et al., 2026; Petscher et al., 2020; Steacy, 2020).")

# ------------------------------------------------------------------ Task 3: cross-references
item("P045", "Whole manuscript, inventory of cross-references", "clarity", "consider", None,
     "Every cross-reference, by paragraph. Figures: Figure 1 in P045 and P051; Figure 2 in P053; Figure 3 in P065; Figure 4A in P071, 4B in P072, 4C in P073; captions at P184, P185, P187, P189. Tables: Table 1 in P031; Table 2 in P061 and P062; Table 3 in P065. Supplements: 'Supplement 1' in P024 and P031; S1 in P033 and P035; S3 in P035; S2 in P043; S5 in P058 and P069; S4 nowhere. Appendix A in P049, P058, P066 and P181. Equations 1 (P048), 2 (P056) and A1 to A4 (P132, P134, P136, P138) are numbered in order and none is referred to by number. Research questions: 'research question 1, 2, 3' in P028 and 'RQ1, RQ2, RQ3' in the headings P060, P064, P068; the abbreviation RQ is never introduced. Figures are first cited in the order 1, 2, 3, 4 and tables in the order 1, 2, 3, and every figure and table is cited. Each use of Appendix A points to something the appendix holds. Measured by " + N4 + " (section 'CROSS-REFERENCES', patterns printed with the results).",
     "No change for figures, tables, equations and the appendix. In P028 write '(RQ1)' at the first question so that the headings' labels have been met. The faults are in AUDIT-28 to AUDIT-32.",
     None)
item("P024", "Role of Artificial Intelligence, last sentence of the first paragraph; and P031", "error", "should",
     "Supplement 1",
     "P024 and P031 write 'Supplement 1'; P033, P035, P043, P058 and P069 and the list at P095 to P099 write 'Supplement S1' and so on.",
     "Write 'Supplement S1' in P024 and P031.", None)
item("P024", "Role of Artificial Intelligence, last sentence of the first paragraph", "error", "must",
     "BRIDGE’s correspondence to children’s word reading is evaluated in Supplement 1.",
     "Supplement S1 is titled 'BRIDGE architecture and training settings', and no supplement in the list (P095 to P099) covers the model's correspondence to children's reading. The same claim is left open in P085 ('rests on [link]') and in the placeholder reference P128.",
     "Decide where the evidence of correspondence lives and cite that one place in P024 and P085: a supplement added to the list with a title that says so, or the published source. Until then the sentence points at nothing.",
     None)
item("P098", "Supplemental Material, the list; with P033, P035, P043", "error", "should",
     "Supplement S4. Full results on both measures",
     "Four faults. (1) Supplement S4 is never cited in the text. (2) The supplements are first cited in the order S1, S3, S2, S5: S3 (P035) comes before S2 (P043). (3) P033 cites S1 for the 6,809 words retained, but S1's title covers the architecture and training settings, not the selection of words; no supplement's title does. (4) P043 cites S2 for the statement that no run was excluded and no observation is missing, but S2's title covers the definition of the acquisition point and the checkpoints, which are described in P040 and P041 without a citation. The two citations of S5 (P058, P069), of S3 (P035) and of S1 for the training total (P035) fit their titles.",
     "Cite S4 where the full results belong: after '(Table 3)' in P065 and after '(Figure 4C)' in P073. Move the citation of S2 from P043 to the end of P041. In P033 either drop '(Supplement S1)' or widen S1's title to 'BRIDGE architecture, word selection, and training settings'. Then renumber S2 and S3 so that they are first cited in order, or cite S2 at P041, which comes after P035 either way; renumbering is the sure fix. The titles of S3 and S4 also carry words the rulings retire ('the stack split', 'word and learner patterns', 'exploratory features').",
     "Supplement S3. Sources of difference between training runs, deterministic training, and the check on runs trained together. Supplement S4. Full results on both measures: the variance each dimension accounts for, word scores and learner weights, the exploratory word characteristics, and the neighborhood analysis.")
item("P071", "Results, RQ3, third sentence of the third paragraph", "clarity", "consider",
     "(r = .17 and .10; Figure 4A)",
     "The sentence gives the correlation on both measures and cites Figure 4A, which shows the acquisition point only (its caption says so, and the figure's vertical axis is in doublings). Both values are confirmed: .172 and .100.",
     "Move the figure citation next to the value it shows.",
     "This exposure contrast rose with a word's inconsistency on both measures (r = .17 for the acquisition point, Figure 4A; r = .10 for the relative acquisition point).")
item("P189", "Figure captions and figure files", "clarity", "consider",
     "(B) The same contrast by the change in the consistency of each word’s trained neighborhood, for the 1,523 words that gained neighbors.",
     "Three small things. (1) Panel B plots five groups of words (two below zero, those with no change, two above), which the caption does not say; panel A's eight equal bins and the error bars of one standard error are as stated. Read from /tmp/claude-1000/s/003509429840/scratchpad/v3/figures_branch.py lines 318 to 346. (2) '1,523 words that gained neighbors' should read as in P072: 1,784 words gained neighbors, and 1,523 of them already had one. (3) The figure files are numbered as before Figure 2 was added: data/derived/figures/figure2_learners.png is Figure 3, figure3_consistency.png is Figure 4, and figure_measures.png is Figure 2. The labels drawn inside Figures 3 and 4 still say 'Component', 'learner loading', 'Alignment' and 'Neighborhood consistency'. Empty picture markers stand at P183, P186 and P188, and at the head of P185.",
     "Correct the caption as below. Hand the file names and the labels inside the figures to whoever redraws them.",
     "(B) The same contrast by the change in the consistency of each word's trained neighborhood, for the 1,523 words that already had a neighbor and gained more, in five groups: two in which the neighborhood became more consistent, one with no change, and two in which it became less consistent.")

# ------------------------------------------------------------------ Task 4: the paper against itself
item("P018", "Title, as given on the title page (P001, P011) and above the Introduction (P018)", "error", "must",
     "Which Words Are Hard for Whom? Replicated Artificial Learners Make Learner-by-Word Interactions in Word Reading Observable",
     "The paper carries two titles. P001 and P011 read 'Which Words Are Hard for Whom? Using Artificial Learners to Investigate Individual Differences in Word Reading'; P018 has a different subtitle.",
     "Keep one. If the title page is the current one, replace P018 with it.",
     "Which Words Are Hard for Whom? Using Artificial Learners to Investigate Individual Differences in Word Reading")
item("P028", "The third design factor, wherever it is named", "error", "should",
     "the amount of word exposure",
     "The same manipulation is described in ways that can be read as different designs: 'the amount of word exposure' (P028), 'print exposure' (P031), 'learners with more exposure' (P071, P072), 'how much print they had met' (P077), 'the amount of print experience' (P072) and 'vocabularies' (P087), against 'breadth' in P031, P067 and P078. The tables support breadth only: every one of the 384 runs received exactly 16,777,216 presentations (runs table, `examples_seen`), and P035 says the two groups 'differed in how their experience was divided, not in its amount'. Learners with background words met each core word 22% less often. Measured by " + N2 + " (rows P035, P152).",
     "Apply the ruling in the brief everywhere: breadth of word exposure, the number of different words trained on, with the total amount of training held equal. 'More exposure' becomes 'broader exposure' or 'learners trained on more different words'.",
     None)
item("P062", "Quantities stated more than once, and which value the tables support", "clarity", "consider", None,
     "The remaining pairs, with the table's value for each. Reliability: .97 (P015), .973 (P062, Table 2), 'highly reliable' (P075); the table gives .97295, and .95122 for the relative acquisition point. Size of the interaction: 1.7% (P015, P061 twice), .017 (Table 2), 'less than 2%' (P075); the table gives 1.726%, and 0.954% for the relative acquisition point, so all agree. Typical interaction effect: 0.25 doublings (P063) and 0.247 (Table 2); table 0.2471. Chance variation of one run on one word: 0.31 doublings (P063) and 0.305 (Table 2); table 0.3051. One run per learner: .43 (P063, Table 2) and 'more than half of the observed interaction would have been noise' (P085); the table gives .428, so 57% chance on the acquisition point and 71% on the relative acquisition point. Consistency and the first dimension: r = .25 (P015), .249 (P069, Table 3); table .2494. Share carried by three dimensions, 19% against 20%, 77%, and the year of Compton et al. are AUDIT-04, AUDIT-02, AUDIT-01 and AUDIT-23. Units: one showing of one word is a 'presentation' in P035 and Table 1's note, an 'example' in P040, P063 and P071, and an 'exposure' in Table 1's column head 'Total exposures'. The 500 words kept out of training are 'withheld' in P033 and 'holdout words' in P043. Measured by " + N2 + ".",
     "No number changes here. Print each quantity to the same number of decimals in text and table where space allows (0.25 and 0.31 in P063 could be 0.247 and 0.305), and use 'presentation' and 'withheld words' throughout.",
     None)
item("P010", "Title page, use of generative AI", "clarity", "consider",
     "running Opus 5.5",
     "Not found: no table or sidecar records which model was used, so this could not be checked.",
     "Confirm the model name and version against the sessions in which the work was done.", None)

# ------------------------------------------------------------------ revised reference list (changed, removed and added entries only)
TBS = "details to be supplied by the authors"
revised = [
    {"paragraph": "P103", "heading": None, "text": ""},
    {"paragraph": "P110a", "heading": None, "text": "Harm, M. W., & Seidenberg, M. S. (1999). Phonology, reading acquisition, and dyslexia: Insights from connectionist models. Psychological Review, 106(3), 491–528. https://doi.org/10.1037/0033-295X.106.3.491"},
    {"paragraph": "P112a", "heading": None, "text": f"Kearns et al. (2016): {TBS}."},
    {"paragraph": "P112b", "heading": None, "text": f"Kellenberger et al. (2024): {TBS}."},
    {"paragraph": "P116", "heading": None, "text": "Petscher, Y., Compton, D. L., Steacy, L., & Kinnon, H. (2020). Past perspectives and new opportunities for the explanatory item response model. Annals of Dyslexia, 70(2), 160–179."},
    {"paragraph": "P118a", "heading": None, "text": f"Rueckl and Seidenberg (2011): {TBS}."},
    {"paragraph": "P119a", "heading": None, "text": f"Seidenberg (2005): {TBS}."},
    {"paragraph": "P119b", "heading": None, "text": "Seidenberg, M. S. (2017). Language at the speed of sight: How we read, why so many can't, and what can be done about it. Basic Books."},
    {"paragraph": "P120a", "heading": None, "text": f"Seidenberg et al. (2020): {TBS}."},
    {"paragraph": "P122", "heading": None, "text": "Steacy, L. M. (2020). Capitalizing on the promise of item-level analyses to inform new understandings of word reading development. Annals of Dyslexia, 70(2), 153–159."},
    {"paragraph": "P122a", "heading": None, "text": f"Steacy et al. (2021a): {TBS}."},
    {"paragraph": "P122b", "heading": None, "text": f"Steacy et al. (2021b): {TBS}."},
    {"paragraph": "P123", "heading": None, "text": "Steacy, L. M., Rigobon, V. M., Edwards, A. A., Abes, D. R., Marencin, N. C., Smith, K., ... & Compton, D. L. (2022). Modeling complex word reading: Examining influences at the level of the word and child on mono- and polymorphemic word reading. Scientific Studies of Reading, 26(6), 527–544."},
    {"paragraph": "P126a", "heading": None, "text": "Venezky, R. L. (1999). The American way of spelling: The structure and origins of American English orthography. Guilford Press."},
    {"paragraph": "P127a", "heading": None, "text": "Ziegler, J. C., & Goswami, U. (2005). Reading acquisition, developmental dyslexia, and skilled reading across languages: A psycholinguistic grain size theory. Psychological Bulletin, 131(1), 3–29. https://doi.org/10.1037/0033-2909.131.1.3"},
    {"paragraph": "P128", "heading": None, "text": ""},
]

text = (HERE.parent / "numbered.txt").read_text(encoding="utf-8")
paras = dict(re.findall(r"^\[(P\d{3})\] ?(.*)$", text, flags=re.M))
before = sum(len(paras[p].split()) for p in paras if "P101" <= p <= "P128")
after = before - sum(len(paras[r["paragraph"]].split()) for r in revised if r["paragraph"] in paras) + sum(len(r["text"].split()) for r in revised)

mism = [c for c in checks if c["verdict"].startswith("MISMATCH")]
summary = (
    f"I checked {counts['numbers_checked']} printed numbers against the tables: {counts['matched']} match outright, {counts['matched_with_a_qualification']} match with a qualification, "
    f"{counts['mismatched']} do not match, {counts['not_found']} have no table row, 4 learner labels in Table 1 are shortened from the names in the data, and 1 percentage holds in one direction only. "
    "The mismatches are 77% in P061 (the tables give 79%), 20% in P075 (19%), 97% in the Abstract (97.6% and 96.6%), the bound .21 in P036 (.20), the word count of 3,993 (about 7,500 as counted), and the last sentence of the Figure 2 caption (two words change place, not one). "
    "Two results in the consistency section need a decision and not only a correction: the recovery table shows that the check 'with word difficulty removed' reads .15 when there is no relation at all, so the observed .122 cannot count as a check passed (AUDIT-10), and that on the relative acquisition point the test is passed in 100 of 100 arrays whether or not the first dimension is related to consistency (AUDIT-11). "
    "Both identities are confirmed by the code and by recomputation: the figure for one characteristic and one dimension is the absolute Pearson correlation, and the figure against three dimensions together is the multiple correlation R. "
    f"Not found in any table: the neighbors of mint, the size, grades and ages of the d-ELP sample (the repository's manifest says grades 1 to 6, the manuscript 1 through 5), the aim of .90 behind the 48 runs, and the name of the AI model. "
    f"References: {counts['references_cited_and_missing']} works are cited and missing, 1 is listed and not cited, one work carries two years, and three placeholders remain. "
    f"Cross-references: {counts['cross_reference_faults']} faults, all among the supplements, Figure 2's caption, one panel citation and the placeholders; figures and tables are cited in order and all are cited."
)
handoffs = [
    "Results editor: P069 and P070 need rewording on the evidence in AUDIT-10 and AUDIT-11, and the hypothesis in P028 says 'independent of overall word difficulty', which the check cannot support.",
    "Lead editor (Analytic Approach and Appendix A): define sigma squared in the appendix as the variance of one run on one word after the run's own mean is removed, the sigma of Table 2 (AUDIT-15); name both criteria for keeping a dimension, since all seven dimensions exceed the 95th percentile of chance on both measures and the second criterion alone holds the number at three (AUDIT-12, AUDIT-13).",
    "Lead editor: the identities in AUDIT-20 license 'correlation' for one characteristic with one dimension and 'multiple correlation' for one characteristic with the three dimensions together.",
    "Abstract editor: 'about 97%' and the reliability on both measures (AUDIT-04, AUDIT-05).",
    "Discussion editor: 19%, not 20%, in P075 (AUDIT-02); 'largest share' in P078 (AUDIT-14).",
    "Method editor: |rho| <= .20 in P036 (AUDIT-06); the grade range in P038 (AUDIT-08); 'Supplement S1' in P024 and P031 and the uncovered claim in P024 (AUDIT-28, AUDIT-29).",
    "Whoever redraws the figures: the caption of Figure 2 (AUDIT-17), the labels inside Figures 3 and 4, and the file names, which are numbered as before Figure 2 was added (AUDIT-32).",
    "Supplement S5 should report three rows of the recovery table that the text relies on: nothing planted (3.5% and 4.5%), no relation planted (.15 after word difficulty is removed; .11 on the relative acquisition point with the test passed in every array), and three dimensions planted (more than three exceed chance in every array).",
]
out = {"section": "Checking: numbers, references, cross-references", "summary": summary, "items": items, "revised": revised, "handoffs": handoffs,
       "words_before": before, "words_after": after, "counts": counts,
       "mismatches": [{k: c[k] for k in ("paragraph", "what", "printed", "source", "table_value", "table_rounded")} for c in mism],
       "checks": checks,
       "artifacts": {"numbers": N2, "identities_words_grid_recovery": N3, "references_cross_references_word_count": N4, "table_dump": A + "a01_dump_tables.py -> " + A + "a01_dump_tables.out", "this_file": A + "a05_build_audit_json.py"}}
blob = json.dumps(out, ensure_ascii=False, indent=1, default=str)
bad = [w for w in ["clock", "energy", "onset", "tipping point", "—"] if w in blob.lower()]
assert not bad, bad
# every AUDIT-nn named in prose exists
named = set(re.findall(r"AUDIT-\d\d", blob)); have = {i["id"] for i in items}
assert named <= have, named - have
(HERE.parent / "out" / "audit.json").write_text(blob, encoding="utf-8")
print(len(items), "items;", counts, "; words", before, after)
for i in items: print(i["id"], i["paragraph"], i["kind"], i["priority"], "|", (i["now"] or "")[:60])
