"""The lead editor's own text for the review page, and the reconciliations between sections."""
import json
from pathlib import Path

W = Path(__file__).parent
_analytic = {r["paragraph"]: r["text"] for r in json.loads((W / "out" / "analytic.json").read_text(encoding="utf8"))["revised"]}
CAP1, CAP2, CAP3 = _analytic["P184"], _analytic["P185"], _analytic["P185a"]
CAP4 = (
    "Figure 4. Learner weights on the three dimensions for the acquisition point (top) and the relative "
    "acquisition point (bottom). Bars show the eight learners in the same order in every panel (E = encoder "
    "layers, D = decoder layers; solid bars, learners trained on the core words only; hatched bars, learners "
    "trained on the core and background words). Each panel names the design factor whose contrast correlates "
    "most highly with the dimension's learner weights and gives that correlation. The sign of a dimension is "
    "arbitrary."
)
CAP5 = (
    "Figure 5. Spelling–sound consistency and the learner-by-word interaction. (A) The contrast for breadth "
    "of exposure on the acquisition point (the mean interaction effect of the learners trained with "
    "background words minus that of the learners trained without them) by OPC, in eight groups of core words "
    "of equal size. (B) The same contrast by the change in a word's OPC from the smaller training set to the "
    "larger, for the 1,523 words that already had a neighbor among the words trained on and gained more, in "
    "five groups (two in which OPC fell, one with no change, and two in which it rose). Error bars are ±1 SE. "
    "(C) Multiple correlation of each of four word characteristics with the word scores of the three "
    "dimensions taken together. A higher OPC means less consistency."
)

KIND_NAMES = {"error": "error", "leftover": "edit that did not land", "comment": "co-author's comment",
              "clarity": "clarity", "cut": "cut", "figure": "figure"}

SECTION_TITLES = {
    "intro": "Title page, Abstract and Introduction",
    "method": "Method: learners, words and the two measures",
    "analytic": "Analytic Approach and Appendix A",
    "results": "Results and Tables 2 and 3",
    "discussion": "Discussion, Limitations, Conclusion and supplements",
    "audit": "References, supplements and facts to confirm",
}

SECTION_LEADS = {
    "intro": (
        "<p>The first two paragraphs carry the argument of the paper and stay almost as Don wrote them. The trouble "
        "starts after them: the same argument, that one reading of each word by each child cannot separate an "
        "interaction from chance, is then made three more times. The changes here give each later part its own "
        "job. Item-Level Research says what the field has done within that limit and ends on the two questions it "
        "leaves open. The section on artificial intelligence gives three roles that do not overlap. The Present "
        "Study states each question once, with its hypothesis and, for consistency, its reason.</p>"
        "<p>The Abstract loses 66 words and keeps its four parts. Two errors of fact are corrected in The Present "
        "Study: the third design factor is breadth of word exposure, not amount, and an acquisition point is not "
        "the first correct reading.</p>"),
    "method": (
        "<p>Words and Training reads well and needs small repairs only. The paragraph on the learners is rebuilt, "
        "because it described them in a modeler's terms and used the core and background words before the reader "
        "had met them. The outcome section is rebuilt around the question a reader asks first: why would the "
        "first correct reading not do? The answer (in 99.99% of records a word was read correctly and later "
        "incorrectly) is what Nuria wanted moved to the Results; here it stays in the Method and becomes the "
        "reason for the measure.</p>"
        "<p>The heading Design goes, and its two surviving sentences close the outcome section. The reader then "
        "reaches the Analytic Approach holding a complete table of 8 learners by 6,309 words with 48 training runs "
        "in every cell, which is exactly what a two-way analysis of variance with replication needs.</p>"),
    "analytic": (
        "<p>This is the part of the paper that lost Jay, and the reason is the same in every paragraph: each step "
        "is stated in the vocabulary of matrices before the reader knows what it is for. The rewrite keeps every "
        "step and every number and changes the order of telling. It opens with three questions and the familiar "
        "method that answers each. Reliability moves up to sit with the split halves that produce it. The "
        "decomposition is introduced as a principal components analysis of the table of interaction effects, and "
        "the rule for keeping a dimension is stated as the reader's own two questions: is it larger than chance "
        "(parallel analysis), and does it come out the same in two halves of the data (the congruence "
        "coefficient)?</p>"
        "<p>One sentence does most of the work for Jay's last comment: a dimension has two sides, a weight for "
        "each learner and a score for each word, and both are interpreted.</p>"),
    "results": (
        "<p>Every finding stands and every number has been checked against the tables. Two things change. Each "
        "section now opens with its question and reports in the Method's terms, so that the second section can "
        "read the learner side of the dimensions and hand the word side to the third. And each paragraph used to "
        "end in interpretation that the Discussion then repeated; about 700 words of it now live in the "
        "Discussion only.</p>"
        "<p>One finding of this pass matters more than the rest. Two of the checks reported on the consistency "
        "result cannot carry the weight the text gives them, as the simulated data in Supplement S5 themselves "
        "show (RESULTS-14 and RESULTS-32). The confirmatory result on the acquisition point is sound. What has to "
        "change is the wording around it.</p>"
        "<p class='small'>Figure numbers in the texts to paste assume the new schematic is added as Figure 3, so "
        "the present Figure 3 is cited as Figure 4 and the present Figure 4 as Figure 5.</p>"),
    "discussion": (
        "<p>The Discussion said most things two or three times and one thing wrongly: it described the third "
        "design factor as how much print the learners had met, when every learner received the same amount of "
        "training. Each idea now has one home, and the opening paragraph is a four-sentence signpost in place of a "
        "second telling of the Results.</p>"
        "<p>Three changes go beyond wording and are yours and Don's to judge. The paragraph on dyslexia proposed "
        "that a child's skill changes what reading experience does, while two paragraphs earlier the paper "
        "reports that in these learners it did not; the rewrite says so. The account of supporting and "
        "conflicting neighbors is now offered as one reading of an exploratory result, with the missing control "
        "named. And Limitations gains the three limits that the rewritten Method created.</p>"),
    "audit": (
        "<p>A separate check compared 293 printed numbers with the project's tables. 272 match outright and 4 "
        "match with a qualification. The six that did not match are corrected in the sections above (79% for 77% "
        "in the first Results paragraph, 19% for 20% in the Discussion, about 97% in the Abstract, the "
        "correlations of OPC in Words and Training, the word count, and the last sentence of the caption of "
        "Figure 2). What is left here is the reference list, the supplements, and two facts that only the authors "
        "can confirm.</p>"
        "<p class='small'>The scripts and their output are in "
        "<code>probes/manuscript_review_2026-12-14/audit/</code>: "
        "<code>a02_numbers.out</code> lists every number with its table row.</p>"),
}

F3 = ("replacement", "reply", "revised")
F5 = ("replacement", "reply", "revised", "do", "problem")
SUBS = {
    "intro": [
        ("leading dimension", "first dimension", F5),
        ("Three dimensions accounted for 97% of", "Three dimensions accounted for about 97% of", F3),
        ("three dimensions accounted for 97% of", "three dimensions accounted for about 97% of", F3),
    ],
    "method": [
        ("(mint has hint, mist, and mints)", "(the neighbors of mint include hint, mist, and mints)", F3),
    ],
    "results": [
        ("about 77% of the variance", "about 79% of the variance", F3),
        ("after about 19% more or fewer presentations than", "after about 19% more presentations, or about 16% fewer, than", F3),
        ("Each of the remaining dimensions accounted for less than 2% of it and agreed only partly between halves (.56 or less), and we do not interpret them.",
         "The four remaining dimensions were also larger than chance alone produced, by smaller margins (1.2 to 1.9 times the 95th percentile). Each accounted for less than 2% of the systematic interaction variance, however, and agreed only partly between halves (.56 or less). They did not meet the second condition, and we do not interpret them.", F3),
        ("a correlation of .122 remained, so word difficulty did not account for the whole relation. The size of this partial correlation should not be interpreted, because partialling can itself induce a correlation: in the simulated data (Supplement S5), a simulated dimension with no relation to consistency gave .15 after the same step.",
         "the correlation was .122. We do not interpret this value, because partialling can itself induce a correlation of this size: in the simulated data (Supplement S5), a first dimension built with no relation to consistency gave .15 after the same step. Whether the relation holds apart from overall word difficulty therefore rests on the relative acquisition point, on which no dimension's word scores were related to word difficulty.", F3),
        ("the correlation was .101, with the same two p values.", "the correlation was .101.", F3),
        ("and not to the first dimension in particular.", "and not to the first dimension in particular, and we attach no p value to it.", F3),
        ("on both measures p = .001 against chance alone in the split-half comparisons and p < .001 against a permutation of morphological families.",
         "for the acquisition point, p = .001 against chance alone in the split-half comparisons and p < .001 against a permutation of morphological families; for the relative acquisition point no p value is given, because on that measure the test does not single out the first dimension (Supplement S5).", F3),
        ("(permutation test, p < .001; Figure 4B)", "(p < .001 by a permutation of the words; Figure 4B)", F3),
        ("(r = .17 for the acquisition point and .10 for the relative acquisition point; Figure 4A)",
         "(r = .17 for the acquisition point, Figure 4A; r = .10 for the relative acquisition point)", F3),
        ("These comparisons were exploratory.",
         "These comparisons were exploratory. Held to the stricter standard that the Method sets for exploratory characteristics, none of the three passed both tests for the same dimension on both measures (Supplement S4).", F3),
        ("for the 1,523 words that gained neighbors beyond those they already had.",
         "for the 1,523 words that already had a neighbor among the words trained on and gained more, in five groups (two in which OPC fell, one with no change, and two in which it rose).", F3),
        ("Figure 4", "Figure 5", F3),
        ("Figure 3", "Figure 4", F3),
    ],
    "audit": [
        ("/tmp/claude-1000/s/003509429840/scratchpad/v3/audit/", "probes/manuscript_review_2026-12-14/audit/", F5),
        ("/tmp/claude-1000/s/003509429840/scratchpad/v3/", "probes/manuscript_review_2026-12-14/", F5),
    ],
    "discussion": [
        ("about 19% more or less training to acquire a word than", "about 19% more training to acquire a word, or 16% less, than", F3),
        ("Figure 4C", "Figure 5C", F5),
        ("The prediction about consistency was confirmed in its direction as well as its presence: words",
         "The prediction about consistency was confirmed, and the relation had a direction that the prediction had not specified: words", F3),
    ],
}

PATCH = {
    "results": {
        ("RESULTS-14", "problem"): (
            "A reader stops here: the correlation that remained (.122) is smaller than the value that a dimension "
            "with no relation to consistency gave (.15), so in what sense was a check passed? I read the table of "
            "simulated results to settle it (recovery table in data/derived, 14 December). After overall word "
            "difficulty is partialled out, a first dimension built with no relation to consistency gives .148; one "
            "built with a correlation of .10 gives .036; one built with .20 gives .081; and the simulated copy of "
            "the real result gives .122. The value does not rise with the relation that was built in. A partial "
            "correlation behaves this way when the dimension's word scores are themselves related to word "
            "difficulty, as the first two dimensions' are on the acquisition point. So the .122 is evidence neither "
            "for nor against a relation apart from word difficulty, and the sentence cannot say that word "
            "difficulty 'did not account for the whole relation'."),
        ("RESULTS-14", "do"): (
            "Replace the sentence with the three below. They report the value, say plainly why it is not "
            "interpreted, and tell the reader where the question is answered instead: on the relative acquisition "
            "point, where no dimension's word scores are related to word difficulty. The hypothesis in The Present "
            "Study ('independent of overall word difficulty') can stand as written, because it is what was "
            "specified in advance; what changes is the honest report of how far the check could test it."),
        ("RESULTS-14", "replacement"): (
            "With overall word difficulty partialled out of both the word scores and OPC, the correlation was "
            ".122. We do not interpret this value, because partialling can itself induce a correlation of this "
            "size: in the simulated data (Supplement S5), a first dimension built with no relation to consistency "
            "gave .15 after the same step. Whether the relation holds apart from overall word difficulty therefore "
            "rests on the relative acquisition point, on which no dimension's word scores were related to word "
            "difficulty."),
        ("RESULTS-19", "problem"): (
            "'An exploratory analysis asked why' does not say why of what. 'The change in the consistency of the "
            "neighbors actually trained on', 'per unit of distance', 'lexicon-wide consistency' and 'training "
            "frequency' each need the reader's words: OPC computed over the neighbors in each training set, a unit "
            "of OPC, OPC over the full dictionary, and the word's frequency of presentation. 'Learners with more "
            "exposure' is again against the design. The text also did not say what the permutation test permuted. "
            "I checked the function that wrote these rows: it permutes the change in OPC across the 1,523 single "
            "words, not across morphological families."),
        ("RESULTS-19", "do"): (
            "Replace the first six sentences with the paragraph below. It says 'a permutation of the words', which "
            "is what was done. Because morphological relatives are not independent, a permutation of families "
            "would be the stricter test, as in the confirmatory analysis; the paragraph is marked exploratory, so "
            "I have left the analysis as it is and only named it accurately."),
        ("RESULTS-23", "problem"): (
            "The Method sets a stricter rule for the three exploratory characteristics, and the Results never say "
            "how it came out. I read the outcome from the table of correlations (data/derived, 14 December). On the "
            "acquisition point, neighborhood density passed both tests on the first dimension, and density, "
            "frequency and length passed both on the second. On the relative acquisition point, only frequency "
            "passed both, on the first dimension. No characteristic passed both tests for the same dimension on "
            "both measures."),
        ("RESULTS-23", "do"): (
            "Report the outcome in one sentence after the multiple correlations; the revised text below includes "
            "it. A rule stated in the Method with no outcome in the Results is what a reviewer notices. The "
            "alternative is to move both the rule and its outcome to Supplement S4 and say in the Method only that "
            "the three characteristics were exploratory."),
        ("RESULTS-23", "replacement"): (
            "Held to the stricter standard that the Method sets for exploratory characteristics, none of the three "
            "passed both tests for the same dimension on both measures (Supplement S4)."),
        ("RESULTS-23", "priority"): "should",
    },
    "audit": {
        ("AUDIT-08", "problem"): (
            "The manuscript says the d-ELP rests on 1,907 U.S. children in Grades 1 through 5, aged 6 to 13. I "
            "opened the published child-level file to check (the file of children's item responses with "
            "demographics, read 14 December). It holds 1,907 children. Recorded grades run from 1.2 to 5.9 for "
            "1,884 of them; 5 children are recorded at 6.9, and 18 have no grade. Ages run from 5.95 to 13.08 for "
            "the 1,706 children with a recorded age. So '1,907' and 'aged 6 to 13' hold, and 'Grades 1 through 5' "
            "describes all but five children."),
        ("AUDIT-08", "do"): (
            "Ask Don how Compton et al. (2026) describe the sample, and use those words. If the published "
            "description is Grades 1 through 5, nothing changes."),
    },
}

DROP = {
    "ANALYTIC-12", "ANALYTIC-13", "ANALYTIC-15", "RESULTS-28", "RESULTS-29", "RESULTS-30",
    "AUDIT-01", "AUDIT-02", "AUDIT-03", "AUDIT-04", "AUDIT-06", "AUDIT-07", "AUDIT-09", "AUDIT-10", "AUDIT-11",
    "AUDIT-12", "AUDIT-13", "AUDIT-14", "AUDIT-15", "AUDIT-16", "AUDIT-17", "AUDIT-18", "AUDIT-19", "AUDIT-20",
    "AUDIT-23", "AUDIT-26", "AUDIT-27", "AUDIT-28", "AUDIT-29", "AUDIT-31", "AUDIT-32", "AUDIT-33", "AUDIT-34",
    "AUDIT-35", "AUDIT-36",
}

EXTRA_ITEMS = {
    "results": [
        dict(id="RESULTS-32", paragraph="P070", kind="error", priority="must",
             where="RQ3, second paragraph, first sentence; and the note to Table 3",
             now="For the relative acquisition point, the alignment was .101 (same p values).",
             problem=(
                 "The p values for the relative acquisition point cannot be offered as evidence. In the simulated "
                 "data (recovery table in data/derived, read 14 December), a first dimension built with no relation "
                 "to consistency gave a correlation of .108 on this measure (5th to 95th percentile over 100 "
                 "simulated tables: .102 to .113), and it passed both tests in 100 of 100. The observed .101 is no "
                 "larger. The paragraph already explains why: on this measure the first dimension blends the three, "
                 "so the correlation belongs to the three together. But '(same p values)' and the table note's 'on "
                 "both measures' still present the p values as a test passed. On the acquisition point the test "
                 "behaves as a test should: with no relation built in it passed in 0 of 100 simulated tables, and "
                 "with a correlation of .10 built in it passed in 100 of 100. The confirmatory result there (r = "
                 ".249) is sound."),
             do=(
                 "Report the value for the relative acquisition point without p values, and give the p values in "
                 "the note to Table 3 for the acquisition point only. The revised text of the section already does "
                 "both. The evidence that consistency matters on the relative acquisition point is then the "
                 "contrast for breadth of exposure (r = .10) and the multiple correlation with the three dimensions "
                 "(R = .12), which is what the paragraph goes on to say."),
             replacement=(
                 "For the relative acquisition point the correlation was .101. [the paragraph continues as in the "
                 "revised section, and ends:] The result for the relative acquisition point therefore ties "
                 "consistency to the three dimensions taken together, and not to the first dimension in particular, "
                 "and we attach no p value to it.\n\n"
                 "[Note to Table 3, last sentence:] r of word scores with OPC: the confirmatory test, made on the "
                 "first dimension only (Appendix A), in absolute value; for the acquisition point, p = .001 against "
                 "chance alone in the split-half comparisons and p < .001 against a permutation of morphological "
                 "families; for the relative acquisition point no p value is given, because on that measure the test "
                 "does not single out the first dimension (Supplement S5)."),
             comment_ids=[], reply=None),
        dict(id="RESULTS-33", paragraph="P065", kind="clarity", priority="should",
             where="RQ2, first paragraph, the sentence on the remaining dimensions",
             now="The remaining components were small, each under 2% of the real interaction variance, and replicated only partly (cosines of .56 or less).",
             problem=(
                 "The sentence lets the reader assume that the other four dimensions failed the comparison with "
                 "chance. They did not. All seven dimensions were larger than the 95th percentile of chance on both "
                 "measures; the last four by 1.2 to 1.9 times, against 4 to 8 times for the first three (table of "
                 "dimensions in data/derived, read 14 December). What holds the number at three is the second "
                 "condition, agreement between halves, and no cutoff for it was fixed in advance: the dimensions "
                 "simply fall into two groups, at .90 or more and at .56 or less. A reviewer who computes the first "
                 "condition alone will count seven."),
             do=(
                 "Say it plainly, as below. The Method now names both conditions, and the sentence on simulated "
                 "data says that the second is the one that separates dimensions that were built in from those "
                 "that were not."),
             replacement=(
                 "The four remaining dimensions were also larger than chance alone produced, by smaller margins (1.2 "
                 "to 1.9 times the 95th percentile). Each accounted for less than 2% of the systematic interaction "
                 "variance, however, and agreed only partly between halves (.56 or less). They did not meet the "
                 "second condition, and we do not interpret them."),
             comment_ids=[], reply=None),
    ],
}

FIGURES = {"f1": "figure1_method", "f2": "figure_measures", "f3": "figure_dimensions",
           "f4": "figure4_learner_weights", "f5": "figure5_opc"}

FIG_ITEMS = [
    dict(id="FIG-01", kind="figure", priority="must", where="Figure 1: replace the picture and the caption",
         now="Figure 1. Design of the study and the seed-split null.",
         problem=("The picture in the document still says 'mean over seeds', '48 seeds', 'one split of each learner's "
                  "seeds', 'remove learner pace', 'signal' and 'noise', and its caption says 'seed-split null' and "
                  "'double-centered'."),
         do=("Replace the picture with the redrawn one, data/derived/figures/figure1_method.png (the EPS for the "
             "journal is beside it). It overwrote the earlier file of the same name; the earlier picture is kept at "
             "probes/manuscript_review_2026-12-14/figure_backup/. Replace the caption with the one below."),
         replacement=CAP1, comment_ids=[], reply=None, img="f1"),
    dict(id="FIG-02", kind="figure", priority="must", where="Figure 2: keep the picture, replace the caption",
         now="The learners now agree except on word 4, the one word that changed its place in the order.",
         problem=("Two faults, both mine. In panel C two words change place, not one: when word 4 moves up, word 5 "
                  "must move down. And the caption does not name the two bars of panel A, which the rewritten outcome "
                  "section now cites as the upper bar and the lower bar. The caption is also run on to the picture "
                  "with no line between them."),
         do="Put the caption on its own line under the picture and replace it with the one below. The picture is right as it stands.",
         replacement=CAP2, comment_ids=[], reply=None, img="f2"),
    dict(id="FIG-03", kind="figure", priority="should", where="A new Figure 3: what a dimension is",
         now=None,
         problem=("Jay wrote that he did not understand what the components are. A sentence can say that a dimension "
                  "gives each learner a weight and each word a score; a small table split into two such products "
                  "shows it, and shows at a glance why a dimension can be read from the learner side or the word "
                  "side."),
         do=("Add data/derived/figures/figure_dimensions.png after Figure 2, with the caption below, and cite it "
             "where the Analytic Approach introduces dimensions. The table in the picture is invented for "
             "illustration, and it is exactly the sum of the two dimension tables shown. If you add it, the two "
             "figures that follow become Figures 4 and 5; every text to paste on this page already uses those "
             "numbers. If you do not, lower each of those two numbers by one."),
         replacement=CAP3, comment_ids=[22], reply=None, img="f3"),
    dict(id="FIG-04", kind="figure", priority="must", where="The present Figure 3 (learner weights), which becomes Figure 4",
         now="Component 1: exposure, .81 [panel title]; learner loading [axis]",
         problem=("The picture says 'Component', 'learner loading' and 'exposure', where the text now says dimension, "
                  "learner weight and breadth of word exposure."),
         do=("Replace the picture with data/derived/figures/figure4_learner_weights.png and the caption with the one "
             "below. Every bar is unchanged; only the words on the picture differ. The earlier file, "
             "figure2_learners.png, is untouched."),
         replacement=CAP4, comment_ids=[], reply=None, img="f4"),
    dict(id="FIG-05", kind="figure", priority="must", where="The present Figure 4 (consistency), which becomes Figure 5",
         now="Neighborhood consistency (sound distance to neighbors); Exposure contrast; Alignment with the three components together [axes]",
         problem=("The axes use three retired terms. The caption also said 'the 1,523 words that gained neighbors', "
                  "where 1,784 words gained neighbors and 1,523 of them already had one, and it did not say that "
                  "panel B shows five groups of words."),
         do=("Replace the picture with data/derived/figures/figure5_opc.png and the caption with the one below. Every "
             "point and bar is unchanged. The earlier file, figure3_consistency.png, is untouched."),
         replacement=CAP5, comment_ids=[], reply=None, img="f5"),
]

NAV_TOP = [("start", "Start here"), ("seed", "The name of the split-half comparison"),
           ("lens", "The analysis in familiar terms"), ("story", "The paper as one story"),
           ("twice", "What was said more than once"), ("decisions", "Decisions that are yours"),
           ("words", "One vocabulary")]
NAV_END = [("figures", "Figures"), ("comments", "The co-authors' comments"), ("after", "After this pass")]


def render(figs, esc, paras, copybox, item_html, comments_table):
    top = f"""
<h1>Review of the manuscript</h1>
<div class="dateline">The copy exported on 13 December at 22:41, read on 14 December 2026. Written for you as first author; the texts to paste and the replies are written for the paper's readers and for your co-authors.</div>

<section id="start">
<div class="callout">
<h3>How to work through this page</h3>
<p>Each numbered item says where the problem is, what the text says now, what is wrong, what to do, and gives the text to paste. Find the place in your document by searching for the words quoted under "It now reads". Tick an item when it is done; the page remembers your ticks in this browser. Red items are errors or co-authors' comments and should all be dealt with; amber items make the paper read better; green items are yours to take or leave.</p>
<p>At the end of each section, "The whole section as it would read" gives the section with every change applied, so you can judge it as prose and paste it whole if you prefer.</p>
<p>The paragraph numbers some items mention (P053 and the like) are my own count of the paragraphs in the export. They are not in your document.</p>
</div>

<h3>Three answers first</h3>
<p><strong>Figure 1 is redrawn and ready to put in.</strong> The file is <code>data/derived/figures/figure1_method.png</code>, with an EPS beside it. It uses training runs, random halves, and chance in place of the old labels. Its caption is under <a href="#FIG-01">FIG-01</a>. Four more figure files are ready as well: see <a href="#figures">Figures</a>.</p>
<p><strong>On "seed-split null": I would not keep the name, and I would keep the word seed in one place only.</strong> The reasons and the one find-and-replace it costs are in <a href="#seed">the next part</a>.</p>
<p><strong>On the decomposition: yes, it needs different treatment, and the treatment is less mathematics, not more.</strong> The rewritten Analytic Approach presents the whole analysis as three methods the reader already uses, and a new schematic figure shows what a dimension is. See <a href="#lens">The analysis in familiar terms</a>.</p>
<p><strong>One finding of this pass is more important than any wording.</strong> Two of the checks reported on the consistency result do not show what the text says they show, and the paper's own simulated data are what reveal it. The confirmatory result itself is sound. The repair is three sentences and a table note: <a href="#RESULTS-14">RESULTS-14</a> and <a href="#RESULTS-32">RESULTS-32</a>.</p>
</section>

<section id="seed">
<h2>The name of the split-half comparison</h2>
<p>You are right about two things. The word seed is needed where the paper says how the training runs of one learner were made to differ. And most readers who analyse data in R have typed <code>set.seed</code>, so the word will not be strange to them.</p>
<p>What that reader knows about a seed is narrow, though. It is the number that makes a random procedure come out the same way twice. They have never met a seed as a unit of observation, and that is how the label uses it. Three things follow.</p>
<ul>
<li><strong>What is divided into halves is the set of training runs.</strong> A reader who meets "seed-split" has to translate seed into training run before the phrase means anything, and the paper has just taught them to say training run.</li>
<li><strong>"Null" as a noun is a statistician's shorthand.</strong> This reader says "null distribution", or says what it is: what chance alone would produce.</li>
<li><strong>The reader already owns the idea under another name.</strong> Comparing random halves of the same observations is split-half reliability, and a reference distribution built from many random divisions is that of a permutation test. "Split-half comparison" brings both to mind without a definition. A name that needs no definition is also the one Jay will not stop at.</li>
</ul>
<p>So my recommendation is this. In Words and Training, one sentence may say that the 48 training runs of a learner differed only in their random seeds, which fixed the starting weights, the order of the words and the dropout (<a href="#METHOD-10">METHOD-10</a> gives that sentence with the term and without it). Everywhere else the unit is a training run and the procedure is the split-half comparison. Every text to paste on this page is written that way.</p>
<p>If you decide to keep your name, nothing else on this page depends on the choice: replace "split-half comparison" with it throughout, and keep the sentence in Words and Training that introduces the seed.</p>
</section>

<section id="lens">
<h2>The analysis in familiar terms</h2>
<p>Jay's two comments on the analysis are one comment. At the equation he wrote that it "usually looks like a regression equation", with frequency, consistency and the number of layers among its terms. At the second Results section he wrote that he did not know what the components were, what analysis revealed them, or why they were read as properties of learners and not of words. A reader trained on explanatory item response models expects the predictors to be named at the start, because in those models they are. Here they come last, and nothing told him so. Everything after the equation then reads as a regression with its predictors missing.</p>
<p>The repair is to say at the outset that the analysis runs the other way round, and to give each step the name the reader already has for it.</p>
<table>
<tr><th>The question</th><th>The method the reader knows</th><th>What we do</th><th>The one new name, given once</th></tr>
<tr><td>How much of a word's acquisition point is particular to one learner?</td><td>Two-way analysis of variance with replication: cell mean, minus row mean, minus column mean, plus grand mean</td><td>The same, on the 8 by 6,309 table of cell means. No predictor enters. The result is a table of interaction effects.</td><td>none</td></tr>
<tr><td>Is that part more than chance?</td><td>Split-half reliability; a permutation test</td><td>Divide each learner's 48 training runs into random halves 1,000 times. Half the difference between halves contains chance and nothing else.</td><td>none</td></tr>
<tr><td>Does it have structure?</td><td>Principal components analysis; how many factors to retain (parallel analysis); whether a factor replicates (congruence coefficient)</td><td>A principal components analysis of the table of interaction effects. A dimension is kept if it is larger than chance and agrees between halves.</td><td>singular value decomposition, in parentheses, as the computation</td></tr>
<tr><td>What do the dimensions mean?</td><td>Interpreting a factor from its loadings and scores</td><td>Each dimension gives every learner a weight and every word a score. Learner weights are compared with the three design factors; word scores are correlated with word characteristics.</td><td>none</td></tr>
</table>
<p>Two sentences in the rewrite carry most of the weight. The first is at the equation: it "has the form of a two-way analysis of variance with replication, not of a regression: its terms are effects of learners and of words, and none is a predictor such as frequency or encoder depth." The second is where dimensions arrive: each "gives every learner a weight" and "every word a score". Once the reader holds those two sides, the Results can read one side in the second section and the other in the third, and Jay's question of why the components are tied to learners answers itself: they are tied to both, in turn.</p>
<p>The new schematic (<a href="#FIG-03">FIG-03</a>) shows a small table of interaction effects as the sum of two dimensions, each with its learner weights and word scores. I think it earns its place, because this is the one idea in the paper that the reader has not met in this form. The full rewrite is in <a href="#s-analytic">Analytic Approach and Appendix A</a>.</p>
<p class="small">The rewrite cites two works that are not yet in the reference list, and I have given them from memory: Gollob (1968), the classical statement of principal components applied to the interaction of a two-way table, and Tucker (1951), the source of the congruence coefficient. Both need checking against the sources before they go in (<a href="#ANALYTIC-14">ANALYTIC-14</a>).</p>
</section>

<section id="story">
<h2>The paper as one story</h2>
<p>The paper has a good story, and the first two paragraphs tell it. The difficulty was that later sections had been edited one at a time, so several of them began again from the beginning. I asked of each section what the reader already holds on arriving, what the section alone must add, and what it must hand to the next. The table gives the answers the revised text is built on.</p>
<table>
<tr><th>Section</th><th>The reader arrives holding</th><th>The section adds</th><th>It hands on</th></tr>
<tr><td>Introduction, first two paragraphs</td><td>Nothing yet</td><td>English is quasi-regular. Some words are hard for some children only, and theory expects it. One reading of each word by each child cannot separate that interaction from chance. Artificial learners can be trained again.</td><td>What has the field done within that limit?</td></tr>
<tr><td>Item-Level Research</td><td>The limit</td><td>Within it, studies test interactions between named predictors. Two prior questions stay open: how large is the whole interaction, and does it have a few dimensions?</td><td>The first two research questions, already half formed</td></tr>
<tr><td>The Role of Artificial Intelligence</td><td>The two open questions</td><td>Three things artificial learners supply: a model of the learner, replication, and control over how learners differ</td><td>A design that uses all three</td></tr>
<tr><td>The Present Study</td><td>The three roles</td><td>Eight learners, 48 training runs each, 6,309 words. Each question once, with its hypothesis, and the reason consistency was chosen in advance</td><td>Who are these learners, and which words?</td></tr>
<tr><td>Learners; Words and Training</td><td>The design in one sentence</td><td>A learner in the reader's terms: two differences of makeup, one of experience. Which words, how often, and what consistency means here (OPC), defined once</td><td>When does a learner know a word?</td></tr>
<tr><td>Outcome measures</td><td>That question</td><td>Why the first correct reading will not do; the acquisition point; the relative acquisition point. A complete table with 48 training runs in every cell</td><td>A table ready for a two-way analysis of variance</td></tr>
<tr><td>Analytic Approach</td><td>The complete table</td><td>Three questions, three familiar methods; why two measures; what a dimension is and how it is interpreted</td><td>Three kinds of result, in the order of the three research questions</td></tr>
<tr><td>Results</td><td>The methods and their names</td><td>The interaction is small and almost all systematic. Three dimensions, read from the learner side. Consistency, read from the word side, with its direction</td><td>What does a small, reliable, three-dimensional interaction mean?</td></tr>
<tr><td>Discussion</td><td>The three answers</td><td>What small but reliable means; why dimensions matching the design matters; consistency as something that depends on the words a learner has met; a lesson for work with models; a test for children; the limits</td><td>A contrast that can be tested in children's item responses</td></tr>
</table>
<p>Four joins needed the most care, and each is one sentence in the revised text. The outcome section ends on the complete table, and the Analytic Approach begins from it. The section on two measures begins "Chance is one thing that can pass for a learner-by-word interaction. The course of a learner's progress is another", so that it follows from the split halves instead of standing alone. The second Results section ends by saying that the next reads the word side. And the Discussion opens with four sentences that recall the obstacle from the Introduction and give the three answers, in place of a second telling of the Results.</p>
</section>

<section id="twice">
<h2>What was said more than once</h2>
<p>You asked me to look for repetition, and it is where most of the cuts are. Each idea below now has one home. Where a short reminder elsewhere helps the reader keep their place, I have kept it and marked it as a signpost.</p>
<table>
<tr><th>The idea</th><th>Where the copy of 13 December says it</th><th>Its one home now</th><th>Signposts kept</th></tr>
<tr><td>One reading of each word by each child cannot separate an interaction from chance</td><td>Abstract; Introduction, second paragraph; Item-Level Research; twice in the section on artificial intelligence; after Equation 1; first Results section; first Discussion paragraph; A Laboratory for Measurement</td><td>Introduction, second paragraph</td><td>One clause in Item-Level Research; the first sentence of the Discussion; the first sentence of Implications</td></tr>
<tr><td>What consistency means and how it was measured</td><td>The Present Study; Words and Training; the paragraph on the confirmatory test; third Results section</td><td>Words and Training</td><td>"A higher OPC means less consistency" in the caption of the consistency figure</td></tr>
<tr><td>Why there are two measures</td><td>Outcome section; Two Measures of Acquisition; first and second Results sections</td><td>Two Measures of Acquisition</td><td>A pointer at the end of the outcome section; one sentence in the second Results section where the difference shows</td></tr>
<tr><td>What the d-ELP is</td><td>Item-Level Research; Words and Training; Human Data and Ethics</td><td>Words and Training, for the words; Human Data and Ethics, for the children only</td><td>none needed</td></tr>
<tr><td>The three ways the learners differed</td><td>Abstract; The Present Study; the paragraph on the learners; Design; first paragraph of Learner Differences</td><td>The paragraph on the learners</td><td>One clause in the Abstract and in The Present Study; the names of the three factors in the Discussion</td></tr>
<tr><td>What each result means</td><td>The last two or three sentences of nearly every Results paragraph, and again in the Discussion</td><td>Discussion</td><td>One closing sentence in the second Results section</td></tr>
<tr><td>The results themselves</td><td>Results; first Discussion paragraph; Conclusion; Abstract</td><td>Results</td><td>Four sentences at the head of the Discussion; a Conclusion two fifths shorter</td></tr>
<tr><td>The check on simulated data</td><td>The former Recovery Checks section; the paragraph on the confirmatory test; twice in the third Results section</td><td>One sentence where the rule for keeping a dimension is stated; Supplement S5</td><td>Two cautions in the third Results section, where the simulated data limit what can be claimed</td></tr>
<tr><td>Runs trained together on one graphics card</td><td>Design; the split-half paragraph; first Results section; Table 2</td><td>One row of Table 2 with its note; Supplement S3</td><td>none</td></tr>
<tr><td>Artificial learners are not a stand-in for children</td><td>The section on artificial intelligence; A Laboratory for Measurement; Limitations; Conclusion</td><td>The section on artificial intelligence</td><td>One sentence in A Laboratory for Measurement; the last sentence of Limitations</td></tr>
</table>
<p class="small">This pass does not make the paper shorter. The repetition removed is about matched by the definitions your co-authors asked for and by the plainer account of the analysis. Counted by the rule on the title page, the copy of 13 December holds about 7,500 words. Shortening comes after the content is settled, as you said; the table above is where to look first when it does.</p>
</section>

<section id="decisions">
<h2>Decisions that are yours</h2>
<p>Most items on this page are corrections with one right answer. These are not. Each has my recommendation and the item where the texts are.</p>
<ol>
<li><strong>The name of the procedure.</strong> Split-half comparison, or your name for it. See <a href="#seed">above</a> and <a href="#ANALYTIC-03">ANALYTIC-03</a>.</li>
<li><strong>How the consistency result is reported.</strong> The partial correlation of .122 and the p values on the relative acquisition point cannot be offered as checks passed. I recommend the wording in <a href="#RESULTS-14">RESULTS-14</a> and <a href="#RESULTS-32">RESULTS-32</a>. Your co-authors should see this change, because it narrows one claim.</li>
<li><strong>Whether to add the schematic as Figure 3.</strong> I recommend it (<a href="#FIG-03">FIG-03</a>). It renumbers the two figures after it.</li>
<li><strong>Where the comparison of BRIDGE with children is reported.</strong> The Introduction points to a supplement that does not exist, the Discussion has "[link]", and the reference list has "[Companion paper.]". In November you planned to post the comparisons with the model's documentation and cite them from this paper. The revised Discussion proposes a sixth supplement instead, because a web page can change after publication. Either works; the paper must name one place, in both sentences (<a href="#DISC-16">DISC-16</a>, <a href="#DISC-30">DISC-30</a>, <a href="#AUDIT-25">AUDIT-25</a>).</li>
<li><strong>A third role for artificial intelligence.</strong> The revised Introduction adds control over how learners differ as the third role. It is new content, and the second research question depends on it. If you or Don would sooner not add it, the section says "in two ways" (<a href="#INTRO-26">INTRO-26</a>).</li>
<li><strong>The paragraph on dyslexia.</strong> The rewrite changes its claim so that it no longer contradicts the finding two paragraphs earlier. It reads as Don's paragraph; he should see it (<a href="#DISC-07">DISC-07</a>).</li>
<li><strong>How firmly to state the account of supporting and conflicting neighbors.</strong> The revised Results report what was associated with what, and the revised Discussion offers the account as one reading of an exploratory result and names the control that is missing. I recommend that strength and no more (<a href="#DISC-11">DISC-11</a>, <a href="#DISC-14">DISC-14</a>, <a href="#RESULTS-19">RESULTS-19</a>).</li>
<li><strong>The heading Design.</strong> Deleted, with its two sentences moved to the end of the outcome section (<a href="#METHOD-25">METHOD-25</a>, <a href="#METHOD-26">METHOD-26</a>).</li>
<li><strong>Two sentences Nuria would move to the Results.</strong> I recommend both stay in the Method: one is the reason for the measure, the other is a check on the learners (<a href="#METHOD-19">METHOD-19</a>, <a href="#METHOD-24">METHOD-24</a>). If you prefer to move them, <a href="#RESULTS-31">RESULTS-31</a> gives the paragraph that would receive them.</li>
<li><strong>The outcome of the rule for exploratory characteristics.</strong> Report it in one sentence, or move the rule and its outcome to the supplement (<a href="#RESULTS-23">RESULTS-23</a>).</li>
<li><strong>Which title stands.</strong> The title page and the page above the Introduction disagree (<a href="#INTRO-03">INTRO-03</a>).</li>
<li><strong>The statement on generative AI.</strong> It names one model version for work that ran over several months, and "used during analysis" understates what the tool did. Only you can fill this in (<a href="#INTRO-02">INTRO-02</a>).</li>
<li><strong>Smaller ones.</strong> "Artificial Learners" as the heading for the paragraph on the learners (<a href="#METHOD-01">METHOD-01</a>); whether Kim et al. (2026) is the work meant in Item-Level Research (<a href="#INTRO-17">INTRO-17</a>); how the d-ELP sample's grades are described (<a href="#AUDIT-08">AUDIT-08</a>); the source of the pronunciation dictionary of 115,552 words, which the paper never names.</li>
</ol>
</section>

<section id="words">
<h2>One vocabulary</h2>
<p>These are the terms the texts on this page use, with the terms they replace. After the section edits are in, a search of the document for each word in the right-hand column should find nothing, apart from the one sentence on random seeds if you keep it.</p>
<table>
<tr><th>Write</th><th>For</th><th>Search the document for</th></tr>
<tr><td>a training run; the 48 training runs of each learner</td><td>one training of one learner from the beginning</td><td>seed, replicate, replication (as a noun for a run)</td></tr>
<tr><td>the split-half comparison; random halves</td><td>the comparison that gives the null distribution</td><td>seed-split, null matrix, null matrices</td></tr>
<tr><td>chance; random variability across training runs</td><td>what differs between runs of the same learner</td><td>noise, signal</td></tr>
<tr><td>the learner's overall rate of acquisition (learner main effect)</td><td>the learner term of the equation</td><td>pace</td></tr>
<tr><td>overall word difficulty (word main effect)</td><td>the word term</td><td>word difficulty used alone where the main effect is meant</td></tr>
<tr><td>interaction effects; the table of interaction effects</td><td>the estimated interaction, cell by cell</td><td>double-centered, matrix</td></tr>
<tr><td>dimension; the first dimension</td><td>what the principal components analysis finds</td><td>component, primary dimension, leading dimension</td></tr>
<tr><td>learner weights; word scores</td><td>the two sides of a dimension</td><td>loading, learner pattern, word pattern</td></tr>
<tr><td>size of a dimension; variance it accounts for</td><td>how large a dimension is</td><td>singular value (outside Appendix A)</td></tr>
<tr><td>agreement between halves (the congruence coefficient)</td><td>whether a dimension comes out the same in two halves</td><td>cosine, replication (as a column head)</td></tr>
<tr><td>correlation; multiple correlation</td><td>a characteristic with one dimension; with the three together</td><td>alignment, aligned</td></tr>
<tr><td>interpreting a dimension</td><td>saying what a dimension reflects</td><td>naming (which here means reading aloud)</td></tr>
<tr><td>word characteristic</td><td>frequency, length, density, OPC</td><td>word feature, feature</td></tr>
<tr><td>spelling–sound consistency for the idea; OPC for the measure</td><td>the confirmatory word characteristic</td><td>neighborhood consistency</td></tr>
<tr><td>breadth of word exposure: the number of different words trained on, with total training held equal</td><td>the third design factor</td><td>amount of exposure, more exposure, print exposure, print experience, vocabularies</td></tr>
<tr><td>presentation</td><td>one showing of one word in training</td><td>example, exposures (as a count)</td></tr>
<tr><td>core words, background words, withheld words</td><td>the 6,309, the 4,174 and the 500</td><td>holdout</td></tr>
<tr><td>morphological family; permutation of morphological families</td><td>words that share their roots; the second test</td><td>word family, family-shuffle, reassignment</td></tr>
<tr><td>learner</td><td>one of the eight</td><td>configuration, option</td></tr>
<tr><td>testing occasion (checkpoint, once, in parentheses)</td><td>a point in training at which every word was tested</td><td>checkpoint used alone</td></tr>
<tr><td>runs trained together on one graphics card</td><td>the grouping of runs in training</td><td>stack</td></tr>
<tr><td>simulated data with a known interaction</td><td>what Supplement S5 reports</td><td>recovery, planted</td></tr>
</table>
</section>
"""

    fig_parts = []
    for it in FIG_ITEMS:
        fig_parts.append(f'<figure><img alt="{esc(it["where"])}" src="{figs[it["img"]]}"></figure>')
        fig_parts.append(item_html(it))
    end = f"""
<section id="figures" class="sec">
<h2>Figures</h2>
<div class="lead"><p>All five pictures are ready in <code>data/derived/figures/</code>, each as a PNG to look at and an EPS for the journal. Figures 1 and 3 are schematics drawn for this pass. Figures 4 and 5 are the present results figures with the words on them changed and nothing else: they are drawn from the same tables by the same code.</p>
<p class="small">The two relabelled figures were made by a scratch script (<code>probes/figure_measures/relabel_data_figures.py</code>) that runs the project's figure code with the new labels. Before submission the label changes, and the two schematics, belong in the project's own figure code, so that the published files carry a record of what made them. I can do that on your word; it touches a branch that is still waiting for your review.</p></div>
{''.join(fig_parts)}
</section>

<section id="comments">
<h2>The co-authors' comments</h2>
<p>Nineteen comments are open in this copy; four more are replies already posted. Each open comment has an item with a change to the text and a reply you can post.</p>
{comments_table}
</section>

<section id="after">
<h2>After this pass</h2>
<ul>
<li><strong>Recount the words once the edits are in</strong>, by the rule on the title page, and enter the figure there (<a href="#INTRO-01">INTRO-01</a>). Then shorten, starting from the table of what was said more than once.</li>
<li><strong>The supplements have to hold what the text now sends to them.</strong> S1: the selection of words with its counts, and the settings removed from the note to Table 1. S2: why testing was sparser at the very start of training, and how training was set so that every word has an acquisition point in every run. S4: the outcome of the rule for exploratory characteristics, and the full results. S5: the simulated data, including the three rows behind RESULTS-14 and RESULTS-32. The proposed titles are in the Discussion section's items.</li>
<li><strong>Renumber the footnotes in order of appearance</strong>: dropout and the definition of neighbors in Words and Training, then the F test in the Analytic Approach.</li>
<li><strong>Check the bars over A in Appendix A</strong> (cell means). They did not survive the export I read, so I cannot tell whether they display in your document.</li>
<li><strong>Nothing in the repository was changed or committed in this pass</strong> apart from the figure files in <code>data/derived/figures/</code> and two scratch scripts in <code>probes/figure_measures/</code>, neither of which git tracks.</li>
</ul>
</section>
"""
    return {"top": top, "end": end}
