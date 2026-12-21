"""The lead editor's own section (Analytic Approach, Appendix A, Figures 1 and 3) as JSON."""
import json
import re
from pathlib import Path

W = Path(__file__).parent
numbered = dict(re.findall(r"\[(P\d+)\] (.*)", (W / "numbered.txt").read_text(encoding="utf8")))

LEAD = (
    "The analysis asks three questions in turn, and each is answered with a method familiar from work with "
    "children and items. How much of a word's acquisition point is particular to one learner? We answer with "
    "the decomposition of a two-way analysis of variance. Is that part more than chance? We answer with a "
    "split-half comparison, of the kind used to estimate reliability. Does it have structure? We answer with "
    "a principal components analysis. In one respect the approach differs from the explanatory models "
    "reviewed above. No word characteristic and no property of a learner enters until the last step: the "
    "interaction is first estimated whole and tested against chance, and only then do we ask what explains it."
)

DECOMP_1 = "Each acquisition point was treated as the sum of five terms,"
EQ1 = "A_θws = μ + α_θ + β_w + H_θw + ε_θws    (1)"
DECOMP_2 = (
    "where A_θws is the acquisition point of word w for learner θ in training run s; μ is the grand mean; "
    "α_θ is the learner main effect, the learner's overall rate of acquisition; β_w is the word main effect, "
    "overall word difficulty; H_θw is the learner-by-word interaction, the part of a word's difficulty that "
    "is particular to one learner; and ε_θws is the random variability of a single training run. Equation 1 "
    "has the form of a two-way analysis of variance with replication, not of a regression: its terms are "
    "effects of learners and of words, and none is a predictor such as frequency or encoder depth. We "
    "estimated the interaction as interaction effects are always computed. Each learner-by-word cell was "
    "averaged over its 48 training runs, and from each cell mean we subtracted the learner's mean and the "
    "word's mean and added back the grand mean (Appendix A). The result is a table of 8 × 6,309 interaction "
    "effects, one for each learner and word. A positive entry marks a word that the learner acquired later "
    "than its own overall rate and the word's overall difficulty predict."
)

SPLIT = (
    "Averaging over 48 training runs reduces random variability but does not remove it, so some part of "
    "every interaction effect is chance. With children the analysis would have to stop here. With artificial "
    "learners it can go on, because each learner was trained many times. We divided each learner's 48 "
    "training runs at random into two halves of 24 and took half the difference between the two halves' cell "
    "means. Everything systematic is the same in both halves and cancels. What remains is chance alone, in "
    "the same amount as in the full table (Figure 1). Removing learner and word means from this difference, "
    "exactly as from the data, gives a table of interaction effects as chance alone would produce them. We "
    "repeated the random division 1,000 times. The 1,000 chance tables are the null distribution used "
    "throughout: any quantity computed from the observed interaction is compared with the same quantity "
    "computed from each of them."
)
REL_1 = (
    "The reliability of the interaction follows directly. It is the share of the observed sum of squares of "
    "the interaction effects that is not chance,"
)
EQ2 = "ρ̂ = 1 − (mean sum of squares of the chance tables) / (sum of squares of the observed table)    (2)"
REL_2 = (
    "which carries the logic of split-half reliability from a test score to a whole table. As a conventional "
    "check we also report the F test of the interaction from the two-way analysis of variance.³ We rely on "
    "the split-half comparison because F assumes independent residuals, and the residuals of different words "
    "within one training run need not be independent."
)
FOOT = (
    "³ The F statistic is the ratio of the interaction mean square to the residual mean square. The residual "
    "is the variability across training runs of the same learner and word, after each training run's own "
    "mean is removed. With no systematic interaction the ratio is expected to be near 1."
)

TWO = (
    "Chance is one thing that can pass for a learner-by-word interaction. The course of a learner's progress "
    "is another. Removing each learner's mean removes a difference among learners only when that difference "
    "is the same for every word. A learner that needs proportionally more training for every word (for "
    "example, because it met each core word less often) differs by a constant on the logarithmic scale of "
    "the acquisition point, and its mean absorbs the constant. A learner that is slow at first and later "
    "catches up is another matter. It is late on the words acquired early and not on the words acquired "
    "late, much as a child who begins instruction late and then progresses quickly is behind on first-grade "
    "words and level on fourth-grade words. That pattern survives the removal of means. It appears as a "
    "learner-by-word interaction related to overall word difficulty, although it reflects the course of the "
    "learner's progress and nothing particular to any word. The relative acquisition point guards against "
    "this reading. It records only the order in which a training run acquired its words, and that order is "
    "the same however quickly or unevenly the learner progressed (Figure 2). Because it is a rank, every "
    "training run has the same mean on it, and the learner main effects are zero by construction. We ran "
    "every analysis on both measures and trusted a result that held on both. Where an interaction related to "
    "overall word difficulty appeared on the acquisition point alone, we attributed it to the course of the "
    "learner's progress."
)

DIM_1 = (
    "A table of 50,472 interaction effects cannot be read cell by cell, and the second research question "
    "asks whether it needs to be: whether a few dimensions carry most of it. This is the question a factor "
    "analyst asks of a correlation matrix, and we answered it in the same way, with a principal components "
    "analysis of the table of interaction effects (computed by singular value decomposition; Gollob, 1968). "
    "Each dimension has two sides (Figure 3). It gives every learner a weight, and the weights show which "
    "learners the dimension sets against which. It gives every word a score, and the scores show on which "
    "words those learners differ: a word with a high score was acquired relatively later by the learners "
    "with positive weights and relatively earlier by the learners with negative weights. A learner's weight "
    "multiplied by a word's score is that dimension's share of their interaction effect. The dimensions "
    "are ordered by size, that is, by the variance they account for, so the first dimension accounts for "
    "the most."
)
DIM_2 = (
    "How many dimensions to keep is the familiar question of how many factors to retain. A dimension was "
    "kept when it met two conditions. It had to be larger than the dimension of the same "
    "rank was in 95% of the chance tables, which is the logic of parallel analysis (Horn, 1965) with the "
    "split halves in place of random data. And its word scores had to agree when they were estimated "
    "separately from two random halves of the training runs, as measured by the congruence coefficient "
    "between the two sets of scores (Tucker, 1951). Before applying this rule to the trained learners, we "
    "confirmed on simulated data with a known interaction that the first condition reports a dimension where "
    "none exists at close to the nominal 5% rate, and that the two conditions together keep the dimensions "
    "that were built in and no others (Supplement S5)."
)
INTERP = (
    "A dimension is interpreted from both of its sides. On the learner side, we compared each dimension's "
    "eight weights with the three contrasts of the design: with against without background words, four "
    "against two encoder layers, and four against two decoder layers. On the word side, we correlated each "
    "dimension's word scores with the four word characteristics. The confirmatory test, specified in "
    "advance, was the correlation between OPC and the word scores of the first dimension. Such a correlation "
    "can mislead in two ways, and each was given its own test. The dimension may itself be chance, so the "
    "correlation was compared with the same correlation in the 1,000 chance tables. And a characteristic may "
    "line up with a real dimension by accident, the more easily because morphological relatives share their "
    "characteristics and are not independent observations. So it was also compared with 2,000 permutations "
    "in which whole morphological families were reassigned at random. Because OPC is itself related to "
    "overall word difficulty, we computed the correlation a second time with overall word difficulty "
    "partialled out of both (Appendix A). Neighborhood density, frequency, and length were exploratory and "
    "were held to a stricter standard in the permutation test: each had to exceed the largest correlation "
    "that any of the four characteristics reached in each permutation."
)

APP = [
    ("P129", "Appendix A", ""),
    ("P130", "Model Specification", ""),
    ("P131", None, "Interaction effects. With Ā_θw the mean of a learner-by-word cell over its S training runs, the estimated interaction effect is"),
    ("P132", None, "Ĥ_θw = Ā_θw − Ā_θ· − Ā_·w + Ā_··    (A1)"),
    ("P133", None, "where a dot marks the mean over that index. Ĥ is unbiased for H. Under independent residuals, the sum of squares that chance is expected to contribute to Ĥ is (L − 1)(W − 1)σ²/S, where L = 8 learners, W = 6,309 words, S = 48 training runs, and σ² is the variance of an acquisition point across training runs of the same learner and word, with each training run's own mean removed. Split-half comparison. For one random division of each learner's training runs into two halves, with cell means Ā⁽¹⁾ and Ā⁽²⁾,"),
    ("P134", None, "D_θw = (Ā⁽¹⁾_θw − Ā⁽²⁾_θw) / 2    (A2)"),
    ("P135", None, "Removing learner and word means from D as in Equation A1 gives one chance table N. It contains no H, and its random variability has the same covariance as that of Ĥ. Each learner's training runs are divided independently of the others', and the same 1,000 divisions serve every test. Dimensions. The singular value decomposition Ĥ = Σ_k d_k u_k v_kᵀ gives, for dimension k, the eight learner weights u_k, the 6,309 word scores v_k, and the sum of squares d_k² that the dimension accounts for. This is a principal components analysis of the table of interaction effects (Gollob, 1968). Dimension k was larger than chance when"),
    ("P136", None, "d_k(Ĥ) > q.95[d_k(N)]    (A3)"),
    ("P137", None, "where q.95 is the 95th percentile over the chance tables (cf. Horn, 1965). Its agreement across halves is the absolute congruence coefficient between the word scores estimated from two disjoint random halves of the training runs. Confirmatory test. For a word characteristic centered over words, x̃, the statistic is its absolute correlation with the word scores of the first dimension,"),
    ("P138", None, "a = |v₁ᵀx̃| / ‖x̃‖    (A4)"),
    ("P139", None, "compared with the same statistic in the chance tables and in 2,000 permutations of whole morphological families, and computed again after overall word difficulty is partialled out of both the word scores and the characteristic. Learner weights and the design. The agreement between the learner weights of the first three dimensions and the three contrasts of the design is the sum of their squared canonical correlations, which can be at most 3. It was compared with its value under every one of the 40,320 ways of assigning the eight learners to the eight cells of the design."),
]

CAP1 = (
    "Figure 1. The design and the split-half comparison. Top: acquisition points are averaged over training "
    "runs, and learner and word means are removed, which gives the table of interaction effects. Bottom: each "
    "learner's training runs are divided at random into two halves. Half the difference between the halves "
    "cancels everything systematic and keeps chance, which gives one table of interaction effects as chance "
    "alone would produce them. The observed table is compared with 1,000 such tables."
)
CAP2 = (
    "Figure 2. The two measures of acquisition (schematic). (A) The acquisition point of one word in one "
    "training run. Upper bar: the word's record, read incorrectly (shaded) or correctly (open) as training "
    "went on. Lower bar: the same stretches of incorrect reading placed end to end. The acquisition point is "
    "where they end, so each later lapse moves it later. (B) Acquisition points of six words for two "
    "learners. A learner that is slow at first and then catches up is delayed most on the words it acquired "
    "first, which resembles a learner-by-word interaction. (C) The same words as relative acquisition "
    "points, each word's rank among the words of its training run. The learners now agree except on words 4 "
    "and 5, which changed places in the order."
)
CAP3 = (
    "Figure 3. What a dimension of the interaction is (schematic). Left: a table of interaction effects for "
    "eight learners and twelve words. Darker cells mark words that a learner acquired relatively later. "
    "Right: the same table as the sum of two dimensions. Each dimension gives every learner a weight (bars at "
    "its left) and every word a score (bars above it), and its table is their product. Dimension 1 sets the "
    "four learners with background words against the four without. Dimension 2 sets the learners with four "
    "encoder layers against those with two."
)

items = [
    dict(id="ANALYTIC-01", paragraph="P047", where="Analytic Approach, before Equation 1", kind="comment", priority="must",
         now="To separate the learner-by-word interaction from noise, we decomposed each acquisition point additively:",
         problem="The section opens on an equation with no account of where the analysis is going. Jay read the equation as a regression and looked for frequency, OPC and encoder depth among its terms. A reader used to explanatory item response models will do the same, because in those models the predictors are named at the start. Here they come last, and nothing says so.",
         do="Insert one paragraph ahead of the equation that gives the three questions and the familiar method that answers each, and that says plainly that predictors enter only at the end.",
         replacement=LEAD, comment_ids=[15],
         reply="You are right that it reads like a regression at first sight, and that was the problem. I have added a paragraph before the equation that lays out the three steps (the two-way decomposition, the split-half comparison, the principal components analysis) and says that no word or learner predictor enters until the last one. The sentence after the equation now says it has the form of a two-way analysis of variance with replication."),
    dict(id="ANALYTIC-02", paragraph="P049", where="Analytic Approach, the paragraph after Equation 1", kind="comment", priority="must",
         now="α_(θ) is the configuration’s pace, μ + β_(w) is the difficulty of word w",
         problem="Three things stop the reader here. 'Pace' is not a term of the field (Jay asked what it is). 'Double-centered' arrives before the plain description of what was done. And 'configuration' is used where every other section says learner. Jay also asked whether the grand mean is constant on the second measure; it is, and the text never says so. The closing two sentences of the paragraph repeat the Introduction's argument that children give one observation per cell.",
         do="Replace the sentence before Equation 1 and the paragraph after it with the blocks below. They name each term by its analysis-of-variance name, say that this is not a regression, describe the computation as the subtraction of means that the reader already knows, and end by telling the reader how to read one entry of the table. Equation 1 itself is unchanged, so keep the typeset one in the document. Cut the last two sentences of the present paragraph (from 'Of particular interest' to the end): the Introduction owns that argument.",
         replacement=DECOMP_1 + "\n\n" + EQ1 + "\n\n" + DECOMP_2, comment_ids=[16, 17],
         reply="On 'pace': it was my shorthand for the learner main effect, and the text now says 'the learner's overall rate of acquisition'. On the grand mean: yes. The relative acquisition point is a rank divided by the number of words, so every training run has the same mean and the learner main effects are zero by construction. The section on the two measures now says this in one sentence, and the note to Table 2 says it too."),
    dict(id="ANALYTIC-03", paragraph="P050", where="Heading above P051", kind="leftover", priority="must",
         now="The Seed-Split Null",
         problem="The heading names the procedure after the one word the paper is retiring. What is divided is the set of training runs, and the reader's own word for comparing random halves is split-half. See the note on 'seed' at the top of this page.",
         do="Rename the heading. Make the same change in the two sentences that say 'seed-split approach' (here and in the first Results section) and in the caption of Figure 1.",
         replacement="The Split-Half Comparison", comment_ids=[], reply=None),
    dict(id="ANALYTIC-04", paragraph="P051", where="The paragraph under that heading", kind="comment", priority="must",
         now="formed the null distribution against which every threshold was judged",
         problem="The paragraph states the procedure in the notation of the model ('Both halves hold the same μ, α, β, and H') before the reader knows why halves are being compared. Jay stopped at 'threshold', which appears nowhere else. The last sentence, on runs trained together, uses two words the paper is dropping and reports a check the reader does not need in the main text.",
         do="Replace P051 with the paragraph below, which starts from the reader's worry (some of every interaction effect is chance), shows why halves answer it, and says what the 1,000 tables are for. Delete the last sentence of P051 ('One further split kept each stack...'). The check keeps one row of Table 2, explained in the note to that table, and its account in Supplement S3; its sentence leaves the first Results section.",
         replacement=SPLIT, comment_ids=[18],
         reply="Agreed, 'threshold' came from nowhere. The paragraph now says what the 1,000 random divisions produce (tables of interaction effects as chance alone would give them) and that every quantity computed from the real table is compared with the same quantity in those tables."),
    dict(id="ANALYTIC-05", paragraph="P055", where="'Reliability, Structure, and Their Interpretation', first paragraph and Equation 2", kind="clarity", priority="must",
         now="where Ĥ is the estimated interaction, N is one null matrix, and ‖·‖_(F)² is the squared Frobenius norm",
         problem="Reliability is defined two sections after the split halves that produce it, with the section on the two measures in between, and in matrix notation this reader has not met. The quantity is a sum of squares, a term they use every day. The same sentence then turns to structure without a break, so two different ideas share one paragraph.",
         do="Move reliability up so that it closes the split-half section, written as below. Delete P055, P056 and the first sentence of P057 from their present place. The matrix symbols stay in Appendix A only.",
         replacement=REL_1 + "\n\n" + EQ2 + "\n\n" + REL_2, comment_ids=[], reply=None),
    dict(id="ANALYTIC-06", paragraph="P051", where="The F test sentence, now in the split-half section", kind="comment", priority="should",
         now="we also conducted an F test of the learner-by-word interaction",
         problem="Nuria proposed a footnote explaining the F statistic. Her wording describes the residual as variability across replications of the same learner and word. The degrees of freedom in Table 2 (44,156 and 2,371,808) show that the error term is narrower than that: each training run's own mean is removed first. A reader who computed F from the plain within-cell variance would not reproduce the value.",
         do="Add the footnote below at the F test sentence. It is Nuria's footnote with the error term stated exactly.",
         replacement=FOOT, comment_ids=[19],
         reply="Thank you, added as a footnote. I changed one phrase: the residual is the variability across training runs of the same learner and word after each run's own mean is removed, which is what gives the 2,371,808 degrees of freedom in Table 2."),
    dict(id="ANALYTIC-07", paragraph="P053", where="Two Measures of Acquisition", kind="clarity", priority="should",
         now="Removing each learner's mean removes a difference among learners only when that difference is the same for every word.",
         problem="The paragraph is in its new place but still opens as if nothing came before it, and its last sentence speaks of 'structure', which the reader has not yet met at this point. It also lacks the one-sentence answer to Jay's question about the grand mean.",
         do="Replace P053 with the version below. Three changes only: two bridging sentences at the start, one sentence saying that learner main effects are zero on the relative acquisition point, and a last sentence that needs nothing from later sections.",
         replacement=TWO, comment_ids=[16], reply=None),
    dict(id="ANALYTIC-08", paragraph="P054", where="Heading", kind="clarity", priority="should",
         now="Reliability, Structure, and Their Interpretation",
         problem="With reliability moved up, this heading covers two things: finding the dimensions and interpreting them. 'Their' has nothing plural to refer to.",
         do="Replace the one heading with two, one above each of the next two items.",
         replacement="The Dimensions of the Interaction\n\nInterpreting a Dimension", comment_ids=[], reply=None),
    dict(id="ANALYTIC-09", paragraph="P057", where="The sentences on singular value decomposition", kind="comment", priority="must",
         now="we split Ĥ by singular value decomposition into components, each pairing a pattern over learners with a pattern over words",
         problem="This is the passage behind Jay's comment on the second Results section ('I don't understand what the components are, what analysis was used to reveal them, and why we are interpreting them as related to learner properties and not word properties'). One sentence introduces the central tool of the paper by its mathematical name, and the rule for keeping a component is given in terms of singular values and cosines. The reader owns all of these ideas under other names: principal components, eigenvalues on a scree plot, parallel analysis, the congruence coefficient. The text never says that a dimension has a learner side and a word side, which is the whole answer to his question.",
         do="Replace the rest of P057 with the two paragraphs below, under the heading 'The Dimensions of the Interaction'. They motivate the step from the second research question, name it as a principal components analysis (with the mathematical name once, in parentheses), say what the two sides of a dimension are and how to read each, and state the rule for keeping a dimension as the reader's own two questions. Cite the new Figure 3 here. The sentence on simulated data moves here from the end of P058, because it vouches for this rule. I have made it say exactly what the simulated data show (table of simulated results, read 14 December): with no interaction built in, a dimension exceeded chance in 3.5% and 4.5% of 200 simulated tables on the two measures; with three dimensions built in, more than three exceeded chance in every table, and agreement between halves is what separated the three (.90 to .98) from the rest (.15 or less). The second condition is therefore doing real work, and the sentence now says so.",
         replacement=DIM_1 + "\n\n" + DIM_2, comment_ids=[22],
         reply="This was the weakest part of the Method and your comment is why it has been rewritten. A 'component' is a dimension from a principal components analysis of the 8 by 6,309 table of interaction effects. Each dimension has two sides: a weight for every learner, which shows which learners it sets against which, and a score for every word, which shows on which words those learners differ. We interpret both sides: the learner weights against the three design factors in the second Results section, and the word scores against OPC and the other word characteristics in the third. There is also a new schematic figure of one table split into two dimensions."),
    dict(id="ANALYTIC-10", paragraph="P058", where="The paragraph on the confirmatory test", kind="clarity", priority="must",
         now="The confirmatory test asked whether the leading word pattern aligned with neighborhood consistency, the mean distance between a word’s pronunciation and those of its orthographic neighbors",
         problem="The paragraph defines consistency a second time (Words and Training now does that), calls a correlation an 'alignment', says 'word feature' and 'word families', and gives two tests without saying what each protects against. It reports how the word side of a dimension was interpreted and is silent on the learner side, which the Results then read first.",
         do="Replace P058 with the paragraph below, under the heading 'Interpreting a Dimension'. It covers both sides, says why there are two tests of the correlation, and uses the terms already defined. Its former last sentence, on simulated data, has moved to the previous item.",
         replacement=INTERP, comment_ids=[], reply=None),
    dict(id="ANALYTIC-11", paragraph="P131", where="Appendix A, throughout", kind="leftover", priority="should",
         now="with σ² the training run variance of an acquisition point. For one training run split",
         problem="Three faults. The find-and-replace left 'training run variance' and 'training run split', which read as nonsense. The symbol σ stands for two things within five lines: the variance across training runs (σ²) and the singular values (σ_k). And the appendix still speaks of components, word patterns, word features and word families.",
         do="Replace Appendix A with the version in the revised section below. The mathematics is unchanged. The singular values are written d_k so that σ² keeps one meaning. Each block opens with a run-in label that matches a heading of the Analytic Approach. Check in the document that the bars over A in Equations A1 and A2 display; they did not survive the export I read.",
         replacement=None, comment_ids=[], reply=None),
    dict(id="ANALYTIC-12", paragraph="P184", where="Figure 1 and its caption", kind="leftover", priority="must",
         now="Figure 1. Design of the study and the seed-split null.",
         problem="The picture in the document still says 'mean over seeds', '48 seeds', 'one split of each learner's seeds', 'remove learner pace' (twice), 'signal' and 'noise'. The caption says 'seed-split null' and 'double-centered'.",
         do="Replace the picture with the redrawn one: data/derived/figures/figure1_method.png (EPS beside it). Replace the caption with the one below.",
         replacement=CAP1, comment_ids=[], reply=None),
    dict(id="ANALYTIC-13", paragraph="P185", where="A new figure, cited in 'The Dimensions of the Interaction'", kind="comment", priority="should",
         now=None,
         problem="Jay's comment 22 is about a picture the reader does not have: what one dimension looks like. A sentence can say that a dimension pairs learner weights with word scores; a small table split into two such products shows it.",
         do="Add data/derived/figures/figure_dimensions.png as Figure 3, after the figure of the two measures, with the caption below. The figure of learner weights becomes Figure 4 and the consistency figure becomes Figure 5; change the four citations in the Results to match. The table in the picture is invented for illustration, and it is exactly the sum of the two dimension tables shown.",
         replacement=CAP3, comment_ids=[22], reply=None),
    dict(id="ANALYTIC-14", paragraph="P057", where="Two new citations in the rewritten paragraphs", kind="error", priority="must",
         now=None,
         problem="The rewrite cites two works that are not in the reference list, and I have given them from memory, not from the sources.",
         do="Check both before they go in. Gollob, H. F. (1968). A statistical model which combines features of factor analytic and analysis of variance techniques. Psychometrika, 33(1), 73 to 115. This is the classical statement of a principal components analysis applied to the interaction effects of a two-way table. Tucker, L. R. (1951). A method for synthesis of factor analysis studies (Personnel Research Section Report No. 984). Department of the Army. This is the source of the congruence coefficient; if a journal article is preferred, Lorenzo-Seva and ten Berge (2006, Methodology, 2, 57 to 64) reviews it. Horn (1965) is already in the list.",
         replacement=None, comment_ids=[], reply=None),
    dict(id="ANALYTIC-15", paragraph="P185", where="Caption of Figure 2", kind="leftover", priority="consider",
         now="[]Figure 2. The two measures of acquisition (schematic).",
         problem="The caption is jammed against the picture with no line between them.",
         do="Put the caption on its own line under the picture. The text is right as it stands.",
         replacement=None, comment_ids=[], reply=None),
]

revised = [
    ("P046", "Analytic Approach", ""),
    ("P047", None, LEAD),
    ("P047a", None, DECOMP_1),
    ("P048", None, EQ1),
    ("P049", None, DECOMP_2),
    ("P050", "The Split-Half Comparison", ""),
    ("P051", None, SPLIT),
    ("P051a", None, REL_1),
    ("P051b", None, EQ2),
    ("P051c", None, REL_2),
    ("P051d", None, FOOT),
    ("P052", "Two Measures of Acquisition", ""),
    ("P053", None, TWO),
    ("P054", "The Dimensions of the Interaction", ""),
    ("P055", None, DIM_1),
    ("P056", None, DIM_2),
    ("P057", "Interpreting a Dimension", ""),
    ("P058", None, INTERP),
] + APP + [
    ("P184", None, CAP1),
    ("P185", None, CAP2),
    ("P185a", None, CAP3),
]

count = lambda s: len(s.split())
before = sum(count(numbered[p]) for p in numbered if "P046" <= p <= "P058" or "P129" <= p <= "P139" or p in ("P184", "P185"))
after = sum(count(t) + (count(h) if h else 0) for _, h, t in revised)

out = dict(
    section="Analytic Approach, Appendix A, Figures 1 and 3",
    summary=(
        "This is the part of the paper that lost Jay, and the reason is the same in every paragraph: each step is "
        "stated in the vocabulary of matrices before the reader knows what it is for. The rewrite keeps every step "
        "and every number and changes the order of telling. It opens with the three questions and the familiar "
        "method that answers each. Reliability moves up to sit with the split halves that produce it. The "
        "decomposition into dimensions is introduced as a principal components analysis of the table of "
        "interaction effects, with the rule for keeping a dimension stated as parallel analysis and agreement "
        "between halves. A dimension is said to have two sides, a weight for each learner and a score for each "
        "word, and both are interpreted. Figure 1 is redrawn, and a new schematic shows a table split into two "
        "dimensions."
    ),
    items=items,
    revised=[dict(paragraph=p, heading=h, text=t) for p, h, t in revised],
    handoffs=[
        "Results: use 'dimension', 'learner weights', 'word scores', 'correlation'; cite Figure 4 for the learner weights and Figure 5 for consistency if the new Figure 3 is adopted.",
        "Results and Table 2: remove the sentence and the row on runs trained together; the check lives in Supplement S3.",
        "Reference list: add Gollob (1968) and Tucker (1951) once checked.",
    ],
    words_before=before, words_after=after,
)
(W / "out" / "analytic.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf8")
print("items", len(items), "words", before, "->", after)
bad = [w for w in ("clock", "energy", "onset", "tipping point", "—") if w in json.dumps(out, ensure_ascii=False).lower()]
print("banned words found:", bad)
