**Which Words Are Hard for Whom? Using Artificial Learners to Investigate Individual Differences in Word Reading**

Nathan Crock^1^, Nuria Gutierrez^1,2^, Jay G. Rueckl^4^, Laura M. Steacy^1,2,4^, and Donald L. Compton^1,2,3^

^1^Florida State University, Tallahassee, USA

^2^Florida Center for Reading Research, Tallahassee, USA

^3^Australian Centre for the Advancement of Literacy, North Sydney, Australia

^4^University of Connecticut, Storrs, USA

**Corresponding author.** Nathan Crock, Florida State University, 32306. Email: ncrock@fsu.edu.

**Word count.** [\@nathan@emelex.ai work on a cut after the final pass of edits that you complete this week\
\_Assigned to nathan@emelex.ai\_]{.comment-start id="0" author="Nathan Crock" date="2026-12-15T01:34:15Z"}[7,496]{.mark}[]{.comment-end id="0"} (main text, appendix and figure captions, excluding abstract, references and tables).

**Disclosure statement.** The authors report there are no competing interests to declare.

**Use of generative AI.** Claude Code (Anthropic), running Opus 5.5, was used during analysis and to edit the manuscript. The authors reviewed and verified all output and take full responsibility for the content of this article.

**Which Words Are Hard for Whom? Using Artificial Learners to Investigate Individual Differences in Word Reading**

# Abstract

**Purpose:** A word’s difficulty depends, in part, on the characteristics of the reader. With only one observation per reader–word combination, however, systematic learner-by-word interactions cannot be distinguished from random response variability. We trained artificial learners repeatedly to isolate systematic learner-by-word interactions and investigate what makes particular words difficult for particular learners.

**Method:** We trained eight versions of BRIDGE, a transformer model of word reading, 48 times each on the same 6,309 English words. The learners differed in breadth of word exposure and in the depth of the network’s print and sound components. We recorded when each training run acquired each word, separated these acquisition points into learner, word, and learner-by-word effects, and compared random halves of each learner’s training runs to estimate chance variation.

**Results:** The learner-by-word interaction accounted for 1.7% of the variance in mean acquisition points and was highly reliable (.97). Three dimensions accounted for about 97% of the systematic interaction variance, replicated across random halves of the training runs, and corresponded to the three ways the learners differed. As predicted, spelling–sound consistency was correlated with the primary dimension, although modestly (*r* = .25), and broader word exposure made inconsistent words relatively more difficult to acquire. More broadly, exploratory analyses suggested that the word characteristics that explain most of overall word difficulty explain only about a quarter of this interaction, pointing to structure that current word-level measures do not yet capture.

**Conclusion:** Replicated artificial learners turn the learner-by-word interaction into a measured quantity with interpretable structure. Results suggest that the influence of a particular linguistic characteristic on word-reading difficulty may depend on the accumulated linguistic experience and functional organization of the individual learner’s developing reading system.

**Keywords:** artificial intelligence; computational modeling; word reading; item-level analysis; learner-by-word interaction; reliability

**Which Words Are Hard for Whom? Using Artificial Learners to Investigate Individual Differences in Word Reading**

The English orthography is characterized by probabilistic rather than strictly rule-governed mappings between orthography and phonology across multiple grain sizes (see Venezky, 1999; Ziegler & Goswami, 2005). The complex interplay of morphological regularities, syllabic constraints, and sublexical spelling–sound correspondences has led Seidenberg (2005, 2017) and colleagues (e.g., Plaut et al., 1996; Rueckl & Seidenberg, 2009; Seidenberg et al., 2020; Seidenberg & McClelland, 1989) to characterize English as quasi-regular. Learning to read within such a system requires children to develop sensitivity to the statistical structure of the orthography through accumulated experience with spoken and written language. Not surprisingly, the acquisition of accurate and efficient word-reading skills in English is characterized by substantial variability both across words and across children.

Some words are hard for every beginning reader (see Compton et al., 2026), whereas others are hard for some children and easy for others (e.g., Kearns et al., 2016; Kellenberger et al., 2024; Steacy et al., 2022). Developmental theories of word reading provide a theoretical basis for understanding this second source of variability by emphasizing the role of individual differences in linguistic experience and learning in the transition from novice to skilled word reading. In the accounts of Perfetti (2007) and Share (1995), the acquisition of word-specific knowledge reflects a learner’s history of experience with a particular word and with words that share its linguistic characteristics. Thus, the difficulty of a word should depend not only on its linguistic characteristics but also on the functional organization of the individual learner’s developing reading system. Consistent with this view, item-level studies that jointly model characteristics of readers and words have provided empirical evidence of systematic learner-by-word interactions in reading and spelling (e.g., de Jong & Molenaar, 2025; Rigobon et al., 2024). However, characterizing the nature and magnitude of these interactions has proven methodologically challenging. When each learner is observed only once on each word, systematic learner-by-word interactions cannot be distinguished from random variability associated with individual observations (Brennan, 2001; Cronbach et al., 1972). Disentangling these sources of variability requires independent replications of the same learner’s acquisition of the same word. Such replication is not possible with children because each learning experience alters the developing reading system, thereby changing the conditions under which subsequent learning occurs. Artificial learners, in contrast, can be repeatedly trained under identical initial conditions, providing a unique opportunity to isolate systematic learner-by-word interactions and investigate the mechanisms that give rise to them.

## Learner-by-Word Interactions in Item-Level Research

Item-level research has worked within this limit. Crossed random-effects and explanatory item response models treat readers and words as joint sources of variance (Baayen et al., 2008; De Boeck & Wilson, 2004). They estimate how much readers and words differ and which word characteristics predict difficulty, and can model how a child’s responses vary across items (Kim et al., 2026; Petscher et al., 2020; Steacy, 2020). Large item-level databases such as the developmental English Lexicon Project (d-ELP; Compton et al., 2026) now estimate the difficulty of thousands of words, but each child reads each word once. Thus, a child-by-word variance component can only be estimated against a residual drawn from the same single observation. Studies therefore test interactions between named predictors, as Steacy et al. (2022) did for word reading skill by morphological structure, rather than asking how large the whole interaction is and whether it has structure.

## The Role of Artificial Intelligence in This Study

To overcome these limitations, the present study uses artificial intelligence in three ways. First, artificial intelligence provides a computational model of the learner in the form of BRIDGE (Crock, 2026), a multi-modal transformer-based neural network behind current language technologies (Vaswani et al., 2017) trained in the present study to read printed English words aloud. It learns spelling-sound regularities from exposure, with no rules programmed, and so continues the tradition of connectionist learning models of reading (Plaut et al., 1996; Seidenberg & McClelland, 1989). BRIDGE’s correspondence to children’s word reading is evaluated in Supplement 1.

Second, artificial intelligence provides the replication that children cannot. The same learner can be trained again from the beginning, on the same words and under the same conditions, so that its training runs differ only by chance. Rather than treating this chance variation as a methodological nuisance, we measure it: the differences among a learner’s training runs give an empirical estimate of random variability in word acquisition, against which the magnitude of the learner-by-word interaction can be evaluated.

Third, artificial intelligence provides control over how learners differ. Children differ from one another in many ways at once, and most of those differences are unmeasured. Artificial learners can be built to differ in a few known ways, in their experience and in their makeup, with everything else held equal, so that a pattern in the learner-by-word interaction can be traced to the difference that produced it. The findings of the present study are derived from artificial rather than human learners. Their value for reading research lies in the theoretically motivated, empirically testable predictions they generate concerning individual differences in children’s word-reading development.

## The Present Study

In the present study, we trained eight BRIDGE learners 48 times each. The learners differed in three ways: the depth of the print encoder, the depth of the sound decoder, and the amount of word exposure. For each training run, we recorded the acquisition point of each of 6,309 words: the amount of training experience the learner needed to acquire the word, counting later lapses as well as the training before its first correct reading. This design allowed us to address three research questions. First, how much of the learner-by-word interaction variance in word acquisition is systematic, and how much is random variability across training runs (research question 1)? We hypothesized that a substantial proportion would be systematic. Second, can the systematic interaction be characterized by a small number of underlying dimensions that replicate across independent sets of training runs (research question 2)? We hypothesized that it could. Third, is spelling–sound consistency correlated with the first dimension, the one that accounts for the most interaction variance (research question 3)? We chose consistency in advance because, in the accounts of Perfetti (2007) and Share (1995), the difficulty of a word depends on the learner’s experience with similar words, and the effect of consistency depends in particular on the balance between similarly spelled words that share the word’s pronunciation and those that do not (Jared et al., 1990). Which of those words a learner has met depends on how widely the learner has read, so the effect of consistency should differ from one learner to another. We therefore hypothesized that consistency would be correlated with the first dimension independent of overall word difficulty.

# Method

## Artificial Learners

The learners were BRIDGE models trained on a single pathway, from print to sound. The architecture supporting this pathway consists of three components that progressively transform orthographic input into phonological output. An orthographic encoder processes the individual letters of a word, a mixing layer condenses the letters into a small embedding, and a phonological decoder produces the pronunciation as a sequence of articulatory feature vectors, one per phoneme. The architecture is shown in Supplement S1. To investigate how individual differences in both the computational mechanisms supporting word reading and the breadth of word experience influence word acquisition, we systematically varied three characteristics of the artificial learners, resulting in eight learner configurations (Table 1): orthographic encoder depth (two or four layers), phonological decoder depth (two or four layers), and word exposure (the core words alone or the core words supplemented with 4,174 background words). Encoder depth refers to the number of successive computational layers involved in transforming the orthographic input into an internal representation of the printed word, whereas decoder depth refers to the number of successive computational layers involved in transforming this internal representation into a phonological output. Variation in encoder and decoder depth was intended to introduce individual differences among artificial learners in the computational mechanisms supporting orthographic and phonological processing. Breadth of word exposure, in contrast, was intended to introduce individual differences in the breadth of learners’ experience with printed words and, consequently, in the distributional properties of the spelling–sound correspondences encountered during training. Together, these manipulations allowed us to investigate how differences in both the computational architecture of the learner and the statistical properties of the learning environment influence the acquisition of individual words.

## Words and Training

Every learner was observed on the same words, so that learners and words were fully crossed (Figure 1). The words came from the 9,961 words of the d-ELP (Compton et al., 2026). We retained a word if the model's pronunciation dictionary gave it a single pronunciation, if it had a frequency in SUBTLEX-US (Brysbaert & New, 2009), and if it had at least one orthographic neighbor, without which consistency is undefined. Of the 6,809 words retained (Supplement S1), we drew 500 at random and withheld them from training, to check each learner's reading of untaught words. The other 6,309 are the core words, on which every learner was trained and every analysis rests.

Four of the eight learners were also trained on 4,174 background words, whose acquisition was not analyzed. These came from books read by children aged 7 to 9 in the United Kingdom (CYP-LEX; Korochkina et al., 2024). To ensure that each was a new word, we used the English Lexicon Project (Balota et al., 2007), which divides each word into roots and affixes, and treated words that share their roots as one morphological family: act, action, and actor form one family, whereas mint and hint, which only look alike, do not. No background word belonged to the family of a d-ELP word or of another background word, so it could give a core word a new neighbor in spelling but never a morphological relative.

Children encounter some words far more often than others, and so did the learners. Training consisted of repeated passes through a reshuffled list of the learner's words, in which each word appeared round(log₂(f + 2)) times, where f is its frequency per million in SUBTLEX-US (cf. Seidenberg & McClelland, 1989). One pass therefore held 22,009 presentations for the core words alone and 28,268 with the background words. Every learner received the same total of 2²⁴ (about 16.8 million) presentations (Table 1; Supplement S1). The two groups thus differed in how their experience was divided, not in its amount: learners given background words met each core word about 22% less often. This common reduction affects a learner's overall rate of acquisition, which the analysis removes as the learner main effect. Training runs of the same learner differed only by chance: in their starting weights, the order of the words, and the random dropout of network units (Supplement S3).

Four characteristics of the core words enter the analyses: spelling–sound consistency, which our prediction concerns, and neighborhood density, frequency, and length, which were exploratory. Neighbors can be defined in several ways; here, a word's orthographic neighbors are the words one letter away by substitution, insertion, or deletion (mint has hint, mist, and mints). Density is their number. Of the several measures of consistency, we used orthography–phonology consistency (OPC; Schmalz et al., 2026), the average distance in pronunciation between a word and its orthographic neighbors, which can be computed for words of any length. Pint looks like mint and hint but does not share their vowel, so it lies farther from its neighbors (OPC = 1.75) than mint does (1.38); a higher OPC means less consistency. Both measures were computed over the model's dictionary of 115,552 words and so describe English at large, not a particular learner's training words. No word was selected or matched on these characteristics. Length and density were strongly related (Spearman ρ = −.81) and cannot be separated here, whereas OPC was only weakly related to the other three (ρ = .20 with density, .07 with frequency, and −.18 with length).

## Outcome Measures

To find when a learner came to know a word, we tested each learner on every word at set points in its training. The first testing occasion came after 512 presentations and the last after 16,777,216, at the end of training. We expected reading to change quickly at first and slowly later. Testing occasions a fixed number of presentations apart would therefore have been too sparse early in training or needlessly dense late in it. We spaced them by a fixed proportion instead. Each testing occasion came after about half a percent more training than the one before, which placed 128 occasions in every doubling of training. Between 8,192 and 16,384 presentations the occasions were about 64 presentations apart. Between 8.4 million and 16.8 million presentations there were again 128 occasions, now about 64,000 presentations apart. Spacing of this kind is even on a logarithmic scale of training. The four doublings before 8,192 presentations held fewer than 128 occasions each, because a learner's knowledge was updated only once in every 32 presentations and it could not usefully be tested more often than that (Supplement S2). On each occasion a word was scored correct only if every phoneme of its pronunciation was correct. In scoring each phoneme the learner was given the word's correct preceding phonemes, a procedure known as teacher forcing.

The obvious measure of when a word was acquired is the first occasion on which it was read correctly. It would not do here, because words were rarely acquired in one step: in 99.99% of the records of one word in one training run, the word was read correctly and then incorrectly on at least one later occasion (Figure 2A, upper bar). A first correct reading therefore says when a word was first read, not when it was known. The acquisition point uses the whole record instead: it is the amount of training during which the word was read incorrectly, counted from the first testing occasion. With the stretches of incorrect reading placed end to end, it is where they end (Figure 2A, lower bar). For a word read incorrectly up to some occasion and correctly ever after, it coincides with the first correct reading, and each later lapse moves it later by the length of the lapse. The acquisition point is expressed in doublings of the number of presentations, so a difference of one unit is a twofold difference in training. Higher values indicate later acquisition.

The second measure, the relative acquisition point, records when a training run acquired a word relative to the other words. Within each training run we ranked the acquisition points of the 6,309 core words and divided each word's rank by the number of core words, so that the measure runs from just above 0 for the word a run acquired first to 1 for the word it acquired last (Figures 2B and 2C). Higher values again indicate later acquisition. Why the analysis needs both measures is taken up in the Analytic Approach.

By the end of training the learners could read words they had never been trained on: across training runs, accuracy on the 500 withheld words over the final doubling of training ranged from .76 to .83. Because 286 of the withheld words have a morphological relative among the core words, this is a check on reading untaught words, not on reading morphologically new ones. Every core word, for its part, was read correctly at least once in every training run, so every word had an acquisition point in every run, and no run and no word was dropped (Supplement S2). The data are thus a complete table of 8 learners by 6,309 core words with 48 training runs in every cell: 384 training runs and 2,422,656 acquisition points in all (Figure 1). We chose 48 training runs to give the learner-by-word interaction a reliability of at least .90 on both measures.

## Analytic Approach

The explanatory models reviewed above begin with predictors. The researcher chooses a characteristic of words and a characteristic of children, and the model tests whether the two together account for which children find which words hard. With one response from each child to each word there is no other way in, because what is particular to a child and a word cannot be told apart from chance. Such a model can therefore find only the interactions its authors thought to specify. Replication removes that limit, and the present analysis runs in the opposite order. No word characteristic and no property of a learner enters until the last step. The learner-by-word interaction is first estimated whole, and only after it has been tested against chance and examined for structure do we ask what explains it. Three questions therefore come before any explanation, and each is answered with a method familiar from work with children and items. How much of a word's acquisition point is particular to one learner? We answer with the decomposition of a two-way analysis of variance. Is that part more than chance? We answer with a split-half comparison, of the kind used to estimate reliability. Does it have structure? We answer with a principal components analysis. Each acquisition point was treated as the sum of five terms,

$A_{\theta ws} = \mu + \alpha_{\theta} + \beta_{w} + H_{\theta w} + \varepsilon_{\theta ws}$(1)

where *A*~θ*ws*~ is the acquisition point of word *w* for configuration θ under training run *s*, μ is the grand mean, α~θ~ is the learner main effect, the learner’s overall rate of acquisition; β*~w~* is the word main effect, overall difficulty, *H*~θ*w*~ is the learner-by-word interaction, the part of a word’s difficulty that is particular to one learner, and ε~θ*ws*~ is the random variability of a single run. Equation 1 has the form of a two-way analysis of variance with replication, not of a regression: its terms are effects of learners and of words, and none is a predictor such as frequency or encoder depth. We estimated the interaction as interaction effects are always computed. Each learner-by-word cell was averaged over its 48 training runs, and from each cell mean we subtracted the learner's mean and the word's mean and added back the grand mean (Appendix A). The result is a table of 8 × 6,309 interaction effects, one for each learner and word. A positive entry marks a word that the learner acquired later than its own overall rate and the word's overall difficulty predict.

### The Split-Half Comparison

Averaging over 48 training runs reduces random variability but does not remove it, so some part of every interaction effect is chance. With children the analysis would have to stop here. With artificial learners it can go on, because each learner was trained many times. We divided each learner's 48 training runs at random into two halves of 24 and took half the difference between the two halves' cell means. Everything systematic is the same in both halves and cancels. What remains is chance alone, in the same amount as in the full table (Figure 1; Appendix A). Removing learner and word means from this difference, exactly as from the data, gives a table of interaction effects as chance alone would produce them. We repeated the random division 1,000 times. The 1,000 chance tables are the null distribution used throughout: any quantity computed from the observed interaction is compared with the same quantity computed from each chance table.

The reliability of the interaction follows directly. It is the share of the observed sum of squares of the interaction effects that is not chance,

$\widehat{\rho} = 1 - \frac{mean\ {\| N\|}_{F}^{2}}{{\|\widehat{H}\|}_{F}^{2}}\$(2)

which carries the logic of split-half reliability from a test score to a whole table. In Equation 2, Ĥ is the table of estimated interaction effects, *N* is one chance table, and ‖·‖*~F~*^2^ is the sum of the squared entries of a table, which for Ĥ is the interaction sum of squares of a two-way analysis of variance. As a conventional check we also report the F test of the interaction from the two-way analysis of variance, with each training run's own mean removed from the residual. The interaction was significant on both measures, F(44156, 2371808) = 36.99, p \< .001, for the acquisition point and F(44156, 2371808) = 20.49, p \< .001, for the relative acquisition point. We rely on the split-half comparison because F assumes independent residuals, and the residuals of different words within one training run need not be independent.

### Two Measures of Acquisition

Chance is one thing that can pass for a learner-by-word interaction. The course of a learner's progress is another. Removing each learner's mean removes a difference among learners only when that difference is the same for every word. A learner that needs proportionally more training for every word (for example, because it met each core word less often) differs by a constant on the logarithmic scale of the acquisition point, and its mean absorbs the constant. A learner that is slow at first and later catches up is another matter. It is late on the words acquired early and not on the words acquired late, much as a child who begins instruction late and then progresses quickly is behind on first-grade words and level on fourth-grade words. That pattern survives the removal of means (Figure 2B). It appears as a learner-by-word interaction related to overall word difficulty, although it reflects the course of the learner's progress and nothing particular to any word. The relative acquisition point guards against this reading. It records only the order in which a training run acquired its words, and that order is the same however quickly or unevenly the learner progressed (Figure 2C). Because it is a rank, every training run has the same mean on it, and the learner main effects are zero by construction. We ran every analysis on both measures and trusted a result that held on both. Where an interaction related to overall word difficulty appeared on the acquisition point alone, we attributed it to the course of the learner's progress.

### The Dimensions of the Interaction

A table of 50,472 interaction effects cannot be read cell by cell, and the second research question asks whether it needs to be: whether a few dimensions carry most of it. This is the question a factor analyst asks of a correlation matrix, and we answered it in the same way, with a principal components analysis of the table of interaction effects (computed by singular value decomposition; Gollob, 1968). Each dimension has two sides (Figure 3). It gives every learner a weight, and the weights show which learners the dimension sets against which. It gives every word a score, and the scores show on which words those learners differ: a word with a high score was acquired relatively later by the learners with positive weights and relatively earlier by the learners with negative weights. A learner's weight multiplied by a word's score is that dimension's share of their interaction effect. The dimensions are ordered by size, that is, by the variance they account for, so the first dimension accounts for the most.

How many dimensions to keep is the familiar question of how many factors to retain. A dimension was kept when it met two conditions (Appendix A). It had to be larger than the dimension of the same rank was in 95% of the chance tables, which is the logic of parallel analysis (Horn, 1965) with the split halves in place of random data. And its word scores had to agree when they were estimated separately from two random halves of the training runs, as measured by the congruence coefficient between the two sets of scores (Tucker, 1951). Before applying this rule to the trained learners, we confirmed on simulated data with a known interaction that the first condition reports a dimension where none exists at close to the nominal 5% rate, and that the two conditions together keep the dimensions that were built in and no others (Supplement S5).

### Interpreting a Dimension

A dimension is interpreted from both of its sides. On the learner side, we compared each dimension's eight weights with the three contrasts of the design. These were whether a learner was trained with background words, whether its encoder had two layers or four, and whether its decoder had two layers or four. On the word side, we correlated each dimension's word scores with the four word characteristics. The confirmatory test, specified in advance, was the correlation between OPC and the word scores of the first dimension. Such a correlation can mislead in two ways, and each was given its own test. The dimension may itself be chance, so the correlation was compared with the same correlation in the 1,000 chance tables. And a characteristic may line up with a real dimension by accident, the more easily because morphological relatives share their characteristics and are not independent observations. So it was also compared with 2,000 permutations in which whole morphological families were reassigned at random. Because OPC is itself related to overall word difficulty, we computed the correlation a second time with overall word difficulty partialled out of both (Appendix A). Neighborhood density, frequency, and length were exploratory and were held to a stricter standard in the permutation test: each had to exceed the largest correlation that any of the four characteristics reached in each permutation. Finally, because these four characteristics are only a few of those in common use, further exploratory analyses examined how much of each dimension a broad set of word characteristics accounts for when taken together (Supplement S6).

# Results

## Reliability of the Interaction (RQ1)

Table 2 shows how the variance among the 8 × 6,309 learner-by-word means divided. Each mean is taken over the 48 training runs of one learner, so the shares leave out the chance variation of single runs. For the acquisition point, overall word difficulty accounted for 97.8% of the variance, the learners' overall rate of acquisition for 0.5%, and the learner-by-word interaction for 1.7%. The interaction was small beside word difficulty, but it made up about 79% of the variance that word difficulty left. For the relative acquisition point, on which the learner main effect is zero by construction, word difficulty accounted for 99.0% and the interaction for 1.0%. A share of this size could be chance variation and nothing more. The split-half comparison showed otherwise: the reliability of the interaction was .973 for the acquisition point and .951 for the relative acquisition point, so nearly all of the observed interaction variance on either measure was systematic. The conventional F test of the interaction agreed (F = 36.99 and 20.49; Table 2).

How large is an interaction effect in practical terms? The acquisition point is on a base-2 logarithmic scale, so its unit is one doubling of the amount of training. The typical interaction effect, taken as the root mean square over the 8 × 6,309 learner-by-word means, was 0.25 doublings: a learner acquired a word after about 19% more presentations, or about 16% fewer, than the word's overall difficulty and the learner's overall rate of acquisition would predict. The random variability of a single training run was larger than this, with a standard deviation of 0.31 doublings for one run on one word. With one training run per learner, the reliability of the interaction would therefore have been .43 for the acquisition point and .29 for the relative acquisition point (Table 2).

## Dimensions of the Interaction (RQ2)

The interaction was reliable; the second question was whether a small number of dimensions could describe it. Recall from the Method that a dimension comes from a principal components analysis of the 8 × 6,309 table of interaction effects and has two sides: a weight for each learner, which shows which learners the dimension sets against which, and a score for each word, which shows the words on which those learners differ. On both measures, three dimensions met both conditions for retention (Table 3). Each was at least four times as large as the 95th percentile of what chance alone produced in the split-half comparisons, and the word scores of each agreed closely between random halves of the training runs (Tucker's congruence coefficients of .92 to .98 for the acquisition point and .90 to .97 for the relative acquisition point). Together the three accounted for 97.6% of the systematic interaction variance for the acquisition point and 96.6% for the relative acquisition point. The four remaining dimensions were also larger than chance alone produced, by smaller margins (1.2 to 1.9 times the 95th percentile). Each accounted for less than 2% of the systematic interaction variance, however, and agreed only partly between halves (.56 or less). They did not meet the second condition, and we do not interpret them.

We read the learner side of the three dimensions first, because the learners differed in only three ways and all three were known. If a dimension reflects one design factor, its learner weights should set the four learners at one level of that factor against the four at the other (Figure 4). For the relative acquisition point they did so almost exactly (Table 3): the learner weights of the first dimension correlated 1.00 with the contrast for breadth of word exposure, those of the second .96 with the contrast for encoder depth, and those of the third .96 with the contrast for decoder depth. For the acquisition point the third dimension again followed decoder depth (.95), whereas the first and second each blended breadth of exposure with encoder depth (correlations of .81 with exposure for the first and .78 with encoder depth for the second). Such a blend is to be expected: a principal components analysis orders its dimensions by the variance they account for, and two that account for similar amounts are free to rotate into one another, as two factors with similar eigenvalues are.

What no rotation can change is how well the three dimensions, taken together, match the three design factors. We measured this by the sum of the squared canonical correlations between the three sets of learner weights and the three design contrasts (Appendix A), which is 3 when the two sets carry the same information. It was 2.99 for the relative acquisition point and 2.94 for the acquisition point. When the eight learners were reassigned at random to the eight cells of the design, its mean was 1.29. Of the 40,320 possible reassignments, only 48 gave a value as high as the true assignment, and these are the 48 that merely exchange the factors, or the two levels of a factor, and so leave the crossed design as it was (p = .001). This joint comparison was not specified in advance.

One property of the word scores bears on the dimensions themselves. For the acquisition point, the word scores of the first and second dimensions were related to overall word difficulty (\|r\| = .64 and .44). For the relative acquisition point no dimension's word scores were (\|r\| ≤ .03). A relation to word difficulty that appears on the acquisition point alone is what the course of a learner's progress through training produces (see Two Measures of Acquisition), and we attribute it to that and not to anything particular to the words. The third dimension was unrelated to word difficulty on both measures, and its word scores agreed across the two measures (congruence coefficient of .88). On both measures, then, three dimensions accounted for nearly all of the systematic interaction, one for each way in which the learners differed.

## Spelling–Sound Consistency (RQ3)

As predicted, spelling–sound consistency was correlated with the first dimension of the learner-by-word interaction. For the acquisition point, the correlation between OPC and the word scores of the first dimension was .25 (Table 3), indicating that OPC accounted for 6% of the variance in those scores. This correlation exceeded what was observed both in the chance tables (*p* = .001) and in the permutations of morphological families (*p* < .001). A smaller correlation remained when overall word difficulty was partialled out (.12), and a correlation of similar size was observed for the relative acquisition point (.10). Because values of this size also arose in simulated data in which the first dimension had no relation to consistency (Supplement S5), neither of these two correlations is interpreted as an estimate of the size of the association. Although the magnitude of the association was modest, these findings suggest that spelling–sound consistency contributes not only to overall differences in word-reading difficulty but also to systematic differences in word difficulty across learners.

The direction of this association was examined using the interaction effects themselves. For each word, we subtracted the mean interaction effect of the four learners trained without background words from that of the four learners trained with them. This contrast for breadth of exposure increased with OPC on both measures (*r* = .17 and .10; Figure 5A). Thus, the association between consistency and the learner-by-word interaction cannot be attributed solely to differences in the overall rate of word acquisition across learners. Of particular theoretical interest is the direction of this interaction. Increasing the breadth of word exposure altered the relative difficulty of acquiring individual words, with words characterized by inconsistent spelling–sound correspondences becoming relatively more difficult for learners exposed to a larger set of printed words. For the least consistent quarter of words, this difference amounted to 0.11 doublings, or about 8% more presentations. This finding suggests that the difficulty associated with inconsistent spelling–sound correspondences is not simply an inherent property of individual words but depends, in part, on the statistical structure of the learning environment to which the learner is exposed.

To explore why broader exposure might have this effect, we examined one possibility, namely that the background words are themselves orthographic neighbors of core words. In the larger training set, 1,784 core words had more neighbors than in the smaller set, and for 261 of these words the added neighbors were their first. The words that gained their first neighbor were acquired relatively earlier by the learners trained with background words (by 0.08 doublings). Among the 1,523 words that already had a neighbor and gained more, the contrast increased with the change in OPC computed over the neighbors actually trained on (0.17 doublings per unit of OPC; permutation test, *p* < .001; Figure 5B), a relation that held on both measures and when dictionary-wide OPC, frequency of presentation, and length were held constant. These exploratory findings provide insight into a potential mechanism underlying the interaction between word exposure and consistency. For some words, additional exposure may provide opportunities to learn and strengthen shared spelling–sound correspondences, whereas for others it may introduce competing correspondences that increase the relative difficulty of word acquisition.

Consistency was not, however, the strongest correlate of the dimensions. When the three dimensions were considered together, length and neighborhood density were more strongly related to them than was OPC for the acquisition point, as was frequency for the relative acquisition point (Figure 5C; Supplement S4). Although consistency was selected a priori as a theoretically motivated predictor, these findings suggest that the linguistic basis of such interactions extends beyond spelling–sound consistency. This led us to a broader question, namely how much of the interaction the word characteristics in common use in reading research can explain when taken together. To explore this question, we assembled 172 such characteristics, covering length, frequency, orthographic and phonological similarity, spelling–sound consistency of whole words and of their parts, morphology, and meaning (Supplement S6). Whereas together these characteristics accounted for about four fifths of the variance in overall word difficulty, they accounted for only between a sixth and a third of the variance in the word scores of each dimension of the relative acquisition point, or about a quarter of the systematic interaction in all. Moreover, no single characteristic correlated above .25 with any dimension.

Importantly, the part left unexplained did not appear to be arbitrary. Morphological relatives had similar word scores on every dimension (intraclass correlations near .5), and a word's score could be predicted from the scores of the ten words most similar to it in spelling and sound (*r* between .4 and .5). Because the learners had no access to meaning, this resemblance can only reflect shared letters and sounds. Taken together, these exploratory findings suggest that the characteristics that explain which words are difficult explain considerably less of which words are difficult for which learner.

# Discussion

Training each artificial learner 48 times made its learner-by-word interaction a measured quantity. Specifically, independent replications of the learning process allowed us to separate systematic learner-by-word interaction variance from random variability in word acquisition, yielding a highly reliable estimate of the interaction that is not obtainable in traditional behavioral studies in which each child is observed only once on each word. The interaction was small beside word difficulty and almost entirely real. Three replicable dimensions, corresponding closely to the experimentally manipulated differences in word exposure, orthographic encoder depth, and phonological decoder depth, accounted for nearly all of the systematic learner-by-word interaction variance. As predicted, spelling–sound consistency was associated with the leading dimension, although the magnitude of this association was modest. Word difficulty in these artificial learners cannot, therefore, be fully characterized by a single estimate of difficulty for each word. A systematic and highly reliable component of word difficulty depends on which learner is reading the word. Although this component accounted for less than 2% of the variance in acquisition, its relative contribution should be interpreted in light of the experimental design. Learner differences were restricted to three experimentally manipulated characteristics of a common computational model, whereas the words represented a broad developmental continuum of word-reading difficulty. The relative magnitude of these variance components is therefore not directly comparable to that observed in behavioral studies of children. Nevertheless, the typical magnitude of the learner-by-word interaction corresponded to a difference of approximately 20% in the amount of training experience required to acquire an individual word. This systematic source of variability could not have been reliably isolated from random variability using a single training run per learner. The ability to isolate and characterize this source of variability provides an opportunity to investigate the mechanisms underlying individual differences in word acquisition that are difficult to examine using traditional behavioral designs.

## Learner Differences and Word Difficulty

Each of the three dimensions matched one way the learners differed: how much print they had been exposed to, their capacity on the print side (orthographic processing), and their capacity on the sound side (phonological processing). Eight crossed learners allow seven independent contrasts, three for the single design factors and four for their combinations. The interaction used almost only the first three. Thus, experience and capacity each shifted which words were relatively hard, and their shifts added; little depended on how they combined. In other words, within the range of conditions examined in the present study, differences in word exposure, orthographic processing capacity, and phonological processing capacity each made largely independent contributions to the emergence of distinct profiles of word-reading difficulty, with relatively little evidence that the influence of any one factor depended on the levels of the other two.

Of particular theoretical interest was the finding that differences in word exposure, rather than differences in the computational architecture of the artificial learners, accounted for the largest dimension of systematic learner-by-word interaction variance. This finding is consistent with developmental accounts of word reading that emphasize the role of accumulated reading experience in shaping the quality of word-specific lexical representations and the functional organization of the developing reading system (Perfetti, 2007; Share, 1995). Within a quasi-regular orthography such as English, the acquisition of an individual word depends not only on prior experience with that word but also on the knowledge of spelling–sound correspondences acquired through experience with other words. Thus, individual differences in the breadth and linguistic composition of children's print experience may give rise to systematic differences in the relative difficulty of acquiring individual words. The finding that variation in the depth of the orthographic encoder and phonological decoder gave rise to distinct profiles of word difficulty further suggests that individual differences in the computational mechanisms supporting word-reading acquisition may differentially influence the acquisition of words with particular linguistic characteristics.

These findings also have potentially important implications for our understanding of word-reading development in children with dyslexia. To the extent that children with dyslexia experience difficulties in acquiring and exploiting sublexical orthography-to-phonology correspondences (see Harm & Seidenberg, 1999; Steacy et al., 2021a), the consequences of accumulated word exposure for the acquisition of individual words may differ systematically from those of typically developing readers. That is, even when provided with comparable print experiences, children with and without dyslexia may differ in the extent to which they extract and generalize the statistical regularities embedded in those experiences, giving rise to qualitatively different developmental profiles of word-reading difficulty. An important direction for future behavioral research will be to investigate how individual differences in the ability to acquire and utilize sublexical spelling–sound correspondences moderate the effects of word exposure on the acquisition of individual words.

## Spelling–Sound Consistency: Confirmed but Modest

As predicted, spelling–sound consistency was associated with the primary dimension of systematic learner-by-word interaction variance, and the subsequent exploratory analyses provide insight into a potential mechanism underlying this relationship. Expanding the corpus of words encountered during training altered the distributional properties of the spelling–sound correspondences available to the learner, with differential consequences for the acquisition of individual words. Whereas the introduction of a word's first orthographic neighbor appeared to facilitate its acquisition, the introduction of neighbors containing competing spelling–sound correspondences appeared to increase its relative difficulty. These findings are consistent with the notion that the acquisition of individual words within a quasi-regular orthography reflects the balance of facilitative and competing influences arising from experience with orthographically similar words (i.e., friends and enemies; Jared et al., 1990; Steacy et al., 2021b).

From a developmental perspective, these findings raise an interesting question concerning the manner in which we conceptualize and operationalize spelling–sound consistency in studies of word-reading development. Traditionally, consistency has been treated as a static word-level characteristic derived from the distribution of spelling–sound correspondences within a reference lexicon. However, the extent to which these distributional properties influence the acquisition of a particular word necessarily depends on the extent to which they are represented in the learner's accumulated print experience. Thus, the functional consistency of a word may change over the course of reading development as children encounter an increasingly diverse set of printed words and may differ across children as a function of individual differences in the breadth and linguistic composition of their print experience.

Several qualifications concerning these findings warrant consideration, and each suggests a direction for future research. First, although spelling–sound consistency was selected a priori as a theoretically motivated predictor of learner-by-word interactions, the magnitude of its association with the interaction was modest, and the exploratory analyses suggest that this modesty is not peculiar to consistency. Word characteristics that together accounted for most of the variance in overall word difficulty accounted for only about a quarter of the systematic learner-by-word interaction, yet the remaining variance was not arbitrary, in that morphological relatives and words similar in spelling and sound tended to have similar word scores. The interaction thus appears to be organized by letters and sounds in ways that current word-level measures do not fully capture. Second, the manner in which consistency was operationalized in the present study may not fully capture the units of orthographic and phonological information that influence word-reading acquisition. OPC is one of several available definitions, and in exploratory comparisons the consistency of units smaller than the word, such as vowels and rimes (Treiman et al., 1995), was more closely related to the dimensions than was the consistency of the whole word. Such sublexical measures, along with continuous measures of orthographic similarity (Yarkoni et al., 2008), warrant investigation. Moreover, because measures derived from a reference lexicon assign a word the same value for every learner, capturing a learner-by-word interaction may require measures computed within each learner's own print experience. Third, the outcome measure itself may limit what can be explained. Because each word was scored as read correctly or incorrectly as a whole, the present data cannot reveal which spelling–sound correspondences within a word a learner misreads, and recording such information may help to locate the interaction more precisely. Similarly, the acquisition point combines a word's first correct reading with its later misreadings, and exploratory analyses suggested that these two components carry different learner-by-word patterns. Finally, the additional words used to manipulate word exposure were not selected to systematically vary the distributional properties of spelling–sound correspondences. Consequently, the magnitude and nature of the observed consistency effects are likely to depend, in part, on the linguistic composition of the particular training corpus. Future computational experiments that systematically manipulate these properties while controlling other linguistic characteristics would provide a means of directly examining the causal role of experience-dependent consistency in word-reading acquisition.

## A Laboratory for Measurement

These findings rest on a property that artificial learners have and children lack: the same learner can learn the same word again. Replication lets the study ask how large and how structured learner-specific difficulty is, rather than whether one named interaction is significant. In this role artificial intelligence is a laboratory for measurement, not a stand-in for children. BRIDGE’s correspondence to human readers rests on \[link\]. In evaluating such models, one training run is one draw: with a single run per learner, more than half of the observed interaction would have been chance variation. The spread between runs should be measured before differences between models are interpreted.

## Implications for Research With Children

For research with children, the simulation supplies a set of word scores for each dimension. Crossed with a child characteristic that stands in for a design factor, such as a measure of word exposure for the first dimension, a set of word scores defines a single-degree-of-freedom interaction contrast. This contrast can be tested in the manner of Tukey (1949), with the remaining interaction as error, or as one product term in a crossed random-effects model. Databases such as the d-ELP are suited to the test. The neighborhood finding adds a second prediction: a word should be relatively harder for children whose lexicons hold more of its conflicting neighbors.

## Limitations

The learners come from one model family, and eight learners sample a small part of the space of possible learners. The three dimensions reflect the three design factors that were varied; other differences among learners would add others. Because the choices of scale, measure, and length of training shape what the interaction contains, every result is reported on two measures. Every claim concerns BRIDGE learners, and whether children show the same structure is the test proposed above. Moreover, the analyses of word characteristics beyond consistency were exploratory, and the patterns they suggest await confirmation in future work.

## Conclusion

Taken together, the results of the present study, based on a set of computational artificial learners, suggest that the influence of a particular linguistic characteristic on word-reading difficulty may depend on the accumulated linguistic experience and functional organization of the individual learner’s developing reading system. From this perspective, word-reading difficulty is not simply a static property of a word but emerges, in part, from the interaction between the linguistic characteristics of the word and the developing competencies and experiences of the learner. An important direction for future research will be to investigate how these linguistic characteristics interact with individual differences in learning experience and learning mechanisms to produce distinct developmental profiles of word-reading difficulty. The present study illustrates how artificial intelligence can contribute to this scientific enterprise by making theoretically important phenomena that are difficult to isolate using traditional behavioral research methods amenable to controlled computational experimentation. Such experimentation has the potential not only to complement existing behavioral research but also to inform the development and refinement of theories of individual differences in word-reading development and generate novel, empirically testable predictions concerning the acquisition of word-reading skills in children.

# Data Availability Statement

The code, training records, and derived data that support the findings of this study are openly available at \[repository DOI; anonymized link for review\]. With the exception of the exploratory analyses described in Supplement S6, every statistic reported here is a row of a table written by that code, with a record of the code version that wrote it. The d-ELP, SUBTLEX-US, and CYP-LEX data are available from their original sources (Brysbaert & New, 2009; Compton et al., 2026; Korochkina et al., 2024).

# Supplemental Material

**Supplement S1.** BRIDGE architecture and training settings.

**Supplement S2.** The acquisition point: its definition, the alternative definitions compared, and the checkpoint grid.

**Supplement S3.** Sources of run-to-run difference, deterministic training and the stack split.

**Supplement S4.** Full results on both measures: spectra, word and learner patterns, exploratory features and the neighborhood analysis.

**Supplement S5.** Recovery checks on test arrays with a known answer.

**Supplement S6.** Exploratory analyses of commonly used word characteristics and the dimensions of the learner-by-word interaction.

# References

Baayen, R. H., Davidson, D. J., & Bates, D. M. (2008). Mixed-effects modeling with crossed random effects for subjects and items. *Journal of Memory and Language, 59*(4), 390–412. https://doi.org/10.1016/j.jml.2007.12.005

Balota, D. A., Yap, M. J., Hutchison, K. A., Cortese, M. J., Kessler, B., Loftis, B., Neely, J. H., Nelson, D. L., Simpson, G. B., & Treiman, R. (2007). The English Lexicon Project. *Behavior Research Methods, 39*(3), 445–459. https://doi.org/10.3758/BF03193014

Brennan, R. L. (2001). *Generalizability theory*. Springer. https://doi.org/10.1007/978-1-4757-3456-0

Brysbaert, M., & New, B. (2009). Moving beyond Kučera and Francis: A critical evaluation of current word frequency norms and the introduction of a new and improved word frequency measure for American English. *Behavior Research Methods, 41*(4), 977–990. https://doi.org/10.3758/BRM.41.4.977

Compton, D. L., Rueckl, J. G., Steacy, L. M., Siegelman, N., Edwards, A. A., Petscher, Y., Patton-Terry, N., Cooper Borkenhagen, M. J., & Starke, C. (2026). The developmental English Lexicon Project (d-ELP): Continuous word reading difficulty estimates of the 9,961 most frequently printed English words for US children. *Behavior Research Methods, 58*(12), Article 342. https://doi.org/10.3758/s13428-026-03222-7

Crock, N. (2026). *BRIDGE* (Version 32b66a4) \[Computer software\]. GitHub. https://github.com/emelex-ai/BRIDGE

Cronbach, L. J., Gleser, G. C., Nanda, H., & Rajaratnam, N. (1972). *The dependability of behavioral measurements: Theory of generalizability for scores and profiles*. Wiley.

De Boeck, P., & Wilson, M. (Eds.). (2004). *Explanatory item response models: A generalized linear and nonlinear approach*. Springer. https://doi.org/10.1007/978-1-4757-3990-9

de Jong, P. F., & Molenaar, D. (2025). Shifting reading processes and the development of word reading fluency. *Scientific Studies of Reading, 29*(3), 328–349. https://doi.org/10.1080/10888438.2025.2481073

Gollob, H. F. (1968). A statistical model which combines features of factor analytic and analysis of variance techniques. *Psychometrika, 33*(1), 73–115. https://doi.org/10.1007/BF02289676

Harm, M. W., & Seidenberg, M. S. (1999). Phonology, reading acquisition, and dyslexia: Insights from connectionist models. *Psychological Review, 106*(3), 491–528. https://doi.org/10.1037/0033-295X.106.3.491

Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. *Psychometrika, 30*(2), 179–185. https://doi.org/10.1007/BF02289447

Jared, D., McRae, K., & Seidenberg, M. S. (1990). The basis of consistency effects in word naming. *Journal of Memory and Language, 29*(6), 687–715. https://doi.org/10.1016/0749-596X(90)90044-Z

Kearns, D. M., Steacy, L. M., Compton, D. L., Gilbert, J. K., Goodwin, A. P., Cho, E., Lindstrom, E. R., & Collins, A. A. (2016). Modeling polymorphemic word recognition: Exploring differences among children with early-emerging and late-emerging word reading difficulty. *Journal of Learning Disabilities, 49*(4), 368–394. https://doi.org/10.1177/0022219414554229

Kellenberger, M. G., Steacy, L. M., Cooper Borkenhagen, M. J., Dozier, J., & Compton, D. L. (2024). Modeling item-level variance of polysyllabic word reading in developing readers: Exploring semantically related child, word, and child-by-word predictors. *Journal of Experimental Child Psychology, 246*, Article 105998. https://doi.org/10.1016/j.jecp.2024.105998

Kim, J., Harriott, E. M., Spencer, M., Gaab, N., Gabrieli, J. D. E., & Norton, E. S. (2026). Beyond total time measures of rapid automatized naming (RAN): Do pause time variability and alternate task lengths improve prediction of future reading? *Scientific Studies of Reading*. Advance online publication. https://doi.org/10.1080/10888438.2026.2754725

Korochkina, M., Marelli, M., Brysbaert, M., & Rastle, K. (2024). The Children and Young People’s Books Lexicon (CYP-LEX): A large-scale lexical database of books read by children and young people in the United Kingdom. *Quarterly Journal of Experimental Psychology, 77*(12), 2418–2438. https://doi.org/10.1177/17470218241229694

Perfetti, C. (2007). Reading ability: Lexical quality to comprehension. *Scientific Studies of Reading, 11*(4), 357–383. https://doi.org/10.1080/10888430701530730

Petscher, Y., Compton, D. L., Steacy, L., & Kinnon, H. (2020). Past perspectives and new opportunities for the explanatory item response model. *Annals of Dyslexia, 70*(2), 160–179. https://doi.org/10.1007/s11881-020-00204-y

Plaut, D. C., McClelland, J. L., Seidenberg, M. S., & Patterson, K. (1996). Understanding normal and impaired word reading: Computational principles in quasi-regular domains. *Psychological Review, 103*(1), 56–115. https://doi.org/10.1037/0033-295X.103.1.56

Rigobon, V. M., Gutiérrez, N., Edwards, A. A., Marencin, N. C., Cooper Borkenhagen, M. J., Steacy, L. M., & Compton, D. L. (2024). Modeling item-level spelling variance in adults: Providing further insights into lexical quality. *Scientific Studies of Reading, 28*(2), 120–141. https://doi.org/10.1080/10888438.2023.2234519

Rueckl, J. G., & Seidenberg, M. S. (2009). Computational modeling and the neural bases of reading and reading disorders. In K. Pugh & P. McCardle (Eds.), *How children learn to read: Current issues and new directions in the integration of cognition, neurobiology, and genetics of reading and dyslexia research and practice* (pp. 101–133). Psychology Press.

Schmalz, X., Rueckl, J. G., & Siegelman, N. (2026). How we should measure orthographic depth: Or should we? *Psychonomic Bulletin & Review, 33*(1). https://doi.org/10.3758/s13423-025-02831-1

Seidenberg, M. (2017). *Language at the speed of sight: How we read, why so many can’t, and what can be done about it*. Basic Books.

Seidenberg, M. S. (2005). Connectionist models of word reading. *Current Directions in Psychological Science, 14*(5), 238–242. https://doi.org/10.1111/j.0963-7214.2005.00372.x

Seidenberg, M. S., Cooper Borkenhagen, M., & Kearns, D. M. (2020). Lost in translation? Challenges in connecting reading science and educational practice. *Reading Research Quarterly, 55*(S1), S119–S130. https://doi.org/10.1002/rrq.341

Seidenberg, M. S., & McClelland, J. L. (1989). A distributed, developmental model of word recognition and naming. *Psychological Review, 96*(4), 523–568. https://doi.org/10.1037/0033-295X.96.4.523

Share, D. L. (1995). Phonological recoding and self-teaching: Sine qua non of reading acquisition. *Cognition, 55*(2), 151–218. https://doi.org/10.1016/0010-0277(94)00645-2

Steacy, L. M. (2020). Capitalizing on the promise of item-level analyses to inform new understandings of word reading development. *Annals of Dyslexia, 70*(2), 153–159. https://doi.org/10.1007/s11881-020-00203-z

Steacy, L. M., Edwards, A. A., Rueckl, J. G., Petscher, Y., & Compton, D. L. (2021a). Modeling and visualizing the codevelopment of word and nonword reading in children from first through fourth grade: Informing developmental trajectories of children with dyslexia. *Child Development, 92*(3), e252–e269. https://doi.org/10.1111/cdev.13468

Steacy, L. M., Petscher, Y., Elliott, J. D., Smith, K., Rigobon, V. M., Abes, D. R., Edwards, A. A., Himelhoch, A. C., Rueckl, J. G., & Compton, D. L. (2021b). The effect of facilitative versus inhibitory word training corpora on word reading accuracy growth in children with dyslexia. *Learning Disability Quarterly, 44*(3), 158–169. https://doi.org/10.1177/0731948720938684

Steacy, L. M., Rigobon, V. M., Edwards, A. A., Abes, D. R., Marencin, N. C., Smith, K., Elliott, J. D., Wade-Woolley, L., & Compton, D. L. (2022). Modeling complex word reading: Examining influences at the level of the word and child on mono- and polymorphemic word reading. *Scientific Studies of Reading, 26*(6), 527–544. https://doi.org/10.1080/10888438.2022.2077109

Treiman, R., Mullennix, J., Bijeljac-Babic, R., & Richmond-Welty, E. D. (1995). The special role of rimes in the description, use, and acquisition of English orthography. *Journal of Experimental Psychology: General, 124*(2), 107–136. https://doi.org/10.1037/0096-3445.124.2.107

Tucker, L. R. (1951). *A method for synthesis of factor analysis studies* (Personnel Research Section Report No. 984). Department of the Army.

Tukey, J. W. (1949). One degree of freedom for non-additivity. *Biometrics, 5*(3), 232–242. https://doi.org/10.2307/3001938

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In I. Guyon, U. von Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, & R. Garnett (Eds.), *Advances in neural information processing systems* (Vol. 30, pp. 5998–6008). Curran Associates. https://papers.nips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html

Venezky, R. L. (1999). *The American way of spelling: The structure and origins of American English orthography*. Guilford Press.

Yarkoni, T., Balota, D., & Yap, M. (2008). Moving beyond Coltheart’s *N*: A new measure of orthographic similarity. *Psychonomic Bulletin & Review, 15*(5), 971–979. https://doi.org/10.3758/PBR.15.5.971

Ziegler, J. C., & Goswami, U. (2005). Reading acquisition, developmental dyslexia, and skilled reading across languages: A psycholinguistic grain size theory. *Psychological Bulletin, 131*(1), 3–29. https://doi.org/10.1037/0033-2909.131.1.3

\[Companion paper.\]

# Appendix A

**Model Specification**

The interaction effects are computed from the means over training runs *Ā*~θ*w*~ of each learner-by-word cell by removing the learner and word means:

${\widehat{H}}_{\theta w} = {\underline{A}}_{\theta w} - {\underline{A}}_{\theta \cdot} - {\underline{A}}_{\cdot w} + {\underline{A}}_{\cdot \cdot}$(A1)

where a dot marks the mean over that index. Under independent chance variation, the sum of squares that chance alone contributes to Ĥ has the expected value (*L* − 1)(*W* − 1)σ^2^/*S*, where *L* is the number of learners, *W* the number of words, *S* the number of training runs, and σ^2^ the variance of an acquisition point across training runs. For one random split, *Ā*^(1)^ and *Ā*^(2)^ are the cell means of the two random halves of a learner's training runs, and

$D_{\theta w} = \frac{{\underline{A}}_{\theta w}^{(1)} - {\underline{A}}_{\theta w}^{(2)}}{2}$(A2)

Removing the learner and word means from *D* in the same way gives one chance table *N*, which has the same chance variation as Ĥ and contains no systematic interaction. Each learner's training runs were divided on their own, and the same 1,000 splits served every test. In the singular value decomposition Ĥ = Σ*~k~* σ*~k~u~k~v~k~^T^*, *u~k~* holds the learner weights of dimension *k*, *v~k~* its word scores, and σ*~k~* its size. Dimension *k* met the first condition for retention when

$\sigma_{k}\left( \widehat{H} \right) > q_{.95}\left\lbrack \sigma_{k}(N) \right\rbrack$(A3)

where *q*~.95~ is the 95th percentile over the 1,000 chance tables (Horn, 1965). The second condition used the congruence coefficient (Tucker, 1951), the absolute cosine between the word scores estimated from two random halves of the training runs. For a word characteristic centered over words, x̃, the confirmatory statistic is the absolute correlation between the characteristic and the word scores of the first dimension,

$|r| = \frac{\left| v_{1}^{T}\widetilde{x} \right|}{\|\widetilde{x}\|}$(A4)

which is a correlation because the word scores have a mean of zero and unit length. It was compared with the same statistic in the chance tables and in 2,000 permutations in which whole morphological families were reassigned at random, and it was computed again with overall word difficulty partialled out of both the word scores and the characteristic. The match between the learner weights of the three dimensions and the three design contrasts is the sum of their squared canonical correlations, which was compared with every reassignment of the eight learners to the cells of the design.

**Table 1**

*The Eight Learner Configurations*

| Learner | Encoder layers | Decoder layers | Background words | Words trained | Total presentations | Passes through the list | Training runs |
|--------|---------|--------|-----------|-------|---------|------------|----------|
| e2d2 | 2 | 2 | 0 | 6,309 | $2^{24}$ | 762 | 48 |
| e2d4 | 2 | 4 | 0 | 6,309 | $2^{24}$ | 762 | 48 |
| e4d2 | 4 | 2 | 0 | 6,309 | $2^{24}$ | 762 | 48 |
| e4d4 | 4 | 4 | 0 | 6,309 | $2^{24}$ | 762 | 48 |
| e2d2b | 2 | 2 | 4,174 | 10,483 | $2^{24}$ | 594 | 48 |
| e2d4b | 2 | 4 | 4,174 | 10,483 | $2^{24}$ | 594 | 48 |
| e4d2b | 4 | 2 | 4,174 | 10,483 | $2^{24}$ | 594 | 48 |
| e4d4b | 4 | 4 | 4,174 | 10,483 | $2^{24}$ | 594 | 48 |

*Note.* e = encoder layers; d = decoder layers; b = trained with the background words. Every learner was trained on the 6,309 core words; learners with background words were also trained on 4,174 words from CYP-LEX (Korochkina et al., 2024). Presentations per training run: 2²⁴ = 16,777,216 for every learner. Passes through the list: that number divided by the length of the training list, rounded. In the list each word appears from 1 to 15 times according to its frequency, which gives 22,009 presentations for the core words alone and 28,268 with the background words. All other settings of the network were the same for every learner (Supplement S1).

**Table 2**

*Division of the Variance in Acquisition and Reliability of the Learner-by-Word Interaction on the Two Measures*

| Quantity | Acquisition point | Relative acquisition point |
|-----------------------------------|------------------|--------------------|
| Share of the variance among learner-by-word means | | |
|     Learners' overall rate of acquisition (learner main effect) | .005 | .000 |
|     Overall word difficulty (word main effect) | .978 | .990 |
|     Learner-by-word interaction | .017 | .010 |
| Interaction sum of squares | 3,167 | 39.14 |
| Sum of squares from chance alone, mean (95th percentile) | 85.67 (94.25) | 1.91 (2.12) |
| Reliability of the interaction | .973 | .951 |
| *F* for the interaction (conventional test) | 36.99 | 20.49 |
| Runs trained together against runs trained apart, *p* | .28 | .26 |
| Standard deviation of one training run on one word | 0.305 | 0.046 |
| Root-mean-square interaction effect | 0.247 | 0.027 |
| Reliability of the interaction with one training run per learner | .43 | .29 |

*Note.* Acquisition point: in doublings of the number of presentations (a base-2 logarithmic scale). Relative acquisition point: each word's rank among the acquisition points of its training run, divided by the number of core words; the learner main effect is zero on this measure by construction. Shares are of the variance among the 8 × 6,309 learner-by-word means, each a mean over 48 training runs. Sums of squares are taken over the 8 × 6,309 interaction effects. The sum of squares from chance alone comes from the same 1,000 chance tables on both measures, and reliability is 1 minus the ratio of its mean to the interaction sum of squares (Equation 2). The *F* statistic has 44,156 and 2,371,808 degrees of freedom and assumes independent residuals. Runs trained together: each learner's 48 training runs were trained in four groups of 12, and *p* is for a split that kept the groups whole, compared with the 1,000 random splits; it tests whether runs trained together were more alike than runs trained apart (Supplement S3). The standard deviation of one training run on one word is taken with each run's own mean removed.

**Table 3**

*The Three Dimensions of the Learner-by-Word Interaction and the Confirmatory Test of Consistency*

<table style="width:100%;">
<colgroup>
<col style="width: 16%" />
<col style="width: 18%" />
<col style="width: 15%" />
<col style="width: 14%" />
<col style="width: 19%" />
<col style="width: 15%" />
</colgroup>
<thead>
<tr>
<th style="text-align: left;">Dimension</th>
<th style="text-align: center;">Size (95th percentile from chance alone)</th>
<th style="text-align: center;">Share of systematic interaction variance</th>
<th style="text-align: center;">Agreement between halves</th>
<th style="text-align: center;">Design factor (<em>r</em> with learner weights)</th>
<th style="text-align: center;"><em>r</em> of word scores with OPC</th>
</tr>
<tr>
<th colspan="2" style="text-align: left;"><em>Acquisition point</em></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
<tr>
<th style="text-align: left;">1</th>
<th style="text-align: center;">41.2 (5.0)</th>
<th style="text-align: center;">.548</th>
<th style="text-align: center;">.98</th>
<th style="text-align: center;">Breadth of exposure (.81)</th>
<th style="text-align: center;">.249</th>
</tr>
<tr>
<th style="text-align: left;">2</th>
<th style="text-align: center;">32.6 (4.1)</th>
<th style="text-align: center;">.340</th>
<th style="text-align: center;">.97</th>
<th style="text-align: center;">Encoder depth (.78)</th>
<th style="text-align: center;"></th>
</tr>
<tr>
<th style="text-align: left;">3</th>
<th style="text-align: center;">16.8 (3.8)</th>
<th style="text-align: center;">.088</th>
<th style="text-align: center;">.92</th>
<th style="text-align: center;">Decoder depth (.95)</th>
<th style="text-align: center;"></th>
</tr>
<tr>
<th colspan="2" style="text-align: left;"><em>Relative acquisition point</em></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
<tr>
<th style="text-align: left;">1</th>
<th style="text-align: center;">4.66 (0.75)</th>
<th style="text-align: center;">.575</th>
<th style="text-align: center;">.97</th>
<th style="text-align: center;">Breadth of exposure (1.00)</th>
<th style="text-align: center;">.101</th>
</tr>
<tr>
<th style="text-align: left;">2</th>
<th style="text-align: center;">3.17 (0.62)</th>
<th style="text-align: center;">.263</th>
<th style="text-align: center;">.95</th>
<th style="text-align: center;">Encoder depth (.96)</th>
<th style="text-align: center;"></th>
</tr>
<tr>
<th style="text-align: left;">3</th>
<th style="text-align: center;">2.24 (0.55)</th>
<th style="text-align: center;">.128</th>
<th style="text-align: center;">.90</th>
<th style="text-align: center;">Decoder depth (.96)</th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

*Note.* Size: the square root of the sum of squares that the dimension accounts for, in the units of the measure; in parentheses, the 95th percentile of the same quantity for the dimension of the same rank in the 1,000 chance tables. Share of systematic interaction variance: the dimension's sum of squares, less the amount that chance variation adds to it, divided by the part of the interaction sum of squares that is not chance variation. Agreement between halves: the congruence coefficient between the dimension's word scores estimated from two random halves of the training runs. Design factor: the factor whose contrast correlates most highly with the dimension's learner weights (breadth of word exposure, encoder depth, or decoder depth), with that correlation in absolute value. *r* of word scores with OPC: the confirmatory test, made on the first dimension only (Appendix A), in absolute value. For the acquisition point, *p* = .001 against the chance tables and *p* \< .001 against permutations of morphological families. For the relative acquisition point, a correlation of this size also arose in simulated data in which the first dimension had no relation to consistency (Supplement S5).

# Figure Captions

![](paper/media/image2.png){width="6.5in" height="2.83in"}

**Figure 1.** Design of the study and the split-half comparison. Top: the acquisition points of 8 learners by 6,309 words by 48 training runs are averaged over training runs, and the learner and word means are removed, which gives the interaction effects. Bottom: each learner's training runs are divided at random into two halves. Half the difference between the cell means of the two halves cancels everything systematic and keeps chance variation, and removing the learner and word means from it gives one chance table. The interaction effects are compared with 1,000 such tables.

![](paper/media/image3.png){width="6.5in" height="3.46in"}

**Figure 2.** The two measures of acquisition (schematic). (A) The acquisition point of one word in one training run: the start of training plus all the training during which the word was read incorrectly, so that later lapses move it later. (B) Acquisition points of six words for two learners. A learner that is slow at first and then catches up is delayed most on the words it acquired first, which resembles a learner-by-word interaction. (C) The same words as relative acquisition points, each word's rank among the words of its run. The learners now agree except on word 4, the one word that changed its place in the order.

![](paper/media/figure3_dimensions.png){width="6.5in" height="2.00in"}

**Figure 3.** The two sides of a dimension (schematic). A table of interaction effects for eight learners and twelve words (left) is the sum of its dimensions, of which two are shown (right). Each dimension gives every learner a weight (bars beside the table) and every word a score (bars above it), and a learner's weight multiplied by a word's score is that dimension's share of their interaction effect. In this example the first dimension sets the learners trained with background words against those trained without them, and the second sets the learners with four-layer encoders against those with two-layer encoders. E = encoder layers; D = decoder layers.

![](paper/media/figure4_learner_weights.png){width="6.5in" height="3.85in"}

**Figure 4.** Learner weights on the three dimensions for the acquisition point (top) and the relative acquisition point (bottom). Bars show the eight learners in the same order in every panel (E = encoder layers; D = decoder layers; solid bars, learners trained on the core words only; hatched bars, learners trained on the core and background words). Each panel names the design factor whose contrast correlates most highly with the dimension's learner weights and gives that correlation. The sign of a dimension is arbitrary.

![](paper/media/figure5_consistency.png){width="6.5in" height="2.38in"}

**Figure 5.** Spelling–sound consistency and the learner-by-word interaction. (A) The contrast for breadth of exposure on the acquisition point (the mean interaction effect of the learners trained with background words minus that of the learners trained without them) by OPC, in eight groups of core words of equal size. (B) The same contrast by the change in a word's OPC from the smaller training set to the larger, in five groups, for the 1,523 words that already had a neighbor and gained more. Error bars are ±1 *SE*. (C) Multiple correlation of each of four word characteristics with the word scores of the three dimensions taken together. A higher OPC means less consistency.
