**Which Words Are Hard for Whom? Using Artificial Learners to Investigate Individual Differences in Word Reading**

Nathan Crock^1^, Nuria Gutierrez^1,2^, Jay G. Rueckl^4^, Laura M. Steacy^1,2,4^, and Donald L. Compton^1,2,3^

^1^Florida State University, Tallahassee, USA

^2^Florida Center for Reading Research, Tallahassee, USA

^3^Australian Centre for the Advancement of Literacy, North Sydney, Australia

^4^University of Connecticut, Storrs, USA

**Corresponding author.** Nathan Crock, Florida State University, 32306. Email: ncrock@fsu.edu.

**Word count.** [\@nathan@emelex.ai work on a cut after the final pass of edits that you complete this week\
\_Assigned to nathan@emelex.ai\_]{.comment-start id="0" author="Nathan Crock" date="2026-12-15T01:34:15Z"}[5,000]{.mark}[]{.comment-end id="0"} (main text and figure captions, excluding abstract, references and tables).

**Disclosure statement.** The authors report there are no competing interests to declare.

**Use of generative AI.** Claude Code (Anthropic), running Opus 5.5, was used during analysis and to edit the manuscript. The authors reviewed and verified all output and take full responsibility for the content of this article.

**Which Words Are Hard for Whom? Using Artificial Learners to Investigate Individual Differences in Word Reading**

# Abstract

**Purpose:** Word difficulty depends partly on the reader, but with one observation per reader–word combination, learner-by-word interactions cannot be distinguished from chance. We trained artificial learners repeatedly to isolate these interactions.

**Method:** Eight versions of BRIDGE, a transformer model of word reading, differing in word exposure and depth of print and sound components, each learned 6,309 English words in 48 separate training runs. We recorded when each word was acquired and estimated chance variation from random halves of the runs.

**Results:** The learner-by-word interaction was small (1.7% of the variance) but highly reliable (.97). Three dimensions, one for each way the learners differed, accounted for about 97% of its systematic variance. As predicted, spelling–sound consistency was correlated with the primary dimension, although modestly (*r* = .25), and broader word exposure made inconsistent words relatively harder. More broadly, exploratory analyses suggested that word characteristics explaining most of overall word difficulty explain only about a quarter of this interaction, pointing to structure that current word-level measures do not yet capture.

**Conclusion:** Results suggest that the influence of a particular linguistic characteristic on word-reading difficulty may depend on the accumulated linguistic experience and functional organization of the individual learner’s developing reading system.

**Keywords:** artificial intelligence; computational modeling; word reading; item-level analysis; learner-by-word interaction; reliability

**Which Words Are Hard for Whom? Using Artificial Learners to Investigate Individual Differences in Word Reading**

The English orthography is characterized by probabilistic rather than strictly rule-governed mappings between orthography and phonology across multiple grain sizes (see Venezky, 1999; Ziegler & Goswami, 2005). The complex interplay of morphological regularities, syllabic constraints, and sublexical spelling–sound correspondences has led Seidenberg (2005, 2017) and colleagues (e.g., Plaut et al., 1996; Rueckl & Seidenberg, 2009; Seidenberg et al., 2020; Seidenberg & McClelland, 1989) to characterize English as quasi-regular. Learning to read within such a system requires children to develop sensitivity to the statistical structure of the orthography through accumulated experience with spoken and written language. Not surprisingly, the acquisition of accurate and efficient word-reading skills in English is characterized by substantial variability both across words and across children.

Some words are hard for every beginning reader (see Compton et al., 2026), whereas others are hard for some children and easy for others (e.g., Kearns et al., 2016; Kellenberger et al., 2024; Steacy et al., 2022). In the developmental accounts of Perfetti (2007) and Share (1995), the acquisition of word-specific knowledge reflects a learner’s history of experience with a particular word and with words that share its linguistic characteristics. Thus, the difficulty of a word should depend not only on its linguistic characteristics but also on the functional organization of the individual learner’s developing reading system. Consistent with this view, item-level studies that jointly model characteristics of readers and words have provided empirical evidence of systematic learner-by-word interactions in reading and spelling (e.g., de Jong & Molenaar, 2025; Rigobon et al., 2024). However, when each learner is observed only once on each word, systematic learner-by-word interactions cannot be distinguished from random variability associated with individual observations (Brennan, 2001; Cronbach et al., 1972). Disentangling these sources of variability requires independent replications of the same learner’s acquisition of the same word. Such replication is not possible with children because each learning experience alters the developing reading system, thereby changing the conditions under which subsequent learning occurs. Artificial learners, in contrast, can be repeatedly trained under identical initial conditions, providing a unique opportunity to isolate systematic learner-by-word interactions and investigate the mechanisms that give rise to them.

## Learner-by-Word Interactions in Item-Level Research

Item-level research has worked within this limit. Crossed random-effects and explanatory item response models treat readers and words as joint sources of variance (Baayen et al., 2008; De Boeck & Wilson, 2004). They estimate how much readers and words differ and which word characteristics predict difficulty (Petscher et al., 2020; Steacy, 2020). Large item-level databases such as the developmental English Lexicon Project (d-ELP; Compton et al., 2026) now estimate the difficulty of thousands of words, but each child reads each word once. Studies therefore test interactions between named predictors, as Steacy et al. (2022) did for word reading skill by morphological structure, rather than asking how large the whole interaction is and whether it has structure.

## The Role of Artificial Intelligence in This Study

To overcome these limitations, the present study uses artificial intelligence in three ways. First, artificial intelligence provides a computational model of the learner in the form of BRIDGE (Crock, 2026), a multi-modal neural network built on the transformer, the architecture behind current language technologies (Vaswani et al., 2017), and trained in the present study to read printed English words aloud. It learns spelling–sound regularities from exposure, with no rules programmed, and so continues the tradition of connectionist learning models of reading (Plaut et al., 1996; Seidenberg & McClelland, 1989).

Second, artificial intelligence provides the replication that children cannot. The same learner can be trained again from the beginning, so that its training runs differ only by chance. Rather than treating this chance variation as a methodological nuisance, we measure it, which gives an empirical estimate of random variability in word acquisition, against which the magnitude of the learner-by-word interaction can be evaluated.

Third, artificial intelligence provides control over how learners differ. Artificial learners can be built to differ in a few known ways, with everything else held equal, so that a pattern in the learner-by-word interaction can be traced to the difference that produced it. The findings of the present study are derived from artificial rather than human learners. Their value for reading research lies in the theoretically motivated, empirically testable predictions they generate concerning individual differences in children’s word-reading development.

## The Present Study

In the present study, we trained eight BRIDGE learners 48 times each. The learners differed in three ways: the depth of the print encoder, the depth of the sound decoder, and the amount of word exposure. For each training run, we recorded the acquisition point of each of 6,309 words, the amount of training experience the learner needed to acquire the word. This design allowed us to address three research questions. First, how much of the learner-by-word interaction variance in word acquisition is systematic, and how much is random variability across training runs (research question 1)? We hypothesized that a substantial proportion would be systematic. Second, can the systematic interaction be characterized by a small number of underlying dimensions that replicate across independent sets of training runs (research question 2)? We hypothesized that it could. Third, is spelling–sound consistency correlated with the first dimension, the one that accounts for the most interaction variance (research question 3)? We chose consistency in advance because its effect depends on the balance between similarly spelled words that share the word’s pronunciation and those that do not (Jared et al., 1990). Which of those words a learner has met depends on how widely the learner has read, so the effect of consistency should differ from one learner to another. We therefore hypothesized that consistency would be correlated with the first dimension independent of overall word difficulty.

# Method

## Artificial Learners

The learners were BRIDGE models trained on a single pathway, from print to sound. An orthographic encoder processes the individual letters of a word, a mixing layer condenses the letters into a small embedding, and a phonological decoder produces the pronunciation as a sequence of articulatory feature vectors, one per phoneme (Figure S1 of Supplement S1). To investigate how individual differences in both the computational mechanisms supporting word reading and the breadth of word experience influence word acquisition, we systematically varied three characteristics of the artificial learners, resulting in eight learner configurations (Table 1): orthographic encoder depth (two or four layers), phonological decoder depth (two or four layers), and word exposure (the core words alone or the core words supplemented with 4,174 background words).

## Words and Training

Every learner was observed on the same words, so that learners and words were fully crossed (Figure 1). The words were 6,809 words of the d-ELP (Compton et al., 2026; Supplement S1), of which 500 were drawn at random and withheld from training to check the reading of untaught words (accuracy of .76 to .83 by the end of training). The other 6,309 are the core words, on which every learner was trained and every analysis rests.

Four of the eight learners were also trained on 4,174 background words, which came from books read by children aged 7 to 9 in the United Kingdom (CYP-LEX; Korochkina et al., 2024). No background word shared a root with a d-ELP word (roots from the English Lexicon Project; Balota et al., 2007), so it could give a core word a new neighbor in spelling but never a morphological relative.

Training consisted of repeated passes through a reshuffled list of the learner’s words, in which each word appeared $\mathrm{round}(\log_{2}(f + 2))$ times, where $f$ is its frequency per million in SUBTLEX-US (Brysbaert & New, 2009; cf. Seidenberg & McClelland, 1989). Every learner received the same total of $2^{24}$ (about 16.8 million) presentations (Table 1; Supplement S1). Learners given background words therefore met each core word about 22% less often, a common reduction that the analysis removes with the learner main effect. Training runs of the same learner differed only by chance: in their starting weights, the order of the words, and the random dropout of network units (Supplement S2).

Four characteristics of the core words enter the analyses: spelling–sound consistency, which our prediction concerns, and neighborhood density, frequency, and length, which were exploratory. Neighbors can be defined in several ways; here, a word’s orthographic neighbors are the words one letter away by substitution, insertion, or deletion (*mint* has *hint*, *mist*, and *mints*), and density is their number. Of the several measures of consistency, we used orthography–phonology consistency (OPC; Schmalz et al., 2026), the average distance in pronunciation between a word and its orthographic neighbors, which can be computed for words of any length. A higher OPC means less consistency: *pint*, which does not share the vowel of *mint* and *hint*, has an OPC of 1.75, whereas *mint* has one of 1.38. Both measures were computed over the model’s dictionary of 115,552 words and not over a learner’s training words.

## Outcome Measures

To find when a learner came to know a word, we tested each learner on every word at set points in its training, 128 to every doubling after the earliest ones (Supplement S3). On each occasion a word was scored correct only if every phoneme of its pronunciation was correct.

A word’s first correct reading says when it was first read, not when it was known, because nearly every word was later read incorrectly at least once (99.99% of cases; Figure 2A). The acquisition point uses the whole record instead: it is the amount of training during which the word was read incorrectly, so that each later lapse moves it later by the length of the lapse. It is expressed in doublings of the number of presentations, so that a difference of one unit is a twofold difference in training, and higher values indicate later acquisition.

The second measure, the relative acquisition point, is the word’s place, as a proportion, in the order in which a training run acquired the core words. It guards against a pattern that can pass for a learner-by-word interaction. A learner that is slow at first and later catches up is late on the words acquired early and not on the words acquired late, much as a child who begins instruction late and then progresses quickly is behind on first-grade words and level on fourth-grade words. That pattern remains when each learner’s overall rate is removed and is related to overall word difficulty (Figure 2B), whereas the order of acquisition is the same however unevenly the learner progressed (Figure 2C). We therefore ran every analysis on both measures and trusted a result that held on both. No training run and no word was dropped (Supplement S3).

## Analytic Approach

The explanatory models reviewed above begin with predictors, and so can find only the interactions their authors thought to specify. Replication removes that limit, and the present analysis runs in the opposite order. The learner-by-word interaction is first estimated whole, and only after it has been tested against chance and examined for structure do we ask what explains it. Each acquisition point was treated as the sum of five terms, as in a two-way analysis of variance,

$A_{\theta ws} = \mu + \alpha_{\theta} + \beta_{w} + H_{\theta w} + \varepsilon_{\theta ws}$(1)

where $A_{\theta ws}$ is the acquisition point of word $w$ for configuration $\theta$ under training run $s$, $\mu$ is the grand mean, $\alpha_{\theta}$ is the learner’s overall rate of acquisition (the learner main effect), $\beta_{w}$ is the word’s overall difficulty, $H_{\theta w}$ is the learner-by-word interaction, the part of a word’s difficulty that is particular to one learner, and $\varepsilon_{\theta ws}$ is the random variability of a single run. Each learner-by-word cell was averaged over its 48 training runs, and from each cell mean we subtracted the learner’s mean and the word’s mean and added back the grand mean, which gives a table of 8 × 6,309 interaction effects (Supplement S4).

### The Split-Half Comparison

Averaging over 48 training runs reduces random variability but does not remove it, so part of every interaction effect is chance. We divided each learner’s 48 training runs at random into two halves of 24 and took half the difference between the two halves’ cell means, in which everything systematic cancels and chance remains in the same amount as in the full table (Figure 1; Supplement S4). Removing learner and word means from this difference gives a table of interaction effects as chance alone would produce them. Repeating the random division gave 1,000 such chance tables, with which every quantity computed from the observed interaction is compared.

The reliability of the interaction is the share of its observed sum of squares that is not chance, which carries the logic of split-half reliability from a test score to a whole table (Supplement S4).

### The Dimensions of the Interaction

To ask whether a few dimensions carry most of these interaction effects, we proceeded as a factor analyst would, with a principal components analysis (Gollob, 1968). Each dimension has two sides (Figure 3). It gives every learner a weight, which shows which learners the dimension sets against which, and every word a score, which shows on which words those learners differ: a word with a high score was acquired relatively later by the learners with positive weights and relatively earlier by the learners with negative weights.

A dimension was kept when it met two conditions, a rule that we first checked on simulated data with a known interaction (Supplements S4 and S5). It had to be larger than the dimension of the same rank was in 95% of the chance tables, which is the logic of parallel analysis (Horn, 1965) with the split halves in place of random data. And its word scores had to agree when they were estimated separately from two random halves of the training runs, as measured by a congruence coefficient (Tucker, 1951).

### Interpreting a Dimension

On the learner side, we compared each dimension’s eight weights with the three contrasts of the design, one for each way the learners differed. On the word side, we correlated each dimension’s word scores with the four word characteristics. The confirmatory test, specified in advance, was the correlation between OPC and the word scores of the first dimension. It was compared with the same correlation in the 1,000 chance tables, because the dimension may itself be chance, and in 2,000 permutations of whole morphological families, the words that share a root, because a characteristic may line up with a real dimension by accident. Because OPC is itself related to overall word difficulty, we also computed it with word difficulty partialled out (Supplement S4).

# Results

## Reliability of the Interaction (RQ1)

Overall word difficulty accounted for 97.8% of the variance in mean acquisition points, the learners’ overall rate of acquisition for 0.5%, and the learner-by-word interaction for 1.7%, with a corresponding share of 1.0% for the relative acquisition point (Table 2). A share of this size could be nothing more than chance. The split-half comparison showed otherwise: the reliability of the interaction was .973 for the acquisition point and .951 for the relative acquisition point, and the conventional *F* test agreed. Thus, although words differed far more in their overall difficulty than in their difficulty for particular learners, the latter was, as predicted, almost entirely systematic.

In practical terms, the typical interaction effect was 0.25 doublings: a learner acquired a word after about 19% more presentations, or about 16% fewer, than the word’s overall difficulty and the learner’s overall rate would predict. The random variability of a single training run was larger than this, so that with one training run per learner the reliability of the interaction would have been only .43 for the acquisition point and .29 for the relative acquisition point (Table 2). In other words, more than half of the observed interaction would have been chance variation.

## Dimensions of the Interaction (RQ2)

Because the interaction was reliable, we could ask whether a small number of dimensions describes it. On both measures, three dimensions met both conditions for retention (Table 3). Each was at least four times as large as the 95th percentile from chance alone, and the word scores of each agreed closely between random halves of the training runs (congruence coefficients of .90 to .98). Together the three accounted for 97.6% of the systematic interaction variance for the acquisition point and 96.6% for the relative acquisition point. The four remaining dimensions, although larger than chance alone produced, agreed only partly between halves (.56 or less), and we do not interpret them (Supplement S6).

If a dimension reflects one design factor, its learner weights should set the four learners at one level of that factor against the four at the other (Figure 4). For the relative acquisition point they did so almost exactly (Table 3): the weights of the first dimension correlated 1.00 with breadth of word exposure, those of the second .96 with encoder depth, and those of the third .96 with decoder depth. For the acquisition point the third dimension again followed decoder depth (.95), whereas the first and second each blended breadth of exposure with encoder depth (.81 and .78; Table 3). Such a blend is to be expected when two design factors account for similar amounts of variance. Taken together, however, the three dimensions matched the three design factors almost exactly on both measures (2.94 and 2.99 on an index with a maximum of 3; Supplement S6), although this joint comparison was not specified in advance.

The word scores of the first and second dimensions were related to overall word difficulty for the acquisition point (\|*r*\| = .64 and .44) but not for the relative acquisition point (\|*r*\| ≤ .03), and we therefore attribute that relation to the course of the learners’ progress. On both measures, then, three dimensions accounted for nearly all of the systematic interaction, one for each way in which the learners differed. These findings suggest that which words were hard for whom was not idiosyncratic but followed from what made the learners different.

## Spelling–Sound Consistency (RQ3)

As predicted, spelling–sound consistency was correlated with the first dimension of the learner-by-word interaction. For the acquisition point, the correlation between OPC and the word scores of the first dimension was .25 (Table 3), indicating that OPC accounted for 6% of the variance in those scores. This correlation exceeded what was observed both in the chance tables (*p* = .001) and in the permutations of morphological families (*p* < .001). A smaller correlation remained when overall word difficulty was partialled out (.12), and a correlation of similar size was observed for the relative acquisition point (.10). Because values of this size also arose in simulated data in which the first dimension had no relation to consistency (Supplement S5), neither of these two correlations is interpreted as an estimate of the size of the association. Although the magnitude of the association was modest, these findings suggest that spelling–sound consistency contributes not only to overall differences in word-reading difficulty but also to systematic differences in word difficulty across learners.

To examine the direction of this association, we subtracted, for each word, the mean interaction effect of the four learners trained without background words from that of the four learners trained with them. This contrast for breadth of exposure increased with OPC on both measures (*r* = .17 and .10; Figure 5A). Increasing the breadth of word exposure altered the relative difficulty of acquiring individual words, with words characterized by inconsistent spelling–sound correspondences becoming relatively more difficult for learners exposed to a larger set of printed words. For the least consistent quarter of words, this difference amounted to 0.11 doublings, or about 8% more presentations. This finding suggests that the difficulty associated with inconsistent spelling–sound correspondences is not simply an inherent property of individual words but depends, in part, on the statistical structure of the learning environment to which the learner is exposed.

To explore why broader exposure might have this effect, we examined one possibility, namely that the background words are themselves orthographic neighbors of core words. The 261 core words that gained their first neighbor were acquired relatively earlier by the learners trained with background words (by 0.08 doublings). Among the 1,523 words that already had a neighbor and gained more, the contrast increased with the change in OPC computed over the neighbors actually trained on (0.17 doublings per unit of OPC; permutation test, *p* < .001; Figure 5B), a relation that held on both measures (Supplement S6). These exploratory findings provide insight into a potential mechanism underlying the interaction between word exposure and consistency.

Consistency was not, however, the strongest correlate of the dimensions. When the three dimensions were considered together, length and neighborhood density, which were themselves strongly related (ρ = −.81), were more closely tied to them than was OPC for the acquisition point, as was frequency for the relative acquisition point (Figure 5C; Supplement S6). This led us to a broader question, namely how much of the interaction can be explained by the word characteristics in common use in reading research when taken together. We assembled 172 of them, covering length, frequency, similarity to other words, consistency, morphology, and meaning (Supplement S7). Whereas together these characteristics accounted for about four fifths of the variance in overall word difficulty, they accounted for only about a quarter of the systematic interaction on the relative acquisition point.

Importantly, the part left unexplained did not appear to be arbitrary. Morphological relatives had similar word scores on every dimension (intraclass correlations near .5), and a word’s score could be predicted from the scores of the ten words most similar to it in spelling and sound (*r* between .4 and .5). Taken together, these exploratory findings suggest that the characteristics that explain which words are difficult explain considerably less of which words are difficult for which learner.

# Discussion

Training each artificial learner 48 times made its learner-by-word interaction a measured quantity. Three replicable dimensions, corresponding closely to the experimentally manipulated differences in word exposure, orthographic encoder depth, and phonological decoder depth, accounted for nearly all of the systematic learner-by-word interaction variance. Word difficulty in these artificial learners cannot, therefore, be fully characterized by a single estimate of difficulty for each word. A systematic and highly reliable component of word difficulty depends on which learner is reading the word. Although this component accounted for less than 2% of the variance in acquisition, its relative contribution should be interpreted in light of the experimental design. Learner differences were restricted to three experimentally manipulated characteristics of a common computational model, whereas the words represented a broad developmental continuum of word-reading difficulty. The relative magnitude of these variance components is therefore not directly comparable to that observed in behavioral studies of children. Nevertheless, the typical magnitude of the learner-by-word interaction corresponded to a difference of approximately 20% in the amount of training experience required to acquire an individual word.

## Learner Differences and Word Difficulty

Within the range of conditions examined in the present study, differences in word exposure, orthographic processing capacity (encoder depth), and phonological processing capacity (decoder depth) each made largely independent contributions to the emergence of distinct profiles of word-reading difficulty, with relatively little evidence that the influence of any one factor depended on the levels of the other two.

Of particular theoretical interest was the finding that differences in word exposure, rather than differences in the computational architecture of the artificial learners, accounted for the largest dimension of systematic learner-by-word interaction variance. This finding is consistent with developmental accounts of word reading that emphasize the role of accumulated reading experience in shaping the quality of word-specific lexical representations and the functional organization of the developing reading system (Perfetti, 2007; Share, 1995). Thus, individual differences in the breadth and linguistic composition of children’s print experience may give rise to systematic differences in the relative difficulty of acquiring individual words.

These findings also have potentially important implications for our understanding of word-reading development in children with dyslexia. To the extent that children with dyslexia experience difficulties in acquiring and exploiting sublexical orthography-to-phonology correspondences (see Harm & Seidenberg, 1999; Steacy, Edwards, et al., 2021), the consequences of accumulated word exposure for the acquisition of individual words may differ systematically from those of typically developing readers.

## Spelling–Sound Consistency: Confirmed but Modest

As predicted, spelling–sound consistency was associated with the primary dimension of systematic learner-by-word interaction variance, and the subsequent exploratory analyses provide insight into a potential mechanism underlying this relationship. Whereas the introduction of a word’s first orthographic neighbor appeared to facilitate its acquisition, the introduction of neighbors containing competing spelling–sound correspondences appeared to increase its relative difficulty. These findings are consistent with the notion that the acquisition of individual words within a quasi-regular orthography reflects the balance of facilitative and competing influences arising from experience with orthographically similar words (i.e., friends and enemies; Jared et al., 1990; Steacy, Petscher, et al., 2021).

From a developmental perspective, these findings raise an interesting question concerning the manner in which we conceptualize and operationalize spelling–sound consistency in studies of word-reading development. Traditionally, consistency has been treated as a static word-level characteristic derived from the distribution of spelling–sound correspondences within a reference lexicon. However, the extent to which these distributional properties influence the acquisition of a particular word necessarily depends on the extent to which they are represented in the learner’s accumulated print experience. Thus, the functional consistency of a word may change over the course of reading development as children encounter an increasingly diverse set of printed words and may differ across children as a function of individual differences in the breadth and linguistic composition of their print experience.

Several qualifications concerning these findings warrant consideration, and each suggests a direction for future research. First, the association between consistency and the interaction was modest, and the exploratory analyses suggest that this modesty is not peculiar to consistency. Word characteristics that accounted for most of overall word difficulty accounted for only about a quarter of the interaction, yet words similar in spelling and sound tended to have similar word scores. The interaction thus appears to be organized by letters and sounds in ways that current word-level measures do not fully capture. Second, the manner in which consistency was operationalized in the present study may not fully capture the units of orthographic and phonological information that influence word-reading acquisition. In exploratory comparisons, the consistency of units smaller than the word, such as vowels and rimes (Treiman et al., 1995), was more closely related to the dimensions than was the consistency of the whole word. Such sublexical measures, along with continuous measures of orthographic similarity (Yarkoni et al., 2008), warrant investigation. Third, because each word was scored as read correctly or incorrectly as a whole, the present data cannot reveal which spelling–sound correspondences within a word a learner misreads. Finally, the additional words used to manipulate word exposure were not selected to systematically vary the distributional properties of spelling–sound correspondences. Future computational experiments that systematically manipulate these properties while controlling other linguistic characteristics would provide a means of directly examining the causal role of experience-dependent consistency in word-reading acquisition.

## Implications for Research With Children

In this study artificial intelligence served as a laboratory for measurement, not a stand-in for children, and what it offers research with children is a set of testable predictions. The word scores of each dimension say which words should be relatively harder for which readers. Crossed with a corresponding characteristic of children, such as a measure of word exposure for the first dimension, they define an interaction that is specified in advance and can therefore be tested even when each child reads each word only once, as one product term in a crossed random-effects model. The neighborhood finding adds a second prediction: a word should be relatively harder for children whose lexicons hold more of its conflicting neighbors.

## Limitations

The learners come from one model family, and eight learners sample a small part of the space of possible learners. Every claim concerns BRIDGE learners, and whether children show the same structure is the test proposed above. Moreover, the analyses of word characteristics beyond consistency were exploratory, and the patterns they suggest await confirmation.

## Conclusion

Taken together, the results of the present study, based on a set of computational artificial learners, suggest that the influence of a particular linguistic characteristic on word-reading difficulty may depend on the accumulated linguistic experience and functional organization of the individual learner’s developing reading system. From this perspective, word-reading difficulty is not simply a static property of a word but emerges, in part, from the interaction between the linguistic characteristics of the word and the developing competencies and experiences of the learner. The present study illustrates how artificial intelligence can contribute to this scientific enterprise by making theoretically important phenomena that are difficult to isolate using traditional behavioral research methods amenable to controlled computational experimentation.

# Data Availability Statement

The code, training records, and derived data that support the findings of this study are openly available at \[repository DOI; anonymized link for review\]. With the exception of the exploratory analyses described in Supplement S7, every statistic reported here is a row of a table written by that code, with a record of the code version that wrote it. The d-ELP, SUBTLEX-US, and CYP-LEX data are available from their original sources (Brysbaert & New, 2009; Compton et al., 2026; Korochkina et al., 2024).

# Supplemental Material

**Supplement S1.** The learners, the words, and the training.

**Supplement S2.** How training runs of one learner differ.

**Supplement S3.** The acquisition point and the testing occasions.

**Supplement S4.** Statistical details.

**Supplement S5.** Checks on simulated data.

**Supplement S6.** Full results on both measures.

**Supplement S7.** Exploratory analyses of word characteristics.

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

Korochkina, M., Marelli, M., Brysbaert, M., & Rastle, K. (2024). The Children and Young People’s Books Lexicon (CYP-LEX): A large-scale lexical database of books read by children and young people in the United Kingdom. *Quarterly Journal of Experimental Psychology, 77*(12), 2418–2438. https://doi.org/10.1177/17470218241229694

Perfetti, C. (2007). Reading ability: Lexical quality to comprehension. *Scientific Studies of Reading, 11*(4), 357–383. https://doi.org/10.1080/10888430701530730

Petscher, Y., Compton, D. L., Steacy, L., & Kinnon, H. (2020). Past perspectives and new opportunities for the explanatory item response model. *Annals of Dyslexia, 70*(2), 160–179. https://doi.org/10.1007/s11881-020-00204-y

Plaut, D. C., McClelland, J. L., Seidenberg, M. S., & Patterson, K. (1996). Understanding normal and impaired word reading: Computational principles in quasi-regular domains. *Psychological Review, 103*(1), 56–115. https://doi.org/10.1037/0033-295X.103.1.56

Rigobon, V. M., Gutiérrez, N., Edwards, A. A., Marencin, N. C., Cooper Borkenhagen, M. J., Steacy, L. M., & Compton, D. L. (2024). Modeling item-level spelling variance in adults: Providing further insights into lexical quality. *Scientific Studies of Reading, 28*(2), 120–141. https://doi.org/10.1080/10888438.2023.2234519

Rueckl, J. G., & Seidenberg, M. S. (2009). Computational modeling and the neural bases of reading and reading disorders. In K. Pugh & P. McCardle (Eds.), *How children learn to read: Current issues and new directions in the integration of cognition, neurobiology, and genetics of reading and dyslexia research and practice* (pp. 101–133). Psychology Press.

Schmalz, X., Rueckl, J. G., & Siegelman, N. (2026). How we should measure orthographic depth: Or should we? *Psychonomic Bulletin & Review, 33*(1), Article 45. https://doi.org/10.3758/s13423-025-02831-1

Seidenberg, M. (2017). *Language at the speed of sight: How we read, why so many can’t, and what can be done about it*. Basic Books.

Seidenberg, M. S. (2005). Connectionist models of word reading. *Current Directions in Psychological Science, 14*(5), 238–242. https://doi.org/10.1111/j.0963-7214.2005.00372.x

Seidenberg, M. S., Cooper Borkenhagen, M., & Kearns, D. M. (2020). Lost in translation? Challenges in connecting reading science and educational practice. *Reading Research Quarterly, 55*(S1), S119–S130. https://doi.org/10.1002/rrq.341

Seidenberg, M. S., & McClelland, J. L. (1989). A distributed, developmental model of word recognition and naming. *Psychological Review, 96*(4), 523–568. https://doi.org/10.1037/0033-295X.96.4.523

Share, D. L. (1995). Phonological recoding and self-teaching: Sine qua non of reading acquisition. *Cognition, 55*(2), 151–218. https://doi.org/10.1016/0010-0277(94)00645-2

Steacy, L. M. (2020). Capitalizing on the promise of item-level analyses to inform new understandings of word reading development. *Annals of Dyslexia, 70*(2), 153–159. https://doi.org/10.1007/s11881-020-00203-z

Steacy, L. M., Edwards, A. A., Rueckl, J. G., Petscher, Y., & Compton, D. L. (2021). Modeling and visualizing the codevelopment of word and nonword reading in children from first through fourth grade: Informing developmental trajectories of children with dyslexia. *Child Development, 92*(3), e252–e269. https://doi.org/10.1111/cdev.13468

Steacy, L. M., Petscher, Y., Elliott, J. D., Smith, K., Rigobon, V. M., Abes, D. R., Edwards, A. A., Himelhoch, A. C., Rueckl, J. G., & Compton, D. L. (2021). The effect of facilitative versus inhibitory word training corpora on word reading accuracy growth in children with dyslexia. *Learning Disability Quarterly, 44*(3), 158–169. https://doi.org/10.1177/0731948720938684

Steacy, L. M., Rigobon, V. M., Edwards, A. A., Abes, D. R., Marencin, N. C., Smith, K., Elliott, J. D., Wade-Woolley, L., & Compton, D. L. (2022). Modeling complex word reading: Examining influences at the level of the word and child on mono- and polymorphemic word reading. *Scientific Studies of Reading, 26*(6), 527–544. https://doi.org/10.1080/10888438.2022.2077109

Treiman, R., Mullennix, J., Bijeljac-Babic, R., & Richmond-Welty, E. D. (1995). The special role of rimes in the description, use, and acquisition of English orthography. *Journal of Experimental Psychology: General, 124*(2), 107–136. https://doi.org/10.1037/0096-3445.124.2.107

Tucker, L. R. (1951). *A method for synthesis of factor analysis studies* (Personnel Research Section Report No. 984). Department of the Army.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In I. Guyon, U. von Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, & R. Garnett (Eds.), *Advances in neural information processing systems* (Vol. 30, pp. 5998–6008). Curran Associates. https://papers.nips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html

Venezky, R. L. (1999). *The American way of spelling: The structure and origins of American English orthography*. Guilford Press.

Yarkoni, T., Balota, D., & Yap, M. (2008). Moving beyond Coltheart’s *N*: A new measure of orthographic similarity. *Psychonomic Bulletin & Review, 15*(5), 971–979. https://doi.org/10.3758/PBR.15.5.971

Ziegler, J. C., & Goswami, U. (2005). Reading acquisition, developmental dyslexia, and skilled reading across languages: A psycholinguistic grain size theory. *Psychological Bulletin, 131*(1), 3–29. https://doi.org/10.1037/0033-2909.131.1.3

# Tables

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

*Note.* e = encoder layers; d = decoder layers; b = trained with the background words. Every learner was trained on the 6,309 core words; learners with background words were also trained on 4,174 words from CYP-LEX (Korochkina et al., 2024). Presentations per training run: $2^{24}$ = 16,777,216 for every learner. Passes through the list: that number divided by the length of the training list, rounded. In the list each word appears from 1 to 15 times according to its frequency, which gives 22,009 presentations for the core words alone and 28,268 with the background words. All other settings of the network were the same for every learner (Supplement S1).

**Table 2**

*Division of the Variance in Acquisition and Reliability of the Learner-by-Word Interaction on the Two Measures*

| Quantity | Acquisition point | Relative acquisition point |
|-----------------------------------|------------------|--------------------|
| Share of the variance among learner-by-word means | | |
|     Learners’ overall rate of acquisition (learner main effect) | .005 | .000 |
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

*Note.* Acquisition point: in doublings of the number of presentations (a base-2 logarithmic scale). Relative acquisition point: each word’s rank among the acquisition points of its training run, divided by the number of core words; the learner main effect is zero on this measure by construction. Shares are of the variance among the 8 × 6,309 learner-by-word means, each a mean over 48 training runs. Sums of squares are taken over the 8 × 6,309 interaction effects. The sum of squares from chance alone comes from the same 1,000 chance tables on both measures, and reliability is 1 minus the ratio of its mean to the interaction sum of squares (Supplement S4). The *F* statistic has 44,156 and 2,371,808 degrees of freedom and assumes independent residuals. Runs trained together: each learner’s 48 training runs were trained in four groups of 12, and *p* is for a split that kept the groups whole, compared with the 1,000 random splits; it tests whether runs trained together were more alike than runs trained apart (Supplement S2). The root-mean-square interaction effect has chance variation removed. The standard deviation of one training run on one word is taken with each run’s own mean removed.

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

*Note.* Size: the square root of the sum of squares that the dimension accounts for, in the units of the measure; in parentheses, the 95th percentile of the same quantity for the dimension of the same rank in the 1,000 chance tables. Share of systematic interaction variance: the dimension’s sum of squares, less the amount that chance variation adds to it, divided by the part of the interaction sum of squares that is not chance variation. Agreement between halves: the congruence coefficient between the dimension’s word scores estimated from two random halves of the training runs. Design factor: the factor whose contrast correlates most highly with the dimension’s learner weights (breadth of word exposure, encoder depth, or decoder depth), with that correlation in absolute value. *r* of word scores with OPC: the confirmatory test, made on the first dimension only (Supplement S4), in absolute value. For the acquisition point, *p* = .001 against the chance tables and *p* \< .001 against permutations of morphological families. For the relative acquisition point, a correlation of this size also arose in simulated data in which the first dimension had no relation to consistency (Supplement S5).

# Figure Captions

![](paper/media/image2.png){width="6.5in" height="2.83in"}

**Figure 1.** Design of the study and the split-half comparison.

![](paper/media/figure2_measures.png){width="6.5in" height="3.46in"}

**Figure 2.** The two measures of acquisition (schematic). (A) The acquisition point of one word in one training run. (B) Acquisition points of six words for two learners; word 4 is also harder for the second. (C) The same words as relative acquisition points.

![](paper/media/figure3_dimensions.png){width="6.5in" height="2.00in"}

**Figure 3.** The two sides of a dimension (schematic). A table of interaction effects is the sum of its dimensions, of which two are shown. Each gives every learner a weight (bars beside the table) and every word a score (bars above it).

![](paper/media/figure4_learner_weights.png){width="6.5in" height="3.85in"}

**Figure 4.** Learner weights on the three dimensions for the acquisition point (top) and the relative acquisition point (bottom). E = encoder layers; D = decoder layers. Each panel names the design factor that correlates most highly with the learner weights. The sign of a dimension is arbitrary.

![](paper/media/figure5_consistency.png){width="6.5in" height="2.09in"}

**Figure 5.** Spelling–sound consistency and the learner-by-word interaction. (A) Effect of broader exposure on relative word difficulty by OPC, in eight equal groups of core words. (B) The same effect by the change in OPC, in five groups of the 1,523 words that already had a neighbor and gained more. Error bars are ±1 *SE*. (C) Multiple correlation of each word characteristic with the three dimensions taken together.
