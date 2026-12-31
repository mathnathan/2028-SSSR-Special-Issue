This document accompanies the article in seven supplements, given in the order in which the article cites them. Supplements S1 to S3 describe the learners, the training runs, and the outcome measures. Supplements S4 and S5 give the statistical details and the checks made on simulated data. Supplement S6 reports the full results on both measures, and Supplement S7 describes the exploratory analyses of word characteristics.

# Supplement S1. The Learners, the Words, and the Training

## S1.1 The Architecture

Every learner is a BRIDGE model (Authors, 2026) trained on a single pathway, from print to sound (Figure S1). A printed word enters the orthographic encoder one letter at a time, with marks for the language and for the beginning and end of the word. The encoder relates the letters to one another through layers of the kind introduced by Vaswani et al. (2017), in which the representation of each letter is adjusted by the letters around it. Encoder depth refers to the number of such layers through which the printed word passes. The mixing layer then condenses the encoded letters into an embedding of four vectors, whatever the length of the word, so that everything the learner knows about a printed word must pass through this small embedding on its way to a pronunciation. The phonological decoder reads the word only through the embedding and produces the pronunciation one phoneme at a time, given the phonemes that precede it. Decoder depth refers to the number of layers through which the embedding is transformed into a phonological output.

![](figureS1_architecture.png){width="6.3in"}

**Figure S1.** The BRIDGE pathway from print to sound, as trained in this study. The letters of a printed word (here, *mint*) enter the orthographic encoder one at a time. The mixing layer condenses the encoded letters into an embedding of four vectors, whatever the word's length, and the phonological decoder reads the word only through that embedding. The decoder produces the pronunciation one phoneme at a time, given the phonemes that precede it, and each phoneme is produced as a pattern of 31 binary articulatory features (shown for /m/). Bars inside a component are its layers. The encoder and the decoder each had two layers (solid bars) or four (solid and dashed bars), and these two depths were two of the three ways in which the learners differed. All other settings were the same for every learner.

The learner does not choose a phoneme from a list. For each position in the word it decides, for each of 31 articulatory features, whether the feature is present: six features for place of articulation, eight for manner, one for voicing, fourteen for the position, height, and quality of vowels and for the glide that ends a diphthong, and two for stress. Taken together the features distinguish 86 phonemes, counting each vowel at each level of stress separately, so that reading a word correctly includes stressing it correctly. An output is read as the phoneme whose features are jointly the most probable. Consequently, the scoring does not depend on how confident a learner's outputs are, only on which phoneme they favor.

Knowledge is held in connection weights that start at random values and are adjusted after every 32 presentations so as to reduce the error in the predicted features (the AdamW procedure, without weight decay). The adjustments were largest at the start of training. Their size, the learning rate, fell smoothly over the first half of the presentations and was then held at one fifth of its starting value to the end. During training one unit in ten was silenced at random at every update, a procedure known as dropout (Supplement S2). Table S1 lists the settings that were the same for all eight learners. The learners had between 1.79 and 2.71 million connection weights, depending on their depth. About 0.63 million of these belong to pathways of the model that this study did not use, and they were never trained.

@@ settings | Table S1 | Settings Common to All Eight Learners | Presentations: words shown to the learner, counting repetitions. The three characteristics that differed among learners are given in Table 1 of the article.

## S1.2 The Words

The words came from the 9,961 words of the developmental English Lexicon Project (d-ELP; Compton et al., 2026). A word was kept if it met three conditions. It had to have a single pronunciation in the model's pronunciation dictionary, because a word with two correct readings, such as *read*, has no single target to learn. It had to have a frequency in SUBTLEX-US (Brysbaert & New, 2009), because frequency determined how often it was presented. And it had to have at least one orthographic neighbor, because spelling–sound consistency is undefined for a word without one. As Table S2 shows, the condition on pronunciation removed the most words, among them several of the most frequent words of English (*the*, *and*, *to*, *a*), and the condition on neighbors removed mostly long words. The results therefore describe words with one accepted pronunciation and at least one close neighbor in spelling.

@@ word_selection | Table S2 | Selection of Words From the d-ELP | A word that failed more than one condition is counted at the first it failed. The withheld words were drawn at random from the words kept.

The model's dictionary holds 115,552 words with their pronunciations and is part of the published model. The complete list of words is provided as a data file in the study's repository (word_list.csv). For each word it gives the word's role in the study (core, withheld, or background), its morphological family, its number of appearances in one pass through the training list, and the four characteristics described in Supplement S1.5.

## S1.3 The Background Words

The background words were intended to broaden a learner's experience with print without teaching it the core words by another route. They came from the words found in books read by children aged 7 to 9 in the United Kingdom (CYP-LEX; Korochkina et al., 2024). To ensure that each was a new word, we used the English Lexicon Project (Balota et al., 2007), which divides words into roots and affixes, and treated words that share their roots as one morphological family. Thus *act*, *action*, and *actor* form one family, whereas *mint* and *hint*, which only look alike, do not. A word form was set aside if it belonged to the family of any d-ELP word, and when several forms of one new family remained, only the most frequent was kept (Table S3). The learners trained on the core words alone therefore met 4,189 morphological families, and those trained with the background words met 8,363.

@@ background_selection | Table S3 | Selection of the Background Words | A word form that failed more than one condition is counted at the first it failed.

Because the books are British, we asked whether British spellings had entered the training list. According to the VarCon list of spelling variants (Atkinson & Titze, 2020), 13 of the background words, 8 of the core words, and 1 of the withheld words are spellings preferred in Britain. They were kept, because each also met the conditions above.

## S1.4 Frequency in Training

Each word appeared in the training list $\mathrm{round}(\log_{2}(f + 2))$ times, where $f$ is its frequency per million words. The rarest word therefore appeared once, and each doubling of frequency added one appearance, a compression of frequency that follows Seidenberg and McClelland (1989). Table S4 shows how the words were distributed. Background words were on the whole rarer than core words, and most of them appeared only once or twice.

@@ presentations | Table S4 | Number of Words by Number of Appearances in One Pass Through the Training List | No word appeared 14 times. Frequency is given per million words in SUBTLEX-US, with limits rounded to one decimal.

One pass through the list took 22,009 presentations for the learners trained on the core words alone and 28,268 for those also trained on the background words. Since every training run lasted for 16,777,216 presentations, the first group made about 762 passes and the second about 594. In every pass each word appeared exactly as often as the rule gives, and only the order of the words was drawn at random. No learner could therefore miss a word by chance.

## S1.5 The Four Word Characteristics

Four characteristics of the core words enter the main analyses. *Orthography–phonology consistency* (OPC; Schmalz et al., 2026) is the average distance in pronunciation between a word and its orthographic neighbors, that is, the average number of phonemes that must be substituted, inserted, or deleted to turn one pronunciation into the other, with stress ignored. A higher value means less consistency. *Neighborhood density* is the number of those neighbors, *frequency* is the base-10 logarithm of one plus the word's frequency per million in SUBTLEX-US, and *length* is the number of letters. The first two were computed over the model's dictionary of 115,552 words and so describe English at large, not the words on which a particular learner was trained.

Two properties of these characteristics matter for the results, and Table S5 gives both. The first is how much the words vary, which gives meaning to an effect stated per unit of a characteristic. A word with an OPC of 1 differs from its neighbors by one phoneme on average, about what a change of one letter would be expected to produce. The core words had a mean OPC of 1.39 and a standard deviation of 0.50, so that a difference of one unit, or one additional phoneme, is two standard deviations and separates words that are quite unlike in consistency.

@@ characteristics | Table S5 | Characteristics of the 6,309 Core Words | *M* = mean; *SD* = standard deviation; ρ = Spearman rank correlation. OPC is in phonemes, and a higher value means less consistency. Frequency is on a logarithmic scale.

The second is how closely the characteristics are related, which determines whether their effects can be told apart. Length and neighborhood density were strongly related (ρ = −.81), because long words have few neighbors, and we therefore do not attempt to separate their contributions. OPC, in contrast, was only weakly related to density, frequency, and length (ρ = .20, .07, and −.18). This is important for the confirmatory test, because it makes it unlikely that a correlation between OPC and a dimension merely reflects the length of the words, their frequency, or the number of their neighbors.

# Supplement S2. How Training Runs of One Learner Differ

The analysis rests on one requirement, namely that two training runs of the same learner differ only by chance. This supplement describes where that chance comes from, which other sources of difference we held constant and why, and how we checked that training several runs together left nothing in common among them.

Figure S2 traces the influences on a single acquisition point. The learner ($\theta$) and the word ($w$) are set by the design. The learner is defined by the three ways in which our learners differed, namely the depths of its encoder and decoder and whether the background words were among the words it was trained on. It shapes a training run ($s$), and the word is then read by the learner that this training run produces. The two paths meet at the acquisition point, $A_{\theta ws}$ in Equation 1 of the article, which is what allows a word to be difficult for one learner and not for another. The boxes show what is repeated. Because the learner stands outside the box of training runs, it is the same in all 48 of them, and whatever makes one of these runs differ from another must enter from inside that box. For a child the box would hold a single learning history, and the accidents of that history could not be told apart from the child.

## S2.1 The Three Sources of Chance

The three ellipses with heavy outlines in Figure S2 are the only places at which chance enters.

*Starting weights.* Before training, the connection weights of a network are set to small random values. Each training run was given its own.

*Order of the words.* The training list was reshuffled before every pass, separately for each training run, so that two runs of a learner met the same words equally often but in different orders.

*Dropout.* At every update, one unit in ten was silenced at random. A network trained in this way cannot come to depend on any single unit, and it tends to generalize better as a result. What matters here is that the units silenced differed from one run to the next. In a preliminary check in which the starting weights and the order of the words were held constant, dropout alone produced about three quarters of the variability among runs, which makes it the largest of the three sources.

The analysis does not separate these sources. All three act on the acquisition point through the training run, and their joint effect is the random variability of a training run, $\varepsilon$ in Equation 1. Averaging over 48 training runs averages over all three at once.

![](figureS2_sources_of_chance.png){width="6.1in"}

**Figure S2.** The influences on an acquisition point. An arrow means that one thing influences another, and a box means that everything inside it is repeated the stated number of times (a diagram of this kind is known as a graphical model). Rectangles are set by the design. The three ellipses with heavy outlines are drawn anew by chance for every training run and are the sources of $\varepsilon$ in Equation 1 of the article. The training run follows entirely from the learner and these three. The shaded ellipse is what we record. Dashed ellipses are influences that could have varied from one training run to another but were held constant. The words on which a learner was trained, including the background words given to four of the eight learners, are part of the learner and were therefore the same in all of its training runs. The background words were never tested, so the box on the right contains only the core words.

## S2.2 Sources Held Constant

Children who are alike in ability and instruction differ in further ways, and a simulation could let its training runs differ in those ways as well. The dashed ellipses in Figure S2 are the three that we considered most relevant to reading. We held each of them constant for a reason, and each would be informative to vary in future work.

*Different words in each training run.* Children taught in the same classroom do not encounter the same words. We held the words constant across the training runs of a learner because differences in word experience were a question of the study. They are represented by the background words, which in Figure S2 belong to the learner, and they could not at the same time be part of chance. Moreover, a training run that happened to miss a core word would have had no acquisition point for it. Future studies could draw a different sample of words for each training run, which would show whether the interaction holds across the varied experiences of children who are otherwise alike.

*How a word appears.* Print varies in typeface and legibility, and children sometimes misperceive a letter or mishear a word. Our learners received the same letters and phonemes at every presentation, so that a word's difficulty could be attributed to its spelling and pronunciation and not to the quality of the input. Varying that quality would be of particular interest in modeling children with weaker phonological or orthographic representations, although it might then be better treated as a difference between learners, and so as part of $\theta$, than as chance.

*Variation at testing.* A child may misread on Tuesday a word read correctly on Monday. In Figure S2 this influence would act on the acquisition point directly and not through the training run, because it changes what is observed without changing what has been learned. Our learners give the same response whenever they are tested at the same point in training, so that variability across training runs reflects learning and not the unreliability of a test. Adding variability at testing would bring the simulation closer to children's data and would allow the two to be separated.

What remained were nuisances that no study would wish to include. Training involved no random event other than the three above. All runs were trained on one computer with the same software, and the order of its arithmetic was fixed, because sums of many numbers can differ in their last digit from one computation to the next, and training can magnify the difference. To confirm that nothing else remained, a group of eight training runs was trained twice from the same random starting values. The two trainings gave the same score for every word on every testing occasion. A training run can therefore be repeated exactly on the computer on which it was made. On different equipment, the same starting values would give another run drawn from the same distribution.

## S2.3 Runs Trained Together

For the sake of speed, the 48 training runs of each learner were trained in four groups of 12. The runs in a group shared no weights, no word orders, and no updates, and each had its own pattern of dropout. They were nevertheless trained by a single process, which also generated the random numbers for the dropout of the whole group, and we therefore asked whether runs trained together were more alike than runs trained apart. If they were, Figure S2 would lack an influence that several runs share. The 48 runs would then amount to fewer than 48 independent replications, and the random variability would be underestimated.

The split-half comparison offers a direct test. In a random division, runs from every group fall into both halves, and anything common to a group largely cancels. In a division that keeps the groups whole, with two groups in one half and two in the other, it does not. We therefore compared the difference between halves under this one division with the same difference under the 1,000 random divisions (Table S6). For all learners together, the sum of squares was 1.03 times the average of the random divisions on both measures, a value that the random divisions reached or exceeded in 28% of cases for the acquisition point and 26% for the relative acquisition point. Of the 16 comparisons for single learners, one fell just below the .05 level (*p* = .045, for the learner with four encoder layers, four decoder layers, and background words, on the relative acquisition point), which is about what 16 comparisons would be expected to produce by chance. We found no evidence, then, that runs trained together were more alike than runs trained apart.

@@ groups_of_runs | Table S6 | Training Runs Trained Together Compared With Training Runs Trained Apart | Ratio: the sum of squares of the difference between halves when the groups were kept whole, divided by its mean over 1,000 random divisions. A ratio above 1 means that runs trained together were more alike than runs trained apart. *p*: the proportion of divisions with a difference at least as large. Learners are named as in Table 1 of the article: e = encoder layers, d = decoder layers, b = trained with the background words.

# Supplement S3. The Acquisition Point and the Testing Occasions

## S3.1 Scoring a Word

On each testing occasion every core word and every withheld word was presented to the learner once, with dropout switched off and without any adjustment of the weights, so that testing taught the learner nothing. A word was scored correct only if every phoneme of its pronunciation was correct, stress included. In scoring each phoneme the learner was given the word's correct preceding phonemes, a procedure known as teacher forcing and the same one used in training. For our purposes the procedure loses nothing. Once a learner has produced one incorrect phoneme the word is already incorrect, whatever follows, and so feeding the error back to the learner could not change the score.

## S3.2 The Acquisition Point

The acquisition point of a word in one training run is the amount of training during which the word was read incorrectly. It is measured in doublings of the number of presentations, counted from the first testing occasion, which came after 512 presentations ($2^{9}$). A word that was read incorrectly up to 32,768 presentations ($2^{15}$) and correctly on every later occasion has an acquisition point of 15, the same as its first correct reading. Suppose that the same word was later misread between $2^{20}$ and $2^{20.5}$ presentations. That lapse lasted half a doubling, and the acquisition point becomes 15.5. A second lapse of a tenth of a doubling would make it 15.6. The acquisition point thus says when a word was settled and not only when it was first read.

Formally, let $y_{j}$ be 1 if the word was read correctly on testing occasion $j$ and 0 if it was not, and let $x_{j}$ be the base-2 logarithm of the number of presentations by that occasion. The acquisition point is

$$A = x_{1} + \sum_{j}\left( x_{j + 1} - x_{j} \right)\left( 1 - \frac{y_{j} + y_{j + 1}}{2} \right). \tag{S1}$$

A change from incorrect to correct is thereby placed midway between the two occasions on which it was observed.

The relative acquisition point uses only the order in which a training run acquired the core words. It is the word's rank among the acquisition points of that run, divided by 6,309, with tied words sharing the mean of their ranks. A value of .25 means that the learner had acquired a quarter of the core words by the time it acquired this one. The measure is needed because subtracting each learner's mean removes a difference between learners only when that difference is the same for every word. If one learner is late by a constant amount on all words, the learner main effect accounts for the whole of the difference and no interaction remains. If instead it is late on the words acquired early and not on those acquired late, part of the difference remains and appears as an interaction, although the two learners acquired the words in exactly the same order. The relative acquisition point is unaffected by such differences.

## S3.3 The Testing Occasions

We expected reading to change quickly at first and slowly later. Testing occasions a fixed number of presentations apart would therefore have been either too sparse early in training or needlessly dense late in it, and we spaced them by a fixed proportion instead. Each occasion came after about half a percent more training than the one before, which places 128 occasions in every doubling (Table S7). The first four doublings hold fewer, because a learner's weights were adjusted only once in every 32 presentations, and there is nothing new to observe between adjustments.

@@ testing_occasions | Table S7 | Testing Occasions in Each Doubling of Training | The last interval includes the occasion at the end of training.

Were the occasions close enough together? We asked how far the acquisition points would have moved with only every second occasion. They moved by 0.05 doublings on average (root mean square), and the mean square of this change was 3.1% of the variance among training runs of the same learner. The spacing of the testing occasions therefore contributed little beside the chance variation that the analysis already measures.

## S3.4 Completeness

Artificial learners allow a table of learners by words without missing cells, and we took care to preserve it. All 384 training runs were completed. In every run every core word was read correctly at least once, the last of them after about 14.3 million presentations, so that every word had an acquisition point in every run and none was dropped. The analyses thus rest on 8 × 6,309 × 48 = 2,422,656 acquisition points.

A first correct reading was rarely the end of the matter. In all but 141 of the 2,422,656 records the word was later misread at least once. The median word changed between correct and incorrect 91 times in a training run (5th to 95th percentile, 21 to 227). This is the reason for a measure that uses the whole record.

## S3.5 Other Definitions Compared

The acquisition point can be defined in other ways, and the choice might matter. We settled on ours before training the learners of this study, on the evidence of 56 earlier training runs, by asking three questions of each candidate. Does it give every word a value in every run? Does it agree from one training run to another? And is it undisturbed by a single late misreading? Table S8 repeats that comparison on the 384 training runs of the study itself.

@@ definitions | Table S8 | Five Definitions of When a Word Was Acquired | The first definition is the one used in the article. Missing values: records, of 2,422,656, in which the definition gives no value; for the other columns such a word was given the value of the last testing occasion. Reliability: the reliability of the learner-by-word interaction with 48 training runs of each learner. Reliability, one run: the same with a single training run of each learner. Shift: the change in the value of a word read correctly from $2^{16}$ presentations onward when it is misread on one occasion at $2^{23.5}$.

The five definitions differ first in whether they give every word a value. The definition closest to the everyday sense of mastery, the first testing occasion after the last misreading, left 190 records without one, in 116 of the 384 training runs, because a word misread on the final occasion has not yet been mastered in this sense. It was also the most easily disturbed. A single misreading late in training moved the word's value by 7.5 doublings, whereas it moved the amount of training spent misreading the word by .008 of a doubling. The three definitions based on the first correct readings have the opposite character. Because a later misreading cannot reach them they do not shift at all, but for the same reason they take no account of the changes back and forth that make up most of the record of a typical word (Supplement S3.4).

This difference appears to matter for how well a definition agrees with itself. With all 48 training runs, the reliability of the interaction was high under every definition, ranging from .83 to .97 for the acquisition point. With a single training run, however, it was .43 for the definition used in the article, .22 to .28 for the three based on first correct readings, and .09 for the first occasion after the last misreading, and the relative acquisition point gave the same ordering of the first and the last. Thus, the definition we adopted was the only one of the five to combine a value for every word in every run with the highest reliability on both measures, at the cost of a negligible sensitivity to a late misreading.

## S3.6 Reading of the Withheld Words

The 500 withheld words show whether the learners acquired a skill that extends beyond the words they were taught. Over the last doubling of training the learners read between 76% and 83% of them correctly, depending on the training run (Table S9). Learners with deeper encoders read slightly more of them than learners with shallower ones, and learners given the background words more than learners trained on the core words alone. Because 286 of the withheld words have a morphological relative among the core words, this is a test of reading untaught words and not of reading morphologically unfamiliar ones.

@@ withheld_words | Table S9 | Proportion of the 500 Withheld Words Read Correctly, by Learner | Each training run contributes its mean accuracy over the testing occasions in the last doubling of training. *M* and *SD* are taken over the 48 training runs of a learner. Learners are named as in Table S6.

# Supplement S4. Statistical Details

## S4.1 The Interaction Effects

The interaction effects are computed from the means over training runs, $\bar{A}_{\theta w}$, of each learner-by-word cell by removing the learner and word means,

$$\widehat{H}_{\theta w} = \bar{A}_{\theta w} - \bar{A}_{\theta \cdot} - \bar{A}_{\cdot w} + \bar{A}_{\cdot \cdot}, \tag{S2}$$

where a dot marks the mean over that index. These are the interaction effects of a two-way analysis of variance. The relative acquisition point was computed within each training run before any averaging, so that both measures were analyzed in the same way from the first step.

## S4.2 The Chance Tables and Reliability

Under independent chance variation, the sum of squares that chance alone contributes to $\widehat{H}$ has the expected value $(L - 1)(W - 1)\sigma^{2}/S$, where $L$ is the number of learners, $W$ the number of words, $S$ the number of training runs, and $\sigma^{2}$ the variance of an acquisition point across training runs. In our data words need not vary independently, since a run that is slow to acquire one word may be slow to acquire its neighbors. We therefore estimated the contribution of chance from the training runs themselves. For one random split, $\bar{A}^{(1)}$ and $\bar{A}^{(2)}$ are the cell means of the two random halves of a learner's training runs, and

$$D_{\theta w} = \frac{\bar{A}_{\theta w}^{(1)} - \bar{A}_{\theta w}^{(2)}}{2}. \tag{S3}$$

Everything systematic is the same in both halves and cancels. What remains is chance, and in the right amount. A half of 24 runs has twice the chance variance of the full 48, the difference between two halves has twice that of one half, and dividing by 2 reduces the variance by a factor of 4, which returns it to the variance of a mean over 48 runs. Removing the learner and word means from $D$ in the same way as in Equation S2 gives one chance table, $N$, which has the same chance variation as $\widehat{H}$, including any dependence among words, and contains no systematic interaction. Each learner's training runs were divided separately, because the runs of one learner have no counterparts among the runs of another. The same 1,000 random splits served every test in the article.

The reliability of the interaction is the share of its sum of squares that is not chance,

$$\widehat{\rho} = 1 - \frac{\mathrm{mean}\left( \| N \|^{2} \right)}{\| \widehat{H} \|^{2}}, \tag{S4}$$

where $\| \cdot \|^{2}$ is the sum of the squared entries of a table. The reliability that the interaction would have with a single training run of each learner follows from the same two quantities, because a single run carries 48 times the chance variance of a mean over 48. This is the Spearman–Brown formula applied in reverse.

## S4.3 Finding and Keeping Dimensions

The dimensions come from the singular value decomposition of the table of interaction effects, which is a principal components analysis of a table from which both row and column means have been removed (Gollob, 1968):

$$\widehat{H} = \sum_{k} \sigma_{k}\, u_{k} v_{k}^{T}. \tag{S5}$$

Here $u_{k}$ holds the learner weights of dimension $k$, $v_{k}$ its word scores, and $\sigma_{k}$ its size. The weights and the scores each have a mean of zero and a sum of squares of 1. A learner's weight multiplied by a word's score and by the size of the dimension is that dimension's part of their interaction effect, and the parts sum over the dimensions to the whole effect. The squared size is the sum of squares for which the dimension accounts. The dimensions are ordered by size, and with eight learners there can be at most seven. The sign of a dimension is arbitrary, since reversing both the weights and the scores leaves their product unchanged. Throughout this document each dimension is given the sign that makes its weights positive for the learners with more of the design factor it matches best, that is, for the learners with background words, four encoder layers, or four decoder layers.

A dimension met the first condition for retention when

$$\sigma_{k}\left( \widehat{H} \right) > q_{.95}\left\lbrack \sigma_{k}(N) \right\rbrack, \tag{S6}$$

where $q_{.95}$ is the 95th percentile over the 1,000 chance tables. This is parallel analysis (Horn, 1965) with the split halves in place of random data. The second condition concerned agreement between halves. Each learner's training runs were divided at random into two halves, the analysis was carried out on each half separately, the dimensions of the two halves were paired by the similarity of their word scores, and the congruence coefficient (Tucker, 1951) was computed for each pair. It is the absolute cosine between two sets of word scores and, because the scores have a mean of zero, equals the absolute correlation between them. The values reported are medians over random divisions. A half contains only 24 training runs, and so the coefficient understates the agreement that two full sets of 48 would show.

We did not fix in advance the value that would count as close agreement. In the event, however, no choice was needed. The coefficients of the three dimensions kept were .90 or higher on both measures, and those of the remaining four were .56 or lower (Table S13), so that any criterion between these values leads to the same three dimensions.

The share of systematic interaction variance for which a dimension accounts (Table 3 of the article) is corrected for chance twice. Chance variation makes every dimension appear larger than it is. The size of each dimension was therefore first reduced to the size that, with chance variation of the observed amount added, would be expected to give the size observed, by a standard result for tables of this kind (Gavish & Donoho, 2017). The square of the corrected size was then divided by the part of the interaction sum of squares that is not chance, the numerator of the reliability.

## S4.4 The Confirmatory Test and the Exploratory Correlations

For a word characteristic centered over words, $\widetilde{x}$, the confirmatory statistic is the absolute correlation between the characteristic and the word scores of the first dimension,

$$|r| = \frac{\left| v_{1}^{T}\widetilde{x} \right|}{\| \widetilde{x} \|}. \tag{S7}$$

It is a correlation because the word scores have a mean of zero and unit length. The article sets it against two standards, and each answers a different question. The first is whether the dimension might itself be chance. For this the same statistic was computed for the first dimension of each of the 1,000 chance tables, and *p* is the proportion of chance tables, counting the observed value as one of them, with a correlation at least as large.

The second question is whether a characteristic that has nothing to do with a real dimension might nevertheless be correlated with it by accident. Here the danger lies in morphological families. *Teach*, *teacher*, and *teaching* resemble one another in length, frequency, and spelling, and they also tend to have similar word scores. Permuting single words would treat them as three independent observations and make accidental correlations appear rarer than they are. We therefore averaged both the word scores and the characteristic within each of the 4,189 families and reassigned whole families at random, 2,000 times. The observed correlation was computed on the family means in the same way.

Neighborhood density, frequency, and length were exploratory, as were all correlations with the second and third dimensions, and they were held to a stricter standard. When several characteristics are examined and the largest correlation is singled out, some correlation will appear large by accident. Each exploratory correlation was therefore compared, in each permutation, with the largest correlation reached by any of the exploratory characteristics.

Finally, because OPC is itself related to overall word difficulty, each correlation was computed again with overall word difficulty partialled out of both the word scores and the characteristic.

## S4.5 Matching the Dimensions to the Design Factors

The article compares each dimension with each design factor by correlating the eight learner weights with a contrast that sets the four learners at one level of the factor against the four at the other. When two dimensions account for similar amounts of variance, however, the analysis may return a blend of the two, much as two factors with similar eigenvalues may be rotated without loss. The individual correlations then fall, although together the dimensions carry the same information.

To compare the three dimensions with the three design factors as sets, we computed the canonical correlations between the three columns of learner weights and the three contrasts and summed their squares. The sum is 3 when the two sets carry the same information and 0 when they have nothing in common, and no rotation of the dimensions can change it. It was then recomputed for every one of the 40,320 ways of assigning the eight learners to the eight cells of the design. Of these, 48 merely exchange the factors, or the two levels of a factor, and so leave the crossed design as it was. If the match between the two sets were a matter of chance, many of the other assignments would give a value as high as the true one.

## S4.6 The *F* Test

The interaction can also be tested with the *F* test of a two-way analysis of variance with replication. The residual is the variability of training runs within a learner-by-word cell. Each training run's own mean is first removed, because a run that is slow on every word shifts all of its acquisition points together and does not affect the interaction. The complete analysis is given in Table S12. We rely on the split-half comparison because *F* assumes that residuals are independent, and the residuals of different words within one training run need not be.

## S4.7 Why 48 Training Runs

A further training run of every learner reduces chance variation and changes nothing else, so the number of runs determines the reliability of the interaction. Our aim was a reliability of at least .90 on both measures. In a first set of 24 training runs of each learner, the reliability was .947 for the acquisition point and .905 for the relative acquisition point. The aim was therefore met, but on the second measure only barely. We then doubled the number to 48, retaining the first 24. With 48 runs the reliabilities were .973 and .951.

# Supplement S5. Checks on Simulated Data

## S5.1 Why the Checks Were Made

Before a new item response model is trusted with children's responses, it is customary to simulate responses from known item parameters and to see whether the model recovers them. The analysis in the article has not, to our knowledge, been applied to data of this kind before, and we subjected it to the same test. Three questions were asked. Does the analysis report a dimension when there is none? Does it recover the dimensions that are there? And does the confirmatory correlation arise when the first dimension has no relation to consistency?

## S5.2 How the Data Were Simulated

Simulated data are only as informative as the chance variation they contain. Rather than draw it from a formula, we took it from the trained learners. From each training run we removed its learner's cell means, which leaves only what chance contributed to that run. These remainders were combined at random into 44 new sets of remainders for each learner, in a way that preserves the amount of chance variation in a cell mean and the dependence among words. Forty-four is the largest number that 48 training runs allow in four groups of equal size once the cell means have been removed. To the remainders we added the overall word difficulties and learner means of the trained learners and an interaction of our own making. Each simulated data set was then analyzed exactly as the real one was, with the same number of random splits and permutations.

Six kinds of data were simulated, all on the acquisition point, from which the relative acquisition point was then computed: 200 data sets with no interaction, 100 with the first three dimensions of the trained learners, 100 with their first six, and 100 each in which the word scores of the first dimension were rebuilt to have a correlation with OPC of 0, .10, or .20.

The checks have limits. Combining remainders tends to make chance variation more nearly normal than it was, and because all data sets were built from the same training runs, the spread among them is probably somewhat too narrow.

## S5.3 Dimensions

When there was no interaction, at least one dimension met the first condition in 3.5% of the data sets for the acquisition point and in 4.5% for the relative acquisition point, close to the 5% that the condition is meant to allow.

When three dimensions were built in, all three were recovered. On the acquisition point their word scores agreed with those built in at .98 or higher (Table S10). The first condition alone was too lenient, however. In every data set with three dimensions built in, at least one additional dimension also exceeded the 95th percentile of the chance tables. A likely reason is that large dimensions, estimated with some error, leave traces in the dimensions that follow them. The second condition distinguishes the two cases, because the additional dimensions did not replicate. Their median agreement between halves was .15 or less, whereas that of the three built-in dimensions was .90 or more. It is for this reason that the article requires both conditions.

@@ simulated_dimensions | Table S10 | Recovery of the Dimensions Built Into Simulated Data | Medians over 100 data sets of each kind. Agreement with the built-in dimension: the congruence coefficient between the word scores built in and those found, on the acquisition point, the measure on which the dimensions were built in. Agreement between halves: the congruence coefficient between the word scores from two random halves of the simulated training runs.

The data sets with six dimensions show the limits of the second condition. The fourth to sixth dimensions, which were real in these data but small, agreed between halves at only .32 to .54. The corresponding dimensions of the trained learners behave in much the same way (.29 to .56; Table S13) and not as the additional dimensions did when only three were built in. The four dimensions we do not interpret should therefore not be regarded as pure chance. They are small, together they account for less than 4% of the systematic interaction, and their word scores are not known well enough to be interpreted. Supplement S6 describes what they appear to contain.

## S5.4 The Confirmatory Correlation

Table S11 shows the correlation between OPC and the word scores of the first dimension that the analysis returned for each correlation built in. For the acquisition point it returned the correlation that had been built in, and with none built in the correlation did not exceed .01 in 95% of data sets. The confirmatory correlation of .25 reported in the article is therefore not a product of the analysis.

@@ simulated_correlation | Table S11 | Correlations of OPC With the First Dimension in Simulated Data, by the Correlation Built In | Correlations are absolute values. The correlation of .25 is that of the trained learners, whose first three dimensions were built in unchanged. The last column gives the proportion of 100 data sets in which the correlation passed both the comparison with the chance tables and the permutation of morphological families, together with a further comparison of the variance shared by OPC and the interaction with its value in the chance tables.

The same cannot be said of the two smaller correlations. With overall word difficulty partialled out, a correlation of about .15 arose for the acquisition point when none had been built in. This happens because the first dimension and OPC are each related to overall word difficulty, so that removing it from both can leave them correlated even if they were not correlated before. For the relative acquisition point, a correlation of .11 likewise arose when none had been built in, and it passed every test. The values in Table S11 are absolute and on this measure do not rise steadily with the correlation built in, which suggests that converting acquisition points to ranks itself introduces a relation with OPC. The corresponding values for the trained learners were .12 and .10. Accordingly, the article reports both but interprets neither as an estimate of the size of the association.

# Supplement S6. Full Results on Both Measures

## S6.1 Division of the Variance

Table S12 gives the analysis of variance from which Table 2 of the article is drawn. The sum of squares for words is by far the largest, as one would expect of words that range from the easiest to the most difficult that the learners were taught. The *F* test of the interaction was significant on both measures, *F*(44156, 2371808) = 36.99, *p* < .001, for the acquisition point and *F*(44156, 2371808) = 20.49, *p* < .001, for the relative acquisition point, in agreement with the split-half comparison.

@@ analysis_of_variance | Table S12 | Analysis of Variance of the Acquisition Points on Both Measures | Residual: training runs within learner-by-word cells, with each run's own mean removed. On the relative acquisition point, differences among learners and among runs are zero by construction, because every run ranks the same words.

## S6.2 All Seven Dimensions

Table S13 and Figure S3 show all seven dimensions. On both measures the first three stand apart from the rest, in size as well as in the agreement of their word scores between halves. The remaining four exceed the 95th percentile from chance but agree only partly.

@@ dimensions | Table S13 | The Seven Dimensions of the Learner-by-Word Interaction | Size and share are defined in the note to Table 3 of the article. Agreement: congruence coefficients. Correlations are absolute values. Highest agreement with the other measure: the largest congruence coefficient between the word scores of the dimension and those of any dimension of the other measure. The two measures were computed from the same training runs and so share chance variation, which is why a dimension can agree more closely with the other measure than between halves.

![](figureS3_dimensions.png){width="6.0in"}

**Figure S3.** The seven dimensions of the learner-by-word interaction for the acquisition point (left) and the relative acquisition point (right). Top: the size of each dimension and the 95th percentile of the size of the dimension of the same rank in the 1,000 chance tables. Bottom: agreement of the word scores between random halves of the training runs (congruence coefficient). Shaded bars are the three dimensions kept.

The last column of Table S13 compares the two measures directly. The third dimension is nearly the same on both (.88). The first two agree less closely (.64 and .57), for two reasons given in the article: on the acquisition point they are related to overall word difficulty, and each blends two of the design factors.

## S6.3 The Learner Side

Table S14 gives the learner weights shown in Figure 4 of the article and their correlations with the three design factors.

@@ learner_weights | Table S14 | Learner Weights on the Three Dimensions and Their Correlations With the Design Factors | Learners are named as in Table S6. Columns 1 to 3 are the dimensions. Each dimension has the sign that makes its largest correlation with a design factor positive.

Because the individual correlations depend on how the analysis happens to blend dimensions of similar size, we also compared the three dimensions with the three design factors as sets (Supplement S4.5). The sum of squared canonical correlations, which has a maximum of 3, was 2.94 for the acquisition point and 2.99 for the relative acquisition point. Over all 40,320 assignments of the learners to the cells of the design its mean was 1.29. Only the 48 assignments that leave the crossed design as it was reached the observed value (*p* = .001), and the best of the others reached 2.38 and 2.28. This comparison was not specified in advance.

The design allows a second view that does not depend on the principal components analysis at all. Eight learners that cross three factors permit seven independent contrasts: one for each factor, one for each of the three pairs of factors, and one for all three together. Table S15 divides the interaction among them. The contrasts for the three factors held 95% of the interaction sum of squares for the acquisition point and 94% for the relative acquisition point. The four combinations of factors held the small remainder. Some of that remainder was systematic, most clearly for the combination of encoder and decoder depth (reliabilities of .81 and .71), and this is probably what the fourth to sixth dimensions contain. Within the range examined here, then, exposure and depth each changed which words were relatively difficult, and their effects very nearly added.

@@ contrasts | Table S15 | The Learner-by-Word Interaction Divided Among the Seven Contrasts of the Design | Share of sum of squares: each contrast's share of the interaction sum of squares. Share of systematic variance: the same after subtracting the mean sum of squares of the contrast in the 1,000 chance tables. Reliability: 1 minus the ratio of that mean to the contrast's sum of squares.

## S6.4 The Word Side

Table S16 gives the correlation of each dimension's word scores with each of the four word characteristics, together with the tests described in Supplement S4.4. The rows at the foot of each panel give the multiple correlation of a characteristic with the three dimensions taken together, the quantity shown in Figure 5C of the article.

@@ word_side | Table S16 | Correlations of Word Scores With Word Characteristics | A positive correlation means that words with higher values of the characteristic were relatively more difficult for the learners with more of the matching design factor: for the acquisition point and the relative acquisition point alike, background words for Dimension 1, four encoder layers for Dimension 2, and four decoder layers for Dimension 3. A higher OPC means less consistency. The correlation of OPC with Dimension 1 was the confirmatory test; its permutation *p* is its own, whereas every other permutation *p* is relative to the largest exploratory correlation in each permutation. In the rows for the three dimensions together, *r* is a multiple correlation.

With over 6,000 words, very small correlations can pass the permutation test, and the size of a correlation deserves more attention than its *p* value. None of the exploratory characteristics passed both tests for the same dimension on both measures. The relation of OPC to the first dimension did, although, as explained in Supplement S5.4, the test on the relative acquisition point is not informative by itself.

## S6.5 Breadth of Word Exposure and Consistency

The first part of Table S17 gives the numbers behind Figure 5A of the article. For each word we took the mean interaction effect of the four learners trained with background words and subtracted that of the four trained without them. The contrast was positively correlated with OPC on both measures. For the quarter of the words with the highest OPC, it averaged 0.11 doublings for the acquisition point.

@@ exposure | Table S17 | Breadth of Word Exposure, Consistency, and Orthographic Neighbors | Contrast: the mean interaction effect of the learners trained with background words minus that of the learners trained without them, in doublings for the acquisition point and as a proportion of the core words for the relative acquisition point. A positive contrast means that a word was relatively more difficult for the learners with broader exposure. Change in OPC: OPC computed over the neighbors in the larger training list minus OPC over those in the smaller. Slopes are per unit of OPC.

## S6.6 The Neighbor Analysis

The OPC of the dictionary is the same for every learner, but the neighbors that a learner has actually been trained on are not. For each core word we therefore counted its orthographic neighbors in each of the two training lists and computed OPC over those neighbors alone. The background words gave 1,784 core words at least one additional neighbor. For 261 of these it was their first, and these words were acquired relatively earlier by the learners with broader exposure.

The other 1,523 words already had a neighbor and gained more. For these words it is possible to ask whether the added neighbors agreed with the word's pronunciation better or worse than those it already had. The contrast increased with the change in OPC on both measures (Table S17), and it continued to do so when the word's OPC in the dictionary, its number of presentations, and its length were held constant in a multiple regression. In other words, a word whose new neighbors conflicted with its pronunciation became relatively more difficult for the learners who had been trained on them. The analysis was exploratory, and the words that gained neighbors were not chosen at random but were words short enough to have many neighbors.

## S6.7 Data Files

The article proposes that the word scores could be used to predict which words should be relatively difficult for which children. They are provided in the study's repository. The file word_scores.csv contains, for each of the 6,309 core words, its score on each of the three dimensions of both measures and its mean acquisition point over all learners and training runs. The file learner_weights_and_sizes.csv contains the eight learner weights and the size of each dimension. The signs are those of Table S14. Thus, for the first dimension of the relative acquisition point, a word with a positive score was relatively more difficult for the learners with broader word exposure.

# Supplement S7. Exploratory Analyses of Word Characteristics

## S7.1 Status of These Analyses

The analyses in this supplement were not planned. They were prompted by the modest size of the confirmatory correlation, which raised the question of whether other characteristics of words would do better. They differ from the other analyses in one practical respect as well. Apart from the selection of the words (Supplement S1), the numbers reported in the article and in Supplements S1 to S6 can be computed from the training records in the study's repository, whereas those in this supplement also require published word norms, which must be obtained from their owners. The code for both is provided in the repository. Their results should be read as suggestions for further research.

Unless otherwise noted, results are for the relative acquisition point. As Table S13 shows, the word scores on that measure are unrelated to overall word difficulty, so that a characteristic cannot appear to explain a dimension merely because it explains which words are difficult.

## S7.2 The 172 Word Characteristics

We assembled the word characteristics in common use in reading research, 172 in all, in seven groups (Table S18). They came from the d-ELP (Compton et al., 2026), the English Lexicon Project (Balota et al., 2007), and the consistency norms of Chee et al. (2020), and some were computed from the spellings and pronunciations of our words. Not every source covers every word. Coverage was lowest for ratings of imageability and familiarity, at about 2,350 of the 6,309 words.

@@ characteristic_groups | Table S18 | The 172 Word Characteristics by Group | 

## S7.3 How They Were Fitted

Each dimension's word scores were predicted from all 172 characteristics at once, in two ways. The first was a linear regression with a penalty on large coefficients (ridge regression), which is suited to many correlated predictors. The second was a flexible method that builds its prediction from many small decision trees (gradient-boosted regression trees). It allows curved relations and allows the effect of one characteristic to depend on another. With so many predictors, a model will always appear to fit the words from which it was estimated. We therefore report only the variance explained in words that the model had not seen. The morphological families were divided into five parts, and the words of each part were predicted by a model fitted to the other four, so that no word was ever predicted from its own relatives.

Two controls were set beforehand. The same characteristics and methods had to explain at least .60 of the variance in overall word difficulty, since otherwise a poor fit to the dimensions might only mean that the characteristics were poorly chosen. And they had to explain nothing when the word scores were replaced with random numbers. Both controls were met.

## S7.4 What the Characteristics Explain

Table S19 gives the result. With the flexible method the 172 characteristics explained .82 of the variance in overall word difficulty but only .30, .16, and .19 of the variance in the three dimensions. The reliability of the word scores does not account for the difference, because the scores of all three dimensions agreed at .90 or higher between halves of the training runs.

@@ variance_explained | Table S19 | Proportion of Variance Explained by the 172 Word Characteristics in Words Not Used for Fitting | Linear: ridge regression. Flexible: gradient-boosted regression trees. Each morphological family was predicted by a model fitted to other families.

Table S19 also shows why we rely on the relative acquisition point here. On the acquisition point the characteristics appear to explain more of the first two dimensions, but the word scores of those dimensions are correlated with overall word difficulty, and the characteristics explain word difficulty well.

No single characteristic stood out. The largest correlation with the first dimension was .25, for the number of films and television programs in which a word occurs, a measure closely related to frequency. The largest for the second was .14, for the mean frequency of a word's three-letter sequences, and the largest for the third was .15, for the consistency of the rime. The largest correlation with overall word difficulty, in contrast, was .67. When each group of characteristics was left out in turn, the group measuring spelling–sound consistency was missed the most on all three dimensions (losses of .050, .017, and .025 in the linear fit). Ratings of meaning were not missed at all, which is as it should be, since the learners were given no information about meaning.

## S7.5 The Consistency of Parts of Words

Consistency can be measured for units smaller than the word (Treiman et al., 1995). The norms of Chee et al. (2020) give the consistency of each part of a syllable for 6,165 of the 6,309 core words. For each unit we took the strongest of its correlations over four ways of summarizing a word of several syllables (first syllable, last syllable, mean, and least consistent). On these words the consistency of the vowel was correlated .19 with the first dimension, compared with .11 for the OPC of the whole word. For the third dimension the rime was the strongest unit (.15, compared with .06 for the whole word). In each case words with inconsistent units were relatively more difficult for the learners with more of the matching design factor, that is, with background words or with four decoder layers. These correlations are small, and because four summaries were tried for each unit they are somewhat favorable to the smaller units. They nevertheless suggest that measures of smaller units deserve attention in future work.

## S7.6 The Part Left Unexplained Is Not Arbitrary

If most of the interaction is not explained by common word characteristics, it might be a peculiarity of the simulation, with nothing in it that a characteristic of words could ever explain. In that case the score of one word would say nothing about the scores of words that resemble it. Two analyses suggest otherwise.

First, words of the same morphological family had similar scores. The intraclass correlation within families was .51, .45, and .45 for the three dimensions. Second, we predicted each word's score from the mean score of the ten words most similar to it in spelling and sound, leaving out members of its own family. Similarity was measured by the number of letters and the number of phonemes that must be changed to turn one word into the other, each relative to length. The predicted and observed scores were correlated .48, .38, and .40. When the scores of whole families were exchanged at random, the correlation was .02. Because the learners had no access to meaning, the resemblance among related words can only reflect shared letters and sounds.

## S7.7 Could the Analysis Conceal an Explanation?

A characteristic might also seem to explain little because the analysis had divided its effect among several dimensions. To examine this possibility, we predicted all seven contrasts of the design (Table S15) from the 172 characteristics with the flexible method and added the variance explained. This total does not depend on how the dimensions are rotated. It amounted to .24 of the interaction sum of squares, or about a quarter of its systematic part, which is the figure given in the article. Nor did a few extreme words determine the result. When the word effects were replaced with their ranks, the variance explained in the contrasts for the three design factors was .34, .19, and .18, compared with .30, .18, and .18 before.

## S7.8 Two Parts of the Acquisition Point

The acquisition point is the sum of two parts: the point at which a word was first read correctly and the amount of later training during which it was misread. The second part averaged 1.4 doublings, and the two parts were only weakly correlated over all records (.18). We therefore repeated the analysis on each part separately, using ranks within each training run as for the relative acquisition point.

Both parts showed a reliable learner-by-word interaction (reliabilities of .91 or higher for the contrasts of the three design factors), but the interactions were different. For breadth of word exposure, the word effects in first correct reading and in later misreading were nearly uncorrelated (.06), and for encoder and decoder depth they were negatively correlated (−.31 and −.34). For breadth of exposure, moreover, the 172 characteristics explained .48 of the variance in first correct reading and only .10 of the variance in later misreading. The familiar characteristics of words thus appear to say more about how a word is first read by learners who differ in experience than about whether it is read reliably afterward. This pattern did not extend to encoder depth, for which later misreading was the better explained of the two (.33 compared with .22), and it should be regarded as tentative.

## S7.9 Limits of These Analyses

Three limits should be kept in mind. All of them used a single set of random numbers and no more than three divisions of the families into parts. The flexible method decided when to stop adding trees by consulting a random 15% of the words to which it was being fitted, which may have included relatives of the others; the words on which it was evaluated never did. And ratings by people were missing for many words, which may understate what those characteristics could explain.

# References

Atkinson, K., & Titze, B. (2020). *VarCon: Variant conversion info* (Version 2020.12.07) [Data set]. https://wordlist.aspell.net/varcon-readme/

Authors. (2026). *BRIDGE* (Version 32b66a4) [Computer software]. Anonymous GitHub. https://anonymous.4open.science/r/BRIDGE-SSR-2028/

Balota, D. A., Yap, M. J., Hutchison, K. A., Cortese, M. J., Kessler, B., Loftis, B., Neely, J. H., Nelson, D. L., Simpson, G. B., & Treiman, R. (2007). The English Lexicon Project. *Behavior Research Methods, 39*(3), 445–459. https://doi.org/10.3758/BF03193014

Brysbaert, M., & New, B. (2009). Moving beyond Kučera and Francis: A critical evaluation of current word frequency norms and the introduction of a new and improved word frequency measure for American English. *Behavior Research Methods, 41*(4), 977–990. https://doi.org/10.3758/BRM.41.4.977

Chee, Q. W., Chow, K. J., Yap, M. J., & Goh, W. D. (2020). Consistency norms for 37,677 English words. *Behavior Research Methods, 52*, 2535–2555. https://doi.org/10.3758/s13428-020-01391-7

Compton, D. L., Rueckl, J. G., Steacy, L. M., Siegelman, N., Edwards, A. A., Petscher, Y., Patton-Terry, N., Cooper Borkenhagen, M. J., & Starke, C. (2026). The developmental English Lexicon Project (d-ELP): Continuous word reading difficulty estimates of the 9,961 most frequently printed English words for US children. *Behavior Research Methods, 58*(12), Article 342. https://doi.org/10.3758/s13428-026-03222-7

Gavish, M., & Donoho, D. L. (2017). Optimal shrinkage of singular values. *IEEE Transactions on Information Theory, 63*(4), 2137–2152. https://doi.org/10.1109/TIT.2017.2653801

Gollob, H. F. (1968). A statistical model which combines features of factor analytic and analysis of variance techniques. *Psychometrika, 33*(1), 73–115. https://doi.org/10.1007/BF02289676

Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. *Psychometrika, 30*(2), 179–185. https://doi.org/10.1007/BF02289447

Korochkina, M., Marelli, M., Brysbaert, M., & Rastle, K. (2024). The Children and Young People's Books Lexicon (CYP-LEX): A large-scale lexical database of books read by children and young people in the United Kingdom. *Quarterly Journal of Experimental Psychology, 77*(12), 2418–2438. https://doi.org/10.1177/17470218241229694

Schmalz, X., Rueckl, J. G., & Siegelman, N. (2026). How we should measure orthographic depth: Or should we? *Psychonomic Bulletin & Review, 33*(1), Article 45. https://doi.org/10.3758/s13423-025-02831-1

Seidenberg, M. S., & McClelland, J. L. (1989). A distributed, developmental model of word recognition and naming. *Psychological Review, 96*(4), 523–568. https://doi.org/10.1037/0033-295X.96.4.523

Treiman, R., Mullennix, J., Bijeljac-Babic, R., & Richmond-Welty, E. D. (1995). The special role of rimes in the description, use, and acquisition of English orthography. *Journal of Experimental Psychology: General, 124*(2), 107–136. https://doi.org/10.1037/0096-3445.124.2.107

Tucker, L. R. (1951). *A method for synthesis of factor analysis studies* (Personnel Research Section Report No. 984). Department of the Army.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In I. Guyon, U. von Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, & R. Garnett (Eds.), *Advances in neural information processing systems* (Vol. 30, pp. 5998–6008). Curran Associates.
