# Supplement S4: Statistical details

<!-- Appendix A of the paper, moved here whole on 21 December 2026 (Phase 3). Equations A1 to A4
     are now S1 to S4. The parts still to be added are listed in tasks/SUPPLEMENT_MAP.md. -->

**Model Specification**

The interaction effects are computed from the means over training runs *Ā*~θ*w*~ of each learner-by-word cell by removing the learner and word means:

${\widehat{H}}_{\theta w} = {\underline{A}}_{\theta w} - {\underline{A}}_{\theta \cdot} - {\underline{A}}_{\cdot w} + {\underline{A}}_{\cdot \cdot}$(S1)

where a dot marks the mean over that index. Under independent chance variation, the sum of squares that chance alone contributes to Ĥ has the expected value (*L* − 1)(*W* − 1)σ^2^/*S*, where *L* is the number of learners, *W* the number of words, *S* the number of training runs, and σ^2^ the variance of an acquisition point across training runs. For one random split, *Ā*^(1)^ and *Ā*^(2)^ are the cell means of the two random halves of a learner's training runs, and

$D_{\theta w} = \frac{{\underline{A}}_{\theta w}^{(1)} - {\underline{A}}_{\theta w}^{(2)}}{2}$(S2)

Removing the learner and word means from *D* in the same way gives one chance table *N*, which has the same chance variation as Ĥ and contains no systematic interaction. Each learner's training runs were divided on their own, and the same 1,000 splits served every test. In the singular value decomposition Ĥ = Σ*~k~* σ*~k~u~k~v~k~^T^*, *u~k~* holds the learner weights of dimension *k*, *v~k~* its word scores, and σ*~k~* its size. Dimension *k* met the first condition for retention when

$\sigma_{k}\left( \widehat{H} \right) > q_{.95}\left\lbrack \sigma_{k}(N) \right\rbrack$(S3)

where *q*~.95~ is the 95th percentile over the 1,000 chance tables (Horn, 1965). The second condition used the congruence coefficient (Tucker, 1951), the absolute cosine between the word scores estimated from two random halves of the training runs. For a word characteristic centered over words, x̃, the confirmatory statistic is the absolute correlation between the characteristic and the word scores of the first dimension,

$|r| = \frac{\left| v_{1}^{T}\widetilde{x} \right|}{\|\widetilde{x}\|}$(S4)

which is a correlation because the word scores have a mean of zero and unit length. It was compared with the same statistic in the chance tables and in 2,000 permutations in which whole morphological families were reassigned at random, and it was computed again with overall word difficulty partialled out of both the word scores and the characteristic. The match between the learner weights of the three dimensions and the three design contrasts is the sum of their squared canonical correlations, which was compared with every reassignment of the eight learners to the cells of the design.
