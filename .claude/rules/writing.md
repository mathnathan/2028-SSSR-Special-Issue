# Writing for this project

This file governs every sentence written in this repo or about it: replies in chat, anything
drafted for the manuscript, documents, pages published as artifacts, figure labels and captions,
commit and pull-request messages, comments and docstrings. It applies to this repo only.

Within this repo it outranks every more general instruction about style, including a user's
own instructions for all their projects. Three habits such instructions commonly ask for give
way here: holding a reply to a fixed number of words, cutting every sentence down to a single
idea, and attaching a definition to each name where the reader's own word would have needed
none. Whatever such instructions say that does not conflict with this file still holds.

## The reader

One reader stands behind all of it: a reading researcher who analyses item-level data. That
reader knows how children learn to read words and how the field studies it. They think in
analysis of variance, regression, crossed random effects for children and words, item response
models, reliability and factor analysis. They have not met matrix analysis, random matrix
theory or machine learning, and they have never seen this repo.

Nathan asks to be written to as that reader, in chat as much as on the page. Prose that works
for a reading researcher is prose he can pass on unchanged, and prose that needs translating
costs him the translation.

## The five rules

<!-- rules:start -->
1. **Write for a reading researcher.** Every example, analogy and intuition comes from their
   work: children, words, tests, items, instruction. If a sentence would puzzle a colleague at
   a reading conference, it is not finished.
2. **Use the field's words and never coin one.** No invented label, no shorthand, no name
   carried out of the code. A word that seems to need a definition is probably the wrong word:
   look for the one the reader already uses. The table in `.claude/rules/writing.md` gives it
   for each part of the analysis.
3. **Carry the analysis in statistical terms; bring the mathematics in as a bridge.** Main
   effects, interaction, residual error, reliability, variance accounted for and dimensions
   tell the story. A mathematical name such as singular value decomposition arrives once,
   after the idea is clear, tied to the nearest thing the reader knows. That is the one place
   a definition belongs.
4. **Develop ideas intuitively; do not list facts.** This is the heart of writing in this
   field. Begin with something the reader already believes. Raise the difficulty it leads to.
   Let each new idea arrive as the answer to a question the reader now has, so that they could
   almost have reached it themselves. Each sentence takes up what the last one left and says
   why the next thing follows.
5. **Give every sentence its place in the story.** A piece tells one story from its first line
   to its last, and each sentence is there because the story needs it at that point. Before
   writing any part, know what the reader has met so far and what this part must leave them
   holding. A term used late was made intuitive early. A sentence that is true but moves the
   story nowhere comes out, and no section reads as if it were written alone and joined on
   afterwards.
<!-- rules:end -->

## What the rules look like in practice

The fault these rules exist to end is a recognisable one. It is a run of short true statements,
each in the project's private vocabulary, with nothing to say why one follows another:

> The seed-split null governs. `H` is double-centred and the null comes from half-differences
> of seed means. Three components clear the 95th percentile on both clocks.

Every statement there is correct and a reading researcher can use none of it. The same content,
developed for that reader, begins with a worry they already have and lets the method arrive as
its answer:

> A researcher who finds that some words are harder for some children than for others must
> first ask whether the same pattern would appear if those children could be tested afresh.
> With children the question cannot be put, because the first testing changes the child. With
> artificial learners it can. Each learner was trained many times over, so we divided its
> training runs at random into two halves and compared them. What the halves share belongs to
> the learner. What differs between them is the chance variation of a single training run, and
> it gives the standard against which every later result is judged.

Three things changed, and they are the things to check in any draft. The words are the
reader's (training runs, chance variation), with no label left over from the code. The method
is motivated before it is described, so the reader knows what it is for. And each sentence
hands something to the next: "the question cannot be put" sets up "with artificial learners it
can".

The manuscript's introduction, as Don Compton rewrote it, is the model for longer pieces
(`paper/manuscript.md` on the branch `wip-paper-draft`, from the first paragraph to "The Present
Study").
It opens on something every reader accepts, that English spelling is quasi-regular. It moves
from there to the observation that some words are hard for some children only, then to the
reason that pattern has resisted study, which is that each child reads each word once. Only
then does it reach artificial learners, which by that point the reader is waiting for. No
paragraph in it could be moved without breaking the one after. Read it before writing anything
longer than a few paragraphs.

## The analysis in the reader's words

The left column is how the code, the outline and the mathematics name a thing. Those names are
identifiers. In prose the middle column carries the meaning, and the left-hand name may follow
it once, in code type or in parentheses, where a reader will need it to find the thing. The
right column is the idea the reader already owns, to be used when building intuition.

The rows are proposals drawn from the manuscript's current wording and from standard
statistics. Nathan and the co-authors amend them; a row they change is changed here. The
co-authors' comments in the manuscript are the best evidence of which words stop this reader.
Where a comment and a row disagree, the comment wins and the row is corrected.

| In the code and the mathematics | Write | The reader's nearest familiar idea |
|---|---|---|
| `A = mu + alpha + beta + H + eps` | a word's acquisition point is the sum of the word's overall difficulty, the learner's overall rate of acquisition, what is particular to that learner with that word, and chance | a two-way analysis of variance with replication; crossed random effects for children and words |
| `alpha` | the learner's overall rate of acquisition | the learner main effect; a child's overall skill |
| `beta` | overall word difficulty | the word main effect; item difficulty |
| `H` | the learner-by-word interaction: the part of a word's difficulty that is particular to one learner | the child-by-item interaction |
| `eps`, `sigma`, noise, noise floor | random variability across training runs of the same learner | residual error; measurement error |
| `config` | a learner, or a learner configuration | a kind of reader, set by experience and makeup |
| `seed`, replicate, `run_id` | a training run; an independent replication of the same learner | retesting a child who kept no memory of the first testing |
| `checkpoint`, examples seen | the amount of training experience | the number of exposures to printed words |
| double centring | removing each learner's mean and each word's mean | computing interaction effects: cell mean, minus row mean, minus column mean, plus grand mean |
| seed-split null | comparing random halves of each learner's training runs | split-half reliability; the reference distribution of a permutation test |
| `rho`, reliability | the share of interaction variance that is systematic | reliability in classical test theory |
| singular value decomposition | finding the few dimensions along which learners differ in which words they find hard | a principal components analysis of the table of interaction effects |
| component, rank | a dimension; the number of dimensions | a factor; the number of factors retained |
| singular value | how much interaction variance a dimension accounts for | an eigenvalue on a scree plot (the squared singular value is the dimension's sum of squares) |
| loading, word pattern, learner pattern | each word's standing on a dimension; each learner's standing on it | factor scores and factor weights |
| null spectrum, Marchenko-Pastur | whether a dimension is larger than chance alone would produce | parallel analysis (Horn, 1965) |
| cosine between halves | agreement between two independent estimates of a dimension | Tucker's congruence coefficient |
| shuffle test | a permutation test | the same |
| alignment | the correlation between a dimension and a word characteristic | a correlation |
| naming (Stage 5b) | interpreting a dimension | interpreting a factor |
| word feature | a word characteristic | an item-level predictor |
| pace | the learner's overall rate of acquisition | the learner main effect |
| stack | leave it out; where it must appear, "runs trained together on one graphics card" | none, and none is needed |

## Words never written

These are checked by `.claude/hooks/writing_check.py` in every chat reply and in every prose
file an agent writes. Code type is exempt, so a column or function may still be named. To add
a ruling, add a row.

An em dash is never written either, in any kind of text, and code type does not excuse it. Use a
comma, a colon, parentheses or a second sentence.

| Word | Write instead | Ruling |
|---|---|---|
| clock | the acquisition point and the relative acquisition point | Nathan, 2026-12-12, for the paper's text and figures; applied here to all prose |
| energy | variance for a share, sum of squares for a raw quantity | Nathan, 2026-12-07; "also known as energy" may appear once in a document |
| onset | the acquisition point | hard rule 12 of `.claude/CLAUDE.md`; allowed only for a syllable's opening consonants |
| tipping point | the acquisition point | hard rule 12 of `.claude/CLAUDE.md` |

## Words that already mean something to this reader

Some ordinary words of machine learning and of this repo are terms of art in reading research.
Use each only in the reader's sense, and find another word for ours.

- **naming**: reading a word aloud. Never "naming a component".
- **decoding**: sounding a printed word out. A network's "decoder" needs its plain description
  beside it.
- **onset**: the consonants before a syllable's vowel.
- **vocabulary**, **word family**, **print exposure**, **orthographic neighborhood**,
  **consistency**: each has a settled definition and a literature. Say exactly how ours was
  measured, or use a different word.
- **feature**: a phonological feature. A property of a word is a word characteristic.

## The manuscript

The paper is connected prose in Donald Compton's register, which the field respects. Each
sentence picks up from the last and carries the reader to the next, and a related idea goes in a
clause of the same sentence. Limits meant for chat, such as one idea to a sentence or a fixed
number of words, are never applied to it.

Nathan ruled this on 21 December 2026, after a draft written to the chat limits read as robotic.
What the register asks for, beyond the five rules:

- **Open with the word that says how the sentence relates to the one before:** As predicted,
  More broadly, Thus, However, Moreover, Whereas, Taken together, From a developmental
  perspective, Of particular theoretical interest.
- **Give a result, then what it suggests**, often in one sentence: "Although the magnitude of the
  association was modest, these findings suggest that".
- **Let the verb carry the caution:** suggest, appear, may, are consistent with. An exploratory
  result is called exploratory where it is reported.
- **Use few colons, semicolons and parentheses.** A statistic may sit in parentheses. An idea may
  not.
- **Never flatten a co-author's sentence into a shorter one.** Keep it, or cut a whole sentence
  whose idea is said elsewhere. The fifth rule removes a sentence that repeats another. It never
  removes the words that connect.

A passage from a draft of the abstract shows the register:

> As predicted, spelling-sound consistency was correlated with the primary dimension, although
> modestly (*r* = .25), and broader word exposure made inconsistent words relatively more
> difficult to acquire. More broadly, exploratory analyses suggested that the word
> characteristics that explain most of overall word difficulty explain only about a quarter of
> this interaction, pointing to structure that current word-level measures do not yet capture.

The same content written to the chat limits is what the ruling rejected:

> Spelling-sound consistency was modestly correlated with the primary dimension (*r* = .25).
> Broader word exposure made inconsistent words relatively harder. In exploratory analyses,
> standard word characteristics explained most of overall word difficulty but only about a
> quarter of the interaction.

In the first passage the opening ties the result to the prediction, "although modestly"
qualifies it inside the sentence, "More broadly" joins the second finding to the first, and the
closing clause says what the finding points to.

## How the rules meet each kind of writing

**Chat with Nathan.** The answer comes first, and the reasoning follows as connected prose in
full sentences. A reply is made shorter by saying fewer things, never by compressing the
sentences that remain. A sentence may carry an idea together with its reason. A repo name
appears after the thing has been said in the reader's words.

**The manuscript, documents and artifacts.** All five rules apply in full, and the manuscript
and its supplement follow "The manuscript" above as well. Before drafting or
revising a section, read the sections on either side of it, and check that every term it uses
has already been met.

**Comments, docstrings and commit messages.** Rules 1 to 3 apply: the statistical name for a
quantity, no invented label, the mathematical name only as a bridge. Rules 4 and 5 apply to
anything of paragraph length. Existing identifiers such as `cross_clock_*` are named as they
are.

## Before sending anything

Read it as the reader would, and ask five questions. Would a reading researcher follow every
sentence without stopping? Is there a word here that I or the code made up? Does each sentence
grow out of the one before? Could I say what each sentence does for the story, and would the
story miss it if it were gone? Has every term already been met by the time it is used?

## How this is enforced

`.claude/hooks/writing_check.py` runs from `.claude/settings.json` at three moments. When a
prompt arrives it prints the five rules and the first paragraph of "The manuscript", so they are
in view on every turn. When a prose file is written it lists any word from the table of words
never written, and any em dash. When a turn ends it does the same for the reply. It warns and
never blocks: Nathan sees the warning, and the wording it names is put right. A hook can check
words. It cannot check whether prose tells a story, so rules 4 and 5 rest on the five questions
above.
