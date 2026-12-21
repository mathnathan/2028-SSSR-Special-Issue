# `probes/`

**The scratch floor. Nothing here is committed and nothing here is precious.**

Reading source gives a hypothesis. Running it gives a result. Only one of those may decide
anything, so when you are about to depend on a behaviour, measure it here first.

Everything except this README is gitignored. Write probes freely, and delete them just as freely.

## The line

**A probe decides *how* to build something. A CLI verb *produces* the number that reaches the
manuscript.**

A probe writes no `.prov.json` and joins to nothing, so a number from one cannot be traced or
made again. That is fine for "is this tensor the shape I think it is" and fatal for anything a
reviewer reads. Two consequences, both hard:

- **Nothing in `probes/` may be imported by `src/lexlearn/`.** If a probe grew something worth
  keeping, move it into the package and give it a test.
- **No manuscript number may come from here.** If a probe produced a number you want to cite,
  that is the signal to write the verb.

## What a good probe looks like

Name the prediction before running it, and name the observation that would refute it. A probe
where every outcome confirms the hypothesis is a demonstration, not a measurement.

```python
"""Does thinning the checkpoint grid by two move acquisition points beyond rounding?

PREDICTION: a single clean flip moves by exactly a quarter of the coarse spacing in size,
up or down. The coarse grid here has 8 checkpoints per doubling, so its spacing is 1 / 8
and the root mean square change over words is near 1 / (4 * 8) = 0.031.

FALSIFIER: a change more than twice that, which would mean words flip more than once
between coarse checkpoints and the coarse grid is too sparse.

CONDITIONS: bridge @ <sha>, torch <version>, RTX 5080, fp32, learner e2d2, seeds 1 to 4,
2,400 core words, 16 checkpoints per doubling thinned to 8.
"""
```

Record the conditions **in the probe**. A number whose device, seed, thread count and input are
unstated is an anecdote.

## The questions the outline still needs a probe for

The outline's "Open items" are the one list of what is still open. A probe that settles one
names the item in its docstring.

Three checks are the `pilot` verb and not probes, because their numbers set the design: sigma,
seed exchangeability and checkpoint resolution.

## Standing questions worth rewriting, not keeping

Some measurements get asked again. Do not preserve the script; rewrite the probe when the
question returns.

- Elapsed time per run and peak GPU memory at the largest configuration.
- Whether a BRIDGE behaviour this repository relies on still holds after a bump. When one
  changes, the finding belongs in `docs/bridge.md` and `tests/test_bridge_contract.py`.
