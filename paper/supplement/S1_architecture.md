# Supplement S1 (part): the architecture figure

![](figureS1_architecture.png){width="6.5in"}

**Figure S1.** The BRIDGE pathway from print to sound, as trained in this study. The letters of a printed word (here, *mint*) enter the orthographic encoder as one token each. The mixing layer condenses the encoded letters into an embedding of four vectors, whatever the word's length, and the phonological decoder reads the word only through that embedding. The decoder produces the pronunciation one phoneme at a time, given the phonemes that precede it, and each phoneme is produced as a pattern of 31 binary articulatory features (shown for /m/). Bars inside a component are its layers. The encoder and the decoder each had two layers (solid bars) or four (solid and dashed bars), and these two depths were two of the three ways in which the learners differed. All other settings were the same for every learner.

<!-- Drawn by probes/figure_architecture/draw_architecture.py. Facts from docs/bridge.md, Part 1
     (BRIDGE at the commit the study used) and configs/base.yaml. Also saved as PDF and EPS. -->
