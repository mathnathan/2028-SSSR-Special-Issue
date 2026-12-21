# Repo files rebuilt from the session log of 13 to 20 December 2026

Each file sits at its path in the repo. `probes/` is ignored by git there, so copy the folders in by hand.

| Files | State |
|---|---|
| `probes/rq3_joint_check/*.py` (10 scripts) | Word for word. `joint_r2.py` and `chee_ladder.py` include the one later edit the session made to each. |
| `probes/figure_measures/relabel_data_figures.py` | Word for word. |
| `probes/manuscript_review_2026-12-14/build_page.py`, `front.py`, `make_analytic.py`, `page_template.html` | Word for word, with every later edit the session made applied in order. |
| `probes/manuscript_review_2026-12-14/comments.txt` | As the session printed it: the 23 co-authors' comments. |
| `probes/manuscript_review_2026-12-14/out/analytic.json` | Made again by running `make_analytic.py`. Its word count before the changes reads 0, because the numbered manuscript text is not in the log. |
| `probes/manuscript_review_2026-12-14/out/` other five files | Rebuilt from what the session printed of them. Revised text of each section: complete (the audit's reference entries are cut at 260 characters). Items: headings complete, bodies mostly missing. |
| `figures-display-copies/` | The pictures as the session viewed them, about 2,500 pixels wide, smaller than the files on the desktop. Figure 1 is cut from a screenshot. Two carry the old labels. |

The rebuilt review page is `../SSR_review.html`. The summary of the 20 December analysis is `../SUMMARY.md`. Only the review page scripts were run, to rebuild that page; the analysis scripts were only parsed.
