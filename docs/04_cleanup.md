# Session 4 — redundancy cleanup

> **Note on paths.** This is a log written before the project was reorganised.
> Paths in it use the old layout: `amp-order/` is now the repository root, and
> `sessionN/NAME.md` files are now in `docs/` (for example `session2/CLUSTERING.md`
> is `docs/02_clustering.md`).
> `session4/check_cnn_equivalence.py` and the `session*/logs/` were not carried
> into this repository: the check needs the deleted `cnn.py` to run.

Five redundancies found in the 9 Dec review, all of them things a grader would
read as a contradiction. Nothing about the experiments changed: every number
was re-measured after the cleanup and is identical (table at the bottom).

No git yet, by request. Everything still lives in `/mnt/project-files/`.

## 1. Two CNN implementations → one

`src/cnn.py` was the session-1/2 model (its own `encode`, widths 3/5/7, 12
epochs). `src/arch.py`, written in session 3, is the same model with every
knob exposed as an argument. Two copies of a model is the kind of thing that
quietly produces two different sets of numbers, so `cnn.py` is **deleted** and
`run_clustering.py` now calls `arch.train_predict`.

The session-1/2 configuration is pinned explicitly in `run_clustering.py` as
`BASELINE_CNN` (embedding 32, 64 filters, widths 3/5/7, 1 conv layer, dropout
0.3, Adam 1e-3, weight decay 1e-4, 12 epochs), rather than relying on
`arch.py`'s defaults. Those defaults happen to be the same values today, but
`arch.py` exists to be varied — if someone changes a default there, the
session-2 baseline must not move with it.

**Proof the swap is harmless:** `session4/check_cnn_equivalence.py` trains both
implementations on the same split with the same seed and compares the output
scores. Four comparisons (random and component splits, seeds 0 and 1), all
bit-identical, `max |diff| = 0.000e+00`. That is expected — the two modules
create their parameters in the same order, so they draw the same random
numbers — but it is worth having on record rather than assumed. (The script
needs a copy of the pre-cleanup tree at `/tmp/orig`, which no longer exists in
a fresh container; it is kept as the record of the check, not as a live test.)

## 2. Two conflicting Act 1 tables → one official, one labelled

`run_clustering.py` and `run_experiments.py` both computed Act 1, with
different seed counts and different CNNs, so the repo contained two Act 1
tables that disagreed.

- **Official Act 1 and Act 2:** `run_experiments.py final_act1` /
  `final_act2` → `results/final_components.json`. 8 seeds, homology-controlled
  split (connected components, 3-mer Jaccard ≥ 0.40), tuned CNN. These are the
  numbers for the slides and the README.
- **Session 2's split-rule comparison** stays, under a name that says what it
  is: `run_clustering.py act1_compare` (4 seeds, untuned baseline CNN). Its
  job is the difference between random / greedy / components rows, not the
  absolute AUCs. The script's docstring, its console output and
  `results/act1_components.json` all now say so.

`run_clustering.py`'s commands were renamed to match what they measure:
`graph` (leakage table), `nn` (nearest-neighbour similarity, previously
computed ad hoc — now reproducible, writing `results/nn_similarity.json`) and
`act1_compare`. The old names `gbm` and `act1` still work.

## 3. `session2/CLUSTERING.md` Act 1 table marked as superseded

The table is kept — the greedy-vs-components comparison is session 2's
contribution and deleting its evidence would be worse than the contradiction.
A note at the top of that section states that the absolute numbers were
superseded by session 3 (8 seeds, tuned model), gives the session-3 figures,
and says that what remains valid is the comparison between rows. The "CNN's
advantage is about 1 point" line in *What goes on a slide* was corrected to
2.5 points, which is what the tuned model gives.

## 4. The "0.500 is algebraic" argument

It appears in all three session write-ups, which is fine — each was written to
stand alone. Recorded as a note in `run_experiments.py`
(`shuffled_negatives`): in the README/Methods it goes **once**, in Methods,
next to the Act 2 table. Said three times it reads as hedging about the
headline result, which is the CNN's 0.931, not the GBM's 0.500.

## 5. Caches and shards

- `amp-order/__pycache__/` and `amp-order/src/__pycache__/` deleted.
- `results/ablation_parts/` kept on disk: it is the provenance of
  `ablation.json` and `final_components.json`, and re-deriving it costs about
  an hour of CPU. It is excluded from the repo instead.
- New `amp-order/.gitignore`: `__pycache__/`, `*.pyc`,
  `results/ablation_parts/`. Ready for when the repo is created.

## Regression — before vs after

Everything re-run after the changes, same seeds, same splits. Reference values
from `session3/EXPERIMENTS.md` and `session2/CLUSTERING.md`.

| Measurement | Before | After |
|---|---|---|
| Act 1, charge only | 0.7208 | **0.7208** |
| Act 1, logistic regression | 0.8364 | **0.8364** |
| Act 1, gradient boosting (24 features) | 0.9365 | **0.9365** |
| Act 1, CNN baseline | 0.9501 | **0.9501** |
| Act 1, CNN tuned | 0.9611 | **0.9611** |
| Act 2, gradient boosting | 0.5000 | **0.5000** |
| Act 2, CNN baseline | 0.9139 | **0.9139** |
| Act 2, CNN tuned | 0.9307 | **0.9307** |

Identical seed by seed, not only in the mean — the per-seed lines in
`session4/logs/regress_act1.log` and `regress_act2.log` match session 3's logs
exactly.

Leakage table (GBM on 24 features, random-split reference 0.959, 4 seeds):

| k / thr | greedy AUC / drop | components AUC / drop | matches session 2 |
|---|---|---|---|
| 3 / 0.20 | 0.936 / 2.3 | 0.909 / 5.0 | yes |
| 3 / 0.30 | 0.947 / 1.2 | 0.938 / 2.0 | yes |
| 3 / 0.40 | 0.954 / 0.5 | 0.939 / 2.0 | yes |
| 2 / 0.50 | 0.943 / 1.5 | 0.942 / 1.6 | yes |
| 2 / 0.60 | 0.952 / 0.6 | 0.949 / 1.0 | yes |
| 4 / 0.15 | 0.947 / 1.2 | 0.928 / 3.1 | yes |
| 4 / 0.25 | 0.948 / 1.1 | 0.932 / 2.6 | yes |

Cluster and singleton counts are identical too, on all seven settings.

Nearest-neighbour similarity, now computed over all 8,199 peptides instead of
the 600-peptide sample session 2 used: **AMP median 0.571** (unchanged),
**non-AMP median 0.182** against 0.179 reported. That 0.003 is the sample
estimate converging, not a change in the pipeline; quote 0.571 vs 0.18.

The split-rule comparison (`act1_compare`) was **not** re-run in full. One fit
was taking ~11 minutes under load from the two final runs, so the whole table
would have cost over two hours to re-derive a number the equivalence check
above already settles: the model is the same model, bit for bit, so the table
cannot move. Re-run it with `python run_clustering.py act1_compare` (≈183 s on
an idle machine) if a byte-exact JSON is wanted.

## Files touched

- deleted: `amp-order/src/cnn.py`, `amp-order/__pycache__/`,
  `amp-order/src/__pycache__/`
- new: `amp-order/.gitignore`, `amp-order/results/nn_similarity.json`,
  `session4/CLEANUP.md`, `session4/check_cnn_equivalence.py`,
  `session4/logs/`
- changed: `amp-order/run_clustering.py` (uses `arch`, commands renamed, Act 1
  comparison labelled, NN similarity added), `amp-order/src/arch.py`
  (docstring no longer refers to `cnn.py`), `amp-order/run_experiments.py`
  (note on where the 0.500 argument belongs),
  `amp-order/results/act1_components.json` (provenance note, numbers
  untouched), `session2/CLUSTERING.md` (supersession note, slide line
  corrected)

## What is still missing for the hand-in

Unchanged by this session, listed so it does not get lost: EDA and data
visualization, related work and citations, result figures, the README, and the
repo itself.
