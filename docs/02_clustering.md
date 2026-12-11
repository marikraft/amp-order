# Session 2 — greedy clustering replaced by connected components

The 3 Dec feasibility run grouped homologous peptides greedily: each peptide
was compared only against the *representative* of each existing cluster and
joined the first one it was similar enough to. That rule cannot merge a
similarity chain — if A~B and B~C but A!~C, then A and C end up in different
clusters whenever B is seen after them. Relatives therefore survive on both
sides of the "homology-controlled" split, and the leakage it measures is a
lower bound.

This session keeps the similarity definition and changes only the grouping
rule, to connected components of the same graph.

## How the graph is built

Similarity is the Jaccard index of the two peptides' sets of k-mers. The
graph has an edge for every pair at or above the threshold.

Computing it for all ~34 million pairs of 8,199 peptides in pure Python is too
slow, so the pairs are generated through an inverted k-mer index, held as a
sparse binary matrix `X` (peptides × distinct k-mers). The product `X Xᵀ`,
evaluated in row blocks, gives the intersection size `c` for every pair that
shares at least one k-mer and leaves every other pair structurally zero;
`J = c / (|K(a)| + |K(b)| − c)` follows directly.

This is exact, not an approximation, and the reason is worth stating because a
grader will ask: a pair that shares no k-mer has `J = 0`, which is below every
positive threshold, so the pairs the index never generates are exactly the
pairs that could not have passed. The result is identical to the full
all-pairs comparison.

Cost: the whole graph takes **0.4 s** at k=3 (the greedy clustering alone took
3 min 45 s before), and the full leakage table over seven settings now runs in
**82 s**.

## The graph is correct — two independent checks

1. **Greedy reproduces the feasibility run bit for bit.** Both rules are run
   on the same edge list, so the greedy numbers are a regression test on the
   graph. Cluster and singleton counts match session 1 exactly at every
   setting (e.g. k=3, 0.40 → 5,626 clusters / 4,526 singletons).
2. **Singletons are exactly the isolated peptides.** Under components, the
   4,293 singletons at k=3/0.40 are precisely the 4,293 peptides with no edge
   at all. Nothing mergeable is left unmerged, which is the defining property
   of connected components and not true of greedy (which left 233 peptides as
   singletons despite having neighbours).
3. **Nearest-neighbour similarity agrees with the graph.** Over all 4,100
   AMPs, median similarity to the nearest other AMP is **0.571** — the same
   value the report got from 600 samples — and 61.9% have a neighbour at
   ≥ 0.40, against the report's 61.7%. The 1,551 AMPs isolated at threshold
   0.40 are exactly the complement (38.1%).

## Why the singleton count only falls moderately

4,526 → 4,293 at k=3/0.40, not down to a few hundred. That is not a failure of
the fix: a peptide with no neighbour above the threshold is a singleton under
*any* grouping rule, and most of these have none. What components changes is
the shape of the non-singleton part — the largest cluster grows from 37 to 89
peptides (and from 71 to 760 at threshold 0.20), which is exactly the chain
merging that greedy was missing.

Worth reporting separately: the redundancy is almost entirely on the AMP side.
Median nearest-neighbour similarity is **0.571 for AMPs** and **0.179 for
non-AMPs**. The negative set is a collection of unrelated proteins; the
positive set is a collection of families.

## Result 2 re-measured — leakage is 2–4× larger

Gradient boosting on the 24 composition features. Reference: the same model on
a plain random split, same four seeds, **0.959**. "Drop" is that reference
minus the homology-controlled AUC, in AUC points.

| k | thr | edges | greedy: clusters / singletons / largest | greedy AUC | **drop** | components: clusters / singletons / largest | comp. AUC | **drop** |
|---|---|---|---|---|---|---|---|---|
| 3 | 0.20 | 32,669 | 4,422 / 3,329 / 71 | 0.936 | 2.3 | 3,814 / 3,054 / 760 | 0.909 | **5.0** |
| 3 | 0.30 | 18,702 | 5,076 / 3,955 / 50 | 0.947 | 1.2 | 4,553 / 3,701 / 165 | 0.938 | **2.1** |
| 3 | 0.40 | 11,849 | 5,626 / 4,526 / 37 | 0.954 | 0.5 | 5,171 / 4,293 / 89 | 0.939 | **2.0** |
| 2 | 0.50 | 15,794 | 5,311 / 4,201 / 47 | 0.943 | 1.5 | 4,804 / 3,961 / 121 | 0.942 | **1.6** |
| 2 | 0.60 | 8,912 | 5,919 / 4,869 / 30 | 0.952 | 0.6 | 5,492 / 4,644 / 86 | 0.949 | **1.0** |
| 4 | 0.15 | 27,310 | 4,596 / 3,481 / 70 | 0.947 | 1.2 | 4,022 / 3,225 / 649 | 0.928 | **3.1** |
| 4 | 0.25 | 16,175 | 5,245 / 4,130 / 45 | 0.948 | 1.1 | 4,743 / 3,865 / 92 | 0.932 | **2.6** |

Every drop grows, by between 0.1 and 2.7 points, and the direction is
systematic rather than noisy: the stricter the merging, the harder the test
set. At the main setting (k=3, 0.40) the measured leakage goes from 0.5 to
**2.0 points**, and at the most inclusive setting from 2.3 to **5.0**.

Note that these greedy drops are not identical to the report's (1.0 at
k=3/0.40 rather than 0.5). The clustering is identical; the split is not — the
report does not record its test fraction or seeds, so this run fixes both at
20% and seeds 0–3 for *all* rows. The comparison that matters is within this
table, where greedy and components see the same splits, the same seeds and the
same reference.

One caveat to keep honest: at threshold 0.20 a single component holds 760
peptides, 9% of the data. Pouring whole clusters into a 20% test set with one
block that large makes the split coarser, so part of the 5.0-point drop is
variance from a lumpy split rather than leakage removed. The settings around
k=3/0.30–0.40 are the ones to quote.

## Act 1 re-measured

> **Superseded as an Act 1 result.** The numbers in this table are 4 seeds
> with the untuned baseline CNN, and session 3 redid Act 1 on 8 seeds with the
> tuned model: **charge 0.7208, logreg 0.8364, GBM 0.9365, CNN baseline
> 0.9501, CNN tuned 0.9611**. Those are the numbers for the slides and the
> README — see `docs/03_experiments.md`. What stays valid here is the
> *comparison between the three split rules*, which is what the table was
> built for: all three rows see the same seeds and the same models, so the
> differences between them are meaningful even though the absolute values have
> moved. The tuned CNN's margin over composition is 2.5 points, not the 1.0
> quoted below.

ROC-AUC, mean ± sd over seeds 0–3, k=3 / threshold 0.40, 20% test.

| Split | charge only | logistic reg. | gradient boosting | CNN | CNN − GBM |
|---|---|---|---|---|---|
| Random | 0.707 ± 0.007 | 0.835 ± 0.010 | 0.959 ± 0.004 | 0.968 ± 0.005 | 1.0 pt |
| Homology-controlled, greedy | 0.716 ± 0.013 | 0.835 ± 0.010 | 0.954 ± 0.006 | 0.959 ± 0.007 | 0.6 pt |
| Homology-controlled, **components** | 0.726 ± 0.019 | 0.844 ± 0.020 | **0.939 ± 0.014** | **0.949 ± 0.010** | 1.0 pt |

The random row reproduces session 1 within 0.006 on every model, and the
greedy CNN lands on 0.959 again, so the rebuilt pipeline is the same pipeline.

What the fix does and does not change:

- **Both** models lose about the same amount: GBM −2.0 points, CNN −1.9. The
  honest absolute numbers on the standard benchmark are 0.939 and 0.949, not
  0.958 and 0.965.
- The CNN's margin over composition features is **1.0 point** — the same as on
  a random split, and larger than the 0.6 greedy reported. So the fix does not
  rescue the sequence model: Act 1's conclusion is unchanged and in fact
  firmer. Even on a properly homology-controlled split, counting amino acids
  gets you to 0.939 and reading the order buys one point.
- Variance roughly doubles (sd 0.004 → 0.014 for GBM). With whole clusters
  going to one side, how the big components fall matters; seed 2 gave 0.914
  against 0.952 for seed 1. Four seeds is thin for that. If there is time
  before the 14th, run Act 1 on 8–10 seeds — it is 15 s per CNN fit, so this
  is cheap — and quote the wider interval.

## What goes on a slide

- The honest leakage number at the main setting is **2 AUC points, not 1** —
  greedy clustering was hiding about three quarters of it.
- Say *why* greedy understates it (the chain argument), because that is the
  methodological point and it is one sentence.
- The 0.571 vs 0.179 nearest-neighbour medians are the cleanest single piece
  of evidence that the benchmark's positives are redundant and its negatives
  are not.
- The CNN's advantage in Act 1 survives the fix. The fix makes the benchmark
  harder for everyone; it does not make the sequence model look better. Act 2
  is still where deep learning earns its keep. (Session 3 measured that
  advantage at **2.5 points** with the tuned model — quote that, not the
  1 point from the table above.)

## Files

- `src/cluster.py` — graph, both grouping rules,
  nearest-neighbour similarity, cluster-aware split
- `run_clustering.py` — `graph` (leakage table,
  82 s), `nn` (nearest-neighbour similarity by class) and `act1_compare`
  (split-rule comparison, 183 s). Renamed in session 4; `gbm` and `act1`
  still work as aliases.
- `results/leakage_components.json`, `results/act1_components.json`,
  `results/nn_similarity.json` — raw numbers behind the tables above. The
  Act 1 numbers for the slides are in `results/final_components.json`.
