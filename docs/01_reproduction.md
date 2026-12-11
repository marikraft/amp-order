# Reproduction of the 3 Dec feasibility run

The pipeline was rewritten from scratch out of the description in `REPORT.md`;
the original code was not available. Exact digit-for-digit agreement is therefore
not expected. Tolerance used below: ±0.01 ROC-AUC.

Run: 3 Dec 2026, 2 CPU threads, total wall time 3 min 55 s (report: 4 min).

## Data

| Quantity | Report | Reproduced | |
|---|---|---|---|
| Sequences after filtering | 8,199 | 8,199 | exact |
| Dropped | 147 | 147 | exact |
| AMP / non-AMP | 4,100 / 4,099 | 4,100 / 4,099 | exact |
| Median length AMP / non-AMP | 25 / 27 | 25 / 27 | exact |
| Exact sequences shared between classes | 0 | 0 | exact |

## Act 1 — standard benchmark, ROC-AUC over 4 seeds

| Split | Model | Report | Reproduced | Δ |
|---|---|---|---|---|
| Random | net charge only | 0.721 | 0.713 ± 0.015 | −0.008 |
| Random | logistic regression | 0.835 | 0.837 ± 0.006 | +0.002 |
| Random | gradient boosting | 0.958 | 0.957 ± 0.001 | −0.001 |
| Random | CNN | 0.965 | 0.968 ± 0.002 | +0.003 |
| Homology-controlled | net charge only | 0.704 | 0.710 ± 0.016 | +0.006 |
| Homology-controlled | logistic regression | 0.835 | 0.835 ± 0.017 | 0.000 |
| Homology-controlled | gradient boosting | 0.945 | 0.943 ± 0.004 | −0.002 |
| Homology-controlled | CNN | 0.956 | 0.959 ± 0.004 | +0.003 |

CNN-over-GBM gap: report 0.7 points (random) and 1.1 (homology-controlled);
reproduced 1.1 and 1.6.

## Act 2 — real AMP vs composition-matched shuffled AMP, 3 seeds

| Model | Report | Reproduced | Δ |
|---|---|---|---|
| Gradient boosting, 24 composition features | 0.500 ± 0.000 | 0.500 ± 0.000 | exact |
| CNN on raw sequence | 0.934 ± 0.006 | 0.937 ± 0.002 | +0.003 |
| Mean absolute feature difference between classes | 0.0 | 0.0 | exact |

Deep-learning advantage: report 43.4 AUC points, reproduced 43.7.

## Clustering (greedy 3-mer Jaccard)

| k | threshold | clusters (report / repro) | singletons (report / repro) |
|---|---|---|---|
| 3 | 0.20 | 4,475 / 4,422 | 3,284 / 3,329 |
| 3 | 0.30 | 5,099 / 5,076 | 3,909 / 3,955 |
| 3 | 0.40 | 5,625 / 5,626 | 4,470 / 4,526 |
| 2 | 0.50 | 5,340 / 5,311 | 4,173 / 4,201 |
| 2 | 0.60 | 5,925 / 5,919 | 4,829 / 4,869 |
| 4 | 0.15 | 4,628 / 4,596 | 3,437 / 3,481 |
| 4 | 0.25 | 5,256 / 5,245 | 4,075 / 4,130 |

Within ~1% throughout. The residual difference is iteration order: the greedy
assignment depends on which sequence is seen first, and the original input order
is not recorded in the report.

## Nearest-neighbour redundancy, 600 sampled AMPs

| 3-mer Jaccard to nearest other AMP | Report | Reproduced |
|---|---|---|
| ≥ 0.3 | 69.2% | 70.2% |
| ≥ 0.4 | 61.7% | 63.0% |
| ≥ 0.5 | 54.5% | 55.3% |
| ≥ 0.7 | 37.0% | 39.2% |
| ≥ 0.9 | 6.8% | 6.0% |
| Median | 0.571 | 0.571 |

Binomial standard error at n = 600 is about 2 percentage points, so every row is
inside sampling noise.

## Verdict

Reproduced. Every ROC-AUC is within 0.008 of the report, well inside the ±0.01
tolerance, and both headline claims hold: composition nearly matches the CNN on
the standard benchmark, and composition collapses to chance once it is matched
by construction while the CNN keeps 0.94.

## Note on the 0.500

The 0.500 ± 0.000 in Act 2 is not an empirical near-chance result. All 24
features are invariant to shuffling, so a peptide and its shuffle have
*identical* feature vectors with opposite labels. Any model on those features is
algebraically forced to a constant prediction. That is the control working as
designed — it certifies that composition carries exactly zero signal in Act 2 —
but the result of the experiment is the CNN's 0.937, not the 0.500.
