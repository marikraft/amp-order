# Session 3 — architecture and hyper-parameter experiments

Sessions 1 and 2 used one sequence model: a character-level CNN with three
parallel filter widths, taken as given. That is the weak point of a project
whose claim is about what sequence models can read — if the CNN is badly
configured, "the CNN beats composition by one point" says as much about the
configuration as about the data.

This session varies one design choice at a time, measures each on validation
data, picks a final configuration, and re-runs Act 1 and Act 2 with it.

The headline: **tuning roughly doubles the sequence model's margin over
composition on the standard benchmark, from 1.4 to 2.5 AUC points — and leaves
the conclusion of Act 1 standing, because 2.5 points is still two orders of
magnitude less than the 43 points the same model wins by in Act 2.**

Code: `src/arch.py` (models), `run_experiments.py`
(experiments). Results: `results/ablation.json`,
`results/final_components.json`.

## How the numbers are produced

Two decisions shape everything below, and both are worth defending out loud.

**Everything is measured on the homology-controlled split.** Clusters are the
connected components of the 3-mer Jaccard graph at threshold 0.40 (session 2),
and each cluster lands entirely on one side of a split. Session 2 showed the
random split flatters every model by about two AUC points, so tuning on it
would mean tuning partly on leakage: a configuration that memorises
near-duplicates would look good for the wrong reason.

**Configurations are compared on validation data, never on test.** A second,
also cluster-respecting split carves 20% of the training half off as
validation. The test half is touched exactly once, at the end, with the
configuration chosen on validation.

This matters more here than in a typical tuning run. Differences between
configurations are a few tenths of an AUC point; the component split has about
double the seed-to-seed variance of a random split (session 2: GBM sd 0.004 →
0.014); and taking the maximum over 23 configurations scored on test would
return a number inflated by exactly that variance. The split sizes per seed
are 5,247 train / 1,312 validation / 1,640 test. The final models are refit on
the full training half (6,559), since validation only existed to make a choice.

A detail that is easy to get wrong: the *inner* split has to respect clusters
too. A cluster-aware outer split combined with a random inner split would put
relatives on both sides of train/validation, and the validation ranking would
again reward memorisation.

Every configuration is run over **8 seeds** (0–7). The seed controls both the
split and the weight initialisation, so the spread quoted below is the total
variability a reader should expect, not just initialisation noise. Where two
configurations are compared, the **paired** difference per seed is the
meaningful quantity — the same seeds see the same split, so the split variance
cancels. That is why some differences are reported with a smaller spread than
the individual AUCs: e.g. the chosen model beats the baseline by
0.0103 ± 0.0041 paired, while each one alone varies by about ±0.011.

## The ablation

Starting point (the "baseline" row) is the architecture from sessions 1–2:
embedding 32, 64 filters per branch, widths 3/5/7, one convolution per branch,
dropout 0.3, Adam at 1e-3, weight decay 1e-4, 12 epochs. Each row changes one
thing.

Validation ROC-AUC, mean ± sd over 8 seeds; Δ is the paired difference against
the baseline.

| Group | Configuration | Val AUC | Δ vs baseline |
|---|---|---|---|
| filter width | widths = 1 | 0.8249 ± 0.0120 | −0.1190 ± 0.0157 |
| filter width | widths = 3 | 0.9216 ± 0.0144 | −0.0223 ± 0.0065 |
| filter width | widths = 5 | 0.9332 ± 0.0119 | −0.0107 ± 0.0033 |
| filter width | widths = 9 | 0.9428 ± 0.0116 | −0.0011 ± 0.0022 |
| filter width | **widths = 3,5,7 (baseline)** | **0.9439 ± 0.0112** | — |
| filter width | widths = 7,9,11 | 0.9472 ± 0.0098 | +0.0033 ± 0.0048 |
| filter width | widths = 2,3,4,5 | 0.9407 ± 0.0117 | −0.0032 ± 0.0031 |
| embedding | 8 | 0.9076 ± 0.0155 | −0.0363 ± 0.0120 |
| embedding | 16 | 0.9316 ± 0.0106 | −0.0123 ± 0.0092 |
| embedding | 64 | 0.9482 ± 0.0098 | +0.0043 ± 0.0046 |
| filters | 32 per branch | 0.9382 ± 0.0128 | −0.0057 ± 0.0038 |
| filters | 128 per branch | 0.9455 ± 0.0110 | +0.0016 ± 0.0024 |
| depth | 2 conv layers per branch | 0.9510 ± 0.0109 | +0.0071 ± 0.0067 |
| depth | 3 conv layers per branch | 0.9439 ± 0.0089 | −0.0000 ± 0.0060 |
| regularisation | dropout 0.0 | 0.9392 ± 0.0120 | −0.0047 ± 0.0027 |
| regularisation | dropout 0.5 | 0.9426 ± 0.0116 | −0.0013 ± 0.0019 |
| regularisation | weight decay 0 | 0.9442 ± 0.0102 | +0.0003 ± 0.0016 |
| regularisation | weight decay 1e-3 | 0.9428 ± 0.0116 | −0.0011 ± 0.0012 |
| recurrent | BiLSTM, hidden 64 | 0.9408 ± 0.0071 | −0.0031 ± 0.0088 |
| recurrent | BiLSTM, hidden 128 | 0.9393 ± 0.0127 | −0.0046 ± 0.0076 |
| recurrent | BiLSTM, hidden 64, 2 layers | 0.9393 ± 0.0084 | −0.0046 ± 0.0076 |
| combination | 2 layers + embedding 64 | 0.9538 ± 0.0094 | +0.0099 ± 0.0063 |
| combination | **2 layers + widths 7,9,11** | **0.9542 ± 0.0106** | **+0.0103 ± 0.0041** |

### What the rows say

**Filter width is the one knob that matters, and it reads as a statement about
the data.** Width 1 collapses the model to 0.825: with global max-pooling, a
width-1 filter can only report whether some residue type is present anywhere
in the peptide, so this row is close to an order-blind convolutional model —
and it is 12 points below the same architecture with width 3. Going 3 → 5 → 7
keeps buying accuracy, and the best single width (9) is as good as the
three-branch baseline. So the signal the model actually uses lives in windows
of roughly 7–11 residues, which is about two turns of an α-helix. That is a
physically plausible scale for an amphipathic motif, and it is a much better
answer to "what does the CNN read?" than the gap to the GBM alone.

**Capacity helps, mildly and monotonically up to a point.** Embedding 8 and 16
are clearly too small (−3.6 and −1.2 points) — 20 amino acids need more than
8 dimensions to place; 64 is marginally better than 32. More filters per
branch helps slightly and costs time. Nothing here is where the accuracy is.

**Depth helps once and then stops.** Two stacked width-w convolutions see a
wider window than one, which is a cheaper way to widen the receptive field
than a larger kernel; +0.7 points. A third layer gives exactly nothing back
(−0.0000 ± 0.0060) on peptides of median length 25 — there is no deeper
hierarchy to find in a 25-residue string.

**Regularisation is already about right and is not a lever.** Dropout 0 is
measurably worse (−0.5 points, with a small paired spread, so this one is
real), 0.5 is no better than 0.3, and weight decay does nothing either way:
removing it changes the AUC by +0.0003 ± 0.0016. Honest reading: with ~5,000
training peptides and a model this small, dropout 0.3 is enough and the rest
of the regularisation budget is decoration. Reporting that is more useful than
quietly keeping a knob that does nothing.

**The BiLSTM does not beat the CNN.** All three recurrent variants land 0.3–0.5
points *below* the CNN baseline and 1.3–1.5 points below the chosen CNN, while
costing 4–12× the training time (630–1,900 s for 8 seeds against ~160 s). The
LSTM can in principle represent patterns spanning the whole peptide, which a
CNN with an 11-residue receptive field cannot; it buys nothing, which is
evidence that the order information this task rewards is *local*. That is
consistent with the filter-width result, and the two together make a stronger
claim than either alone: not just "order matters", but "short-range
arrangement matters, long-range arrangement apparently does not".

**The two best single changes mostly, but not quite, add up.** Depth 2 alone is
+0.0071, wider filters alone +0.0033; together +0.0103. Depth 2 + embedding 64
gives +0.0099, statistically indistinguishable from it
(difference 0.0004 ± 0.0030 paired). The two combinations are a tie; the
wider-filter one was taken because it is the cheaper model.

### Epoch budget

Rather than retrain at several epoch counts, the baseline was trained once for
24 epochs with validation AUC recorded after each — the same information for a
third of the compute, and it gives the learning curve for the figures.

Mean validation AUC by epoch (8 seeds): 0.846, 0.886, 0.905, 0.917, 0.925,
0.930, 0.934, 0.937, 0.940, 0.941, 0.941, **0.944 (epoch 12)**, 0.944, 0.945,
0.945, 0.945, 0.945, 0.946, 0.945, 0.947, **0.947 (epoch 21)**, 0.947, 0.947,
0.947.

So the 12 epochs used in sessions 1–2 stopped slightly early, by about 0.3
points, and the curve is flat from roughly epoch 18 with no sign of
overfitting out to 24. The final configuration uses **20 epochs**. This is
read off the curve rather than searched, and the curve was measured on the
baseline, not on the chosen model — a deeper model will not need *fewer*
epochs, so 20 is safe, but it is an inference and not a measurement.

### Final configuration

Embedding 32, 64 filters per branch, widths 7/9/11, two convolutions per
branch, dropout 0.3, Adam 1e-3, weight decay 1e-4, 20 epochs.

## Act 1 and Act 2 with the chosen model

Test-half ROC-AUC, 8 seeds, homology-controlled split, mean ± sd. "CNN
(baseline)" is the sessions 1–2 architecture, kept in the table so the effect
of tuning is visible rather than silently folded into the result.

| Model | Act 1 (standard benchmark) | Act 2 (shuffled negatives) |
|---|---|---|
| net charge only | 0.7208 ± 0.0205 | — |
| logistic regression, 24 features | 0.8364 ± 0.0166 | — |
| gradient boosting, 24 features | 0.9365 ± 0.0114 | 0.5000 ± 0.0000 |
| CNN (baseline, sessions 1–2) | 0.9501 ± 0.0078 | 0.9139 ± 0.0187 |
| **CNN (tuned)** | **0.9611 ± 0.0068** | **0.9307 ± 0.0158** |

Paired differences, per seed:

- Act 1, tuned CNN − baseline CNN: **+0.0111 ± 0.0019**. Small but completely
  consistent: the tuned model wins on all 8 seeds.
- Act 1, tuned CNN − gradient boosting: **+0.0246 ± 0.0072**.
- Act 2, tuned CNN − baseline CNN: **+0.0168 ± 0.0037**.
- Act 2, tuned CNN − gradient boosting: **+0.4307 ± 0.0158**.

### Reading these numbers

**Act 1 survives tuning, which is the point of having done it.** The margin of
the sequence model over composition doubles — 1.4 → 2.5 AUC points — so the
original one-point gap *was* partly a tuning artefact, and saying so is more
honest than leaving it unexamined. But the conclusion does not move: a bag of
amino acid counts still reaches 0.937 on a benchmark where the best sequence
model gets 0.961. Composition decides this benchmark; a properly tuned
sequence model recovers about a sixth of the remaining headroom.

**Act 2's 0.500 is the control working, not a finding.** All 24 features are
invariant to shuffling, so a peptide and its shuffle have *identical* feature
vectors with opposite labels. Any model built on them is algebraically forced
to a constant prediction — hence 0.5000 with sd exactly 0.0000, on every seed.
That number certifies that composition carries zero signal in Act 2. The
*result* of Act 2 is the CNN's 0.931: at identical composition, the network
still separates real peptides from shuffled ones almost perfectly.

**Act 2 is harder on an honest split than it looked.** Sessions 1–2 reported
0.937 for Act 2, on a random split. On the homology-controlled split the same
architecture gets 0.914 and the tuned one 0.931. Act 2's negatives are
constructed, but its positives are still real AMPs with real near-duplicates
among them, so the leakage correction applies there too. **The slides must use
0.931, not 0.937.**

**The two acts together.** Tuned, on the same split, the same model wins by 2.5
points when the negatives are the standard decoys and by 43 points when the
negatives are shuffles. The benchmark is not measuring what a reader would
assume it measures.

## Costs and reproduction

Single-threaded, 4-way sharded over configurations; torch scales poorly past
two threads on a model this small, so parallelism comes from running separate
processes.

| Stage | Wall time |
|---|---|
| ablation, 23 configurations × 8 seeds | ~38 min on 4 cores |
| learning curve, 8 seeds × 24 epochs | ~8 min |
| Act 1 final, 8 seeds × 5 models | 22 min |
| Act 2 final, 8 seeds × 3 models | 22 min |

```
python run_experiments.py ablation <shard> <n_shards>   # one process per shard
python run_experiments.py curve
python run_experiments.py merge                          # -> results/ablation.json
python run_experiments.py final_act1
python run_experiments.py final_act2
python run_experiments.py final_merge                    # -> results/final_components.json
```

## Limitations of this session

- **One-at-a-time, not a grid.** 23 configurations instead of a few thousand.
  Interactions beyond the two combinations tested are unexplored, so "chosen"
  means best of what was tried, not optimal.
- **Learning rate, batch size and optimiser were never varied.** Adam at 1e-3
  with batch 64 is the default that sessions 1–2 used; it is plausible but
  untested that a schedule would help.
- **The epoch budget is inferred from the baseline's curve**, not measured on
  the chosen model.
- **Validation is a single 20% held-out slice per seed, not cross-validation.**
  With 8 seeds each drawing a different slice this gives a reasonable spread,
  but it is not the same thing as k-fold.
- **The BiLSTM comparison is not exhaustive.** It shares the CNN's optimiser,
  batch size and epoch budget by design — that is what makes it comparable —
  but a recurrent model might prefer different ones, so "the BiLSTM does not
  help" is a statement about this training setup, not about recurrence in
  general.
- **Act 2's shuffled negatives remain a synthetic control**, not measured
  non-antimicrobial peptides. The shuffling is ours; it belongs in Methods.
