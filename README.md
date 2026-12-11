# Does a classifier need to read a peptide, or just count it?

An antimicrobial peptide (AMP) kills bacteria by arranging its residues into a
structure, usually an amphipathic helix that is hydrophobic on one face and
cationic on the other. That arrangement is a fact about *order*. So a model that
reads the sequence in order should beat a model that only counts how many of
each amino acid is present, and the deep learning literature on AMP prediction
is built on that assumption.

This project tests it on the standard benchmark, and the answer is awkward.
Counting amino acids gets you almost everything. A bag of 24 composition
features reaches ROC-AUC 0.937 where a tuned convolutional network reaches
0.961. Two and a half points separate reading the peptide from counting it.

Order is still readable. When the negatives are replaced by shuffled copies of
the positives, so that the amino acid composition is identical by construction,
the composition model falls to chance while the same CNN still reaches 0.931.
The capability is there; the benchmark does not measure it.

So this repository is an audit of a benchmark rather than a new AMP classifier.
The question is what the standard dataset actually measures, and the answer is
composition and provenance, with sequence arrangement worth about two and a half
points on top.

---

## The data

[AMPlify](https://github.com/bcgsc/AMPlify) (BC Cancer Genome Sciences Centre),
the four FASTA files in `data/`. After filtering to the 20 standard amino acids
and lengths 5–100: **4,100 AMPs and 4,099 non-AMPs**, no sequence shared
between classes.

How the two classes were built matters for everything below, and it is
asymmetric. From AMPlify's own Methods:

| | Positives | Negatives |
|---|---|---|
| Source | APD3 + DADP | UniProtKB/Swiss-Prot 2019_02 |
| What a record is | a **mature** peptide, cut out of its precursor | a **whole protein** entry, ≤200 residues |
| Selection | curated AMPs | no antimicrobial-related keyword, sampled to match the positives' length distribution |

The length matching was deliberate. AMPlify's authors wanted to stop the model
"distinguish[ing] classes based on sequence lengths", and it worked: in this
data, length alone reaches AUC 0.503, which is nothing. That matters, because
length bias is the main charge in the 2026 literature on AMP benchmarks and it
does not stick to this dataset.

What was not controlled is composition. Provenance was not controlled either,
and I did not find that one discussed anywhere in the literature I read. Those
are the two shortcuts this project measures.

## What the data looks like

![Amino acid composition difference between classes](figures/fig2_composition.png)

The two classes are written in a different alphabet. Lysine is 4.0 percentage
points more frequent in AMPs, glycine 3.2, leucine 2.5; aspartate and glutamate
are each 2.3 points down. Net charge on its own reaches AUC 0.711.

One detail to get right, because the textbook line is only half true here:
**arginine goes the wrong way.** It is *depleted* in these AMPs (4.9% against
6.3%). The cationicity comes from lysine and from the absence of D and E, not
from arginine. "Rich in K and R" is not what this dataset shows.

![Nearest-neighbour similarity by class](figures/fig4_redundancy.png)

The positives are families and the negatives are mostly strangers. Median
nearest-neighbour 3-mer Jaccard similarity (against the most similar of the
other 8,198 peptides, either class) is **0.57 for AMPs and 0.18 for non-AMPs**;
55.6% of AMPs have a neighbour above 0.5, against 26.8% of non-AMPs. A random
train/test split therefore leaks relatives across the boundary, and leaks them
asymmetrically. **Every number in this repository comes from a
homology-controlled split**, never a random one.

### Something I found by accident

41% of the non-AMP entries start with methionine, against 1.4% of the AMPs. The
negatives are whole protein records that still carry their initiator methionine,
and the positives are mature peptides that had theirs cut away with the rest of
the precursor. So the rule *"does it start with M"*, on its own, separates the
classes at **AUC 0.699**, about as well as net charge does.

That is not biology. It is a record of how the two sets were assembled, and it
is why the Act 1 conclusion below says **composition and provenance** rather
than composition and biology. I found no publication reporting this artefact,
with the caveat that I only searched the AMP and benchmark-auditing literature;
see [`docs/06_related_work.md`](docs/06_related_work.md) §6.

![First residue by class](figures/fig3_first_residue.png)

---

## The result, in two acts

Both acts use the same dataset, the same homology-controlled split, and the same
five models. Only the negative class changes. ROC-AUC on held-out test data,
mean ± sd over 8 seeds.

| Model | Act 1 — standard benchmark | Act 2 — shuffled negatives |
|---|---|---|
| net charge only | 0.7208 ± 0.0205 | — |
| logistic regression, 24 features | 0.8364 ± 0.0166 | — |
| gradient boosting, 24 features | 0.9365 ± 0.0114 | 0.5000 ± 0.0000 |
| CNN (untuned baseline) | 0.9501 ± 0.0078 | 0.9139 ± 0.0187 |
| **CNN (tuned)** | **0.9611 ± 0.0068** | **0.9307 ± 0.0158** |

![The two acts](figures/fig6_two_acts.png)

**Act 1: the standard benchmark is decided by composition and provenance.**
Gradient boosting on 24 composition and physicochemical features reaches 0.9365.
The tuned CNN reaches 0.9611, a paired margin of **+0.0246 ± 0.0072**. Reading
the sequence in order is worth two and a half AUC points on this benchmark. The
margin is real and consistent across all 8 seeds. It is also small.

**Act 2: order is readable, the benchmark just does not ask.** Replace every
negative with a shuffled copy of an AMP and the composition model is pinned at
chance, while the tuned CNN holds **0.9307**. Same architecture, same split,
same training budget. The phrasing matters here: *the CNN distinguishes a real
arrangement from a shuffled arrangement at identical amino acid composition.* It
is not finding the right peptide despite the shuffling.

**The conclusion.** The standard benchmark mostly measures composition, so it
systematically **underestimates** sequence models. The same CNN wins by 2.5
points when the benchmark decides and by 43 points when composition is removed
by construction.

### Why Act 2's 0.500 is exact

All 24 features are invariant to shuffling. A peptide and its shuffle therefore
have *identical* feature vectors with opposite labels, and any model built on
them is algebraically forced to predict a constant, which is why the standard
deviation is exactly 0.000 rather than merely small. The 0.500 is the control
certifying that composition carries zero signal in Act 2, not an empirical
finding about peptides. **The result of Act 2 is the CNN's 0.931.**

One honest limit on the shuffle. It is a single-residue permutation, so it holds
amino acid *composition* fixed but not dipeptide or tripeptide frequencies. Part
of the 0.9307 could be the CNN reading local k-mer statistics rather than
arrangement proper. A k-let-preserving shuffle is the first follow-up worth
running.

---

## Three methodological corrections

The experiments above are only worth their numbers if the pipeline is sound.
Three things had to be fixed, and each one moved a number.

### 1. The pipeline was rebuilt and checked against the original run

The first feasibility run's code was lost. I rewrote the pipeline from its
report alone, and it reproduced every number in the report: largest ROC-AUC
deviation 0.008, with sequence counts, median lengths, median nearest-neighbour
similarity (0.571) and Act 2's exact 0.500 matching exactly. Details in
[`docs/01_reproduction.md`](docs/01_reproduction.md). Those numbers are
the regression baseline for every change since.

### 2. Greedy clustering was hiding three quarters of the leakage

Homology control means clustering similar peptides and keeping each cluster
entirely on one side of the split. The first implementation assigned sequences
to clusters greedily, and greedy assignment cannot merge a chain: if A resembles
B and B resembles C, A and C can still land in different clusters and therefore
on opposite sides of the split.

Replacing it with the **connected components** of the same similarity graph
fixes that. The graph is built exactly rather than approximately, via an
inverted k-mer index as a sparse matrix product, since a pair sharing no k-mer
has Jaccard similarity 0 and can be skipped. It takes 0.4 s instead of 3m45s.

![Leakage, greedy versus connected components](figures/fig5_leakage.png)

Measured leakage grew in **all seven** k/threshold settings. At the main setting
(3-mer, threshold 0.40) the cost of homology control went from 0.5 to **2.0 AUC
points**. Both the feature model and the CNN lose about equally (−2.0 and −1.9),
so the honest split makes the benchmark harder for everyone without widening the
gap, which strengthens Act 1 rather than rescuing the CNN.

Correctness checks, for anyone who wants them: both rules run on the same edge
list; the greedy rule reproduces the earlier run exactly (5,626 clusters, 4,526
singletons); under components the 4,293 singletons are precisely the peptides
with no edge at all. Details in
[`docs/02_clustering.md`](docs/02_clustering.md).

### 3. The CNN was tuned, because an untuned one proves nothing

A project claiming "sequence models gain little here" must not rest on a badly
configured sequence model. I ran 23 configurations, 8 seeds each, one change
from the baseline at a time apart from two deliberate combinations of the two
best single changes. They were scored on a validation slice carved out of the
*training* half with a cluster-respecting inner split, and the test half was
touched once, at the end.

![Ablation, paired differences against the baseline](figures/fig9_ablation.png)

Tuning **doubled** the CNN's margin over composition, from 1.4 to 2.5 AUC
points. The original one-point gap was partly a tuning artefact, and Act 1's
conclusion survives the correction.

What the ablation says about the data is more interesting than the chosen
configuration:

![Filter width](figures/fig7_filter_width.png)

- **Width-1 filters collapse to 0.825, twelve points down.** With global
  max-pooling, a width-1 filter can only report whether a residue type appears
  anywhere, which makes it an order-blind convolution. This is the ablation's
  own internal control, and it fails exactly as it should.
- **Accuracy climbs to about width 9 and stops.** The order information the
  model uses lives in windows of roughly 7–11 residues, about two turns of an
  α-helix, which is a plausible scale for an amphipathic motif.
- **All three BiLSTMs lose to the CNN**, at 4–12× the training cost, despite
  being able in principle to span the whole peptide. Together with the filter
  widths that supports a sharper claim than "order matters": short-range
  arrangement matters, long-range arrangement apparently does not.
- **Weight decay does nothing** (+0.0003 ± 0.0016). Reported rather than quietly
  dropped.

Chosen configuration: embedding 32, 64 filters per branch, widths 7/9/11, two
convolutions per branch, dropout 0.3, Adam 1e-3, weight decay 1e-4, 20 epochs.
Full tables in [`docs/03_experiments.md`](docs/03_experiments.md).

---

## What I took from this

**A benchmark score is a measurement of a dataset at least as much as of a
model.** 0.96 on this benchmark sounds like a solved problem. The same number
decomposes into 0.937 of composition, some unknown share of provenance, and 2.5
points of everything the architecture was built for. Nothing was wrong with the
models. The question the dataset asks is just narrower than its name suggests.

**The cheap baseline turned out to be the most useful model in the project.**
Gradient boosting on 24 counts took seconds to train and set the bar that made
the CNN's result interpretable. Without it, 0.961 is a success story. With it,
0.961 is a 2.5-point margin that needs explaining.

**The boring controls did the most work.** Act 2's 0.500 and the ablation's
width-1 collapse are both unsurprising by construction, and they are what makes
the other numbers mean anything. The 0.500 coming out *exactly* 0.500 is what
proved the control was wired up correctly.

**Fixing the methodology made my own result weaker, which was the point.**
Connected-component clustering cost 2 AUC points. Tuning the CNN doubled the gap
I wanted to be small. Both changes went in and the conclusion held anyway, which
is the only reason it is worth stating.

The transferable version, and the reason I cared about this in the first place:
it is the validation problem from bioprocess scale-up in different clothing. A
model that predicts well on historical runs may be reading the plant, the
campaign, the operator, anything correlated with the outcome but not causal for
it. Knowing what your benchmark actually measures is the same question as
knowing whether your model will survive a change of scale.

---

## Limitations

Ordered by how much they would change the conclusions.

- **The shuffled negatives are a synthetic control, not measured non-AMPs.**
  They establish that the CNN reads arrangement. They do *not* establish that it
  could tell an active peptide from an inactive one at matched composition, and
  recent work finds that nothing currently can (see
  [`docs/06_related_work.md`](docs/06_related_work.md) §3.3). Shuffling
  destroys motifs wholesale; a real activity cliff changes one or two residues.
  **Act 2 is a lower bound on the difficulty of the real problem.**
- **Single-residue shuffling only.** Composition is held fixed, local k-mer
  statistics are not, so part of Act 2's 0.9307 may be dipeptide frequency
  rather than arrangement.
- **The original negative set is arbitrary**, built by keyword exclusion rather
  than measurement, and it carries the initiator-methionine artefact. "Not
  annotated as antimicrobial" is not the same as "not antimicrobial". This is a
  field-level problem and not a flaw unique to AMPlify.
- **The ablation is one-at-a-time, not a grid.** Interactions between design
  choices are mostly unexplored. The two best single changes nearly but not
  quite added up, which is the only evidence here about interactions.
- **The epoch budget is inferred, not searched.** 20 epochs was read off the
  baseline's learning curve, and the final model is deeper than the baseline. A
  deeper model will not need *fewer* epochs, so 20 is safe, but that is an
  inference.
- **Validation is a single 20% slice per seed, not k-fold.** With differences of
  a few tenths of a point between configurations, k-fold would have given a
  steadier ranking. Eight seeds partly compensate; they are not the same thing.
- **The BiLSTM comparison shares the CNN's optimizer and epoch budget by
  design**, so that one architectural factor changes at a time. A BiLSTM tuned
  on its own terms might do better, and the ablation does not rule that out.
- **One clustering rule at one threshold** underlies every headline number
  (3-mer Jaccard, 0.40). `fig5`'s seven settings are the robustness check, and
  the 2.0-point leakage figure should not be quoted as more precise than that.
  Two independent 2026 audits report that the split effect is
  benchmark-specific, with magnitude and even sign varying, so 2.0 points is a
  property of AMPlify rather than a general cost of homology control.
- **A frozen protein language model would have been the better probe.** Both
  November 2026 audits use a frozen ESM-2 classifier as a fixed instrument
  instead of training their own model, which sidesteps the question of whether
  the probe was tuned well enough. This project answers that question with the
  ablation instead. That works, but it is more expensive and less standard.

---

## Reproducing this

Needs Python 3, `torch` and `scikit-learn`; the figures need only `matplotlib`
and `scipy`. Expect about 25 minutes per final experiment on 4 CPU cores. Run
one CNN job at a time: two in parallel on 4 cores slowed a single fit from 15 s
to 11 minutes.

```bash
pip install -r requirements.txt     # or: pip install torch scikit-learn matplotlib scipy

# Homology control: leakage table, nearest-neighbour similarity,
# and session 2's split-rule comparison
python run_clustering.py graph
python run_clustering.py nn
python run_clustering.py act1_compare

# Architecture ablation and learning curve, then merge the shards
python run_experiments.py ablation          # add: <shard> <n_shards> to split
python run_experiments.py curve
python run_experiments.py merge

# The headline numbers
python run_experiments.py final_act1
python run_experiments.py final_act2
python run_experiments.py final_merge

# All nine figures, from the raw data and the stored results (~40 s, no torch)
python make_figures.py                      # or: python make_figures.py fig6
```

### Layout

```
src/data.py        loading and filtering
src/features.py    the 24 composition and physicochemical features
src/cluster.py     k-mer Jaccard graph and connected-component clustering
src/models.py      charge, logistic regression, gradient boosting
src/arch.py        the CNN and BiLSTM architectures
run_clustering.py  homology control and the leakage table
run_experiments.py ablation, learning curve, final Act 1 and Act 2
make_figures.py    all nine figures
results/*.json     every number in this README
requirements.txt   the package versions the numbers were produced with
figures/           PNG (200 dpi) and SVG
docs/              the working notes behind each step, see below
```

### Further reading, in order

The `docs/` folder holds the working notes from each stage of the project,
numbered in the order they were written. The README is the summary; these have
the full tables and the reasoning.

| File | What it covers |
|---|---|
| [`docs/01_reproduction.md`](docs/01_reproduction.md) | Rebuilding the pipeline and checking it against the original run |
| [`docs/02_clustering.md`](docs/02_clustering.md) | Greedy vs connected-component clustering, and the leakage table |
| [`docs/03_experiments.md`](docs/03_experiments.md) | Architecture ablation, learning curve, final Act 1 and Act 2 |
| [`docs/04_cleanup.md`](docs/04_cleanup.md) | Removing a duplicate CNN, and the regression check that numbers did not move |
| [`docs/05_eda.md`](docs/05_eda.md) | Exploratory analysis behind figures 1 to 5 |
| [`docs/06_related_work.md`](docs/06_related_work.md) | Annotated related work, with DOIs |
| [`docs/07_presentation.md`](docs/07_presentation.md) | Script for the 5-minute presentation |
| [`docs/09_verification.md`](docs/09_verification.md) | End-to-end re-run from a clean environment, and what reproduced |

Error bars throughout are the **standard deviation over 8 seeds**, where the
seed controls both the split and the weight initialisation. That is the total
variability a reader should expect, not initialisation noise alone. Result
figures are not axis-cropped: `fig6` runs 0 to 1, because Act 1's message is
that composition and the CNN nearly tie, and a cropped axis would argue against
it.

---

## Related work

Full annotated review, with DOIs and a note on what each reference does to this
project: [`docs/06_related_work.md`](docs/06_related_work.md).

The short version, including what is not mine:

- **The dataset and model audited here.** AMPlify, Li et al. 2022,
  [10.1186/s12864-022-08310-4](https://doi.org/10.1186/s12864-022-08310-4);
  data note, Li et al. 2023,
  [10.1186/s13104-023-06279-1](https://doi.org/10.1186/s13104-023-06279-1). In
  deployment it works: 13 of 38 synthesised candidates showed activity
  ([10.1002/pro.70083](https://doi.org/10.1002/pro.70083)). Auditing the
  benchmark is not a refutation of the tool.
- **AMP benchmarks are biased by negative-set construction.** Sidorczuk et al.
  2022, [10.1093/bib/bbac343](https://doi.org/10.1093/bib/bbac343): 660 models,
  AUC correlating negatively with composition difference between training and
  benchmark sets (ρ = −0.53). They did not test whether simple features alone
  separate the classes. Act 1 does.
- **Leakage is a cross-field failure, not an AMP quirk.** Kapoor & Narayanan
  2023, [10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804):
  leakage documented in 17 fields across 294 papers, and in their own case study
  complex models stop beating decades-old logistic regression once the errors
  are corrected. Act 1 is that result in another field.
- **Homology and length bias.** Paul et al. 2026 (preprint),
  [10.64898/2026.11.18.767483](https://doi.org/10.64898/2026.11.18.767483):
  homology control costs 0.067 MCC and length matching a further 0.115. The
  general argument here is theirs, not mine. Their dominant confound is length,
  which AMPlify controlled and this data does not have (AUC 0.503), so the
  confound left standing is composition, which they do not test.
- **Splitting and negative-set choice, separated.** Chen et al. 2026
  (preprint),
  [10.64898/2026.11.20.768089](https://doi.org/10.64898/2026.11.20.768089):
  on DRAMP, random splitting raises MCC from 0.718 to 0.932 and 75.6% of random
  test sequences share a cluster with training. But across three further
  configurations the split effect ranged from −0.046 to +0.057 MCC, so
  magnitude *and sign* depend on the benchmark. My 2.0 points is a measurement
  of AMPlify, not a constant.
- **Shuffled sequences as a composition-matched control have precedent.**
  Geffen et al. 2022,
  [10.1093/bioinformatics/btac474](https://doi.org/10.1093/bioinformatics/btac474)
  (real vs shuffled proteins, AUC 0.92 at singlet shuffling, close to my 0.931),
  and BATTLE-AMP, Szymczak et al. 2026, *Briefings in Bioinformatics*
  27(6):bbag649, [10.1093/bib/bbag649](https://doi.org/10.1093/bib/bbag649).
  **Act 2's design is not new, and it is not mine.**
- **BATTLE-AMP appears to contradict Act 2, and does not.** They find published
  models cannot separate actives from their shuffles (nine of 21 variants exceed
  FPR 0.80; no model above MCC 0.17). I train *on* that task and reach 0.931.
  Both hold: the capability exists in the architecture, and the standard
  benchmark does not elicit it. That is the audit thesis in one sentence.
- **"Composition is enough" is not an AMP story.** Minhas et al. 2017,
  [10.1371/journal.pcbi.1005465](https://doi.org/10.1371/journal.pcbi.1005465),
  where scrambling prion domains did not reduce accuracy at all; and molecular
  fingerprints matching protein language models on peptide tasks
  ([arXiv:2501.17901](https://arxiv.org/abs/2501.17901)), including the finding
  that count features degrade by ~4% under full sequence shuffling and that
  *local* features suffice. My filter-width and BiLSTM results reach the same
  place independently.
- **Auditing benchmarks for shortcuts is established practice.** Bernett et al.
  2026 (preprint), [arXiv:2609.10193](https://arxiv.org/abs/2609.10193), where
  removing shortcuts from protein–protein interaction datasets moved AUPRC from
  ~0.87 to ~0.56. That is the general category my methionine artefact belongs
  to.

**Positioning, plainly:** this is a replication on the standard AMPlify
benchmark with a stricter homology control. What is mine is the decomposition
(Act 1 and Act 2 on one dataset, split and model set), the clustering correction
that raised measured leakage from 0.5 to 2.0 AUC points, the initiator-
methionine artefact, the 23-configuration ablation, and the reconciliation of
two 2026 results about whether sequence models read order. The general claim
that AMP benchmarks are inflated is not mine, and three references anticipate
parts of the design.
