# Related work

Sixteen references, every one opened and verified before it was written down
here. Each entry says what the work is and, in a second paragraph, what it does
to *this* project, which in three cases is "it got there first". That is said
here rather than smoothed over.

Two conventions. Preprints are labelled as preprints, because four of the most
relevant items are not peer reviewed. And where this project's own numbers are
quoted for comparison, they are the final ones: Act 1 AUC 0.9365 (gradient
boosting on 24 composition features) against 0.9611 (tuned CNN), Act 2 0.5000
against 0.9307, all on the homology-controlled split over 8 seeds.

---

## 1. The benchmark and the model this project audits

### Li et al. 2022 — AMPlify
*AMPlify: attentive deep learning model for discovery of novel antimicrobial
peptides effective against WHO priority pathogens.* BMC Genomics 23:77.
<https://doi.org/10.1186/s12864-022-08310-4>

An attentive BiLSTM ensemble for AMP prediction, applied to the bullfrog
genome; four predicted peptides showed activity against multiple bacterial
species, one of them a carbapenemase-producing *E. coli*. The paper that
produced the dataset this whole project runs on.

**Why it matters here, and the single most useful thing found in this search.**
The Methods describe how the two classes were built, and the asymmetry is
explicit. Positives are *mature* AMP sequences from APD3 and DADP (4,173 after
deduplication). Negatives are *whole Swiss-Prot records* of ≤200 residues, drawn
from UniProtKB/Swiss-Prot 2019_02 after excluding entries carrying any of 16
antimicrobial-related keywords, then sampled from 128,445 candidates
"matching the number and length distribution of sequences in the positive
set", in their words, "so that the model did not learn to distinguish classes
based
on sequence lengths."

That one sentence reframes this project's contribution precisely:

- **AMPlify closed the length shortcut on purpose.** Our EDA independently
  confirms they succeeded: length reaches AUC 0.503 on this data, i.e.
  nothing. So the length critique that dominates the 2026 literature (§3.1)
  does *not* land on AMPlify, and saying so is both honest and a point in
  AMPlify's favour.
- **They did not close the composition shortcut** (Act 1: counting amino acids
  reaches 0.9365) **or the provenance shortcut** (mature peptide vs whole
  protein; "starts with M" alone reaches AUC 0.699). One confound was
  controlled, two were left open, and the two that were left open are the ones
  this project measures.

This is the sentence to defend in the talk, and it is sourced, not inferred.

### Li et al. 2023 — the AMPlify data note
*Models and data of AMPlify: a deep learning tool for antimicrobial peptide
prediction.* BMC Research Notes 16:11.
<https://doi.org/10.1186/s13104-023-06279-1>

The data descriptor releasing the model files and the two AMP / four non-AMP
sequence sets, for both the balanced and an imbalanced model.

**Why it matters here.** This is the formal citation for the four `.fa` files
in `data/`, so it is the provenance of our input and belongs in Methods. Note
one limitation worth admitting: the distributed FASTA headers are anonymised
(`>trNEGATIVE0001`), carrying no accessions, so the provenance of an individual
negative cannot be traced from the release. The mature-vs-whole-protein
asymmetry is documented in the 2022 paper's Methods, not recoverable from the
files themselves.

### Li et al. 2025 — AMPlify in deployment
*Mining the UniProtKB/Swiss-Prot database for antimicrobial peptides.* Protein
Science 34(4):e70083. <https://doi.org/10.1002/pro.70083>

AMPlify applied across all eukaryotic Swiss-Prot sequences: 8,008 putative
AMPs, 40 prioritised, 38 synthesised, 13 with measured activity against
*E. coli* and/or *S. aureus*.

**Why it matters here.** It supplies the stake. A benchmark is not an academic
object: this classifier is used to rank candidates for synthesis, and roughly
a third of the prioritised peptides worked. Also a quiet caution against
overclaiming: an audit of the benchmark is not a refutation of the tool, which
demonstrably finds real peptides.

---

## 2. Deep learning for AMP prediction, and what it reports

### Veltri et al. 2018 — AMP Scanner v2
*Deep learning improves antimicrobial peptide recognition.* Bioinformatics
34(16):2740–2747. <https://doi.org/10.1093/bioinformatics/bty179>

The paper that moved AMP prediction to deep learning: a CNN + recurrent model
on raw sequence, beating the feature-engineered state of the art. It also shows
AMP recognition survives a reduced nine-letter amino acid alphabet.

**Why it matters here.** It is the reference architecture our CNN belongs to,
so it justifies the model family as a sensible thing to test rather than an
arbitrary choice. The reduced-alphabet result is quietly on our side: if nine
residue classes suffice, much of what the model reads is coarse chemistry:
close to composition.

### Xu et al. 2023 — iAMPCN
*iAMPCN: a deep-learning approach for identifying antimicrobial peptides and
their functional activities.* Briefings in Bioinformatics 24(4):bbad240.
<https://doi.org/10.1093/bib/bbad240>

A CNN framework predicting AMP status plus 22 functional activities, reporting
improvements over ten surveyed predictors. Notably, it does evaluate across
several sequence-redundancy thresholds.

**Why it matters here.** A representative of the current generation, and useful
for an honest point: redundancy awareness is not absent from this field. What
is usually missing is not the idea of redundancy control but a *quantified
cost*: how many AUC points the control removes. That gap is what §3 is about,
and
what fig5 reports for our data (2.0 points at 3-mer/0.40).

---

## 3. Homology, length and negative-set bias in AMP benchmarks

This is the section that matters most, and the one where this project has to be
careful about what it claims as new.

### 3.1 Paul et al. 2026 — homology and length bias *(preprint; the closest prior work)*
*Quantifying Homology and Length Bias in Antimicrobial Peptide Prediction.*
bioRxiv, 18 Nov 2026. <https://doi.org/10.64898/2026.11.18.767483>

A controlled evaluation protocol imposing homology separation *and* length
matching, plus a sample-size control that separates the matching from the data
it removes, applied to a four-model ensemble and ten baselines over 16,168
sequences with the models held fixed. Their headline: "A classifier given
nothing but peptide length separates the benchmark far above chance." Homology
control costs 0.067 MCC and length matching a further 0.115, taking the
reported score from 0.834 to 0.661. Over ten redrawn partitions the length term
holds while the homology term shrinks, so length is the effect that survives.
The protocol also reorders the methods: a frozen ESM-2 embedding overtakes
their own ensemble. They report the same pattern in three published
benchmarks.

**Why it matters here, and this is the honest part.** This is the same
argument as ours, published three weeks ago, with a larger evaluation behind
it. It does not get softened: the general claim "AMP benchmarks are inflated by
confounds that have nothing to do with antimicrobial activity" is not this
project's discovery, and the README says so.

What survives, and should be said precisely:

- **Their confound is length; ours cannot be.** On AMPlify, length gives AUC
  0.503, because AMPlify length-matched by design (§1). So their dominant
  effect is absent from our dataset, which is a real and checkable difference
  rather than a hedge.
- **The confound that remains on AMPlify is composition, and they do not test
  it.** Their protocol matches length and separates homology; nothing in it
  matches composition. Act 1 measures composition's share directly (0.9365 of
  0.9611), and Act 2 removes it by construction.
- **Directionally we agree on homology.** They lose 0.067 MCC; we lose 2.0 AUC
  points. Different metrics and datasets, same sign and similar modesty, which
  is mutual corroboration, and worth saying out loud.
- **Their caveat is one we should borrow.** Over redrawn partitions their
  homology term shrank. Our 2.0 points comes from one clustering rule at one
  threshold over 8 seeds; fig5's seven k/threshold settings are the closest we
  come to their robustness check, and we should not quote 2.0 as more precise
  than it is.

If a grader knows one paper in this area, it may well be this one. Mari should
be able to name it and say what is different without being prompted.

### 3.2 Sidorczuk et al. 2022 — negative-set construction
*Benchmarks in antimicrobial peptide prediction are biased due to the selection
of negative data.* Briefings in Bioinformatics 23(5):bbac343.
<https://doi.org/10.1093/bib/bbac343>

660 models: 12 reimplemented architectures × 11 published negative-sampling
methods × one positive set (5,190 DBAASP AMPs, CD-HIT 90%), negatives drawn
from 563,972 Swiss-Prot entries. Models score higher when training and
benchmark negatives come from the *same* sampling method: a gap above 10% for
most architectures. AUC correlates negatively with the difference in amino acid
composition between training and benchmark sets (Spearman ρ = −0.53) and in
median length (ρ = −0.44); where benchmark negatives are much longer than the
positives (dbAMP, iAMP-2L: median ~79 vs ~18), the correlation between mean AUC
and that length difference is ρ = 0.74. Their conclusion: "all the benchmark
analyses that have been performed for AMP prediction models are significantly
biased."

**Why it matters here.** The strongest peer-reviewed support for the premise
that the negative set, not the biology, drives these benchmarks. And it is
measured over 660 models rather than argued. Two things to carry across:

- Their ρ = −0.53 for composition difference is the field-wide version of our
  Act 1. They show composition *difference between sets* predicts AUC; we show
  composition *alone* reaches 0.9365. Complementary, and they came first on the
  general claim.
- They explicitly did **not** test whether simple features alone separate the
  classes. Their own framing is that the correlations are "consistent with"
  that explanation, not a test of it. That is the gap Act 1 fills, and it is
  the cleanest statement of this project's niche: they diagnosed the symptom
  across many benchmarks, we measure the mechanism on one.

AMPlify is not among the 11 sampling methods they reimplement, so their result
does not directly cover our dataset.

### 3.3 Szymczak et al. 2026 — BATTLE-AMP *(peer-reviewed; prior art for Act 2's design)*
*BATTLE-AMP: benchmarking antimicrobial peptide predictors.* Briefings in
Bioinformatics 27(6):bbag649, November 2026.
<https://doi.org/10.1093/bib/bbag649>
(Preprint version, used here for the methodological detail the abstract omits:
bioRxiv 19 Jun 2026, <https://doi.org/10.64898/2026.06.19.733349>.)

Benchmarks predictors against measured MICs per species rather than binary
labels. Of 48 published methods reviewed, fewer than a quarter were
reproducible; 10 model families (21 variants) were benchmarked with
experimental MIC data, synthetic sequence perturbations, activity-cliff
analyses and all-atom molecular dynamics. The published abstract lists four
findings, of which the third is ours: "most models cannot distinguish active
peptides from inactive sequences with identical amino acid composition."

Two results concern us directly. First, they include "SyntheticShuffled
sequences
(per-sequence permutations of real actives)", which "preserve exact amino acid
composition while destroying residue order", and nearly every published model
fails on them: nine of 21 variants exceed FPR 0.80 (MBC-Attention 0.87,
AMPredictor 0.89), no model reaches MCC above 0.17, and most classifiers assign
near-identical scores to an active and its shuffle. The exceptions are the APEX
species-specific regressors (FPR 0.00–0.01). Second, on 50 DBAASP activity-cliff
pairs (median 86% identity) both ML and molecular dynamics fail: MD AUC
0.48–0.61, indistinguishable from chance.

**Why it matters here. Two things, and the second is a correction, not a
footnote.**

**(a) Act 2's design is not novel.** Shuffling actives to make
composition-identical negatives was published in June 2026, independently and
first. The README must present Act 2 as a control with precedent. What is still
ours is the *use* we put it to, as the second half of a decomposition against
Act 1 on the same split and the same models, plus the algebraic observation
that shuffle-invariant features are *forced* to 0.500 rather than merely
measured at it.

**(b) Their result looks like the opposite of ours, and the reconciliation is
the most interesting thing in this document.** They find published models
cannot tell an active from its shuffle; we find a CNN reaching 0.9307 on
exactly that comparison. Both are right, because the questions differ:

- BATTLE-AMP evaluates models **trained on standard benchmarks** against
  shuffled negatives *zero-shot*. Those models were never asked to read order,
  so they didn't learn to.
- Our Act 2 **trains** on the shuffled task. It asks whether the architecture
  *can* learn order, not whether a benchmark-trained model *did*.

Put together these are a stronger argument than either alone, and it is exactly
the audit thesis: the capability is available in the architecture (our 0.931),
and the standard benchmark fails to elicit it (their FPR 0.8+). This belongs in
the README and probably on a slide. It also means our result should never be
phrased as "deep models read order and the field knows it": the field's
deployed models demonstrably do not.

**(c) A limitation we must now state.** Their activity-cliff result shows that
distinguishing real from *shuffled* is a much easier problem than
distinguishing active from *inactive at matched composition*. Shuffling
destroys motifs wholesale; a real activity cliff changes one or two residues.
So Act 2's 0.931 is evidence that the CNN reads arrangement. It is **not**
evidence that it would be useful on real composition-matched discrimination,
where nothing currently works. Act 2 is a lower bound on the difficulty of the
real problem, and the Limitations section says so.

### 3.4 Pham, Huynh & Nguyen-Vo 2026 — GenPept-Curated-2025 *(preprint)*
*GenPept-Curated-2025: A Benchmark Dataset for Antimicrobial Peptide Prediction
with Homology-Controlled Partitioning.* bioRxiv, 25 Apr 2026.
<https://doi.org/10.64898/2026.04.25.720793>

An 11,000-peptide class-balanced benchmark (5,500 / 5,500) from GenPept/NCBI
Protein across Bacteria, Archaea and Fungi, with a documented pipeline
(taxonomic scoping, QC, precursor handling, annotation-based labelling,
IPG deduplication, lengths 10–200 aa). Homology control is CD-HIT at 90%
identity with 0.80 coverage, whole clusters assigned to train/validation/test
(70:9:21), verified by an all-vs-all MMseqs2 search finding no cross-split pair
above those thresholds. They flag that the AMP proportion varies strongly with
length (14.2% in the 10–50 aa bin, 77.1% in 101–150 aa) and treat that
distribution shift as something benchmarks must handle.

**Why it matters here.** The constructive counterpart to the critiques: the
"what should be done instead" citation, and the natural next dataset if this
project continued. Two specifics:

- Their negatives are entries with no recorded AMP activity, and they say so
  plainly: "absence of evidence, not evidence of absence", with validated
  negatives listed as future work. That is the same limitation our original
  negative set has, stated by people building a careful dataset. Good cover for
  our own Limitations, and good evidence that it is a field-level problem.
- They train no models and compare no splits, so they quantify no leakage cost.
  Our fig5 does exactly that. Their 90% CD-HIT threshold is also far more
  permissive than our 3-mer Jaccard 0.40, which is worth noting when we claim
  our split is strict.

### 3.5 Zhou et al. 2026 — AMPBench-MT *(preprint)*
*AMPBench-MT: A Homology-Controlled Benchmark for Antimicrobial Peptide
Potency, Spectrum, and Safety Prediction.* arXiv:2607.25518 [cs.LG],
28 Jul 2026. <https://arxiv.org/abs/2607.25518>

Binary recognition, species-conditioned pMIC regression, spectrum, toxicity,
hemolysis and selectivity under one homology-controlled protocol: MMseqs2 at
30% identity (coverage 0.8), clusters assigned to a single partition, zero
train–test cluster overlap, 70/15/15. Across 161 endpoint-specific evaluations
they report that high binary performance does not reliably predict endpoint
behaviour. They are candid that the protocol does not hold out sources,
databases, species, publications or assays, and that source overlap is a
residual risk.

**Why it matters here.** Independent evidence that homology-controlled
partitioning is becoming the expected standard in 2026: three separate groups
converged on cluster-level assignment, which justifies our split rule by
community practice rather than taste. Their "binary performance does not
predict endpoint behaviour" is the same shape of finding as ours one level up:
the headline AUC measures something other than what the user cares about. And
their residual-risk admission (source overlap) is the honest sibling of our own
provenance artefact: they name the risk, and our Met finding is a measured
instance of it.

### 3.6 Chen et al. 2026 — splitting *and* negative-set selection *(preprint)*
*Effects of sequence splitting and negative-set selection on antimicrobial
peptide prediction.* bioRxiv, 23 Nov 2026.
<https://doi.org/10.64898/2026.11.20.768089>

An audit of DRAMP 5.0 with frozen ESM-2 classifiers, isolating the two design
choices. On DRAMP, random splitting raised MCC from **0.718 under
cluster-disjoint splitting to 0.932**, a difference of 0.214 and larger than
the gains from any architectural addition they tested. And **75.6% of randomly
assigned test sequences shared a homology cluster with a training sequence**.
Separately, holding the fitted classifiers and the positive set fixed and
replacing the test negatives with external hard negatives dropped AUC from
0.9833 to 0.9018 (paired difference 0.0815, bootstrap 95% CI 0.0720–0.0918).
Crucially, across three further dataset configurations the random-minus-cluster
MCC difference ranged from **−0.046 to +0.057**: the effect's magnitude *and
sign* depend on the benchmark.

**Why it matters here. The best single corroboration of this project's method,
and the sharpest caution against overclaiming from it.**

- **It separates exactly the two axes we do**, and in the same order: splitting
  (our §2 clustering correction) and negative-set choice (our Act 2). Their
  0.0815 AUC cost of swapping negatives while holding the model fixed is the
  closest published analogue to Act 2's design, and it lands in the same
  magnitude band as effects we report.
- **Their 0.214 MCC gap dwarfs ours (2.0 AUC points), and that is fine.**
  AMPlify is not DRAMP, and their 75.6% cluster-sharing figure shows DRAMP is
  far more redundant than our set. But it means we must not present 2.0 points
  as "the" cost of homology control in AMP prediction. It is the cost on this
  dataset, at this clustering rule and threshold.
- **The −0.046 to +0.057 range is the finding we should quote against
  ourselves.** The split effect's direction is benchmark-dependent. This is the
  same warning as Paul et al.'s shrinking homology term (§3.1) arrived at
  independently, and between them they mean our 2.0 points is a measurement of
  AMPlify, not a general constant. The Limitations section says so.
- They also use a frozen ESM-2 classifier, as Paul et al. do. Two groups now
  report that a frozen protein language model is the right fixed probe for this
  kind of audit: a cheaper and more standard choice than training our own CNN,
  and the obvious design if this project were started again.

---

## 4. Composition versus sequence order in protein bioinformatics

The "counting is enough" phenomenon is not an AMP story, and framing it as one
would be a mistake.

### Minhas, Ross & Ben-Hur 2017 — composition predicts prion activity
*Amino acid composition predicts prion activity.* PLOS Computational Biology
13(4):e1005465. <https://doi.org/10.1371/journal.pcbi.1005465>

Directly contests a claim that short, specific sequence elements drive prion
formation in Q/N-rich proteins, arguing composition is what matters. Their
evidence is a shuffling argument: scrambling the scoring-matrix columns (all
720 permutations), the hexamers, and the annotated prion domains themselves did
not reduce accuracy. In the abstract's words, permuting gave "even higher
accuracy". A position-*independent* composition model (pRANK, AUC 96.8%) beat a
position-dependent one (86.8%).

**Why it matters here. The single best framing citation in this document.** It
is the same experiment as ours run on a different problem a decade earlier, and
it reached the opposite verdict about the model: there, order genuinely carried
nothing. That is what makes it valuable: it shows this is a *real question*
with a real possible answer of "no", not a rhetorical setup. It also supplies
the method: if shuffling does not hurt, the signal was composition. Act 1 and
Act 2 are that test applied to AMP, and the answer here is split: composition
nearly suffices on the benchmark (0.9365 of 0.9611), while order is available
and unused (0.9307 in Act 2).

### Adamczyk, Ludynia & Czech — molecular fingerprints for peptide function *(preprint)*
*Molecular Fingerprints Are Strong Models for Peptide Function Prediction.*
arXiv:2501.17901. <https://arxiv.org/abs/2501.17901>

Count-based fingerprints (ECFP, Topological Torsion, RDKit) with LightGBM match
or beat GNNs and transformer models on peptide tasks, including three AMP
benchmarks: TT reaches average F1 87.8 against 75.3 for AMP-BERT; ECFP 75.0
AUROC on XUAMP against 73.5 for AMPfun; ECFP 97.37 ± 1.74 AUROC on AMPBenchmark
against 96.79 for AMPScannerV2; and on AutoPeptideML ECFP reaches 78.1 AUROC
with ~22k parameters against protein language models up to 3B. Their stated
conclusion: "Our results challenge the presumed necessity of long-range
interaction modeling."

**Why it matters here. Two independent confirmations of our own results,
arrived at from a different direction.**

- **Act 1's shape, on other benchmarks.** Cheap local-substructure features
  match billion-parameter sequence models. Their AMPBenchmark numbers (97.37 vs
  96.79) are the same near-tie we see at 0.9365 vs 0.9611.
- **Our ablation, replicated.** They report that ECFP degrades "by no more than
  about 4% even with fully shuffled sequences": the shuffle-invariance of
  count features, measured. And their finding that *local* features suffice is
  exactly our filter-width and BiLSTM result (width 9 as good as the
  three-branch baseline; all three BiLSTMs losing at 4–12× the cost). Two
  independent routes to "the useful order information is local".

Their honest counterexample is also instructive: on a synthetic task requiring
recognition of charged motifs like `KKK`/`RRR`, fingerprints fail badly while
ESM-2 nearly solves it. That is the clean statement of what composition
features structurally cannot do, and it is the same capability Act 2 isolates.

---

## 5. Shortcuts and provenance artefacts in biological datasets

### Bernett et al. 2026 — shortcuts in PPI datasets *(preprint)*
*Are You Learning Biological Signal or Shortcuts? Auditing and Mitigating Bias
in Protein-Protein Interaction Datasets.* arXiv:2609.10193 [q-bio.MN],
9 Sep 2026. <https://arxiv.org/abs/2609.10193>

Audits HIPPIE, IntAct, STRING and two PDB-derived sets for four kinds of
shortcut: train/test protein overlap, self-interactions (~80% of PDB-Dimers
positives), taxonomy (~90% of positives same-species vs <20% of random
negatives), and GO-term relatedness. It then removes them with
integer-programming-based splitting and bias-matched negative sampling.
Balanced-test AUPRC falls from roughly
0.83–0.89 to roughly 0.54–0.58 across STRING, HIPPIE and IntAct once both
controls are applied; the PDB sets stay higher (0.95–0.98 → ~0.77) because
self-interactions cannot be fully balanced. Sequence similarity turns out to be
a *weaker* shortcut than previously thought.

**Why it matters here.** The methodological closest relative outside AMP, and
the best answer to "so what". In PPI, auditing the dataset moved reported
performance from 0.87 to 0.56, and the field had to change how it reports.
Three transfers:

- It licenses the project's whole framing: auditing a benchmark is recognised
  work in 2026, not a student's consolation prize.
- Their shortcut taxonomy includes exactly our Met artefact's category: a
  property of how records were *collected* correlating with the label. We
  found no literature naming the initiator-methionine artefact specifically
  (§6), so this is the general citation for the phenomenon.
- Their "sequence similarity is a weaker shortcut than assumed" is a useful
  check on us: our homology control costs 2.0 points, which is real but modest,
  and composition (Act 1) and provenance (Met, AUC 0.699) are the larger
  effects. We should not oversell the clustering fix as the main finding,
  tempting as it is because it was the hardest work.

### Kapoor & Narayanan 2023 — leakage across the sciences
*Leakage and the reproducibility crisis in machine-learning-based science.*
Patterns 4(9):100804. <https://doi.org/10.1016/j.patter.2023.100804>

A survey finding leakage documented in **17 fields, affecting 294 papers**, with
a taxonomy of eight leakage types ranging from textbook errors to open research
problems, and model info sheets proposed as a reporting standard. They close
with a reproducibility study of civil war prediction: "When the errors are
corrected, complex ML models do not perform substantively better than
decades-old LR models."

**Why it matters here. The general frame, and the closest thing to a precedent
for Act 1's *shape* in any field.** Their civil-war result is our Act 1 with
different data: a complex model's advantage over a simple baseline evaporates
once the evaluation is fixed. Three uses:

- It is the citation for why this kind of work is worth a project at all: 294
  papers across 17 fields, so the failure mode is structural rather than
  anecdotal.
- Their eight-type taxonomy is a checklist we can be audited against, and we
  should expect to be. Our homology leakage is their "non-independence between
  train and test"; the methionine artefact is closest to their "illegitimate
  feature" category.
- Their remedy is a *reporting* standard, not a new method. That is also what
  Paul et al. (§3.1) recommend. If this project has a recommendation, it should
  be in that register: report what your baseline gets and what your split
  costs, rather than proposing a new architecture.

### Geffen, Ofran & Unger 2022 — DistilProtBert
*DistilProtBert: a distilled protein language model used to distinguish between
real proteins and their randomly shuffled counterparts.* Bioinformatics
38(Suppl. 2):ii95–ii98. <https://doi.org/10.1093/bioinformatics/btac474>

A distilled ProtBert, evaluated on exactly the real-vs-shuffled task: 12,703
human proteins (20–512 aa) shuffled with uShuffle preserving k-let
distributions for k = 1, 2, 3, then h-CD-HIT filtered at 0.9/0.5/0.1 to reduce
train/test homology. DistilProtBert reaches test AUC 0.92 / 0.91 / 0.87 for
singlet / doublet / triplet shuffling; full ProtBert 0.93 / 0.92 / 0.92; a
BiLSTM baseline only 0.71 / 0.68 / 0.61. Their reasoning is ours: because
shuffling preserves k-let composition, a model relying on composition alone
must fail, so success shows proteins have structure beyond composition.

**Why it matters here. The methodological precedent for Act 2, and it tightens
three separate things.**

- **The logic of the control is established**, in a peer-reviewed venue, before
  BATTLE-AMP. Act 2 is a known design applied to a new question, and the README
  should cite this rather than present the reasoning as fresh.
- **Our 0.9307 is right where theory predicts.** Their singlet-shuffle AUC is
  0.92 on whole human proteins; we get 0.9307 on 25-residue peptides. Close
  agreement across very different sequence lengths, which is reassurance that
  Act 2 is measuring the intended thing.
- **A concrete improvement available to us, and a limitation to admit.** Their
  k = 2 and k = 3 shuffles preserve dipeptide and tripeptide frequencies, and
  performance degrades as k rises (0.92 → 0.87 for DistilProtBert, 0.71 → 0.61
  for the BiLSTM). Our Act 2 uses only singlet shuffling, so it controls
  composition but not local k-mer statistics, meaning part of our 0.9307 could
  be the CNN reading dipeptide frequencies rather than arrangement proper. A
  doublet-preserving Act 2 would be the single most valuable follow-up this
  document suggests, it needs only uShuffle, and until it is run the honest
  phrasing is "arrangement at identical amino acid composition", not "at
  identical local statistics".
- Their BiLSTM underperforming the transformer by 20+ points also sits beside
  our own BiLSTM result, though the architectures and task differ too much for
  this to be more than suggestive.

---

## 6. What was searched for and not found

Stated so that nobody mistakes absence of a citation for absence of a search.

- **The initiator-methionine artefact.** No publication was found naming it as
  a label artefact in AMP or peptide datasets, searched across PubMed, bioRxiv
  and the web for initiator methionine, mature-peptide-versus-precursor
  labelling and provenance artefacts. The general phenomenon has a home
  (Bernett et al., §5); this specific instance appears to be unreported, so the
  README claims it as a finding of this project while noting it is a simple
  observation anyone could have made and the search was not exhaustive.
- **AMPlify specifically re-evaluated under homology control.** Not found.
  Sidorczuk et al. do not include it among their 11 sampling methods; Paul et
  al. report three published benchmarks but AMPlify could not be confirmed as
  one of them, because the full text would not load from any of the three
  routes tried and only the abstract was read. **This is an open item**: if
  AMPlify is in their analysis, our overlap with them is larger than stated
  above and §3.1 needs revising. Worth one more attempt at the PDF before the
  talk.
- **A measured non-AMP set at scale.** Not found. Every benchmark examined here
  builds negatives by assumption (keyword exclusion, or absence of a record).
  GenPept-Curated-2025 lists validated negatives as future work. Our Limitations
  should present the arbitrary negative set as a field-level gap, not an AMPlify
  defect.

---

## 7. Where this leaves the project

Written out plainly, because this is the part a grader tests.

**Not ours.** That ML results collapse when evaluation leakage is fixed, and
that a simple baseline then catches up (Kapoor & Narayanan 2023, across 17
fields). That AMP benchmarks specifically are inflated by confounds unrelated to
antimicrobial activity (Sidorczuk 2022; Paul 2026; Chen 2026). That
homology-controlled cluster splitting is the right default (Pham 2026; Zhou
2026; Paul 2026; Chen 2026). That composition can suffice where sequence order
is assumed necessary (Minhas 2017; Adamczyk). That shuffled sequences make a
sound composition-matched control (Geffen 2022; Szymczak 2026). Every pillar but
the first has prior art, and four of those references are newer than the
project's premise.

**A caution the two November preprints agree on, and we should adopt.** Paul et
al. found their homology term shrank over redrawn partitions; Chen et al. found
the split effect's magnitude *and sign* vary across benchmark configurations
(−0.046 to +0.057 MCC). So the clustering correction should be presented as a
measurement of AMPlify, not as a general result about AMP benchmarks.

**Ours, as far as this search can tell.**

1. **The decomposition itself.** Act 1 and Act 2 on the *same* dataset, split
   and models, turning "the benchmark is biased" into a measurement: composition
   accounts for 0.9365 of the 0.9611 a tuned sequence model reaches, while the
   same architecture reaches 0.9307 when composition is removed by construction.
   Sidorczuk et al. explicitly did not test whether simple features alone
   separate the classes; this does.
2. **The reconciliation in §3.3.** BATTLE-AMP's benchmark-trained models fail
   on shuffles while our benchmark-trained architecture succeeds when trained on
   them, so the capability exists and the benchmark does not elicit it. That
   joins two 2026 results into one claim and may be the most defensible new
   thing here.
3. **The initiator-methionine artefact on AMPlify** (41% vs 1.4%, AUC 0.699
   alone), apparently unreported, and sharpened by AMPlify's own Methods:
   they controlled length deliberately and succeeded (our length AUC 0.503),
   which means composition and provenance are the shortcuts that remain.
4. **The clustering correction.** Greedy representative assignment moved to
   connected components on the same graph, which raised measured leakage from
   0.5 to 2.0 AUC points at 3-mer/0.40 and grew it in all seven settings. Methodological
   housekeeping rather than a result, and Bernett et al. are a caution against
   overselling it.
5. **The ablation**, chiefly the width-1 control (−0.119 AUC) and the three
   BiLSTM variants losing at 4–12× the cost, which locate the useful order
   information in ~7–11 residue windows. Adamczyk et al. reach the same
   conclusion independently, which strengthens it and means we are confirming
   rather than discovering.

**The honest one-sentence positioning:** a replication on the standard AMPlify
benchmark with a stricter homology control, which quantifies how much of that
benchmark is composition and provenance rather than arrangement, and reconciles
two 2026 results about whether sequence models read order at all.

Nothing found in this search contradicts a number in this project. Three
references anticipate parts of its design, one (§3.3) initially appears to
contradict its main result and on reading does not, and three (§3.1, §3.6, §4)
supply independent corroboration of findings we had treated as our own.

**One structural weakness this review exposes, worth naming before a grader
does.** Both November 2026 audits (§3.1, §3.6) use a *frozen ESM-2* classifier
as their fixed probe, rather than training a model of their own. That is the
better design for an audit: it removes the worry that the result depends on how
well the probe was tuned, precisely the worry that forced this project's
23-configuration ablation. Our tuning answers the objection adequately, but if
the project were restarted, a frozen protein language model would be the probe
to use. Honest answer if asked: "two groups independently chose a better
instrument than mine, and I had to spend a session on tuning to earn the same
confidence."
