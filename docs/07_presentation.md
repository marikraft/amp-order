# Presentation script: "Does a model need to read the order?"

Advanced Deep Learning, ZHAW. Built for a **tight 5:00**. Two optional slides
are marked at the end, to add only if 10 minutes turn out to be allowed.

**How to use this file.** Each slide gives the title, the figure, the bullets
that go on the slide (never more than four, never any code), the target time,
and the **spoken text**, written to be said out loud rather than read off the
slide. The spoken text is about 775 words, which is 5:04 at 153 words per
minute, a normal presenting pace, and no single slide runs faster than 161.
Time yourself once out loud; silently you will always be faster than you are on
the day. If you land long, cut the BiLSTM and tuning sentences on slide 7,
which buys about 15 seconds. If you land short, spend it on pauses in slides 6
and 8 rather than on more content.

**Works live or recorded.** Nothing in the script depends on the audience
reacting, and no bullet says "as you can see". If you record it, the only
change is at the very end: swap the closing line for the one marked
*(recorded version)*.

---

## Time budget

| # | Slide | Figure | Target | Running |
|---|---|---|---|---|
| 1 | The question | — | 0:20 | 0:20 |
| 2 | The task and the benchmark | — | 0:25 | 0:45 |
| 3 | Related work, and an apparent contradiction | — | 0:33 | 1:18 |
| 4 | What is actually in the data | fig2 + fig4 | 0:37 | 1:55 |
| 5 | Model and the two experiments | schematic | 0:35 | 2:30 |
| 6 | Results | **fig6** | 1:00 | 3:30 |
| 7 | Tuning, and what the CNN reads | fig7 | 0:40 | 4:10 |
| 8 | The reconciliation, and the limits | — | 0:50 | 5:00 |

Slides **6 and 8 are the two that cannot be cut**. 6 is the result, 8 is the
argument that makes the result mean something. If you overrun earlier, take the
time out of slide 7, then slide 5. Slides 3 and 8 are a matched pair: 3 sets up
the apparent contradiction and 8 resolves it, so do not shorten one without the
other.

---

## Slide 1 — The question

**Figure:** none. Title slide. One sentence, large.

**On the slide**
- Does a model need to read the *order* of a peptide's amino acids, or is
  counting them enough?
- Antimicrobial peptide classification, standard benchmark
- Your name · Advanced Deep Learning · December 2026

**Spoken (0:20)**

> Antimicrobial peptides are short protein fragments that kill bacteria. They
> are one candidate for replacing the antibiotics we are losing, and deep
> learning screens them. So: does a model need to read the *order* of the amino
> acids, or is counting them enough? That turned out to be a question about the
> benchmark.

*Covers: explain the task.*

---

## Slide 2 — The task and the benchmark

**Figure:** none, or a tiny schematic of a sequence string → label. Keep it plain.

**On the slide**
- Input: an amino-acid sequence. Output: antimicrobial, yes or no
- Standard public benchmark: AMPlify, 4,100 peptides vs 4,099 non-peptides
- Two models, same split: 24 composition features vs a character-level CNN
- The composition features are **order-blind by construction**

**Spoken (0:25)**

> The task is binary. A sequence in, a label out. I use the standard AMPlify
> benchmark, four thousand peptides per class, and put two models on the same
> split. The first sees only composition: residue
> frequencies, length, charge, hydrophobicity. All twenty-four of those
> features stay the same if you shuffle the sequence. The second reads the
> sequence itself. The gap between them is my measurement.

*Covers: explain the task; part of the model explanation.*

---

## Slide 3 — Related work, and an apparent contradiction

**Figure:** none. Six references, grouped in three lines. Author + year only on
the slide; the full list goes in the README.

**On the slide**
- Sequence models for AMPs: Veltri 2018 (CNN+RNN), Li 2022 (AMPlify, the data)
- The shuffle control has precedent: Geffen 2022, Szymczak 2026. **Not my invention**
- Evaluation is under audit: Szymczak 2026 (BATTLE-AMP), Paul 2026, Chen 2026
- BATTLE-AMP: published models score **FPR > 0.8** on shuffled actives

**Spoken (0:33)**

> Two things I want to be upfront about. First, the shuffle control I am about
> to show you is not my invention. Geffen used it on whole proteins in 2022,
> and BATTLE-AMP used it on peptides in 2026, before me. Second, BATTLE-AMP
> benchmarked twenty-one published AMP predictors, and almost all of them fail
> on shuffled sequences, with false-positive rates above eighty percent. That
> looks like it contradicts my result. It does not, and why it does not is my
> last slide.

*Covers: related work.*

**Canonical citation list: `docs/06_related_work.md`**,
16 references with every DOI verified there. That file is the single source of
truth for the references and for how they are worded in the README. The seven
below are a reading copy, so you have the one-line version in your head while
you present. If the two ever disagree, session 6 wins.

**The references that matter for the talk:**

| Work | What it gives you |
|---|---|
| Veltri, Kamath & Shehu (2018), *Bioinformatics* 34:2740. doi:10.1093/bioinformatics/bty179 | The canonical CNN+RNN AMP classifier. The architecture family I am testing. |
| Li et al. (2022), *BMC Genomics* 23:77. doi:10.1186/s12864-022-08310-4 | AMPlify. The source of my dataset. |
| **Szymczak et al. (2026)**, *Briefings in Bioinformatics* 27(6):bbag649. doi:10.1093/bib/bbag649 | BATTLE-AMP. 48 methods reviewed, <25% reproducible; 21 variants benchmarked. Their "SyntheticShuffled" negatives are **the design of my Act 2, published first** (preprint June 2026). Published models fail it: 9 of 21 variants at FPR > 0.80, none above MCC 0.17. Their activity-cliff test: AUC 0.48–0.61, chance. |
| **Geffen, Ofran & Unger (2022)**, *Bioinformatics* 38(Suppl. 2):ii95. doi:10.1093/bioinformatics/btac474 | DistilProtBert, real-vs-shuffled on 12,703 human proteins. **The peer-reviewed precedent for the shuffle control.** Singlet-shuffle AUC 0.92, falling to 0.87 when doublets are preserved — my 0.9307 on 25-residue peptides sits right where this predicts. |
| Paul et al. (2026), bioRxiv. doi:10.64898/2026.11.18.767483 | Homology control costs 0.067 MCC and length matching a further 0.115; a length-only classifier beats chance on their benchmark. |
| Chen et al. (2026), bioRxiv. doi:10.64898/2026.11.20.768089 | Random vs cluster-disjoint splitting: MCC 0.932 vs 0.718 on DRAMP; 75.6% of random test sequences share a cluster with training. But across their other three configurations the split effect ranged from −0.046 to +0.057 MCC — **magnitude and sign depend on the benchmark**. |
| Kapoor & Narayanan (2023), *Patterns* 4:100804. doi:10.1016/j.patter.2023.100804 | Leakage as a cross-field reproducibility failure. The general frame. |

Four things to have straight behind this slide. The first two are corrections
to how this project was framed until 9 December. Get them right and the talk is
much harder to attack.

- **Act 2's design is not mine.** Shuffling actives to build
  composition-identical negatives is Geffen 2022 (peer-reviewed, whole
  proteins) and BATTLE-AMP's preprint from June 2026 (peptides). Say "a control
  with precedent". What is still mine: using it as the second half of a
  decomposition against Act 1 on the same split and the same models, plus the
  algebraic observation that shuffle-invariant features are *forced* to 0.500
  rather than merely measured there.
- **BATTLE-AMP's result contradicts mine on the surface, and the reconciliation
  is the best thing in the project.** They test benchmark-trained models
  zero-shot, so those models were never asked to read order. I train on the
  shuffled task, so I measure whether the architecture *can*. Capability
  exists; the benchmark fails to elicit it. That is slide 8, and it is more
  defensible as "new" than anything else here. Never phrase your result as
  "deep models read order and the field knows it", because the field's deployed
  models demonstrably do not.
- **Paul et al.'s length bias does not transfer, and now you can prove why.**
  Length alone gives AUC 0.503 in AMPlify. That is not luck: AMPlify's Methods
  say they sampled negatives "matching the number and length distribution of
  sequences in the positive set", explicitly "so that the model did not learn
  to distinguish classes based on sequence lengths". They closed the length
  shortcut deliberately and it worked, which left composition and provenance
  wide open. The role length plays in Paul's benchmark is played here by the
  initiator methionine (optional slide A).
- **Do not generalise the 2.0-point leakage number.** Chen 2026 found the split
  effect varies in magnitude *and sign* across benchmarks. My 2.0 AUC points is
  a measurement on AMPlify, not a constant for the field.

---

## Slide 4 — What is actually in the data

**Figure:** `fig2_composition.png` left, `fig4_redundancy.png` right. Two panels,
side by side.

**On the slide**
- The classes are written in a different alphabet: K +4.0, G +3.2, L +2.5; D and E −2.3 each
- Length tells you nothing (AUC 0.503)
- The positives are **families**: 56% have a near-duplicate in the set; the negatives mostly do not
- A random split therefore leaks, so everything here uses a homology-controlled split

**Spoken (0:37)**

> On the left, the difference in amino-acid composition between the classes.
> Lysine alone moves four percentage points. The classes are written in a
> different alphabet, already a warning that a model which only counts residues
> has plenty to work with. On the right, for every peptide, how similar its
> nearest neighbour is. More than half the positives have a close relative. The
> negatives are mostly strangers. That asymmetry means a random split puts
> relatives on both sides, so every number here comes from a split that forces
> homologous peptides onto the same side.

*Covers: analyse and visualize the data; part of problems encountered.*

**Keep in your head, do not put on the slide:** the cationicity in this dataset
comes from lysine and from the *absence* of D and E. Arginine actually goes the
wrong way, −1.5 points. Do not say "rich in K and R". The textbook line is only
half true here, and this is exactly the kind of thing a grader catches.

---

## Slide 5 — The model, and the two experiments

**Figure:** a simple two-panel schematic you draw yourself (boxes and arrows,
no code):
*Left:* sequence → embedding → three parallel convolutions → global max-pool →
dense → label.
*Right:* Act 1 = AMP vs collected non-AMP. Act 2 = AMP vs **shuffled copy of
itself**.

**On the slide**
- Character-level CNN: embedding 32, three filter widths 7/9/11, 64 filters each, 2 conv layers, global max-pooling
- Adam 1e-3, weight decay 1e-4, dropout 0.3, 20 epochs, batch 64
- **Act 1:** the standard benchmark
- **Act 2:** negatives replaced by shuffled copies of the positives, so composition is identical by construction

**Spoken (0:35)**

> The sequence model is a character-level CNN. Each amino acid gets a
> thirty-two dimensional embedding. Three parallel convolutions, widths seven,
> nine and eleven, scan for local motifs. Global max-pooling asks only whether
> a motif occurs anywhere, which makes the model length-invariant. Adam,
> dropout and weight decay: I come back to how those were chosen. Then the
> experiment. Act one is the benchmark as published. Act two keeps the
> positives, but every negative is a shuffled copy of a real peptide. Same
> counts, different order. Composition is identical by construction, so
> composition cannot answer.

*Covers: model, architecture, optimizers, regularization; experiment design.*

---

## Slide 6 — Results

**Figure:** `fig6_two_acts.png`, full width. The one essential slide.

**On the slide**
- Act 1: composition 0.936 · tuned CNN 0.961 → **2.5 points** for reading the sequence
- Act 2: composition 0.500 · tuned CNN **0.931** → **43 points**
- 8 seeds, homology-controlled split, error bars are standard deviations
- The 0.500 is the control working, not a measurement
- Published models score FPR > 0.8 on this task (Szymczak 2026). Mine was *trained* on it

**Spoken (1:00)**

> Left panel, the standard benchmark. Counting amino acids gets you nought
> point nine three six. The tuned CNN gets nought point nine six one. Reading
> the whole sequence is worth two and a half points.
>
> Right panel: same models, same split, shuffled negatives. The composition
> model sits exactly at chance, and the reason matters. All twenty-four
> features are shuffle-invariant, so a peptide and its shuffle have *identical*
> feature vectors with opposite labels. The model is algebraically forced to
> predict a constant. That nought point five is the control certifying that
> composition carries zero signal. It is not an empirical finding.
>
> The finding is the blue bar. The CNN reaches nought point nine three one: it
> distinguishes a real arrangement from a shuffled one at identical
> composition. Two and a half points on the benchmark, forty-three points when
> you force it to use order. The benchmark is not measuring what you would
> assume it measures.

*Covers: show and visualize results.*

**Pause after "forty-three points".** That contrast is the whole talk; give it
a beat.

---

## Slide 7 — Tuning, and what the CNN reads

**Figure:** `fig7_filter_width.png`.

**On the slide**
- 23 configurations (one change at a time, plus two combinations), 8 seeds, chosen on validation. Test touched once
- Width-1 filters are order-blind: **−12 points** (0.825)
- Accuracy climbs to width ~9 and stops → signal lives in windows of 7–11 residues
- Three BiLSTMs lose to the CNN at 4–12× the cost

**Spoken (0:40)**

> I did not take the architecture as given: twenty-three configurations,
> nearly all one change at a time, eight seeds, chosen on a cluster-respecting
> validation split. Tuning doubled the CNN's margin in act one: the original gap was
> partly a tuning artefact.
>
> Filter width one, with global pooling, can only report which residues appear
> somewhere. An order-blind convolution. It loses twelve points. Accuracy
> climbs to width nine, then flattens. So the order information lives in
> windows of seven to eleven residues, about two turns of an alpha helix. Three
> bidirectional LSTMs gained nothing at four to twelve times the cost, so the
> useful order information is local.

*Covers: experimentation and tuning; deeper model explanation.*

---

## Slide 8 — The reconciliation, and the limits

**Figure:** none. Three short blocks.

**On the slide**
- The standard benchmark is largely decided by **composition and provenance**, not by sequence order
- **The capability is in the architecture; the benchmark does not elicit it.** Mine reaches 0.931 *trained* on the shuffle task; published models fail it zero-shot
- Limits: real-vs-shuffled is far easier than active-vs-inactive at equal composition, so Act 2 is a **lower bound**. One dataset. My shuffle preserves single-residue frequencies only
- Next: doublet-preserving shuffles; strip the initiator methionine and re-run

**Spoken (0:50)**

> Act one showed this benchmark is decided by composition and provenance, not
> by order. Back to the contradiction. BATTLE-AMP tested models trained on
> this benchmark against shuffles, zero-shot. Those models were never asked to
> read order, so they never learned to. I trained on the shuffled task. Put
> those together: the capability is in the architecture, and the benchmark
> fails to elicit it. That is the audit in one sentence.
>
> The limits, honestly. Telling a real peptide from a shuffle is much easier
> than telling an active one from an inactive one of the same composition,
> where nothing currently works. So 0.931 is a lower bound, not a
> performance claim. And my shuffle preserves single-residue frequencies, not
> dipeptide ones. The lesson: before you trust a score, find out what your
> benchmark is measuring.

*Covers: problems encountered; further work; conclusion.*

**(recorded version)** replace the last sentence with: "The code, the figures
and all the numbers are in the repository linked on this slide."

---

# Optional slides — only if 10 minutes are allowed

Add them in this order. Each is self-contained, so one or both can go in.

## Optional A — "The negatives still carry their initiator methionine" (+0:40)

**Insert after slide 4.** Figure: `fig3_first_residue.png`.

**On the slide**
- 41% of non-AMPs start with M · 1.4% of AMPs
- That one rule alone: **AUC 0.699**, as good as net charge (0.711)
- Because the negatives are whole proteins and the positives are mature peptides
- Does not touch Act 2: shuffled negatives have no provenance

**Spoken (0:40)**

> I found this while simply describing the data, and it is the single
> strongest piece of evidence for my argument. Four in ten of the negatives
> start with methionine. One in a hundred of the positives do. The reason is
> not biology. The negatives are whole protein entries, which keep their
> initiator methionine, and the positives are mature peptides cut out of a
> precursor. A classifier that asks nothing but "does it start with M" gets AUC
> nought point seven. So the benchmark is partly measuring where the sequences
> came from. It cannot affect act two, though, where the negatives are shuffles
> of the positives themselves.

This is the first thing to add back if there is time. It is why slide 8 says
"composition **and provenance**".

## Optional B — "My first clustering was wrong" (+0:40)

**Insert after slide 4, or after A.** Figure: `fig5_leakage.png`.

**On the slide**
- First attempt: greedy clustering. If A~B and B~C but A≁C, A and C land in different clusters
- Fix: connected components on the same similarity graph. Exact, and 500× faster
- Measured leakage quadrupled on this dataset: 0.5 → **2.0 AUC points** at the main setting
- Both models lose about equally, so honest splits do not favour the CNN

**Spoken (0:40)**

> One problem worth showing, because it changed a number I had already
> written down. My first homology control was greedy: each peptide joins the
> first cluster it is similar enough to. But greedy cannot merge a chain. If A
> is like B and B is like C, but A is not like C, then A and C end up
> separated, and relatives still cross the split. Replacing it with connected
> components on the same graph quadrupled the leakage I was measuring on this
> dataset. Two AUC points, not half a point. And both models lost about
> equally, so fixing it did not flatter my own conclusion.

---

# Criterion → slide map

Check this against his brief before you submit. Every criterion has a home.

| His criterion | Where it is covered | Weight |
|---|---|---|
| Explain the task | Slides 1–2 | 0:45 |
| Related work | Slide 3 + slide 8's reconciliation (full list: `docs/06_related_work.md`) | 0:33 |
| Analyse and visualize the data | Slide 4 (fig2, fig4); optional A (fig3) | 0:37 |
| Explain model, architecture, optimizers, regularization | Slide 5 (architecture, Adam, dropout, weight decay); slide 7 adds the evidence for each choice | 0:35 |
| Experimentation and tuning, not a copied model | Slide 7 — 23 configurations, 8 seeds, validation-only selection, the BiLSTM comparison | 0:40 |
| Show and visualize results | Slide 6 (fig6) | 1:00 |
| Problems encountered | Slide 4 (leakage), slide 8 (limitations), optional B (the clustering bug) | woven in |
| Further work | Slide 8 | within 0:50 |

The criterion carrying the least time is **further work**, which is also the
one a grader can verify from the README instead. Related work is no longer a
thin slide. After the 9 December corrections it sets up the contradiction that
slide 8 resolves, which is the strongest argument in the talk, so do not treat
it as a formality.

Deliberately **not** in the 5-minute version: the full ablation table (fig9),
the learning curve (fig8), the descriptor distributions (fig1), and the
reproduction of the original report. All of them belong in the README.

---

# Likely questions, with short answers

Say these in two or three sentences. Do not expand unless asked again.

**"Why exactly 0.500, and why zero variance? That looks like a bug."**
> Because it is algebra, not measurement. All twenty-four features are
> shuffle-invariant, so a peptide and its shuffle get identical feature vectors
> with opposite labels. Any model fitted on them is forced to a constant
> prediction, which gives AUC exactly one half on every seed. If I had seen
> anything other than 0.500 I would have gone looking for a leak in my own
> code. It is the control certifying that composition carries zero signal; the
> result of act two is the CNN's 0.931.

**"Is shuffling a legitimate negative? Those aren't real proteins."**
> It is a legitimate *control*, and it is not my idea. Geffen used it on human
> proteins in 2022 and BATTLE-AMP on peptides in 2026, both for the same
> reason. The claim it supports is narrow: at identical composition, the CNN
> still separates real arrangement from shuffled arrangement. That is exactly
> the comparison the standard benchmark cannot make, because its two classes
> differ in composition. And the limitation is on my last slide. Real-versus-
> shuffled is much easier than active-versus-inactive at matched composition,
> so act two is a lower bound on the real problem, not a performance claim.

**"Your shuffle preserves amino-acid counts, but not dipeptide frequencies.
Could the CNN just be reading those?"**
> Partly, and I cannot rule it out. This is the sharpest question you can ask
> me. I shuffle at the single-residue level, so dipeptide and tripeptide
> statistics are not controlled. Geffen's numbers suggest how much that costs:
> their AUC falls from 0.92 to 0.87 when doublets are preserved, so most of the
> signal survives, but not all. A doublet-preserving shuffle with uShuffle is
> the single most valuable follow-up I have. Until I run it, the honest
> phrasing is "arrangement at identical amino-acid composition", not "at
> identical local statistics".

**"Is your clustering correct?"**
> Yes, and the graph is exact rather than approximate: two peptides that share
> no k-mer have Jaccard similarity zero, so building the similarity graph from
> an inverted k-mer index cannot miss an edge. What I fixed was the clustering
> rule on top of it. Greedy assignment cannot merge a chain of similar
> peptides; connected components can, and under components the singletons are
> exactly the peptides with no edge at all. Greedy reproduced my earlier run
> exactly, so the two rules are comparable on the same edge list.

**"How many times did you touch the test set?"**
> Once, at the end, with the single configuration chosen on validation. The
> ablation and the epoch budget were decided on a validation slice carved out
> of the training half, with an inner split that also respects clusters.
> Otherwise the validation ranking would reward memorising relatives. With 23
> configurations and a split variance of about one AUC point, selecting on test
> would have returned an inflated number by construction.

**"Two and a half points sounds like the CNN is just better. Why is that an audit?"**
> Compare the two panels. The same model gains two and a half points when the
> negatives are the collected ones and forty-three when the negatives are
> shuffles. If the benchmark were measuring sequence structure, those two
> numbers would be closer. The size of the gap between them is the measurement.

**"BATTLE-AMP says models can't do this. You say yours can. Which is it?"**
> Both, and the difference is what was trained. They evaluated models trained
> on the standard benchmark against shuffles those models had never seen, and
> got false positive rates above eighty percent, with no model above MCC 0.17.
> Those models were never asked to read order, so they did not learn to. I
> trained on the shuffled task and got 0.931. So the architecture can read
> arrangement; the standard benchmark just never asks it to. That is my
> conclusion, and their result is the other half of the evidence for it.

**"Why not a transformer, or a protein language model like ESM?"**
> Because the question is what *kind* of information decides the task, not how
> high the score can go. For that I need a model whose receptive field I can
> vary, which is exactly what the filter-width ablation does. A frozen protein
> language model is the obvious next step, and both 2026 audits report that a
> frozen ESM-2 embedding is competitive, so I would expect it to do well. It
> would not change act two's design.

**"Your dataset is small. Is 8 seeds enough?"**
> Eight seeds on a homology-controlled split, where the seed controls both the
> split and the initialisation, so the spread I report is the total variability.
> The key comparisons are paired per seed, which cancels the split variance:
> the tuned CNN beats the baseline on all eight seeds, +0.011 ± 0.002. What
> eight seeds do not give me is a confidence interval, and I do not claim one.

**"What is new here?"**
> Not the CNN, not the dataset, and not the shuffle control. All three have
> precedent and I say so on the related-work slide. What is mine is four
> things. The reconciliation: published models fail the shuffle test zero-shot,
> while the same architecture trained on it reaches 0.931, so the capability is
> in the architecture and the benchmark does not elicit it. The decomposition:
> both acts on the same split with the same models, so the two numbers are
> directly comparable. The clustering correction, which showed the real leakage
> on this dataset is two AUC points rather than half a point. And the
> initiator-methionine artefact, which I found by describing the data rather
> than by looking for it.

**"Did you consider that the CNN might just be memorising the positives in act two?"**
> It is the same homology-controlled split in both acts, so the test peptides
> have no close relatives in training. That is also why act two dropped from
> 0.937 on a random split to 0.931 once the split was fixed: the positives in
> act two are still real AMPs with real near-duplicates among them, so the
> leakage correction applies there too. I quote the 0.931.

**"Why ROC-AUC and not accuracy or MCC?"**
> AUC is threshold-free, and the comparison I care about is between models, not
> at an operating point. The classes are balanced by construction, so AUC is
> not flattering anything. The audits I cite use MCC; if I reported MCC the
> picture would be the same but I would also have to defend a threshold.

---

# Things to have ready but not say

- **Numbers that must not appear anywhere.** The old Act 1 figures 0.939/0.949,
  the Act 2 figure 0.937, and the "CNN margin is about 1 point" line are all
  superseded. The slides use 0.7208 / 0.8364 / 0.9365 / 0.9501 / **0.9611** for
  Act 1 and 0.5000 / 0.9139 / **0.9307** for Act 2.
- **Phrasing to get right.** The CNN distinguishes a real arrangement from a
  shuffled arrangement *at identical amino-acid composition*. It does not "find
  the right peptide despite shuffling", it does not "learn the sequence", and it
  is not "at identical local statistics", because dipeptide frequencies are not
  controlled. Say the wrong version of this sentence and the whole argument
  sounds like something else.
- **Three claims you must not make**, all of which an earlier version of this
  project implied: that the shuffle control is novel (it is Geffen 2022 and
  BATTLE-AMP), that BATTLE-AMP simply agrees with you (on the surface it
  contradicts you, and slide 8 is the resolution), and that two AUC points of
  leakage is a general finding (Chen 2026 shows it varies in sign by
  benchmark).
