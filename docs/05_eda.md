# Session 5 — data description and the figure set

Nine figures, all produced by one command from the raw data and the stored
results:

```
python make_figures.py          # all nine, ~40 s
python make_figures.py fig6                      # one by name
```

Output: `figures/`, inside the repo so the README can link them with
a relative path. Each figure is saved as a 200 dpi PNG (slides, README) and an
SVG. The code is `make_figures.py`, with the shared style in
`figstyle.py`. Nothing in it trains a model, since the model numbers
are read from `results/*.json`, so it runs without torch or scikit-learn and is
cheap to re-run after any wording change.

Two colours carry everything, and they mean the same thing throughout:
**blue = AMP, and the sequence models; orange = non-AMP, and the
composition-feature models.** They were checked with a colour-vision validator
rather than by eye (worst-pair separation ΔE 26.6 under protanopia, 35.2 for
normal vision), and every orange mark also carries a text label, so colour is
never the only channel.

---

## What the EDA found that I did not already know

Two things turned up while describing the data. One of them complicates the
story, so both are written down here.

**1. Arginine goes the wrong way.** AMPs are famously cationic, so I expected
K, R and C to be enriched. K is up 4.0 points and C up 1.3, but **R is down
1.5 points** (4.9% of residues in AMPs against 6.3% in non-AMPs). The
cationicity of this AMP set comes from lysine and from the *absence* of
aspartate and glutamate (both down 2.3 points), not from arginine. It changes
no conclusion, but it is a detail to get right if anyone asks: "AMPs are rich
in K and R" is the textbook line, and this dataset only supports half of it.

**2. The negative class still carries its initiator methionine.** 41% of the
non-AMP entries start with M, against 1.4% of the AMPs. The negatives are whole
protein entries and the AMPs are mature peptides, cut out of a precursor. The
rule "does it start with M" alone separates the two classes at **AUC 0.699**,
about as well as net charge does (0.711). Methionine is also the third most
discriminative residue by composition alone, after K and G.

This is a provenance artefact, not biology, and it matters in three ways:

- It **strengthens the project's thesis**. The claim is that the standard
  benchmark measures something other than "is this peptide antimicrobial", and
  here is a second, independent mechanism by which it does so.
- It **does not touch Act 2.** Act 2's negatives are shuffled copies of the
  AMPs themselves, so there is no Met artefact and no provenance difference at
  all. The CNN's 0.931 there is unaffected.
- It **does qualify the Act 1 sentence.** "Composition decides this benchmark"
  is still true, but part of what composition is reading is how the sequences
  were collected. Say "composition and provenance", not "composition and
  biology".

**Cheap follow-up, if there is time before the 14th:** strip a leading M from
every sequence and re-run Act 1 (about 25 minutes, no new code beyond one line
in the loader). If the numbers barely move, the artefact is already covered by
composition and the Act 1 story is untouched. If the CNN's margin shrinks, that
is worth a sentence on the limitations slide. Nice to have, not a blocker. The
figure and the number stand on their own.

---

## The figures

### For the 5-minute talk

Four figures carry the talk: **fig2, fig4, fig6, fig7**. fig6 is the one that
cannot be cut.

### fig1 — `fig1_descriptors`
Length, net charge and mean hydrophobicity, AMP vs non-AMP, as overlapping
distributions. Each panel carries the two class medians and the AUC that
descriptor reaches on its own (descriptive only: whole dataset, no split, no
model, so not comparable with the held-out model numbers in fig6).

Length 25 vs 27 residues, AUC 0.503. Charge 3 vs 0, AUC 0.711. Hydrophobicity
0.20 vs −0.20, AUC 0.607.

> *To say:* "Length tells you nothing here. The two classes sit on top of each
> other, AUC 0.50. Charge and hydrophobicity do separate them. So whatever this
> benchmark is measuring, it is not peptide size."

### fig2 — `fig2_composition`
The per-residue difference in mean amino-acid fraction, sorted. Blue bars are
enriched in AMPs, orange in non-AMPs. K +4.0, G +3.2, L +2.5 at one end;
E −2.3, D −2.3, M −1.6, R −1.5 at the other.

> *To say:* "The two classes are written in a different alphabet. Lysine alone
> moves four percentage points. That is why a model that only counts amino
> acids gets to 0.937. The signal is sitting right there in the counts."

### fig3 — `fig3_first_residue`
First residue of each sequence, as paired bars. The initiator-methionine
artefact described above.

> *To say:* "While describing the data I found this. Four in ten negatives
> start with methionine, one in a hundred positives do, because the negatives
> are whole proteins and the positives are mature peptides. A classifier that
> asks only that one question gets AUC 0.70. The benchmark is partly measuring
> where the sequences came from."

This is an optional slide for a tight five minutes, but it is the single
strongest piece of evidence for the audit framing, so it is the first thing to
add back if the talk runs short.

### fig4 — `fig4_redundancy`
Nearest-neighbour 3-mer Jaccard similarity for every peptide, by class.
Medians 0.57 for AMPs and 0.18 for non-AMPs. Note what the figure shows
honestly: the negatives are *mostly* unrelated (a sharp peak near 0.1) with a
redundant minority, since 26.8% of them still have a neighbour above 0.5,
against 55.6% of AMPs.

The caption says "the most similar of the other 8,198 peptides, either class",
which is what the code computes, not nearest neighbour within the class.

> *To say:* "The positives are families: more than half of them have a close
> relative in the same set. The negatives are mostly strangers. That asymmetry
> is why a random train/test split leaks, and the reason every number in this
> project comes from a homology-controlled split."

### fig5 — `fig5_leakage`
Seven k-mer/threshold settings, each as a pair: AUC points lost against a
random split under greedy clustering (grey) and under connected components
(blue). Every drop grows. The main setting (3-mer, 0.40) goes from 0.5 to 2.0
points, in bold.

The 3-mer/0.20 row (5.0 points) is in the figure with its caveat in the
caption: one component there holds 760 peptides, so part of that drop is a
lumpy split rather than leakage removed.

> *To say:* "Our first clustering was greedy, and greedy can't merge a chain:
> if A is like B and B is like C, A and C end up in different clusters.
> Switching to connected components on the same graph roughly quadrupled the
> measured leakage. The honest cost of homology control is two AUC points, not
> half a point."

### fig6 — `fig6_two_acts`   ← the main figure
The two acts side by side, same five model rows in both panels, same x-axis
from 0 to 1, chance marked at 0.5. Error bars are the standard deviation over
8 seeds.

Act 1: charge 0.721, logreg 0.836, GBM 0.936, CNN untuned 0.950, CNN tuned
0.961. Act 2: GBM 0.500, CNN untuned 0.914, CNN tuned 0.931.

The axis deliberately runs from 0, not from 0.45. Act 1's message *is* that
composition and the CNN nearly tie; cropping the axis would turn a 2.5-point
gap into a visual landslide and argue against our own conclusion.

The annotation on the Act 2 orange bar says "pinned at chance by construction,
not by measurement": keep that wording. All 24 features are shuffle-invariant,
so a peptide and its shuffle have identical feature vectors with opposite
labels and any model on them is algebraically forced to a constant prediction.
The 0.500 is the control working; the *result* of Act 2 is the CNN's 0.931.

> *To say:* "Left: the standard benchmark. Counting amino acids gets 0.936, the
> tuned CNN 0.961. Two and a half points for reading the whole sequence.
> Right: same models, same split, but the negatives are now shuffled copies of
> the positives, so composition is identical by construction and the feature
> model is pinned at chance. The CNN still gets 0.931. Same architecture, same
> data: it wins by 2.5 points on the benchmark and by 43 points when you force
> it to use order. The benchmark is not measuring what you would assume."

### fig7 — `fig7_filter_width`
Validation AUC against convolution filter width, single-branch models, with the
two three-branch configurations as reference lines. Width 1 collapses to 0.825;
3 → 5 → 9 climbs to 0.943, where it meets the three-branch baseline.

> *To say:* "Width 1 with global max-pooling can only report which residues are
> present anywhere, an order-blind convolution, and it loses twelve points.
> Accuracy keeps climbing to about width 9 and then stops. So the order
> information the model uses lives in windows of roughly 7 to 11 residues,
> which is about two turns of an α-helix. That is a plausible scale for an
> amphipathic motif, and it is a better answer to 'what does the CNN read' than
> the gap to the feature model."

### fig8 — `fig8_learning_curve`
Validation AUC after each of 24 epochs, mean over 8 seeds with a ±1 sd band;
the 12-epoch and 20-epoch choices marked. Flat from about epoch 18, no
overfitting out to 24.

> *To say:* "The epoch budget was read off this curve rather than searched. 12
> epochs stopped about three tenths of a point early; 20 is on the flat part.
> The curve was measured on the baseline, not on the final model, so that is an
> inference and not a measurement."

### fig9 — `fig9_ablation`
The 22 variants as paired differences against the baseline CNN, sorted, with
the relative training cost as a text column on the right. 23 configurations in
total: the baseline is the zero line rather than a bar. Pairing
per seed removes the split-to-split variance, which is why these spreads are
smaller than the spread of each configuration on its own.

Reads at a glance: one change matters enormously (width 1, −0.119, the
order-blind control), two matter mildly (embedding 8 and 16, i.e. too little
capacity), the three BiLSTMs sit slightly below zero at 4–8× the cost, and
regularisation does nothing either way.

> *To say:* "Twenty-three configurations, nearly all of them one change from
> the baseline. Only the one that takes order away moves the result. The BiLSTMs are the
> interesting negative: they can in principle span the whole peptide and they
> gain nothing, for four to eight times the compute, which says the useful
> order information is local, consistent with the filter-width result."

This is a README figure rather than a slide: too dense for a projector at five
minutes.

---

## Conventions to defend if asked

- **Error bars are the standard deviation over 8 seeds**, not a standard error
  and not a confidence interval. The seed controls both the split and the
  weight initialisation, so it is the total variability a reader should expect.
  Stated in every caption that has error bars.
- **No cropped axes on the result figures.** fig6 runs 0 to 1. The ablation
  figure (fig9) is on a difference axis centred at zero, which is a different
  thing and is labelled as such.
- **Descriptive AUCs (fig1, fig3) are not model results.** Whole dataset, no
  split, nothing fitted. They say "how far does this one number get you", and
  they are deliberately not placed on the same figure as the held-out numbers.
- **The homology-controlled split is the default everywhere.** Only fig5 shows
  a random-split number, and only as the reference the drops are measured
  against.

## Files

- `make_figures.py` — all nine figures
- `figstyle.py` — colours, fonts, save helper
- `results/nn_similarity_values.npy` — cached per-peptide
  nearest-neighbour similarity (regenerated automatically if deleted)
- `figures/*.png`, `figures/*.svg`
