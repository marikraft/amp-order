"""Every figure in the project, from the raw data and the stored results.

    python make_figures.py            # all figures
    python make_figures.py fig6       # one figure by name

Outputs go to figures/, inside the repo so the README can link
them, as 200 dpi PNG (slides, README) and SVG. Nothing here trains a model:
the model numbers are read from results/*.json, so this script runs in seconds
and needs neither torch nor scikit-learn. It computes only the data
description (lengths, composition, charge, hydrophobicity) and the
nearest-neighbour similarity, the latter from the same code the clustering
uses.

Figure list, in the order the story tells them:
    fig1  data: length, net charge, hydrophobicity by class
    fig2  data: amino-acid composition difference between classes
    fig3  data: first residue, the initiator-methionine artefact
    fig4  benchmark redundancy: nearest-neighbour similarity by class
    fig5  homology leakage: greedy vs connected-component clustering
    fig6  results: the two acts side by side          <- the main figure
    fig7  filter width: where the sequence signal lives
    fig8  learning curve, 24 epochs
    fig9  the whole ablation as paired differences
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as fs
from figstyle import AMP, NONAMP, SEQ, COMP, GREY, INK, INK2, clean, save
from src import data, features

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


# ---------------------------------------------------------------- helpers

def load_data():
    seqs, y, _ = data.load(os.path.join(HERE, "data"), verbose=True)
    return np.array(seqs, dtype=object), np.array(y)


def rank_auc(values, y):
    """ROC-AUC of a single descriptor, by the rank identity (ties averaged).

    Descriptive only: computed on the whole dataset, with no train/test split
    and no model fitted. It answers "how far does this one number get you on
    its own", which is what the EDA panels need; the model AUCs in fig5 are
    held-out numbers on a homology-controlled split and are not comparable to
    these.
    """
    from scipy.stats import rankdata
    r = rankdata(values)
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def nn_similarity(seqs):
    """Max 3-mer Jaccard to any other peptide, per peptide. Cached on disk."""
    cache = os.path.join(RESULTS, "nn_similarity_values.npy")
    if os.path.exists(cache):
        v = np.load(cache)
        if len(v) == len(seqs):
            return v
    from src import cluster
    v = np.asarray(cluster.nearest_neighbour_similarity(list(seqs)), dtype=float)
    np.save(cache, v)
    return v


def result(name):
    with open(os.path.join(RESULTS, name)) as fh:
        return json.load(fh)


def two_class_legend(ax, labels=("AMP", "non-AMP"), **kw):
    handles = [Line2D([], [], color=AMP, lw=3), Line2D([], [], color=NONAMP, lw=3)]
    ax.legend(handles, labels, **kw)


# ---------------------------------------------------------------- figure 1

def fig1(seqs, y, X):
    """Length, net charge and hydrophobicity, AMP vs non-AMP.

    The point of the figure is the contrast between the three panels: length
    barely separates the classes, charge and hydrophobicity separate them
    clearly. That is already the project's thesis in miniature - what the
    benchmark's two classes differ in is composition.
    """
    panels = [
        ("Length (residues)", X[:, 20], np.arange(0, 102, 4), "upper right", "{:.0f}"),
        ("Net charge (K+R - D-E)", X[:, 21], np.arange(-20.5, 31.5, 2), "upper right", "{:.0f}"),
        ("Hydrophobicity (mean Kyte-Doolittle)", X[:, 22], np.linspace(-3.0, 3.0, 31), "upper right", "{:.2f}"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    for ax, (title, v, bins, loc, fmt) in zip(axes, panels):
        for mask, color, label in [(y == 1, AMP, "AMP"), (y == 0, NONAMP, "non-AMP")]:
            ax.hist(v[mask], bins=bins, density=True, histtype="step",
                    color=color, lw=2.0, label=label)
            med = np.median(v[mask])
            ax.axvline(med, color=color, lw=1.0, alpha=0.55)
        clean(ax)
        ax.set_title(title, pad=22)
        ax.set_ylabel("density" if ax is axes[0] else "")
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        m1, m0 = np.median(v[y == 1]), np.median(v[y == 0])
        auc = rank_auc(v, y)
        ax.text(0.0, 1.015,
                f"median {fmt.format(m1)} / {fmt.format(m0)}"
                f"      separates alone: AUC {auc:.2f}",
                transform=ax.transAxes, ha="left", va="bottom",
                fontsize=9.5, color=INK2)
        two_class_legend(ax, loc=loc)
    fig.suptitle("What the two benchmark classes differ in", x=0.005, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.text(0.005, -0.06,
             "4,100 AMP / 4,099 non-AMP (AMPlify). Vertical rules are class medians, AMP first. "
             "AUC is descriptive - that one descriptor alone, whole dataset, no split, no model.",
             ha="left", fontsize=9, color=INK2)
    fig.tight_layout()
    save(fig, "fig1_descriptors")


# ---------------------------------------------------------------- figure 2

def fig2(seqs, y, X):
    """Per-residue composition difference, sorted. The EDA's headline."""
    aa = list(features.AA)
    diff = (X[y == 1, :20].mean(0) - X[y == 0, :20].mean(0)) * 100  # percentage points
    order = np.argsort(diff)
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    pos = np.arange(20)
    colors = [AMP if diff[i] > 0 else NONAMP for i in order]
    ax.barh(pos, diff[order], height=0.62, color=colors)
    ax.set_yticks(pos)
    ax.set_yticklabels([aa[i] for i in order], fontsize=11, color=INK)
    for p, i in zip(pos, order):
        d = diff[i]
        ax.text(d + (0.08 if d > 0 else -0.08), p, f"{d:+.1f}",
                va="center", ha="left" if d > 0 else "right",
                fontsize=9.5, color=INK2)
    clean(ax, grid="x")
    ax.axvline(0, color=fs.AXIS, lw=1.0)
    ax.set_xlabel("mean fraction in AMP - in non-AMP (percentage points)")
    ax.set_xlim(min(diff) - 1.1, max(diff) + 1.1)
    ax.set_title("AMPs are built from a different alphabet", pad=14)
    ax.text(0.0, 1.015, "blue: enriched in AMP      orange: enriched in non-AMP",
            transform=ax.transAxes, fontsize=9.5, color=INK2)
    fig.text(0.0, -0.085,
             "Amino-acid fractions, averaged over each class. Lysine, glycine and leucine are up by "
             "2.5-4 points,\nglutamate and aspartate down by 2.3: cationic, hydrophobic, depleted in "
             "acidic residues. This is the signal a\ncomposition-only model lives on. Arginine, the "
             "other cationic residue, goes the other way.",
             ha="left", fontsize=9, color=INK2)
    fig.tight_layout()
    save(fig, "fig2_composition")
    return diff, aa


# ---------------------------------------------------------------- figure 3

def fig3(seqs, y):
    """First residue of each sequence: a provenance artefact, not biology.

    Found while describing the data, not predicted: 41% of the benchmark's
    non-AMP entries begin with methionine, because they are whole protein
    entries that keep their initiator Met, while the AMPs are mature peptides
    cut out of a precursor. "Does it start with M" alone separates the two
    classes at AUC 0.70 - as well as net charge does.
    """
    first = np.array([s[0] for s in seqs])
    labels = ["M", "G", "A", "S", "F", "D", "all others"]

    def fracs(mask):
        f = [float((first[mask] == a).mean()) for a in labels[:-1]]
        return np.array(f + [1.0 - sum(f)]) * 100

    amp, non = fracs(y == 1), fracs(y == 0)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.bar(x - 0.21, amp, width=0.38, color=AMP, label="AMP")
    ax.bar(x + 0.21, non, width=0.38, color=NONAMP, label="non-AMP")
    for xi, (a, n) in enumerate(zip(amp, non)):
        ax.text(xi - 0.21, a + 1.2, f"{a:.0f}", ha="center", fontsize=9.5, color=INK2)
        ax.text(xi + 0.21, n + 1.2, f"{n:.0f}", ha="center", fontsize=9.5, color=INK2)
    clean(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11, color=INK)
    ax.set_ylabel("% of the class")
    ax.set_xlabel("first residue of the sequence")
    ax.set_ylim(0, 78)
    ax.set_title("A label artefact: the negatives still carry their initiator methionine")
    ax.annotate("41% of non-AMPs start with M, against 1% of AMPs.\n"
                "That one question, asked alone, separates the\n"
                "classes at AUC 0.70 - as well as net charge does.",
                xy=(0.26, 43), xytext=(1.1, 56), fontsize=10, color=INK, va="center",
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2))
    ax.legend(loc="upper right")
    fig.text(0.0, -0.10,
             "Non-AMP entries are whole proteins and keep the initiator methionine; AMP entries are "
             "mature peptides, cut from\na precursor. Nothing about being antimicrobial is involved. "
             "A composition model already picks part of this up\nthrough the methionine fraction.",
             ha="left", fontsize=9, color=INK2)
    fig.tight_layout()
    save(fig, "fig3_first_residue")


# ---------------------------------------------------------------- figure 4

def fig4_redundancy(seqs, y):
    sim = nn_similarity(seqs)
    stats = result("nn_similarity.json")
    bins = np.linspace(0, 1, 41)
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for mask, color, label, key in [(y == 1, AMP, "AMP", "amp"),
                                    (y == 0, NONAMP, "non-AMP", "non_amp")]:
        ax.hist(sim[mask], bins=bins, density=True, histtype="step",
                color=color, lw=2.0, label=label)
        ax.axvline(stats[key]["median"], color=color, lw=1.0, alpha=0.55)
    top = ax.get_ylim()[1]
    for key, color, frac in [("non_amp", NONAMP, 0.70), ("amp", AMP, 0.92)]:
        med = stats[key]["median"]
        ax.text(med + 0.012, top * frac, f"median {med:.2f}",
                color=color, fontsize=10, va="center", ha="left")
    clean(ax)
    ax.set_xlabel("similarity to the most similar other peptide (3-mer Jaccard)")
    ax.set_ylabel("density")
    ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1)
    ax.set_title("The benchmark's positives are families; most of its negatives are strangers")
    two_class_legend(ax, loc="upper right")
    fig.text(0.0, -0.13,
             "For each peptide, its similarity to the most similar of the other 8,198 peptides "
             "(either class).\n55.6% of AMPs have such a neighbour at Jaccard >= 0.5, against 26.8% "
             "of non-AMPs - the negative set is\nmostly unrelated proteins with a redundant "
             "minority, the positive set is the other way round.",
             ha="left", fontsize=9, color=INK2)
    fig.tight_layout()
    save(fig, "fig4_redundancy")


# ---------------------------------------------------------------- figure 5

def fig5_leakage():
    r = result("leakage_components.json")
    ref = r["reference_random_gbm"]
    rows = sorted(r["rows"], key=lambda d: (d["k"], d["threshold"]))
    labels, greedy, comp = [], [], []
    for row in rows:
        labels.append(f"{row['k']}-mer, {row['threshold']:.2f}")
        greedy.append((ref - row["greedy"]["auc"]) * 100)
        comp.append((ref - row["components"]["auc"]) * 100)
    greedy, comp = np.array(greedy), np.array(comp)
    main = labels.index("3-mer, 0.40")

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    pos = np.arange(len(labels))[::-1]
    for p, g, c in zip(pos, greedy, comp):
        ax.annotate("", xy=(c, p), xytext=(g, p),
                    arrowprops=dict(arrowstyle="-|>", color=fs.AXIS, lw=1.6,
                                    shrinkA=5, shrinkB=5))
    ax.scatter(greedy, pos, s=70, color=GREY, zorder=3, label="greedy clustering")
    ax.scatter(comp, pos, s=70, color=SEQ, zorder=3, label="connected components")
    for p, g, c in zip(pos, greedy, comp):
        ax.text(g - 0.10, p, f"{g:.1f}", ha="right", va="center", fontsize=9.5, color=GREY)
        ax.text(c + 0.10, p, f"{c:.1f}", ha="left", va="center", fontsize=10,
                color=SEQ, fontweight="bold")
    ax.set_yticks(pos)
    ax.set_yticklabels(labels)
    ax.get_yticklabels()[main].set_fontweight("bold")
    ax.get_yticklabels()[main].set_color(INK)
    clean(ax, grid="x")
    ax.set_xlabel("AUC points lost against a random split (= leakage removed)")
    ax.set_xlim(-0.35, max(comp) + 0.8)
    ax.set_title("Greedy clustering hid most of the homology leakage")
    ax.legend(loc="lower right")
    fig.text(0.0, -0.08,
             "Gradient boosting on 24 composition features, 4 seeds, 20% test; reference is the same "
             "model on a random\nsplit (0.959). Main setting in bold. At 3-mer/0.20 one component holds "
             "760 peptides, so part of that\nrow's 5.0 points is a lumpy split rather than leakage.",
             ha="left", fontsize=9, color=INK2)
    fig.tight_layout()
    save(fig, "fig5_leakage")


# ---------------------------------------------------------------- figure 6

def fig6_two_acts():
    f = result("final_components.json")
    names = {
        "charge": ("net charge only", COMP),
        "logreg": ("logistic regression, 24 features", COMP),
        "gbm": ("gradient boosting, 24 features", COMP),
        "cnn_baseline": ("CNN, untuned", SEQ),
        "cnn_final": ("CNN, tuned", SEQ),
    }
    acts = [("Act 1  -  standard benchmark", f["act1"],
             "real AMP  vs  the benchmark's non-AMP proteins"),
            ("Act 2  -  composition-matched control", f["act2"],
             "real AMP  vs  shuffled copies of the same AMPs")]

    # The same five rows in both panels, so a row always means the same model.
    order = list(names)
    rowpos = {k: p for k, p in zip(order, np.arange(len(order))[::-1])}

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.6), sharex=True)
    for ax, (title, res, sub) in zip(axes, acts):
        for k in order:
            p = rowpos[k]
            label, color = names[k]
            if k not in res:
                ax.text(0.02, p, "not run in this act", va="center", fontsize=9.5,
                        color=INK2, style="italic")
                continue
            auc, sd = res[k]["auc"], res[k]["sd"]
            ax.barh(p, auc, height=0.62, color=color, zorder=2)
            ax.errorbar(auc, p, xerr=sd, color=INK, lw=1.4, capsize=4, zorder=4)
            ax.text(auc + sd + 0.015, p, f"{auc:.3f}", va="center", fontsize=10.5,
                    color=INK, fontweight="bold")
        ax.set_yticks(list(rowpos.values()))
        ax.set_yticklabels([names[k][0] for k in order], fontsize=10.5, color=INK)
        ax.set_ylim(-0.7, len(order) - 0.3)
        clean(ax, grid="x")
        ax.axvline(0.5, color=GREY, lw=1.2, ls=(0, (5, 4)), zorder=5)
        ax.set_xlim(0, 1.12)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(title, pad=18)
        ax.text(0.0, 1.015, sub, transform=ax.transAxes, fontsize=9.5, color=INK2)
        ax.set_xlabel("ROC-AUC on held-out test peptides   (0.5 = chance)")

    axes[1].annotate("pinned at chance by construction,\nnot by measurement",
                     xy=(0.52, rowpos["gbm"] + 0.33), xytext=(0.60, rowpos["gbm"] + 0.75),
                     fontsize=9.5, color=INK2, va="center",
                     arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2))
    handles = [Line2D([], [], color=COMP, lw=8), Line2D([], [], color=SEQ, lw=8)]
    fig.legend(handles, ["composition features (order-blind)", "CNN on the raw sequence"],
               loc="lower left", bbox_to_anchor=(0.005, -0.055), ncol=2, fontsize=10.5)
    fig.suptitle("Counting amino acids wins the benchmark; reading their order wins the control",
                 x=0.005, ha="left", fontsize=13.5, fontweight="bold", color=INK)
    fig.text(0.005, -0.145,
             "Mean over 8 seeds; error bars are the standard deviation across those 8 seeds. "
             "Homology-controlled split\n(connected components of the 3-mer Jaccard graph at 0.40), "
             "20% test. Same split, same seeds, same models in both panels.",
             ha="left", fontsize=9, color=INK2)
    fig.tight_layout()
    save(fig, "fig6_two_acts")


# ---------------------------------------------------------------- figure 7

def fig7_width():
    rows = {r["label"]: r for r in result("ablation.json")["rows"]}
    singles = [("w=1 (no order)", 1), ("w=3", 3), ("w=5", 5), ("w=9", 9)]
    xs = [w for _, w in singles]
    ys = [rows[l]["val_auc"] for l, _ in singles]
    sds = [rows[l]["val_sd"] for l, _ in singles]

    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.errorbar(xs, ys, yerr=sds, color=SEQ, marker="o", ms=8, lw=2.0,
                capsize=4, zorder=3)
    for x, yv in zip(xs, ys):
        side = -1 if x == xs[-1] else 1          # last label goes left, to clear
        ax.text(x + 0.18 * side, yv - 0.004, f"{yv:.3f}",   # the reference lines
                ha="left" if side > 0 else "right", va="top",
                fontsize=9.5, color=INK2)
    base = rows["w=3,5,7 (baseline)"]
    best = rows["w=7,9,11"]
    for r, label, dy in [(best, "three branches 7/9/11", +0.0045),
                         (base, "three branches 3/5/7", -0.0045)]:
        ax.axhline(r["val_auc"], color=GREY, lw=1.1, ls=(0, (5, 4)), zorder=1)
        ax.text(10.0, r["val_auc"] + dy, f"{label}   {r['val_auc']:.3f}",
                fontsize=9.5, color=INK2, va="center")
    clean(ax)
    ax.set_xticks(xs)
    ax.set_xlabel("convolution filter width (residues seen at once)")
    ax.set_ylabel("validation ROC-AUC")
    ax.set_xlim(0.3, 14.6)
    ax.set_title("The signal lives in windows of roughly 7-11 residues")
    ax.annotate("width 1 cannot see order at all:\nonly which residues are present",
                xy=(1.12, ys[0] + 0.002), xytext=(3.3, 0.845), fontsize=9.5,
                color=INK2, va="center",
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2))
    fig.text(0.0, -0.08,
             "One convolution branch, everything else held at the baseline configuration. "
             "Mean +- sd over 8 seeds,\nvalidation half of the homology-controlled split; "
             "the test half was never used for these choices.",
             ha="left", fontsize=9, color=INK2)
    fig.tight_layout()
    save(fig, "fig7_filter_width")


# ---------------------------------------------------------------- figure 8

def fig8_curve():
    c = result("ablation.json")["epoch_curve"]
    mean = np.array(c["mean"])
    sd = np.array(c["sd"])
    ep = np.arange(1, len(mean) + 1)
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.fill_between(ep, mean - sd, mean + sd, color=SEQ, alpha=0.15, lw=0)
    ax.plot(ep, mean, color=SEQ, marker="o", ms=5)
    for e, lbl in [(12, "12 epochs\n(sessions 1-2)"), (20, "20 epochs\n(final)")]:
        ax.axvline(e, color=GREY, lw=1.1, ls=(0, (5, 4)), zorder=1)
        ax.text(e + 0.25, 0.855, lbl, fontsize=9.5, color=INK2, va="bottom")
        ax.scatter([e], [mean[e - 1]], s=90, facecolor="white", edgecolor=SEQ,
                   lw=2.0, zorder=5)
        ax.text(e + 0.35, mean[e - 1] - 0.0075, f"{mean[e-1]:.3f}", fontsize=9.5,
                color=INK, va="top")
    clean(ax)
    ax.set_xlabel("training epoch")
    ax.set_ylabel("validation ROC-AUC")
    ax.set_xlim(0.5, 24.5)
    ax.set_title("Flat from about epoch 18, with no sign of overfitting")
    fig.text(0.0, -0.08,
             "Baseline architecture trained once for 24 epochs, validation AUC after each. "
             "Line is the mean over\n8 seeds, band is +- 1 sd. The epoch budget was read off this "
             "curve rather than searched.",
             ha="left", fontsize=9, color=INK2)
    fig.tight_layout()
    save(fig, "fig8_learning_curve")


# ---------------------------------------------------------------- figure 9

def fig9_ablation():
    """Every configuration as a paired difference against the baseline.

    Paired per seed, because the same seed means the same split: the split
    variance cancels and what is left is the effect of the change. One knob -
    how many residues a filter sees at once - dwarfs every other; recurrence
    is on the wrong side of zero.
    """
    ab = result("ablation.json")
    rows = {r["label"]: r for r in ab["rows"]}
    base = np.array(rows["w=3,5,7 (baseline)"]["aucs"])
    base_t = rows["w=3,5,7 (baseline)"]["seconds"]

    picks = [r for r in ab["rows"] if r["label"] != "w=3,5,7 (baseline)"]
    stats = []
    for r in picks:
        d = np.array(r["aucs"]) - base
        stats.append((r["label"], r["group"], d.mean(), d.std(ddof=0),
                      r["seconds"] / base_t))
    stats.sort(key=lambda s: s[2])

    fig, ax = plt.subplots(figsize=(9.6, 7.6))
    pos = np.arange(len(stats))[::-1]
    for p, (label, group, m, sd, rel) in zip(pos, stats):
        color = COMP if group == "recurrent" else SEQ
        ax.errorbar(m, p, xerr=sd, color=color, marker="o", ms=8, lw=0,
                    elinewidth=1.4, capsize=4, markeredgecolor="white",
                    markeredgewidth=1.6, zorder=3)
    ax.set_yticks(pos)
    ax.set_yticklabels([s[0] for s in stats], fontsize=10.5, color=INK)
    clean(ax, grid="x")
    ax.axvline(0, color=fs.AXIS, lw=1.2, zorder=1)
    ax.set_xlim(-0.138, 0.052)
    ax.set_xlabel("change in validation ROC-AUC against the baseline CNN (paired per seed)")
    ax.set_title("Only one design choice moves the needle: how much sequence a filter sees",
                 pad=34)
    # cost column, as text rather than a second axis
    xr = ax.get_xlim()[1]
    ax.text(1.0, 1.012, "train time\nvs baseline", transform=ax.transAxes,
            fontsize=9.5, color=INK2, ha="right", va="bottom", linespacing=1.4)
    for p, (label, group, m, sd, rel) in zip(pos, stats):
        ax.text(xr, p, f"{rel:.1f}x", fontsize=9.5, color=INK2, ha="right",
                va="center")
    handles = [Line2D([], [], color=SEQ, lw=0, marker="o", ms=8),
               Line2D([], [], color=COMP, lw=0, marker="o", ms=8)]
    ax.legend(handles, ["convolutional variant", "recurrent (BiLSTM)"],
              loc="lower left")
    fig.text(0.0, -0.045,
             "23 configurations of the baseline architecture: the 22 variants are the dots, the "
             "baseline is the zero line. Dots are the mean\npaired difference over the same 8 seeds, "
             "bars its standard deviation; pairing removes the split-to-split variance, so these "
             "spreads\nare smaller than the spread of each configuration on its own. Validation half "
             "only. Width 1 is the order-blind control, not a design candidate.",
             ha="left", fontsize=9, color=INK2)
    fig.tight_layout()
    save(fig, "fig9_ablation")


# ---------------------------------------------------------------- driver

def main(which=None):
    todo = which or "all"
    needs_data = {"all", "fig1", "fig2", "fig3", "fig4"}
    seqs = y = X = None
    if todo in needs_data:
        seqs, y = load_data()
        X = features.featurize(list(seqs))
    if todo in ("all", "fig1"):
        fig1(seqs, y, X)
    if todo in ("all", "fig2"):
        fig2(seqs, y, X)
    if todo in ("all", "fig3"):
        fig3(seqs, y)
    if todo in ("all", "fig4"):
        fig4_redundancy(seqs, y)
    if todo in ("all", "fig5"):
        fig5_leakage()
    if todo in ("all", "fig6"):
        fig6_two_acts()
    if todo in ("all", "fig7"):
        fig7_width()
    if todo in ("all", "fig8"):
        fig8_curve()
    if todo in ("all", "fig9"):
        fig9_ablation()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
