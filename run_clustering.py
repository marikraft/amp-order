"""Session 2: the similarity graph, and what it says about the benchmark.

This script owns everything that is about the data's redundancy:

  1. `graph` - how much leakage greedy clustering hides compared with
     connected components on the same edge list (the leakage table).
  2. `nn` - nearest-neighbour similarity, separately for AMPs and non-AMPs.
     The cleanest single piece of evidence that the positives are families and
     the negatives are mostly unrelated proteins.
  3. `act1_compare` - a small Act 1 table across the three split rules
     (random / greedy / components), to show what the clustering fix does to
     the Act 1 story.

IMPORTANT: `act1_compare` is NOT the project's Act 1 result. It runs 4 seeds
and the untuned baseline CNN, because its job is a within-table comparison of
split rules. The Act 1 and Act 2 numbers that go on the slides come from
`run_experiments.py final_*` (8 seeds, components split, tuned CNN) and live in
`results/final_components.json`. Session 3 superseded what is printed here;
it is kept because the greedy-vs-components comparison is session 2's
contribution and needs its own evidence.

Usage:
    python run_clustering.py graph         # leakage table (~82 s)
    python run_clustering.py nn            # NN similarity by class
    python run_clustering.py act1_compare  # split-rule comparison (~183 s)
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import arch
import cluster
import data
import features
import models

SETTINGS = [(3, 0.20), (3, 0.30), (3, 0.40), (2, 0.50), (2, 0.60), (4, 0.15), (4, 0.25)]
MAIN_SETTING = (3, 0.40)
SEEDS = [0, 1, 2, 3]
TEST_FRAC = 0.20
RESULTS = os.path.join(os.path.dirname(__file__), "results")
DATA = os.path.join(os.path.dirname(__file__), "data")

# The CNN configuration sessions 1-2 used, before any tuning. Pinned here so
# this script's numbers stay reproducible now that the old `src/cnn.py` is
# gone and the model comes from `src/arch.py`, whose defaults are meant to be
# varied. Same values as BASE in run_experiments.py.
BASELINE_CNN = dict(kind="cnn", emb_dim=32, n_filters=64, widths=(3, 5, 7),
                    dropout=0.3, n_layers=1, epochs=12, lr=1e-3,
                    weight_decay=1e-4)


def baseline_cnn(seq_train, y_train, seq_test, seed, threads=4):
    cfg = dict(BASELINE_CNN)
    kind = cfg.pop("kind")
    epochs, lr, wd = cfg.pop("epochs"), cfg.pop("lr"), cfg.pop("weight_decay")
    return arch.train_predict(kind, seq_train, y_train, seq_test, seed=seed,
                              epochs=epochs, lr=lr, weight_decay=wd,
                              threads=threads, **cfg)


def random_split(n, seed, test_frac=TEST_FRAC):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    cut = int(round(test_frac * n))
    return idx[cut:], idx[:cut]


def run_graph_table():
    seqs, y, _ = data.load(DATA)
    y = np.array(y)
    X = features.featurize(seqs)
    n = len(seqs)

    # reference: plain random split, same seeds
    ref = [models.auc(y[te], models.gbm(X[tr], y[tr], X[te], seed=s))
           for s in SEEDS for tr, te in [random_split(n, s)]]
    ref_mean = float(np.mean(ref))
    print(f"random-split GBM reference: {ref_mean:.3f} +/- {np.std(ref):.3f}\n")

    rows = []
    for k, thr in SETTINGS:
        t0 = time.time()
        edges = cluster.similarity_edges(seqs, k, thr)
        row = {"k": k, "threshold": thr, "n_edges": int(len(edges[0]))}
        for rule, fn in [("greedy", cluster.greedy), ("components", cluster.components)]:
            labels = fn(n, edges)
            st = cluster.cluster_stats(labels)
            aucs, fracs = [], []
            for s in SEEDS:
                tr, te = cluster.cluster_split(labels, TEST_FRAC, np.random.default_rng(s))
                aucs.append(models.auc(y[te], models.gbm(X[tr], y[tr], X[te], seed=s)))
                fracs.append(y[te].mean())
            row[rule] = {
                **st,
                "auc": float(np.mean(aucs)),
                "auc_sd": float(np.std(aucs)),
                "drop_points": round((ref_mean - float(np.mean(aucs))) * 100, 2),
                "test_pos_frac": float(np.mean(fracs)),
            }
        rows.append(row)
        g, c = row["greedy"], row["components"]
        print(f"k={k} thr={thr:.2f} edges={row['n_edges']:>7,}  "
              f"greedy: {g['n_clusters']:>5} cl / {g['n_singletons']:>5} si / "
              f"AUC {g['auc']:.3f} / drop {g['drop_points']:>4.1f}   "
              f"components: {c['n_clusters']:>5} cl / {c['n_singletons']:>5} si / "
              f"AUC {c['auc']:.3f} / drop {c['drop_points']:>4.1f}   ({time.time()-t0:.0f}s)")

    out = {"reference_random_gbm": ref_mean, "test_frac": TEST_FRAC,
           "seeds": SEEDS, "rows": rows}
    with open(os.path.join(RESULTS, "leakage_components.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def run_nn_similarity():
    """Max Jaccard to any other peptide in the set, per class.

    Reported as medians because the distribution is long-tailed: a handful of
    near-duplicates moves a mean and says nothing about the typical peptide.
    """
    seqs, y, _ = data.load(DATA)
    y = np.array(y)
    sim = cluster.nearest_neighbour_similarity(seqs)
    out = {}
    for name, mask in [("amp", y == 1), ("non_amp", y == 0), ("all", y >= 0)]:
        v = np.asarray(sim)[mask]
        out[name] = {"n": int(mask.sum()), "median": float(np.median(v)),
                     "mean": float(v.mean()),
                     "frac_above_0.5": float((v >= 0.5).mean())}
        r = out[name]
        print(f"{name:>8}: n={r['n']:>5}  median {r['median']:.3f}  "
              f"mean {r['mean']:.3f}  >=0.50 {r['frac_above_0.5']:.2f}")
    with open(os.path.join(RESULTS, "nn_similarity.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def run_act1_comparison():
    """Act 1 under the three split rules - session 2's internal comparison.

    Not the project's Act 1 result: 4 seeds, untuned baseline CNN. What counts
    is the difference between the rows, which all see the same seeds and the
    same models.
    """
    print("session-2 internal comparison (4 seeds, untuned baseline CNN).")
    print("Final Act 1 numbers come from run_experiments.py final_act1.\n")
    seqs, y, _ = data.load(DATA)
    y = np.array(y)
    X = features.featurize(seqs)
    n = len(seqs)
    seqs = np.array(seqs, dtype=object)

    k, thr = MAIN_SETTING
    edges = cluster.similarity_edges(list(seqs), k, thr)
    label_sets = {
        "random": None,
        "greedy": cluster.greedy(n, edges),
        "components": cluster.components(n, edges),
    }

    results = {}
    for split_name, labels in label_sets.items():
        per_model = {m: [] for m in ["charge", "logreg", "gbm", "cnn"]}
        for s in SEEDS:
            if labels is None:
                tr, te = random_split(n, s)
            else:
                tr, te = cluster.cluster_split(labels, TEST_FRAC, np.random.default_rng(s))
            per_model["charge"].append(models.auc(y[te], models.charge_only(X[tr], y[tr], X[te], s)))
            per_model["logreg"].append(models.auc(y[te], models.logreg(X[tr], y[tr], X[te], s)))
            per_model["gbm"].append(models.auc(y[te], models.gbm(X[tr], y[tr], X[te], s)))
            t0 = time.time()
            sc = baseline_cnn(list(seqs[tr]), y[tr], list(seqs[te]), seed=s)
            per_model["cnn"].append(models.auc(y[te], sc))
            print(f"  {split_name} seed {s}: cnn {per_model['cnn'][-1]:.3f} "
                  f"gbm {per_model['gbm'][-1]:.3f} ({time.time()-t0:.0f}s)")
        results[split_name] = {m: {"auc": float(np.mean(v)), "sd": float(np.std(v))}
                               for m, v in per_model.items()}
        r = results[split_name]
        print(f"{split_name:>11}: charge {r['charge']['auc']:.3f}  logreg {r['logreg']['auc']:.3f}  "
              f"gbm {r['gbm']['auc']:.3f}  cnn {r['cnn']['auc']:.3f}")

    with open(os.path.join(RESULTS, "act1_components.json"), "w") as fh:
        json.dump({"note": "session-2 split-rule comparison: 4 seeds, untuned "
                           "baseline CNN. Superseded as an Act 1 result by "
                           "results/final_components.json. Numbers unchanged "
                           "by the session-4 cleanup: the deleted src/cnn.py "
                           "and src/arch.py at the baseline config give "
                           "bit-identical scores.",
                   "setting": {"k": k, "threshold": thr}, "seeds": SEEDS,
                   "test_frac": TEST_FRAC,
                   "cnn_config": {kk: (list(v) if isinstance(v, tuple) else v)
                                  for kk, v in BASELINE_CNN.items()},
                   "results": results}, fh, indent=2)
    return results


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "graph"
    os.makedirs(RESULTS, exist_ok=True)
    t0 = time.time()
    if what in ("graph", "gbm"):        # "gbm" kept: it is what session 2 ran
        run_graph_table()
    elif what == "nn":
        run_nn_similarity()
    elif what in ("act1_compare", "act1"):
        run_act1_comparison()
    else:
        raise SystemExit(f"unknown command: {what}")
    print(f"\ntotal {time.time() - t0:.0f}s")
