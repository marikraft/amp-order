"""Session 3: architecture and hyper-parameter experiments.

This is not a search for the best possible AMP classifier. It measures what
each design choice is worth, and picks the final configuration on evidence
instead of on defaults someone else used.

Two rules decide how the numbers are produced.

1. Everything is measured on the homology-controlled split (connected
   components of the 3-mer Jaccard graph at 0.40). Session 2 showed the random
   split flatters every model by about two AUC points, so tuning on it would
   be tuning on leakage.

2. Configurations are compared on a validation set carved out of the training
   half, never on the test half. The test half is touched once, at the end,
   with the configuration chosen on validation. That matters more than usual
   here: differences between configurations are small, the component split has
   roughly double the seed-to-seed variance of a random split, and taking the
   maximum over 20 configurations scored on test would hand back an AUC
   inflated by exactly that variance.

Both splits respect clusters, inner as well as outer: a peptide and its
relatives always stay on the same side. A cluster-aware outer split with a
random inner split would leak relatives from train into validation, which is
the same problem one level down.

Usage:
    python run_experiments.py ablation     # the table, validation AUC, 8 seeds
    python run_experiments.py curve        # the learning curve
    python run_experiments.py merge        # collect the shards into ablation.json
    python run_experiments.py final_act1   # chosen config on test: Act 1
    python run_experiments.py final_act2   # chosen config on test: Act 2
    python run_experiments.py final_merge  # both into final_components.json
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

K, THRESHOLD = 3, 0.40
TEST_FRAC = 0.20
VAL_FRAC = 0.20          # of the training half
SEEDS = list(range(8))
THREADS = 1   # one thread per process; parallelism comes from sharding
RESULTS = os.path.join(os.path.dirname(__file__), "results")
DATA = os.path.join(os.path.dirname(__file__), "data")
PARTS = os.path.join(RESULTS, "ablation_parts")

# The starting point: the architecture session 1/2 used. Every row of the
# ablation changes one thing about it.
BASE = dict(kind="cnn", emb_dim=32, n_filters=64, widths=(3, 5, 7),
            dropout=0.3, n_layers=1, epochs=12, lr=1e-3, weight_decay=1e-4)

# (group, label, overrides). Grouped so the write-up can discuss one axis at
# a time; "baseline" is run once and reused as the comparison for all groups.
VARIANTS = [
    ("filter width", "w=1 (no order)", dict(widths=(1,))),
    ("filter width", "w=3", dict(widths=(3,))),
    ("filter width", "w=5", dict(widths=(5,))),
    ("filter width", "w=9", dict(widths=(9,))),
    ("filter width", "w=3,5,7 (baseline)", dict()),
    ("filter width", "w=7,9,11", dict(widths=(7, 9, 11))),
    ("filter width", "w=2,3,4,5", dict(widths=(2, 3, 4, 5))),

    ("embedding", "emb=8", dict(emb_dim=8)),
    ("embedding", "emb=16", dict(emb_dim=16)),
    ("embedding", "emb=64", dict(emb_dim=64)),

    ("filters", "filters=32", dict(n_filters=32)),
    ("filters", "filters=128", dict(n_filters=128)),

    ("depth", "2 conv layers", dict(n_layers=2)),
    ("depth", "3 conv layers", dict(n_layers=3)),

    ("regularisation", "dropout=0.0", dict(dropout=0.0)),
    ("regularisation", "dropout=0.5", dict(dropout=0.5)),
    ("regularisation", "weight_decay=0", dict(weight_decay=0.0)),
    ("regularisation", "weight_decay=1e-3", dict(weight_decay=1e-3)),

    ("recurrent", "BiLSTM h=64", dict(kind="bilstm", hidden=64,
                                      widths=None, n_filters=None)),
    ("recurrent", "BiLSTM h=128", dict(kind="bilstm", hidden=128,
                                       widths=None, n_filters=None)),
    # second round: do the two biggest single-knob wins add up? Run on
    # validation like everything else, so the final choice is still made
    # without touching test.
    ("combination", "2 layers + emb=64", dict(n_layers=2, emb_dim=64)),
    ("combination", "2 layers + w=7,9,11", dict(n_layers=2, widths=(7, 9, 11))),

    ("recurrent", "BiLSTM h=64, 2 layers", dict(kind="bilstm", hidden=64,
                                                n_layers=2, widths=None,
                                                n_filters=None)),
]

# Epoch budget is handled differently from the other knobs: instead of
# retraining at 8, 12 and 20 epochs, the baseline is trained once for 24
# epochs with validation AUC recorded after each one. Same information, a
# third of the compute, and it also gives the learning curve for the figures.
CURVE_EPOCHS = 24


def split_within(labels, idx, frac, rng):
    """Cluster-respecting split of a subset of indices.

    Clusters are shuffled and poured into the held-out side until it is full,
    which is the same rule as the outer split - applied to the clusters that
    are present in `idx` rather than to all of them.
    """
    sub = labels[idx]
    uniq = np.unique(sub)
    rng.shuffle(uniq)
    target = int(round(frac * len(idx)))
    held = np.zeros(len(idx), dtype=bool)
    n = 0
    for c in uniq:
        if n >= target:
            break
        m = sub == c
        held |= m
        n += int(m.sum())
    return idx[~held], idx[held]


def make_splits(seqs, y):
    """Outer train/test and inner train/val index sets, one per seed."""
    n = len(seqs)
    edges = cluster.similarity_edges(seqs, K, THRESHOLD)
    labels = cluster.components(n, edges)
    out = []
    for s in SEEDS:
        tr, te = cluster.cluster_split(labels, TEST_FRAC, np.random.default_rng(s))
        inner, val = split_within(labels, tr, VAL_FRAC,
                                  np.random.default_rng(1000 + s))
        out.append({"seed": s, "train": inner, "val": val, "test": te,
                    "fit_all": tr})
    return labels, out


def model_kwargs(cfg):
    """Strip the training-loop arguments out of a config."""
    drop = {"kind", "epochs", "lr", "weight_decay"}
    return {k: v for k, v in cfg.items() if k not in drop and v is not None}


def run_one(cfg, seqs, y, tr, ev, seed, track=False):
    kw = model_kwargs(cfg)
    return arch.train_predict(
        cfg["kind"], [seqs[i] for i in tr], y[tr], [seqs[i] for i in ev],
        seed=seed, epochs=cfg["epochs"], lr=cfg["lr"],
        weight_decay=cfg["weight_decay"], threads=THREADS,
        track=track, y_eval=y[ev] if track else None, **kw)


def run_ablation(shard=None, n_shards=1):
    """Validation AUC for every variant.

    The whole table is ~170 model fits. Torch scales badly past two threads on
    a model this small, so the work is sharded across single-threaded
    processes instead (`ablation i n`) and merged afterwards; each shard
    writes its own file so a crash costs one shard, not the table.
    """
    seqs, y, _ = data.load(DATA)
    y = np.array(y)
    _, splits = make_splits(seqs, y)
    print(f"split sizes (seed 0): train {len(splits[0]['train'])} "
          f"val {len(splits[0]['val'])} test {len(splits[0]['test'])}\n")

    todo = [v for i, v in enumerate(VARIANTS)
            if shard is None or i % n_shards == shard]
    rows = []
    for group, label, over in todo:
        cfg = {**BASE, **over}
        t0 = time.time()
        aucs = []
        for sp in splits:
            sc = run_one(cfg, seqs, y, sp["train"], sp["val"], sp["seed"])
            aucs.append(models.auc(y[sp["val"]], sc))
        rows.append({"group": group, "label": label, "overrides": {
            k: (list(v) if isinstance(v, tuple) else v) for k, v in over.items()},
            "val_auc": float(np.mean(aucs)), "val_sd": float(np.std(aucs)),
            "aucs": [float(a) for a in aucs], "seconds": round(time.time() - t0, 1)})
        r = rows[-1]
        print(f"{group:>15} | {label:<22} {r['val_auc']:.4f} +/- {r['val_sd']:.4f}"
              f"  ({r['seconds']:.0f}s)")

    name = "ablation.json" if shard is None else f"ablation_shard{shard}.json"
    with open(os.path.join(PARTS if shard is not None else RESULTS, name), "w") as fh:
        json.dump({"rows": rows}, fh, indent=2)
    return rows


def run_curve():
    """Validation AUC after every epoch, baseline config, 24 epochs."""
    seqs, y, _ = data.load(DATA)
    y = np.array(y)
    _, splits = make_splits(seqs, y)
    curves = []
    for sp in splits:
        _, curve = run_one({**BASE, "epochs": CURVE_EPOCHS}, seqs, y,
                           sp["train"], sp["val"], sp["seed"], track=True)
        curves.append(curve)
        print(f"  seed {sp['seed']} done")
    curves = np.array(curves)
    for e in range(CURVE_EPOCHS):
        print(f"  epoch {e+1:>2}: {curves[:, e].mean():.4f} +/- {curves[:, e].std():.4f}")
    with open(os.path.join(PARTS, "curve.json"), "w") as fh:
        json.dump({"epochs": CURVE_EPOCHS, "mean": curves.mean(axis=0).tolist(),
                   "sd": curves.std(axis=0).tolist(),
                   "per_seed": curves.tolist()}, fh, indent=2)


def merge():
    """Assemble the shards into results/ablation.json, in VARIANTS order."""
    rows = []
    for fn in sorted(os.listdir(PARTS)):
        if fn.startswith("ablation_shard"):
            with open(os.path.join(PARTS, fn)) as fh:
                rows += json.load(fh)["rows"]
    order = {label: i for i, (_, label, _) in enumerate(VARIANTS)}
    rows.sort(key=lambda r: order[r["label"]])
    missing = [l for l in order if l not in {r["label"] for r in rows}]
    if missing:
        raise SystemExit(f"missing variants: {missing}")
    with open(os.path.join(PARTS, "curve.json")) as fh:
        curve = json.load(fh)
    out = {"setting": {"k": K, "threshold": THRESHOLD}, "seeds": SEEDS,
           "test_frac": TEST_FRAC, "val_frac": VAL_FRAC,
           "base": {k: (list(v) if isinstance(v, tuple) else v)
                    for k, v in BASE.items()},
           "selection": "validation AUC, inner cluster-respecting split",
           "rows": rows, "epoch_curve": curve}
    with open(os.path.join(RESULTS, "ablation.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    for r in rows:
        print(f"{r['group']:>15} | {r['label']:<22} {r['val_auc']:.4f} +/- {r['val_sd']:.4f}")
    return out


# ---------------------------------------------------------------------------
# Final run: the chosen configuration on the test half, Act 1 and Act 2.

def shuffled_negatives(amp_seqs, rng):
    """Act 2's control set: each AMP permuted, composition held fixed.

    Composition is identical by construction, so every one of the 24 features
    is identical for a peptide and its shuffle while the labels are opposite.
    Any model built on those features is algebraically forced to a constant
    prediction. The 0.500 is the control certifying that composition carries no
    signal here, not an empirical finding about the data.

    Note for the write-up: this argument is in all three session notes, so in
    the README it should appear once, next to the Act 2 table. Repeating it
    reads as hedging.
    """
    out = []
    for s in amp_seqs:
        chars = list(s)
        while True:
            rng.shuffle(chars)
            cand = "".join(chars)
            # a permutation that returns the original sequence would put an
            # identical string on both sides with opposite labels
            if cand != s or len(set(chars)) == 1:
                break
        out.append(cand)
    return out


# Epoch budget, read off the learning curve rather than searched: validation
# AUC on the baseline still climbs to about epoch 18-20 and is flat after
# that, so 12 epochs (what sessions 1-2 used) was stopping slightly early.
# The chosen model is deeper, so it will not need fewer epochs than that.
FINAL_EPOCHS = 20


def chosen_config():
    """The configuration the ablation selected, on validation AUC."""
    with open(os.path.join(RESULTS, "ablation.json")) as fh:
        ab = json.load(fh)
    best = max(ab["rows"], key=lambda r: r["val_auc"])
    cfg = {**BASE, **{k: (tuple(v) if isinstance(v, list) else v)
                      for k, v in best["overrides"].items()},
           "epochs": FINAL_EPOCHS}
    print(f"chosen on validation: {best['label']} "
          f"({best['val_auc']:.4f} +/- {best['val_sd']:.4f})")
    print(f"config: {cfg}\n")
    return cfg, best["label"]


def _summary(per_model):
    return {m: {"auc": float(np.mean(v)), "sd": float(np.std(v)),
                "aucs": [float(a) for a in v]} for m, v in per_model.items()}


def run_final_act1():
    """The standard benchmark on the honest split, test half, once."""
    cfg, label = chosen_config()
    seqs, y, _ = data.load(DATA)
    y = np.array(y)
    X = features.featurize(seqs)
    _, splits = make_splits(seqs, y)

    per_model = {m: [] for m in ["charge", "logreg", "gbm", "cnn_baseline", "cnn_final"]}
    for sp in splits:
        # refit on the whole training half: the validation part was only held
        # out to choose the configuration, there is no reason to waste it now
        tr, te, s = sp["fit_all"], sp["test"], sp["seed"]
        per_model["charge"].append(models.auc(y[te], models.charge_only(X[tr], y[tr], X[te], s)))
        per_model["logreg"].append(models.auc(y[te], models.logreg(X[tr], y[tr], X[te], s)))
        per_model["gbm"].append(models.auc(y[te], models.gbm(X[tr], y[tr], X[te], s)))
        for name, c in [("cnn_baseline", BASE), ("cnn_final", cfg)]:
            per_model[name].append(models.auc(y[te], run_one(c, seqs, y, tr, te, s)))
        print(f"  act1 seed {s}: gbm {per_model['gbm'][-1]:.3f} "
              f"base {per_model['cnn_baseline'][-1]:.3f} "
              f"final {per_model['cnn_final'][-1]:.3f}", flush=True)
    act1 = _summary(per_model)
    for m, r in act1.items():
        print(f"{m:>14}: {r['auc']:.4f} +/- {r['sd']:.4f}")
    with open(os.path.join(PARTS, "final_act1.json"), "w") as fh:
        json.dump({"chosen_label": label,
                   "chosen": {k: (list(v) if isinstance(v, tuple) else v)
                              for k, v in cfg.items()}, "act1": act1}, fh, indent=2)


def run_final_act2():
    """Act 2: negatives replaced by shuffles of the positives.

    The split is inherited from Act 1 so the two acts are comparable, and a
    peptide's shuffle always follows the peptide itself. Otherwise the test set
    would hold shuffles of training sequences, which with identical
    composition is about the worst leakage available here.
    """
    cfg, label = chosen_config()
    seqs, y, _ = data.load(DATA)
    y = np.array(y)
    _, splits = make_splits(seqs, y)
    amp_idx = np.where(y == 1)[0]
    amps = [seqs[i] for i in amp_idx]

    per_model = {m: [] for m in ["gbm", "cnn_baseline", "cnn_final"]}
    for sp in splits:
        s = sp["seed"]
        shuf = shuffled_negatives(amps, np.random.default_rng(5000 + s))
        seqs2 = amps + shuf
        y2 = np.array([1] * len(amps) + [0] * len(shuf))
        in_test = np.isin(amp_idx, sp["test"])
        tr2 = np.where(np.concatenate([~in_test, ~in_test]))[0]
        te2 = np.where(np.concatenate([in_test, in_test]))[0]
        X2 = features.featurize(seqs2)
        per_model["gbm"].append(models.auc(y2[te2], models.gbm(X2[tr2], y2[tr2], X2[te2], s)))
        for name, c in [("cnn_baseline", BASE), ("cnn_final", cfg)]:
            per_model[name].append(models.auc(y2[te2], run_one(c, seqs2, y2, tr2, te2, s)))
        print(f"  act2 seed {s}: gbm {per_model['gbm'][-1]:.3f} "
              f"base {per_model['cnn_baseline'][-1]:.3f} "
              f"final {per_model['cnn_final'][-1]:.3f}", flush=True)
    act2 = _summary(per_model)
    for m, r in act2.items():
        print(f"{m:>14}: {r['auc']:.4f} +/- {r['sd']:.4f}")
    with open(os.path.join(PARTS, "final_act2.json"), "w") as fh:
        json.dump({"act2": act2}, fh, indent=2)


def merge_final():
    with open(os.path.join(PARTS, "final_act1.json")) as fh:
        a1 = json.load(fh)
    with open(os.path.join(PARTS, "final_act2.json")) as fh:
        a2 = json.load(fh)
    out = {"setting": {"k": K, "threshold": THRESHOLD}, "seeds": SEEDS,
           "test_frac": TEST_FRAC, "chosen_label": a1["chosen_label"],
           "chosen": a1["chosen"], "baseline": {k: (list(v) if isinstance(v, tuple) else v)
                                                for k, v in BASE.items()},
           "act1": a1["act1"], "act2": a2["act2"]}
    with open(os.path.join(RESULTS, "final_components.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({k: {m: round(r["auc"], 4) for m, r in out[k].items()}
                      for k in ("act1", "act2")}, indent=2))
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "ablation"
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(PARTS, exist_ok=True)
    t0 = time.time()
    if what == "ablation":
        shard = int(sys.argv[2]) if len(sys.argv) > 3 else None
        n_shards = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        run_ablation(shard, n_shards)
    elif what == "curve":
        run_curve()
    elif what == "merge":
        merge()
    elif what == "final_act1":
        run_final_act1()
    elif what == "final_act2":
        run_final_act2()
    elif what == "final_merge":
        merge_final()
    else:
        raise SystemExit(f"unknown command: {what}")
    print(f"\ntotal {time.time() - t0:.0f}s")
