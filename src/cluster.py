"""Homology clustering on a k-mer similarity graph.

Similarity between two peptides is the Jaccard index of their sets of k-mers:

    J(a, b) = |K(a) & K(b)| / |K(a) | K(b)|

A cheap stand-in for an alignment. It ignores where the k-mers sit in the
sequence, which is fine here, since the only question is whether two peptides
are near-duplicates, so that relatives never end up on both sides of a
train/test split.

Two grouping rules run on the *same* graph:

  greedy      - one pass over the sequences; each peptide is compared only
                against the current cluster representatives and joins the
                first one it is similar enough to. This is what the 3 Dec
                feasibility run used.
  components  - connected components of the similarity graph. If A~B and B~C,
                then A, B, C are one cluster even when A and C are not
                similar to each other.

Greedy is a strict subdivision of the components: it can split a connected
group into several clusters (A and C become separate representatives when B
happened to be seen later), but it can never merge two disconnected groups.
So it systematically *underestimates* redundancy, and any leakage measured
with it is a lower bound.
"""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components as _cc


def kmer_matrix(seqs, k):
    """Binary sparse matrix (n_seqs x n_distinct_kmers), one row per peptide.

    Only k-mers that actually occur get a column, so the width stays small
    (a few thousand for k=3) and the matrix is very sparse: a 25-residue
    peptide has at most 23 distinct 3-mers.
    """
    vocab = {}
    indptr = [0]
    indices = []
    for s in seqs:
        ks = {s[i:i + k] for i in range(len(s) - k + 1)}
        for km in ks:
            col = vocab.get(km)
            if col is None:
                col = vocab[km] = len(vocab)
            indices.append(col)
        indptr.append(len(indices))
    data = np.ones(len(indices), dtype=np.float32)
    return csr_matrix(
        (data, np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int64)),
        shape=(len(seqs), len(vocab)),
    )


def similarity_edges(seqs, k, threshold, block=512):
    """All pairs (i < j) with J(i, j) >= threshold. Exact, not approximate.

What makes this affordable: J(i, j) > 0 only if the two peptides share at
    least one k-mer. X @ X.T over the sparse k-mer matrix gives the
    intersection size for exactly those pairs and leaves the rest structurally
    zero, so the k-mer index is a candidate filter that cannot discard a pair
    able to pass the threshold (a pair sharing no k-mer has J = 0). The result
    is the same as comparing all ~34 million pairs without touching the empty
    ones.

    Done in row blocks to keep the intermediate product out of memory.
    """
    X = kmer_matrix(seqs, k)
    sizes = np.diff(X.indptr).astype(np.float32)   # |K(seq)| per row
    n = X.shape[0]
    Xt = X.T.tocsc()
    rows, cols = [], []
    for start in range(0, n, block):
        stop = min(start + block, n)
        inter = (X[start:stop] @ Xt).tocoo()
        i = inter.row + start
        j = inter.col
        keep = i < j                               # upper triangle only
        i, j, c = i[keep], j[keep], inter.data[keep]
        jac = c / (sizes[i] + sizes[j] - c)
        keep = jac >= threshold
        rows.append(i[keep].astype(np.int32))
        cols.append(j[keep].astype(np.int32))
    return np.concatenate(rows), np.concatenate(cols)


def components(n, edges):
    """Connected components of the thresholded graph."""
    i, j = edges
    g = csr_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(n, n))
    _, labels = _cc(g, directed=False)
    return labels


def greedy(n, edges):
    """Reproduce the representative-based clustering from the same edge set.

    Sequences are visited in input order. A sequence joins the cluster of the
    first representative it is similar enough to, otherwise it becomes a new
    representative itself. Because only representatives are ever compared
    against, a chain A~B~C with A !~ C ends up as two clusters.
    """
    i, j = edges
    # neighbours of each node, as an adjacency in CSR form (both directions)
    both_i = np.concatenate([i, j])
    both_j = np.concatenate([j, i])
    order = np.argsort(both_i, kind="stable")
    both_i, both_j = both_i[order], both_j[order]
    starts = np.searchsorted(both_i, np.arange(n + 1))

    labels = np.full(n, -1, dtype=np.int64)
    is_rep = np.zeros(n, dtype=bool)
    for node in range(n):
        nbrs = both_j[starts[node]:starts[node + 1]]
        reps = nbrs[is_rep[nbrs]]
        if len(reps):
            labels[node] = labels[reps.min()]      # first representative seen
        else:
            labels[node] = node
            is_rep[node] = True
    # renumber to 0..n_clusters-1
    _, labels = np.unique(labels, return_inverse=True)
    return labels


def cluster_stats(labels):
    _, counts = np.unique(labels, return_counts=True)
    return {
        "n_clusters": int(len(counts)),
        "n_singletons": int((counts == 1).sum()),
        "largest": int(counts.max()),
        "mean_size": float(counts.mean()),
    }


def nearest_neighbour_similarity(seqs, k=3, block=512):
    """Max J to any *other* sequence in the set, per sequence.

    Independent of the clustering. It says how redundant the data really is,
    and therefore whether a clustering that leaves thousands of singletons can
    be believed.
    """
    X = kmer_matrix(seqs, k)
    sizes = np.diff(X.indptr).astype(np.float32)
    n = X.shape[0]
    Xt = X.T.tocsc()
    out = np.zeros(n, dtype=np.float32)
    for start in range(0, n, block):
        stop = min(start + block, n)
        inter = (X[start:stop] @ Xt).tocoo()
        i, j, c = inter.row, inter.col, inter.data
        keep = (i + start) != j                    # exclude self
        i, j, c = i[keep], j[keep], c[keep]
        jac = c / (sizes[i + start] + sizes[j] - c)
        np.maximum.at(out[start:stop], i, jac)
    return out


def cluster_split(labels, test_frac, rng):
    """Split indices so that every cluster lands entirely on one side.

    Clusters are shuffled and poured into the test set until it is full. This
    is what makes the split homology-controlled: no peptide in test has a
    close relative in train.
    """
    uniq = np.unique(labels)
    rng.shuffle(uniq)
    n_test_target = int(round(test_frac * len(labels)))
    in_test = np.zeros(len(labels), dtype=bool)
    n_test = 0
    for c in uniq:
        if n_test >= n_test_target:
            break
        m = labels == c
        in_test |= m
        n_test += int(m.sum())
    return np.where(~in_test)[0], np.where(in_test)[0]
