"""Loading and filtering the AMPlify dataset.

AMPlify ships four FASTA files: AMP / non-AMP, each split into the authors'
own train and test files. All four are pooled here and split again, because
the published split is random and this project needs homology controlled.
"""

import os
import urllib.request

BASE_URL = "https://raw.githubusercontent.com/bcgsc/AMPlify/master/data/"

FILES = {
    "AMPlify_AMP_train_common.fa": 1,
    "AMPlify_AMP_test_common.fa": 1,
    "AMPlify_non_AMP_train_balanced.fa": 0,
    "AMPlify_non_AMP_test_balanced.fa": 0,
}

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
MIN_LEN, MAX_LEN = 5, 100


def download(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    for name in FILES:
        path = os.path.join(data_dir, name)
        if not os.path.exists(path):
            urllib.request.urlretrieve(BASE_URL + name, path)
    return data_dir


def read_fasta(path):
    seqs, cur = [], []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                cur = []
            elif line:
                cur.append(line.upper())
    if cur:
        seqs.append("".join(cur))
    return seqs


def load(data_dir="data", verbose=True):
    """Return (sequences, labels, n_dropped).

    Dropped: anything with a non-standard residue (X, B, Z, U, ...) or outside
    the 5-100 length window. Non-standard residues would need their own
    embedding row for a handful of peptides, and the length window keeps the
    CNN's padding from dominating the input.
    """
    download(data_dir)
    seqs, labels = [], []
    dropped = 0
    for name, label in FILES.items():
        for s in read_fasta(os.path.join(data_dir, name)):
            if MIN_LEN <= len(s) <= MAX_LEN and set(s) <= STANDARD_AA:
                seqs.append(s)
                labels.append(label)
            else:
                dropped += 1
    if verbose:
        n_pos = sum(labels)
        print(f"  {len(seqs)} sequences ({n_pos} AMP / {len(seqs) - n_pos} non-AMP), "
              f"{dropped} dropped")
    return seqs, labels, dropped
