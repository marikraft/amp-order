"""24 composition features.

All of them count residues and ignore order, so shuffling a peptide leaves
its feature vector untouched. That is the point: in Act 1 the feature model
sees exactly what a "bag of amino acids" view gives, and in Act 2, where the
negatives are shuffled copies of the positives, a peptide and its shuffle get
the same vector with opposite labels. The feature model cannot beat chance
there. Its 0.500 is the control working, not a measurement.
"""

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}

# Kyte-Doolittle hydropathy
KD = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4, "H": -3.2,
    "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5,
    "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
AROMATIC = set("FWY")

FEATURE_NAMES = (
    [f"frac_{a}" for a in AA]
    + ["length", "net_charge", "gravy", "aromaticity"]
)


def featurize(seqs):
    """(n, 24) float32 matrix: 20 amino-acid fractions + 4 global descriptors."""
    X = np.zeros((len(seqs), 24), dtype=np.float32)
    for i, s in enumerate(seqs):
        n = len(s)
        for a in s:
            X[i, AA_IDX[a]] += 1.0
        X[i, :20] /= n
        X[i, 20] = n
        # crude net charge at neutral pH: K+R minus D+E, H ignored. AMPs are
        # famously cationic, and this one feature already gets surprisingly far.
        X[i, 21] = (s.count("K") + s.count("R") - s.count("D") - s.count("E"))
        X[i, 22] = sum(KD[a] for a in s) / n
        X[i, 23] = sum(1 for a in s if a in AROMATIC) / n
    return X


def net_charge(seqs):
    return np.array(
        [[s.count("K") + s.count("R") - s.count("D") - s.count("E")] for s in seqs],
        dtype=np.float32,
    )
