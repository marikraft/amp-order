"""Sequence models for the ablation: a configurable CNN and a BiLSTM.

The one CNN implementation in the repo. It generalises the model sessions 1-2
used so that every knob the ablation varies is an argument: embedding size,
filter widths, number of filters, depth, dropout. Its defaults are those
session-1/2 values, and both run scripts pin them explicitly (BASELINE_CNN /
BASE) so a changed default here cannot silently move the baseline numbers.

The BiLSTM lives here too, because it has to go through exactly the same
training loop to be comparable. A different optimiser or epoch budget would
make the comparison meaningless.

Worth knowing for the write-up: both models end in a pooled,
length-independent representation (CNN max-pools each filter over the
sequence, the BiLSTM takes its final states from both directions), so neither
can see absolute position. Peptides have no fixed frame, so absolute position
would not be a meaningful feature anyway.
"""

import numpy as np
import torch
import torch.nn as nn

AA = "ACDEFGHIKLMNPQRSTVWY"
PAD = 0
AA_IDX = {a: i + 1 for i, a in enumerate(AA)}   # 0 reserved for padding
MAX_LEN = 100
VOCAB = 21


def encode(seqs, max_len=MAX_LEN):
    X = np.zeros((len(seqs), max_len), dtype=np.int64)
    for i, s in enumerate(seqs):
        for j, a in enumerate(s[:max_len]):
            X[i, j] = AA_IDX[a]
    return X


class PeptideCNN(nn.Module):
    """Parallel conv branches, optionally stacked, then global max-pool.

    n_layers > 1 stacks extra convolutions of the same width inside each
    branch. Two width-3 layers see a 5-residue window, so depth is a cheaper
    way to widen the receptive field than one large kernel. That is what the
    depth ablation compares.
    """

    def __init__(self, emb_dim=32, n_filters=64, widths=(3, 5, 7), dropout=0.3,
                 n_layers=1):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, emb_dim, padding_idx=PAD)
        self.branches = nn.ModuleList()
        for w in widths:
            layers, in_ch = [], emb_dim
            for _ in range(n_layers):
                layers += [nn.Conv1d(in_ch, n_filters, w, padding=w // 2), nn.ReLU()]
                in_ch = n_filters
            self.branches.append(nn.Sequential(*layers))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(n_filters * len(widths), 1)

    def forward(self, x):
        mask = (x != PAD).unsqueeze(1)
        h = self.emb(x).transpose(1, 2)            # (B, emb, L)
        feats = []
        for branch in self.branches:
            a = branch(h)
            # an even filter width with padding w//2 returns one position more
            # than it was given, so crop back to the input length before the
            # mask is applied
            a = a[:, :, :x.shape[1]]
            # padding must not win the max-pool: a padded position would
            # otherwise contribute the conv bias through ReLU
            a = a.masked_fill(~mask, float("-inf"))
            feats.append(a.max(dim=2).values)
        return self.out(self.drop(torch.cat(feats, dim=1))).squeeze(1)


class PeptideBiLSTM(nn.Module):
    """Recurrent alternative: reads the sequence residue by residue.

    Included because it reads order in a different way than a CNN. A CNN can
    only see arrangement inside its receptive field; an LSTM carries state
    across the whole peptide, so in principle it can represent long-range
    patterns such as a periodic charge pattern spanning 20 residues. Whether
    that extra capacity buys anything on peptides of median length 25 is what
    these rows of the table answer.

    Padding is handled with a packed sequence so the final state is the state
    after the last real residue, not after 70 pad tokens.
    """

    def __init__(self, emb_dim=32, hidden=64, dropout=0.3, n_layers=1):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, emb_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=n_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if n_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        lengths = (x != PAD).sum(dim=1).clamp(min=1).cpu()
        h = self.emb(x)
        packed = nn.utils.rnn.pack_padded_sequence(
            h, lengths, batch_first=True, enforce_sorted=False)
        _, (hn, _) = self.lstm(packed)
        z = torch.cat([hn[-2], hn[-1]], dim=1)     # last layer, both directions
        return self.out(self.drop(z)).squeeze(1)


def build(kind, **kw):
    if kind == "cnn":
        return PeptideCNN(**kw)
    if kind == "bilstm":
        return PeptideBiLSTM(**kw)
    raise ValueError(kind)


def train_predict(kind, seq_train, y_train, seq_eval, seed=0, epochs=12,
                  batch=64, lr=1e-3, weight_decay=1e-4, threads=None,
                  track=False, y_eval=None, **model_kw):
    """Train one model and score `seq_eval`.

    Everything the two architectures share lives here (Adam, BCE on logits,
    fixed epoch budget, same batch size), so a row of the ablation table
    differs from the baseline in exactly the one thing it is meant to test.

    With track=True and y_eval given, the eval AUC after every epoch comes
    back too. That costs one forward pass per epoch and gives the learning
    curves for free. It is never used to pick a model mid-run, which would be
    early stopping on whatever set is being scored.
    """
    from sklearn.metrics import roc_auc_score

    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed)

    Xtr = torch.from_numpy(encode(seq_train))
    ytr = torch.tensor(np.asarray(y_train, dtype=np.float32))
    Xev = torch.from_numpy(encode(seq_eval))

    model = build(kind, **model_kw)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    lossf = nn.BCEWithLogitsLoss()

    def predict():
        model.eval()
        with torch.no_grad():
            out = [torch.sigmoid(model(Xev[s:s + 256])).numpy()
                   for s in range(0, len(Xev), 256)]
        return np.concatenate(out)

    n = len(Xtr)
    curve = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            opt.zero_grad()
            lossf(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()
        if track and y_eval is not None:
            curve.append(float(roc_auc_score(y_eval, predict())))

    scores = predict()
    return (scores, curve) if track else scores
