"""The three feature-based baselines, kept in one place."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def charge_only(Xtr, ytr, Xte, seed=0):
    # single feature, so a logistic fit is just a monotone rescaling: the AUC
    # is the AUC of net charge itself. Included as a floor, not as a model.
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    m.fit(Xtr[:, [21]], ytr)
    return m.predict_proba(Xte[:, [21]])[:, 1]


def logreg(Xtr, ytr, Xte, seed=0):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def gbm(Xtr, ytr, Xte, seed=0):
    m = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.1, max_leaf_nodes=31, random_state=seed
    )
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def auc(y_true, scores):
    return float(roc_auc_score(y_true, scores))
