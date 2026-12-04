"""
data.py -- Dataset loading and protocol-exact splitting.

Compared with the submitted version, the protocol fixes two leakage problems:
  * the min-max scaler is fitted on the training partition only;
  * SMOTE (when used) is applied to the training partition only, after the
    split.
Both changes make the reported accuracies honest rather than optimistic.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

EPS = 1e-12

DATASETS = {
    "iris": dict(file="iris.csv", target="Species", drop=[],
                 sample_size=None, smote=False, label="Iris"),
    "wine": dict(file="wine.csv", target="target", drop=[],
                 sample_size=None, smote=False, label="Wine"),
    "banknote": dict(file="banknote_authentication.csv", target="class", drop=[],
                     sample_size=150, smote=False, label="Banknote"),
    "fault": dict(file="ai4i2020.csv", target="Machine failure",
                  drop=["UDI", "Product ID", "Type", "TWF", "HDF", "PWF", "OSF", "RNF"],
                  sample_size=200, smote=True, label="AI4I Fault"),
}

_HERE = os.path.dirname(os.path.abspath(__file__))
_SEARCH = [os.path.dirname(_HERE), os.path.join(os.path.dirname(os.path.dirname(_HERE)), "代码")]


def _find(filename):
    for d in [_HERE] + _SEARCH:
        p = os.path.join(d, filename)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(filename)


def _stratified_subsample(y, n, seed):
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        take = max(1, int(round(n * len(ci) / len(y))))
        take = min(take, len(ci))
        idx.append(rng.choice(ci, take, replace=False))
    return np.sort(np.concatenate(idx))


def smote(X, y, seed=42, k=5):
    """Minimal SMOTE, applied to the training partition only."""
    rng = np.random.default_rng(seed)
    counts = np.bincount(y)
    target = counts.max()
    Xs, ys = [X], [y]
    for c in range(len(counts)):
        n_c = counts[c]
        if n_c == 0 or n_c >= target:
            continue
        Xc = X[y == c]
        need = target - n_c
        kk = min(k, len(Xc) - 1)
        if kk < 1:
            continue
        dist = np.linalg.norm(Xc[:, None, :] - Xc[None, :, :], axis=2)
        np.fill_diagonal(dist, np.inf)
        nn = np.argsort(dist, axis=1)[:, :kk]
        synth = np.empty((need, X.shape[1]))
        for i in range(need):
            base = rng.integers(len(Xc))
            nb = nn[base, rng.integers(kk)]
            lam = rng.random()
            synth[i] = Xc[base] + lam * (Xc[nb] - Xc[base])
        Xs.append(synth)
        ys.append(np.full(need, c))
    X2 = np.vstack(Xs)
    y2 = np.concatenate(ys)
    perm = rng.permutation(len(y2))
    return X2[perm], y2[perm]


def load_raw(key):
    spec = DATASETS[key]
    path = _find(spec["file"])
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed")],
                 errors="ignore")
    df = df.drop(columns=[c for c in spec["drop"] if c in df.columns], errors="ignore")
    y_raw = df[spec["target"]].values
    X = df.drop(columns=[spec["target"]]).select_dtypes(include=[np.number]).values.astype(float)
    feature_names = list(df.drop(columns=[spec["target"]]).select_dtypes(include=[np.number]).columns)
    classes, y = np.unique(y_raw, return_inverse=True)
    return X, y.astype(int), feature_names, [str(c) for c in classes]


def prepare(key, seed=42, n_test_ratio=0.30, sample_size=None, obs_noise=0.0):
    """Return a fully prepared, leakage-free split."""
    spec = DATASETS[key]
    X, y, feature_names, class_names = load_raw(key)
    n_use = sample_size if sample_size is not None else spec["sample_size"]
    if n_use is not None and n_use < len(y):
        idx = _stratified_subsample(y, n_use, seed)
        X, y = X[idx], y[idx]

    rng = np.random.default_rng(seed)
    tr_idx, te_idx = [], []
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        ci = ci[rng.permutation(len(ci))]
        n_te = max(1, int(round(len(ci) * n_test_ratio)))
        te_idx.append(ci[:n_te])
        tr_idx.append(ci[n_te:])
    tr_idx = np.sort(np.concatenate(tr_idx))
    te_idx = np.sort(np.concatenate(te_idx))

    X_tr_raw, X_te_raw = X[tr_idx], X[te_idx]
    lo = X_tr_raw.min(0)
    hi = X_tr_raw.max(0)
    span = np.maximum(hi - lo, 1e-9)
    X_tr = np.clip((X_tr_raw - lo) / span, 0, 1)
    X_te = np.clip((X_te_raw - lo) / span, 0, 1)

    y_tr, y_te = y[tr_idx], y[te_idx]

    # ---------------------------------------------------------------
    # Latent-noise (errors-in-variables) design.
    #
    # The class label is determined by the *true* feature vector, which is never
    # observed.  What is observed is a reading x_obs = x_true + e with
    # e ~ U(-delta/2, delta/2), so that the reported measurement interval
    # [x_obs - delta/2, x_obs + delta/2] is guaranteed to contain x_true while
    # its centre is not x_true.  This is the regime in which a grey observation
    # carries information that whitening destroys.
    # ---------------------------------------------------------------
    if obs_noise and obs_noise > 0:
        rng_n = np.random.default_rng(seed + 7919)
        half = float(obs_noise) / 2.0
        X_tr = np.clip(X_tr + rng_n.uniform(-half, half, X_tr.shape), 0, 1)
        X_te = np.clip(X_te + rng_n.uniform(-half, half, X_te.shape), 0, 1)

    if spec["smote"] and len(np.unique(y_tr)) > 1:
        counts = np.bincount(y_tr)
        if counts.max() / (counts.min() + 1) > 3:
            X_tr, y_tr = smote(X_tr, y_tr, seed=seed)

    return dict(X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te,
                feature_names=feature_names, class_names=class_names,
                n_classes=len(class_names), n_features=X_tr.shape[1],
                key=key, label=spec["label"])


def inner_split(d, seed=42, ratio=0.30):
    """Stratified inner train / holdout split of the training partition."""
    X, y = d["X_tr"], d["y_tr"]
    rng = np.random.default_rng(seed + 1013)
    in_idx, ho_idx = [], []
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        ci = ci[rng.permutation(len(ci))]
        n_ho = max(1, int(round(len(ci) * ratio)))
        ho_idx.append(ci[:n_ho])
        in_idx.append(ci[n_ho:])
    in_idx = np.sort(np.concatenate(in_idx))
    ho_idx = np.sort(np.concatenate(ho_idx))
    return X[in_idx], y[in_idx], X[ho_idx], y[ho_idx]
