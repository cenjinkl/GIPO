"""
classifier.py -- Adaptive grey clustering classifier with a grey decision rule.

The classifier is a *grey clustering evaluation model* whose whitening weight
functions are parameterised by a white parameter vector u in [0,1]^d:

    u = [ whitening breakpoints | feature-weight logits | class biases | tolerance ]

Two decision rules share the same parameter vector, which makes the comparison
between the classical formulation and GIPO perfectly controlled:

    crisp  :  k* = argmax_k  sum_j w_j f_kj(x_j) + b_k            (white input)
    grey   :  k* = argmax_k  min_{l!=k} D( (sigma_k) >= (sigma_l) )   (grey input)

so the only difference between the two is *where the greyness is handled*: in
the first case it is whitened away before any decision is taken (the practice
criticised by the reviewer), in the second it is propagated through the whole
model.
"""

from __future__ import annotations

import numpy as np

from . import grey_numbers as gn
from .whitening import (MODES, n_params, whiten_interval, whiten_point,
                        smoothness_penalty, default_params)

EPS = 1e-12


class GreyClusteringClassifier:
    def __init__(self, n_classes, n_features, modes, decision="grey",
                 background=None):
        self.n_classes = int(n_classes)
        self.n_features = int(n_features)
        self.modes = [[str(modes[k][j]) for j in range(self.n_features)]
                      for k in range(self.n_classes)]
        self.decision = decision
        if background is None:
            background = (np.zeros(self.n_features), np.ones(self.n_features))
        self.bg_lo = np.asarray(background[0], float)
        self.bg_hi = np.asarray(background[1], float)
        self.bg_w = np.maximum(self.bg_hi - self.bg_lo, 1e-6)

        self.param_slices = {}
        idx = 0
        for k in range(self.n_classes):
            for j in range(self.n_features):
                n = n_params(self.modes[k][j])
                self.param_slices[(k, j)] = slice(idx, idx + n)
                idx += n
        self.wf_dim = idx
        self.fw_slice = slice(idx, idx + self.n_features); idx += self.n_features
        self.cb_slice = slice(idx, idx + self.n_classes); idx += self.n_classes
        self.tol_slice = slice(idx, idx + 1); idx += 1
        self.dim = idx

        self.wf_params = {}
        for k in range(self.n_classes):
            for j in range(self.n_features):
                self.wf_params[(k, j)] = default_params(self.modes[k][j])
        self.feature_weights = np.ones(self.n_features) / self.n_features
        self.class_bias = np.zeros(self.n_classes)
        self.tolerance = 0.1

    # ------------------------------------------------------------------
    # parameter handling
    # ------------------------------------------------------------------
    def decode(self, u):
        u = np.asarray(u, float).ravel()
        for k in range(self.n_classes):
            for j in range(self.n_features):
                raw = u[self.param_slices[(k, j)]]
                self.wf_params[(k, j)] = self.bg_lo[j] + raw * self.bg_w[j]
        fw = np.exp(3.0 * u[self.fw_slice])
        self.feature_weights = fw / (fw.sum() + EPS)
        self.class_bias = (u[self.cb_slice] - 0.5) * 0.6
        self.tolerance = float(np.clip(u[self.tol_slice][0] * 1.0, 0.02, 1.0))
        return self

    def encode(self):
        out = np.zeros(self.dim)
        for k in range(self.n_classes):
            for j in range(self.n_features):
                out[self.param_slices[(k, j)]] = np.clip(
                    (self.wf_params[(k, j)] - self.bg_lo[j]) / self.bg_w[j], 0, 1)
        out[self.fw_slice] = np.log(np.maximum(self.feature_weights, 1e-6)) / 3.0
        out[self.cb_slice] = np.clip(self.class_bias / 0.6 + 0.5, 0, 1)
        out[self.tol_slice] = np.clip(self.tolerance, 0.02, 1.0)
        return np.clip(out, 0.0, 1.0)

    # ------------------------------------------------------------------
    # grey forward pass
    # ------------------------------------------------------------------
    def whiten(self, X_lo, X_hi):
        """Return F_lo, F_hi of shape (n, K, J): grey whitening values."""
        X_lo = np.atleast_2d(np.asarray(X_lo, float))
        X_hi = np.atleast_2d(np.asarray(X_hi, float))
        n = X_lo.shape[0]
        F_lo = np.empty((n, self.n_classes, self.n_features))
        F_hi = np.empty((n, self.n_classes, self.n_features))
        for k in range(self.n_classes):
            for j in range(self.n_features):
                lo, hi = whiten_interval(X_lo[:, j], X_hi[:, j],
                                         self.wf_params[(k, j)], self.modes[k][j])
                F_lo[:, k, j] = lo
                F_hi[:, k, j] = hi
        return F_lo, F_hi

    def coefficients(self, F_lo, F_hi):
        """Grey clustering coefficients (sigma_k) as interval grey numbers."""
        lo, hi = gn.weighted_sum(F_lo, F_hi, self.feature_weights)
        return lo + self.class_bias[None, :], hi + self.class_bias[None, :]

    def forward(self, X_lo, X_hi=None):
        if X_hi is None:
            X_hi = X_lo
        F_lo, F_hi = self.whiten(X_lo, X_hi)
        return self.coefficients(F_lo, F_hi)

    # ------------------------------------------------------------------
    # decision
    # ------------------------------------------------------------------
    def scores(self, X_lo, X_hi=None):
        """Class-wise decision scores.

        grey  : lower prevision of the grey clustering coefficient,
                sigma_k^L = K(sigma_k) - w(sigma_k)/2, with the grey dominance
                index used only as a tie-breaker.  This is the Wald (robust)
                rule: the class is chosen on the basis of what it can *guarantee*
                rather than on the midpoint of what it might be.  It coincides
                exactly with the classical rule when the observation is white
                (Proposition 2) and differs from it as soon as w(sigma_k) > 0.
        crisp : classical clustering coefficient (white)
        """
        if X_hi is None:
            X_hi = X_lo
        s_lo, s_hi = self.forward(X_lo, X_hi)
        if self.decision == "grey":
            dom, _ = gn.grey_maximin(s_lo, s_hi, tol=self.tolerance)
            return s_lo + 1e-4 * dom, s_lo, s_hi
        return gn.kernel(s_lo, s_hi), s_lo, s_hi

    def predict_proba(self, X_lo, X_hi=None):
        s, s_lo, s_hi = self.scores(X_lo, X_hi)
        if self.decision == "grey":
            p = np.clip(s, 1e-6, 1.0)
            return p / p.sum(1, keepdims=True)
        z = s / max(self.tolerance, 0.02)
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / (e.sum(1, keepdims=True) + EPS)

    def predict(self, X_lo, X_hi=None):
        s, _, _ = self.scores(X_lo, X_hi)
        return np.argmax(s, axis=1)

    # ------------------------------------------------------------------
    # diagnostics
    # ------------------------------------------------------------------
    def mean_coefficient_greyness(self, X_lo, X_hi=None):
        if X_hi is None:
            X_hi = X_lo
        s_lo, s_hi = self.forward(X_lo, X_hi)
        return float(np.mean(gn.grey_degree(s_lo, s_hi, 0.0, 1.0)))

    def smoothness(self):
        params = [self.wf_params[(k, j)] for k in range(self.n_classes)
                  for j in range(self.n_features)]
        modes = [self.modes[k][j] for k in range(self.n_classes)
                 for j in range(self.n_features)]
        widths = [self.bg_w[j] for k in range(self.n_classes)
                  for j in range(self.n_features)]
        return smoothness_penalty(params, modes, widths)

    def export(self):
        wf = {}
        for k in range(self.n_classes):
            wf[k] = {}
            for j in range(self.n_features):
                wf[k][j] = {"mode": self.modes[k][j],
                            "params": list(map(float, np.sort(self.wf_params[(k, j)])))}
        return {"weight_functions": wf,
                "feature_weights": list(map(float, self.feature_weights)),
                "class_bias": list(map(float, self.class_bias)),
                "tolerance": float(self.tolerance)}


# ---------------------------------------------------------------------------
def infer_modes(means):
    """Assign typical / lower-bound / upper-bound by the ordering of class means."""
    K, J = means.shape
    modes = [[None] * J for _ in range(K)]
    for j in range(J):
        order = np.argsort(means[:, j])
        for rank, k in enumerate(order):
            if rank == 0:
                modes[k][j] = "lower_bound"
            elif rank == K - 1:
                modes[k][j] = "upper_bound"
            else:
                modes[k][j] = "typical"
    return modes


def percentile_init_u(cls, X, y):
    """Initialise u from class-conditional percentiles (heuristic baseline start)."""
    u = np.zeros(cls.dim)
    for k in range(cls.n_classes):
        Xk = X[y == k]
        for j in range(cls.n_features):
            m = cls.modes[k][j]
            col = Xk[:, j]
            if m == "lower_bound":
                q = np.percentile(col, [60, 90])
            elif m == "upper_bound":
                q = np.percentile(col, [10, 40])
            else:
                q = np.percentile(col, [10, 30, 70, 90])
            u[cls.param_slices[(k, j)]] = np.clip(
                (np.sort(q) - cls.bg_lo[j]) / cls.bg_w[j], 0.01, 0.99)
    u[cls.fw_slice] = 0.5
    u[cls.cb_slice] = 0.5
    u[cls.tol_slice] = 0.2
    return u


def fisher_feature_weights(X, y):
    """Fisher discriminant scores, used to sanity-check learned feature weights."""
    J = X.shape[1]
    scores = np.zeros(J)
    overall = X.mean(0)
    for j in range(J):
        bv = wv = 0.0
        for k in np.unique(y):
            m = y == k
            nk = m.sum()
            if nk == 0:
                continue
            bv += nk * (X[m, j].mean() - overall[j]) ** 2
            wv += nk * X[m, j].var()
        scores[j] = bv / (wv + 1e-8)
    return scores / (scores.sum() + 1e-8)
