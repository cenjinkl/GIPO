"""
env.py -- The Grey Markov Decision Process (G-MDP) for whitening-function identification.

State, action, reward and transition are all built on interval grey numbers:

  grey state      (s)_t = ( s_t , g_t , g^coef_t )   white kernel s_t plus two
                   grey degrees: the *identification* greyness g_t of the
                   parameter vector and the *decision* greyness g^coef_t of the
                   induced clustering coefficients.
  grey action     (a)_t = [ a_t - h_t , a_t + h_t ] with h_t = kappa * g_t.
                   The kernel a_t is produced by the policy; the half-width h_t
                   is NOT learned but inherited from the grey degree, so the
                   exploration radius is a monotone whitening schedule.
  grey reward     (R)_t = [ R_t - rho_t , R_t + rho_t ] where rho_t is the
                   empirical dispersion of the criterion across independent
                   evidence sources (CV folds and holdout).  The agent optimises
                   the pessimistic bound R_t - lambda*rho_t, i.e. the lower
                   prevision of a reward that cannot be measured exactly with
                   ~150 observations.
  transition      white kernel:  s_{t+1} = clip(s_t + a_t)
                  grey degree:   g_{t+1} = g_min + (g_t-g_min) exp(-eta (dI_t+nu))
                  where dI_t >= 0 is the information gained by the step.

When g_t == 0 and rho_t == 0 the G-MDP degenerates exactly into the classical
(crisp) MDP used by whitening-then-RL approaches; this is what makes the
comparison in the paper controlled and what makes the zero-greyness reduction
proposition true.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

from . import grey_numbers as gn
from .classifier import GreyClusteringClassifier, infer_modes, fisher_feature_weights
from .whitening import n_params

EPS = 1e-12


# ---------------------------------------------------------------------------
@dataclass
class GreyConfig:
    # grey machinery
    kappa: float = 0.20          # exploration radius = kappa * g_t
    g0: float = 1.0              # initial identification greyness
    g_min: float = 0.05          # irreducible greyness floor
    eta_whiten: float = 1.20     # whitening rate
    nu: float = 0.04             # background whitening rate
    lam_disp: float = 1.0        # dispersion -> reward half-width
    lam_pess: float = 0.6        # pessimism coefficient on the grey reward
    # reward weights
    w_combined: float = 1.0
    w_min_recall: float = 0.8
    w_gen: float = 4.0
    w_smooth: float = 0.30
    w_div: float = 0.10
    gen_tolerance: float = 0.02
    # protocol
    n_folds: int = 5
    horizon: int = 40
    holdout_ratio: float = 0.30
    init_jitter: float = 0.10          # half-width of the random episode start
    init_random_prob: float = 0.70     # probability of a fully random start
    measurement_greyness: float = 0.0   # exogenous greyness of the observations
    # classical action clipping (used by the crisp baseline)
    action_clip_start: float = 0.10
    action_clip_end: float = 0.015
    # switches (used for the factorial ablation)
    grey_reward: bool = True
    grey_action: bool = True
    grey_decision: bool = True
    grey_gate: bool = True


# ---------------------------------------------------------------------------
def macro_f1(y, p, K):
    f1s = []
    for k in range(K):
        tp = np.sum((p == k) & (y == k))
        fp = np.sum((p == k) & (y != k))
        fn = np.sum((p != k) & (y == k))
        if tp == 0:
            f1s.append(0.0)
            continue
        prec = tp / (tp + fp + EPS)
        rec = tp / (tp + fn + EPS)
        f1s.append(2 * prec * rec / (prec + rec + EPS))
    return float(np.mean(f1s))


def class_recalls(y, p, K):
    out = []
    for k in range(K):
        m = y == k
        out.append(float(np.sum(p[m] == k) / max(m.sum(), 1)))
    return np.array(out, float)


# ---------------------------------------------------------------------------
class GreyMDP:
    def __init__(self, X_inner, y_inner, X_ho, y_ho, cfg: GreyConfig, seed=42):
        self.cfg = cfg
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.X_inner = np.asarray(X_inner, float)
        self.y_inner = np.asarray(y_inner, int)
        self.X_ho = np.asarray(X_ho, float)
        self.y_ho = np.asarray(y_ho, int)
        self.n_classes = int(len(np.unique(np.concatenate([self.y_inner, self.y_ho]))))
        self.n_features = self.X_inner.shape[1]

        means = np.zeros((self.n_classes, self.n_features))
        for k in range(self.n_classes):
            m = self.y_inner == k
            if m.sum() == 0:
                m = self.y_ho == k
            means[k] = self.X_inner[m].mean(0) if m.sum() else 0.0
        self.modes = infer_modes(means)

        self.background = (np.zeros(self.n_features), np.ones(self.n_features))
        self.clf = GreyClusteringClassifier(
            self.n_classes, self.n_features, self.modes,
            decision=("grey" if cfg.grey_decision else "crisp"),
            background=self.background)

        # stratified folds over the inner training set
        self.folds = self._make_folds()
        self.fisher = fisher_feature_weights(self.X_inner, self.y_inner)
        self.class_counts = np.bincount(
            np.concatenate([self.y_inner, self.y_ho]),
            minlength=self.n_classes).astype(float)
        self.class_counts /= self.class_counts.sum()

        self.state_dim = self.clf.dim + self.n_features + self.n_classes + 6
        self.action_dim = self.clf.dim

        # running state
        self.u = None
        self.g = float(cfg.g0)
        self.t = 0
        self.best_pess = -1e9
        self.best_u = None
        self.best_info = {}
        # global (cross-episode) best, used for model selection
        self.gbest_pess = -1e9
        self.gbest_u = None
        self.gbest_info = {}
        self.last_R = None
        self.trace = []

    # ------------------------------------------------------------------
    def _make_folds(self, n_splits=5):
        y = self.y_inner
        idx = np.arange(len(y))
        folds = []
        rs = np.random.default_rng(self.seed + 977)
        for k in range(self.n_classes):
            ik = idx[y == k]
            ik = ik[rs.permutation(len(ik))]
            chunks = np.array_split(ik, n_splits)
            folds.append(chunks)
        out = []
        for f in range(n_splits):
            va = np.concatenate([folds[k][f] for k in range(self.n_classes)])
            tr = np.setdiff1d(idx, va)
            out.append((tr, np.sort(va)))
        return out

    # ------------------------------------------------------------------
    def _observe(self, X):
        """Turn white observations into grey observations of width delta.

        A model that whitens the observation away before taking a decision (the
        classical practice) is given the kernel of the observation only; a
        grey-native model is given the interval.  This is precisely the
        modelling choice that separates the two families of methods.
        """
        X = np.asarray(X, float)
        d = float(self.cfg.measurement_greyness)
        if d <= 0 or not self.cfg.grey_decision:
            return X, X
        return np.clip(X - d / 2, 0, 1), np.clip(X + d / 2, 0, 1)

    def _evaluate(self):
        """Evaluate the current white parameter vector; returns a full info dict."""
        cfg = self.cfg
        X_in, y_in = self.X_inner, self.y_inner
        X_ho, y_ho = self.X_ho, self.y_ho

        X_all = np.vstack([X_in, X_ho])
        lo, hi = self._observe(X_all)
        s_lo, s_hi = self.clf.forward(lo, hi)
        if cfg.grey_decision:
            dom, pred = gn.grey_maximin(s_lo, s_hi, tol=self.clf.tolerance)
        else:
            pred = np.argmax(gn.kernel(s_lo, s_hi), axis=1)
            dom = None

        p_in = pred[:len(y_in)]
        p_ho = pred[len(y_in):]

        # fold-wise accuracy (the classifier is not refitted, so a single
        # forward pass over the inner set serves all folds)
        fold_acc = []
        for _, va in self.folds:
            fold_acc.append(float(np.mean(p_in[va] == y_in[va])))
        cv_acc = float(np.mean(fold_acc))
        fold_std = float(np.std(fold_acc))
        ho_acc = float(np.mean(p_ho == y_ho))

        recalls = class_recalls(y_in, p_in, self.n_classes)
        min_recall = float(np.min(recalls))
        f1 = macro_f1(y_in, p_in, self.n_classes)

        combined = (2 * cv_acc * ho_acc / (cv_acc + ho_acc + EPS)
                    if (cv_acc + ho_acc) > 0 else 0.0)
        gen_gap = max(0.0, cv_acc - ho_acc - cfg.gen_tolerance)
        smooth = self.clf.smoothness()

        fw = self.clf.feature_weights
        ent = -np.sum(fw * np.log(fw + EPS))
        ent_ratio = ent / (np.log(self.n_features) + EPS)
        div_term = cfg.w_div * (1.0 if 0.45 < ent_ratio < 0.90 else -0.5)

        R = (cfg.w_combined * combined
             + cfg.w_min_recall * min_recall
             - cfg.w_gen * gen_gap
             - cfg.w_smooth * smooth
             + div_term)

        rho = cfg.lam_disp * (fold_std + abs(cv_acc - ho_acc)) if cfg.grey_reward else 0.0
        R_lo, R_hi = R - cfg.lam_pess * rho, R + cfg.lam_pess * rho

        g_coef = float(np.mean(gn.grey_degree(s_lo, s_hi, 0.0, 1.0)))
        return {
            "cv_acc": cv_acc, "holdout_acc": ho_acc, "f1": f1,
            "min_recall": min_recall, "recalls": recalls.tolist(),
            "fold_std": fold_std, "combined": combined, "gen_gap": gen_gap,
            "smooth": smooth, "R": R, "rho": rho, "R_lo": R_lo, "R_hi": R_hi,
            "g_coef": g_coef, "g": self.g,
        }

    # ------------------------------------------------------------------
    def _state(self, info):
        cfg = self.cfg
        return np.concatenate([
            np.clip(self.u, 0, 1),
            self.fisher,
            self.class_counts,
            [info["R_lo"], info["R_hi"], info["combined"], info["cv_acc"],
             info["g"], info["g_coef"]],
        ]).astype(np.float32)

    def reset(self):
        from .classifier import percentile_init_u
        base = percentile_init_u(self.clf, self.X_inner, self.y_inner)
        jit = float(self.cfg.init_jitter)
        if jit > 0 and self.rng.random() < float(self.cfg.init_random_prob):
            start = self.rng.uniform(0.08, 0.92, self.clf.dim)
        else:
            start = base + self.rng.uniform(-jit, jit, self.clf.dim)
        self.u = np.clip(start, 0.01, 0.99)
        self.clf.decode(self.u)
        self.g = float(self.cfg.g0)
        self.t = 0
        self.best_pess = -1e9
        self.best_u = self.u.copy()
        self.trace = []
        info = self._evaluate()
        self.last_info = info
        self.last_R = info["R"]
        if info["R_lo"] > self.best_pess:
            self.best_pess = info["R_lo"]
            self.best_u = self.u.copy()
            self.best_info = info
            if info["R_lo"] > self.gbest_pess:
                self.gbest_pess = info["R_lo"]
                self.gbest_u = self.u.copy()
                self.gbest_info = dict(info)
        return self._state(info)

    def step(self, action):
        cfg = self.cfg
        self.t += 1
        a = np.asarray(action, float).ravel()

        # ---- grey action -------------------------------------------------
        if cfg.grey_action:
            h = cfg.kappa * self.g
            delta = np.clip(a, -1.0, 1.0) * h
            self.action_halfwidth = h
        else:
            progress = (self.t - 1) / max(cfg.horizon - 1, 1)
            clip = cfg.action_clip_start * (1 - progress) + cfg.action_clip_end * progress
            delta = np.clip(a, -clip, clip)
            self.action_halfwidth = clip

        prev_u = self.u.copy()
        prev_pess = self.best_pess
        self.u = np.clip(self.u + delta, 0.01, 0.99)
        self.clf.decode(self.u)
        info = self._evaluate()

        # ---- whitening transition ---------------------------------------
        if cfg.grey_reward:
            dI = float(np.clip(info["R_lo"] - prev_pess, 0.0, 1.0))
        else:
            dI = float(np.clip(info["R"] - prev_pess, 0.0, 1.0))
        g_next = gn.whitening_law(self.g, dI, cfg.eta_whiten, cfg.nu, cfg.g_min)
        info["g_next"] = g_next
        info["dI"] = dI

        # ---- grey reward -------------------------------------------------
        R_used = info["R_lo"] if cfg.grey_reward else info["R"]
        if cfg.grey_reward:
            info["reward_grey"] = (info["R_lo"], info["R_hi"])
        else:
            info["reward_grey"] = (info["R"], info["R"])

        # running best on the pessimistic criterion
        if info["R_lo"] > self.best_pess:
            self.best_pess = info["R_lo"]
            self.best_u = self.u.copy()
            self.best_info = info
        if info["R_lo"] > self.gbest_pess:
            self.gbest_pess = info["R_lo"]
            self.gbest_u = self.u.copy()
            self.gbest_info = dict(info)

        self.g = g_next
        self.trace.append({k: info[k] for k in
                           ("cv_acc", "holdout_acc", "f1", "R", "R_lo", "R_hi",
                            "rho", "g_coef", "dI", "g")})
        self.last_info = info
        self.last_R = R_used

        done = self.t >= cfg.horizon
        return self._state(info), float(R_used), done, info

    # ------------------------------------------------------------------
    def set_params(self, u):
        self.u = np.clip(np.asarray(u, float), 0.01, 0.99)
        self.clf.decode(self.u)
        return self._evaluate()

    def test_predict(self, X, measurement_greyness=None, u=None):
        if u is not None:
            self.clf.decode(np.clip(np.asarray(u, float), 0.01, 0.99))
        old = self.cfg.measurement_greyness
        if measurement_greyness is not None:
            self.cfg.measurement_greyness = float(measurement_greyness)
        lo, hi = self._observe(X)
        pred = self.clf.predict(lo, hi)
        self.cfg.measurement_greyness = old
        return pred

    def test_scores(self, X, measurement_greyness=None, u=None):
        if u is not None:
            self.clf.decode(np.clip(np.asarray(u, float), 0.01, 0.99))
        old = self.cfg.measurement_greyness
        if measurement_greyness is not None:
            self.cfg.measurement_greyness = float(measurement_greyness)
        lo, hi = self._observe(X)
        s, _, _ = self.clf.scores(lo, hi)
        self.cfg.measurement_greyness = old
        return s
