"""
baselines.py -- Metaheuristic optimisers operating on the same parameter vector.

DE-Grey, PSO-Grey and GWO-Grey use exactly the same grey clustering classifier,
the same parameter vector u, the same data splits and the same objective as
GIPO/PPO; only the *search process* differs.  That is what allows the paper to
attribute any performance difference to the decision-theoretic treatment of
greyness rather than to a change of model class.

A fixed population size is used for all three optimisers so that the
computational budget does not grow with the dimension of u (scipy's
differential_evolution scales its population with dimension, which would make
the comparison unfair on the 13-feature Wine problem).
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


class _Base:
    def __init__(self, dim, pop_size=40, max_iter=120, seed=0):
        self.dim = int(dim)
        self.pop_size = int(pop_size)
        self.max_iter = int(max_iter)
        self.rng = np.random.default_rng(seed)

    def optimize(self, objective, x0=None):
        raise NotImplementedError

    def _initial(self, x0=None):
        P = self.rng.uniform(0.02, 0.98, size=(self.pop_size, self.dim))
        if x0 is not None:
            P[0] = np.clip(x0, 0.02, 0.98)
        return P


class DifferentialEvolution(_Base):
    def __init__(self, dim, pop_size=40, max_iter=120, seed=0, F=0.6, CR=0.9):
        super().__init__(dim, pop_size, max_iter, seed)
        self.F, self.CR = F, CR

    def optimize(self, objective, x0=None):
        P = self._initial(x0)
        fit = np.array([objective(p) for p in P])
        for _ in range(self.max_iter):
            for i in range(self.pop_size):
                idxs = [j for j in range(self.pop_size) if j != i]
                a, b, c = self.rng.choice(idxs, 3, replace=False)
                mutant = np.clip(P[a] + self.F * (P[b] - P[c]), 0.01, 0.99)
                cross = self.rng.random(self.dim) < self.CR
                cross[self.rng.integers(self.dim)] = True
                trial = np.where(cross, mutant, P[i])
                f = objective(trial)
                if f > fit[i]:
                    P[i], fit[i] = trial, f
        j = int(np.argmax(fit))
        return P[j].copy(), float(fit[j])


class PSO(_Base):
    def __init__(self, dim, pop_size=40, max_iter=120, seed=0, w=0.72, c1=1.49, c2=1.49):
        super().__init__(dim, pop_size, max_iter, seed)
        self.w, self.c1, self.c2 = w, c1, c2

    def optimize(self, objective, x0=None):
        X = self._initial(x0)
        V = self.rng.uniform(-0.1, 0.1, size=X.shape)
        fit = np.array([objective(x) for x in X])
        pbest = X.copy(); pfit = fit.copy()
        g = int(np.argmax(pfit)); gbest = pbest[g].copy(); gfit = float(pfit[g])
        for _ in range(self.max_iter):
            r1 = self.rng.random(X.shape); r2 = self.rng.random(X.shape)
            V = (self.w * V + self.c1 * r1 * (pbest - X) + self.c2 * r2 * (gbest - X))
            V = np.clip(V, -0.25, 0.25)
            X = np.clip(X + V, 0.01, 0.99)
            fit = np.array([objective(x) for x in X])
            better = fit > pfit
            pbest[better] = X[better]; pfit[better] = fit[better]
            g = int(np.argmax(pfit))
            if pfit[g] > gfit:
                gfit = float(pfit[g]); gbest = pbest[g].copy()
        return gbest, gfit


class GWO(_Base):
    def optimize(self, objective, x0=None):
        X = self._initial(x0)
        fit = np.array([objective(x) for x in X])
        order = np.argsort(-fit)
        alpha, beta, delta = X[order[0]].copy(), X[order[1]].copy(), X[order[2]].copy()
        fa, fb, fd = fit[order[0]], fit[order[1]], fit[order[2]]
        for t in range(self.max_iter):
            a = 2.0 * (1 - t / max(self.max_iter - 1, 1))
            for i in range(self.pop_size):
                for leader in (alpha, beta, delta):
                    r1, r2 = self.rng.random(self.dim), self.rng.random(self.dim)
                    A = 2 * a * r1 - a
                    C = 2 * r2
                    X[i] += -A * np.abs(C * leader - X[i]) / 3.0
                X[i] = np.clip(X[i], 0.01, 0.99)
            fit = np.array([objective(x) for x in X])
            order = np.argsort(-fit)
            if fit[order[0]] > fa:
                fd, delta = fb, beta
                fb, beta = fa, alpha
                fa, alpha = fit[order[0]], X[order[0]].copy()
            elif fit[order[0]] > fb:
                fd, delta = fb, beta
                fb, beta = fit[order[0]], X[order[0]].copy()
            elif fit[order[0]] > fd:
                fd, delta = fit[order[0]], X[order[0]].copy()
        return alpha, float(fa)


def traditional_white_u(clf, X, y):
    """Heuristic initialisation used by the classical grey clustering model.

    Class-conditional percentiles for the breakpoints, uniform feature weights,
    zero class bias.  This is the 'expert heuristic' that GIPO replaces.
    """
    from .classifier import percentile_init_u
    u = percentile_init_u(clf, X, y)
    u[clf.fw_slice] = 0.0              # log-weights equal -> uniform weights
    u[clf.cb_slice] = 0.5              # zero bias
    u[clf.tol_slice] = 0.2
    return u
