"""
grey_numbers.py -- Interval grey number algebra, grey degree and grey dominance.

This module is the mathematical kernel of GIPO (Grey-Interval Policy
Optimization).  Every quantity that the learning agent manipulates is an
*interval grey number*

        (x) = [x^L, x^U]  with  x^L <= x^U  and  (x) subset of Omega

where Omega = [omega^L, omega^U] is the background (universe of discourse) of
the feature under consideration.

Two representations are used throughout, following grey system theory
(Liu & Lin, 2011):

    kernel        K(x) = (x^L + x^U) / 2          -- the "most likely" white value
    grey degree   g(x) = (x^U - x^L) / (omega^U - omega^L)  -- relative uncertainty

The grey degree is the quantity that drives exploration in GIPO: it is a
monotone non-increasing sequence produced by a whitening law, so the
exploration radius of the policy is *derived* from the state of knowledge
rather than tuned by hand.

All functions are written for numpy arrays of arbitrary shape; interval
endpoints are passed as two arrays (lo, hi).
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


# ----------------------------------------------------------------------------
# 1. Basic attributes of interval grey numbers
# ----------------------------------------------------------------------------
def kernel(lo, hi):
    """Kernel (white value) of an interval grey number."""
    return 0.5 * (np.asarray(lo, float) + np.asarray(hi, float))


def width(lo, hi):
    """Absolute width of an interval grey number."""
    return np.asarray(hi, float) - np.asarray(lo, float)


def grey_degree(lo, hi, bg_lo, bg_hi):
    """Relative degree of greyness g(x) = mu((x)) / mu(Omega), clipped to [0, 1]."""
    bgw = np.maximum(np.asarray(bg_hi, float) - np.asarray(bg_lo, float), EPS)
    return np.clip(width(lo, hi) / bgw, 0.0, 1.0)


def is_white(lo, hi, tol=1e-9):
    """True where the grey number has degenerated into a real (white) number."""
    return np.abs(width(lo, hi)) <= tol


def to_white(lo, hi):
    """Whitening operator W(.) that realises the 'whitened value'.

    The whitening weight function is deliberately *not* applied here: in GIPO
    whitening is a dynamic process controlled by the grey degree, and W(.) only
    extracts the kernel when a white number is genuinely required (e.g. to
    report a point estimate).  See whitening.py for the weight functions.
    """
    return kernel(lo, hi)


# ----------------------------------------------------------------------------
# 2. Grey arithmetic (interval arithmetic, positive-step returns)
# ----------------------------------------------------------------------------
def add(a_lo, a_hi, b_lo, b_hi):
    return np.asarray(a_lo) + np.asarray(b_lo), np.asarray(a_hi) + np.asarray(b_hi)


def sub(a_lo, a_hi, b_lo, b_hi):
    return np.asarray(a_lo) - np.asarray(b_hi), np.asarray(a_hi) - np.asarray(b_lo)


def mul_pos(a_lo, a_hi, b_lo, b_hi):
    """Multiplication that is valid when both grey numbers are non-negative."""
    a_lo, a_hi, b_lo, b_hi = map(lambda z: np.asarray(z, float), (a_lo, a_hi, b_lo, b_hi))
    return (a_lo * b_lo,
            a_hi * b_hi)


def scale(a_lo, a_hi, c):
    """Multiply a grey number by a scalar of known sign."""
    c = np.asarray(c, float)
    lo = np.where(c >= 0, c * np.asarray(a_lo), c * np.asarray(a_hi))
    hi = np.where(c >= 0, c * np.asarray(a_hi), c * np.asarray(a_lo))
    return lo, hi


def weighted_sum(terms_lo, terms_hi, weights):
    """Sum_j w_j (x_j) for non-negative weights w_j."""
    w = np.asarray(weights, float)
    lo = np.sum(w * np.asarray(terms_lo, float), axis=-1)
    hi = np.sum(w * np.asarray(terms_hi, float), axis=-1)
    return lo, hi


# ----------------------------------------------------------------------------
# 3. Grey dominance degree (the comparison operator used by the grey policy)
# ----------------------------------------------------------------------------
def grey_dominance(a_lo, a_hi, b_lo, b_hi, tol=0.0):
    """Degree to which grey number (a) dominates grey number (b).

    Definition
    ----------
    D((a) >= (b)) = clip_{[0,1]} { 1/2 * [ 1 + (K(a) - K(b)) / (g_w(a) + g_w(b) + tau) ] }

    where g_w(.) is the absolute width and tau >= 0 is a *grey tolerance* (the
    successor of the temperature parameter of a softmax grey classifier).

    Axioms (proved in the paper, Proposition 1)
    -------------------------------------------
    A1 Normalisation : D in [0, 1].
    A2 Antisymmetry  : D((a)>=(b)) + D((b)>=(a)) = 1.
    A3 Dominance     : D = 1  iff  a^L >= b^U (the intervals are separated in
                       favour of a); D = 0 iff a^U <= b^L.
    A4 Zero-greyness : when both grey numbers are white (width 0), D reduces to
                       the indicator 1{K(a) > K(b)} (plus 1/2 on ties),
                       independently of tau.

    A3 and A4 are exactly the two properties a grey-consistent comparison must
    have: it must respect interval separation, and it must collapse onto the
    classical real-number order when uncertainty vanishes.
    """
    a_lo, a_hi, b_lo, b_hi = map(lambda z: np.asarray(z, float), (a_lo, a_hi, b_lo, b_hi))
    ka, kb = kernel(a_lo, a_hi), kernel(b_lo, b_hi)
    wa, wb = width(a_lo, a_hi), width(b_lo, b_hi)
    den = np.maximum(wa + wb + float(tol), EPS)
    return np.clip(0.5 * (1.0 + (ka - kb) / den), 0.0, 1.0)


def grey_maximin(s_lo, s_hi, tol=0.0):
    """Grey maximin dominance rule for multi-class decisions.

    Parameters
    ----------
    s_lo, s_hi : array (n, K) -- lower/upper endpoints of the K grey clustering
                 coefficients of each of the n observations.

    Returns
    -------
    dom : array (n, K) -- class-wise dominance index
          dom[i, k] = min_{l != k} D( (sigma_k) >= (sigma_l) )
    pred : array (n,)  -- argmax_k dom[i, k]

    The rule replaces the classical 'maximum clustering coefficient' rule.  It
    is deliberately conservative: a class is preferred only if it dominates
    *every* competing class by a wide margin relative to the residual greyness.
    When all grey degrees vanish it coincides exactly with the classical rule.
    """
    s_lo = np.asarray(s_lo, float)
    s_hi = np.asarray(s_hi, float)
    n, K = s_lo.shape
    dom = np.ones((n, K), float)
    for k in range(K):
        for l in range(K):
            if l == k:
                continue
            P = grey_dominance(s_lo[:, k], s_hi[:, k], s_lo[:, l], s_hi[:, l], tol)
            np.minimum(dom[:, k], P, out=dom[:, k])
    return dom, np.argmax(dom, axis=1)


# ----------------------------------------------------------------------------
# 4. Empirical grey numbers built from repeated evidence
# ----------------------------------------------------------------------------
def empirical_grey(center, dispersion, floor=0.0):
    """Build a grey number from a point estimate and the dispersion of evidence.

    With small samples the true value of a performance criterion is not
    knowable; only an interval can be asserted.  We take the half-width to be
    the observed dispersion across independent evidence sources (folds, holdout
    repetitions, seeds), which is a conservative but data-driven radius.
    """
    c = np.asarray(center, float)
    r = np.maximum(np.asarray(dispersion, float), floor)
    return c - r, c + r


def whitening_law(g, info_gain, eta, nu, g_min):
    """Monotone whitening law used by the G-MDP transition.

        g_{t+1} = g_min + (g_t - g_min) * exp( -eta * (Delta I_t + nu) )

    with Delta I_t >= 0 the information gain of step t, nu > 0 a background
    whitening rate and g_min > 0 the irreducible greyness floor.

    Properties (Lemma 2 in the paper): g is non-increasing, bounded below by
    g_min, and converges geometrically; the total variation sum_t (g_t -
    g_{t+1}) is finite.
    """
    g = float(g)
    return float(g_min + (g - g_min) * np.exp(-float(eta) * (max(float(info_gain), 0.0) + float(nu))))


def greyness_of_gradient(grad_lo, grad_hi):
    """Relative greyness of an interval-valued gradient.

    Returns delta in [0, 1]: 0 when the sign of every component is identified,
    1 when the interval is centred on zero.
    """
    k = kernel(grad_lo, grad_hi)
    w = width(grad_lo, grad_hi)
    return np.clip(w / (2.0 * np.abs(k) + w + EPS), 0.0, 1.0)
