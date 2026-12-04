"""
whitening.py -- Whitening weight functions evaluated on white *and* grey inputs.

Classical grey clustering evaluation defines three whitenisation weight
functions on a real-valued observation x (Liu et al., 2015):

    typical (trapezoidal)   f(x) = (x-l1)/(l2-l1)   l1 <= x <  l2
                                  1                 l2 <= x <= l3
                                  (l4-x)/(l4-l3)    l3 <  x <= l4
    lower bound             f(x) = 1                 x <= l3
                                  (l4-x)/(l4-l3)    l3 <  x <= l4
    upper bound             f(x) = (x-l1)/(l2-l1)   l1 <= x <  l2
                                  1                 x >= l2

The classical model assumes that x is a white number.  In the small-sample,
low-information regimes that grey theory was designed for, x is itself a grey
number: sensors have finite resolution, measurements are quantised, and the
class-conditional position of an observation is only known within an interval.
GIPO therefore evaluates the weight functions on the *grey* input

        f((x)) = [ min_{x in (x)} f(x) ,  max_{x in (x)} f(x) ]

which yields an interval grey number in [0, 1] -- the grey whitening value.

Because all three weight functions are piecewise linear and unimodal, the
minimum over an interval is always attained at an endpoint, and the maximum at
an endpoint or on the plateau.  The interval evaluation below is therefore
exact, not an approximation, and costs O(1) per observation.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12

MODES = ("typical", "lower_bound", "upper_bound")


def n_params(mode):
    return 4 if mode == "typical" else 2


def default_params(mode):
    if mode == "typical":
        return np.array([0.20, 0.40, 0.60, 0.80], float)
    if mode == "lower_bound":
        return np.array([0.30, 0.70], float)
    return np.array([0.30, 0.70], float)


def whiten_point(x, params, mode):
    """White-input whitening weight function."""
    x = np.asarray(x, float)
    if mode == "typical":
        l1, l2, l3, l4 = np.sort(np.asarray(params, float))
        r = np.zeros_like(x)
        m = (x >= l1) & (x < l2)
        r[m] = (x[m] - l1) / max(l2 - l1, EPS)
        r[(x >= l2) & (x <= l3)] = 1.0
        m = (x > l3) & (x <= l4)
        r[m] = (l4 - x[m]) / max(l4 - l3, EPS)
        return np.clip(r, 0.0, 1.0)
    if mode == "lower_bound":
        l3, l4 = np.sort(np.asarray(params, float))
        r = np.zeros_like(x)
        r[x <= l3] = 1.0
        m = (x > l3) & (x <= l4)
        r[m] = (l4 - x[m]) / max(l4 - l3, EPS)
        return np.clip(r, 0.0, 1.0)
    l1, l2 = np.sort(np.asarray(params, float))
    r = np.zeros_like(x)
    m = (x >= l1) & (x < l2)
    r[m] = (x[m] - l1) / max(l2 - l1, EPS)
    r[x >= l2] = 1.0
    return np.clip(r, 0.0, 1.0)


def whiten_interval(x_lo, x_hi, params, mode):
    """Exact interval extension of the whitening weight function.

    Returns (f_lo, f_hi), the lower and upper endpoints of f((x)).
    """
    x_lo = np.asarray(x_lo, float)
    x_hi = np.asarray(x_hi, float)
    f_a = whiten_point(x_lo, params, mode)
    f_b = whiten_point(x_hi, params, mode)
    f_lo = np.minimum(f_a, f_b)

    if mode == "typical":
        l1, l2, l3, l4 = np.sort(np.asarray(params, float))
        hits_plateau = (x_hi >= l2) & (x_lo <= l3)
    elif mode == "lower_bound":
        l3, _ = np.sort(np.asarray(params, float))
        hits_plateau = x_lo <= l3
    else:
        _, l2 = np.sort(np.asarray(params, float))
        hits_plateau = x_hi >= l2

    f_hi = np.where(hits_plateau, 1.0, np.maximum(f_a, f_b))
    return f_lo, f_hi


def smoothness_penalty(param_arrays, modes, widths):
    """Geometric admissibility penalty for a whitening-function configuration.

    Discourages degenerate (near step) functions that destroy the
    interpretability of the grey clustering model: adjacent breakpoints must be
    separated by at least 8% (typical) / 12% (two-parameter) of the feature
    background, and a typical function must span at least 20%.
    """
    pen = 0.0
    for params, mode, w in zip(param_arrays, modes, widths):
        w = max(float(w), EPS)
        if mode == "typical":
            sp = np.sort(np.asarray(params, float))
            for i in range(3):
                gap = sp[i + 1] - sp[i]
                thr = 0.08 * w
                if gap < thr:
                    pen += ((thr - gap) / w) ** 2
            span = sp[3] - sp[0]
            if span < 0.20 * w:
                pen += ((0.20 * w - span) / w) ** 2
        else:
            a, b = np.sort(np.asarray(params, float))
            gap = b - a
            thr = 0.12 * w
            if gap < thr:
                pen += ((thr - gap) / w) ** 2
    return float(pen)
