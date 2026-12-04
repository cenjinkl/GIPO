"""Intermediate asymmetry: the true value sits at three quarters of the interval.

The reported interval is [x_s - d/2, x_s + d/2] with the reading shifted down by
s = d/4, so the truth lies at 75% of the interval rather than at its centre
(s = 0, symmetric condition) or at its upper endpoint (s = d/2, one-sided).
"""
import json
import os
import sys
import time

import numpy as np

from .data import prepare
from .experiments import RESULTS, run_method

DELTA = 0.05
SHIFT = DELTA * 0.25
METHODS = ["TG", "TG+", "DE-G", "DE-G+", "GIPO"]
SEEDS = range(42, 52)


def shift(d, amount):
    out = dict(d)
    out["X_tr"] = np.clip(d["X_tr"] - amount, 0.0, 1.0)
    out["X_te"] = np.clip(d["X_te"] - amount, 0.0, 1.0)
    return out


def run_dataset(key):
    rows = []
    for seed in SEEDS:
        d = shift(prepare(key, seed), SHIFT)
        for m in METHODS:
            r = run_method(m, d, seed, delta=DELTA)
            r = {k: v for k, v in r.items() if k != "u"}
            rows.append(r)
            print(f"[q] {key:9s} {m:6s} seed={seed} acc={r['acc']:.4f}", flush=True)
    path = os.path.join(RESULTS, f"asymq_{key}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f)
    print("[q] wrote", path, flush=True)


if __name__ == "__main__":
    keys = sys.argv[1:] or ["iris", "wine", "banknote", "fault"]
    for k in keys:
        t0 = time.time()
        run_dataset(k)
        print(f"[q] {k} done in {time.time()-t0:.0f}s", flush=True)
