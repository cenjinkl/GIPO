"""Asymmetric-uncertainty experiment.

The reading is biased downward by delta/2 (a sensor that can only under-report),
so the reported interval [x_obs - delta/2, x_obs + delta/2] contains the true
value at its upper endpoint while its centre is not the true value.  A method
that whitens to the centre is therefore biased; a method that propagates the
interval is not.
"""
import json
import os
import sys
import time

import numpy as np

from .data import prepare
from .experiments import RESULTS, run_method

DELTA = 0.05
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
        d = shift(prepare(key, seed), DELTA / 2.0)
        for m in METHODS:
            r = run_method(m, d, seed, delta=DELTA)
            r = {k: v for k, v in r.items() if k != "u"}
            rows.append(r)
            print(f"[asym] {key:9s} {m:6s} seed={seed} acc={r['acc']:.4f}", flush=True)
    path = os.path.join(RESULTS, f"asym_{key}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f)
    print("[asym] wrote", path, flush=True)
    return rows


if __name__ == "__main__":
    keys = sys.argv[1:] or ["iris", "wine", "banknote", "fault"]
    for k in keys:
        t0 = time.time()
        run_dataset(k)
        print(f"[asym] {k} done in {time.time()-t0:.0f}s", flush=True)
