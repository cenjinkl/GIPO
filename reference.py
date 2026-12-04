"""Reference classifiers on the same splits and seeds as the grey models (M2)."""
import json
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

from .data import prepare

RESULTS = os.path.dirname(os.path.abspath(__file__)) + os.sep + "results"
KEYS = ["iris", "wine", "banknote", "fault"]
SEEDS = range(42, 52)


def run(key):
    rows = []
    for seed in SEEDS:
        d = prepare(key, seed)
        Xtr, ytr, Xte, yte = d["X_tr"], d["y_tr"], d["X_te"], d["y_te"]

        rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1)
        rf.fit(Xtr, ytr)
        acc_rf = float(np.mean(rf.predict(Xte) == yte))

        gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                            max_depth=3, random_state=seed)
        gb.fit(Xtr, ytr)
        acc_gb = float(np.mean(gb.predict(Xte) == yte))

        grid = GridSearchCV(SVC(), {"C": [1, 10, 100], "gamma": ["scale", 0.1]},
                            cv=5, n_jobs=1)
        grid.fit(Xtr, ytr)
        acc_svm = float(np.mean(grid.predict(Xte) == yte))

        rows.append(dict(seed=seed, RF=acc_rf, GB=acc_gb, SVM=acc_svm))
        print(f"[ref] {key:9s} seed={seed} RF={acc_rf:.4f} GB={acc_gb:.4f} "
              f"SVM={acc_svm:.4f} (C={grid.best_params_['C']}, "
              f"gamma={grid.best_params_['gamma']})", flush=True)

    with open(os.path.join(RESULTS, f"ref_{key}.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f)
    for m in ("RF", "GB", "SVM"):
        v = [r[m] for r in rows]
        print(f"[ref] {key:9s} {m} mean={np.mean(v):.4f} sd={np.std(v, ddof=1):.4f}", flush=True)


if __name__ == "__main__":
    for k in KEYS:
        run(k)
