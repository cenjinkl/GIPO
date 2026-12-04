"""analysis.py -- aggregate experiment results, build tables and figures."""

from __future__ import annotations

import json
import os
import sys

import numpy as np

from . import stats as st

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
DATASETS = ["iris", "wine", "banknote", "fault"]
DS_LABEL = {"iris": "Iris", "wine": "Wine", "banknote": "Banknote", "fault": "AI4I"}
METHODS = ["TG", "TG+", "PSO-G", "GWO-G", "DE-G", "DE-G+", "RL-G", "RL-G+DE", "GIPO"]
SHORT = {"TG": "TG", "TG+": "TG$^{+}$", "PSO-G": "PSO-G", "GWO-G": "GWO-G",
         "DE-G": "DE-G", "DE-G+": "DE-G$^{+}$", "RL-G": "RL-G",
         "RL-G+DE": "RL-G+DE", "GIPO": "GIPO"}



def load(name):
    p = os.path.join(RESULTS, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main_data(tag):
    out = {}
    for ds in DATASETS:
        d = load(f"main_{ds}{tag}.json")
        if d is None:
            print(f"  missing main_{ds}{tag}.json", file=sys.stderr)
            continue
        out[ds] = d
    return out


def per_method(recs, key="acc"):
    """dict method -> list of values ordered by seed."""
    out = {}
    for r in recs:
        out.setdefault(r["method"], {})[r["seed"]] = r[key]
    return {m: [v[s] for s in sorted(v)] for m, v in out.items()}


def summary_table(data, key="acc", digits=4):
    """Mean +- sd per method per dataset plus average rank."""
    ds_list = [d for d in DATASETS if d in data]
    scores = {}
    for m in METHODS:
        row = []
        for ds in ds_list:
            vals = per_method(data[ds], key).get(m)
            if not vals:
                row.append(np.nan)
            else:
                row.append(float(np.mean(vals)))
        scores[m] = row
    mat = np.array([scores[m] for m in METHODS])
    ok = ~np.isnan(mat)
    ranks = np.full(mat.shape, np.nan)
    for j in range(mat.shape[1]):
        idx = np.where(ok[:, j])[0]
        if len(idx) > 1:
            ranks[idx, j] = st.stats.rankdata(-mat[idx, j])
    avg_rank = np.nanmean(ranks, axis=1)

    lines = ["| Method | " + " | ".join(DS_LABEL[d] for d in ds_list) + " | Avg. rank |",
             "|---|---|---|---|---|---|"]
    for i, m in enumerate(METHODS):
        cells = []
        for j, ds in enumerate(ds_list):
            vals = per_method(data[ds], key).get(m)
            if not vals:
                cells.append("--")
            else:
                v = np.array(vals)
                cells.append(f"{v.mean():.4f} ± {v.std(ddof=1):.4f}")
        lines.append(f"| {SHORT[m]} | " + " | ".join(cells) + f" | {avg_rank[i]:.2f} |")
    return "\n".join(lines), mat, avg_rank


def gap_table(data):
    """Generalisation gap and seed dispersion."""
    ds_list = [d for d in DATASETS if d in data]
    lines = ["| Method | " + " | ".join(f"{DS_LABEL[d]} gap / sd" for d in ds_list) + " |",
             "|---|---|---|---|---|"]
    for m in METHODS:
        cells = []
        for ds in ds_list:
            recs = [r for r in data[ds] if r["method"] == m]
            if not recs:
                cells.append("--")
                continue
            gap = np.mean([abs(r["cv_acc"] - r["acc"]) for r in recs])
            sd = np.std([r["acc"] for r in recs], ddof=1)
            cells.append(f"{gap:.3f} / {sd:.3f}")
        lines.append(f"| {SHORT[m]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def wilcoxon_table(data, key="acc", ref="GIPO"):
    ds_list = [d for d in DATASETS if d in data]
    lines = ["| Comparison | " + " | ".join(DS_LABEL[d] for d in ds_list) + " |",
             "|---|---|---|---|"]
    for m in METHODS:
        if m == ref:
            continue
        cells = []
        for ds in ds_list:
            a = np.array(per_method(data[ds], key)[ref])
            b = np.array(per_method(data[ds], key)[m])
            if len(a) != len(b):
                cells.append("--")
                continue
            p, eff = st.wilcoxon_pair(a, b)
            cells.append(f"{p:.3f} ({eff:+.2f})")
        lines.append(f"| {SHORT[ref]} vs {SHORT[m]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def friedman_summary(data, key="acc"):
    ds_list = [d for d in DATASETS if d in data]
    scores = {}
    for m in METHODS:
        row = []
        for ds in ds_list:
            vals = per_method(data[ds], key).get(m)
            row.append(np.mean(vals) if vals else np.nan)
        scores[m] = row
    mat = np.array([scores[m] for m in METHODS]).T  # datasets x methods
    stat, p = st.friedman(mat)
    ranks = st.average_ranks(mat)
    cd = st.nemenyi_cd(len(METHODS), mat.shape[0])
    return dict(friedman_stat=stat, p=p, cd=cd,
                ranks={m: float(ranks[i]) for i, m in enumerate(METHODS)})


def ablation_table():
    """Single merged ablation table: variant x dataset."""
    variants, per = [], {}
    for ds in DATASETS:
        recs = load(f"ablation_{ds}.json")
        if not recs:
            continue
        for r in recs:
            if r["variant"] not in variants:
                variants.append(r["variant"])
        per[ds] = recs
    if not per:
        return ""
    ds_list = [d for d in DATASETS if d in per]
    head = "| Variant | " + " | ".join(f"{DS_LABEL[d]} Acc. | {DS_LABEL[d]} F1"
                                       for d in ds_list) + " |"
    sep = "|---|" + "---|" * (2 * len(ds_list))
    lines = [head, sep]
    for v in variants:
        cells = []
        for ds in ds_list:
            rr = [r for r in per[ds] if r["variant"] == v]
            if not rr:
                cells += ["--", "--"]
                continue
            a = np.array([r["acc"] for r in rr])
            f = np.array([r["f1"] for r in rr])
            cells += [f"{a.mean():.4f} ± {a.std(ddof=1):.4f}", f"{f.mean():.4f}"]
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def noise_table():
    """Single merged greyness-sweep table: dataset x method x interval width."""
    deltas = [0.0, 0.02, 0.05, 0.10, 0.15]
    methods = ["TG", "DE-G", "RL-G", "GIPO"]
    rows, any_data = [], False
    for ds in DATASETS:
        recs = load(f"noise_{ds}.json")
        if not recs:
            continue
        any_data = True
        for m in methods:
            rr = [r for r in recs if r["method"] == m]
            if not rr:
                continue
            cells = [f"{np.mean([r[f'acc@{d}'] for r in rr]):.4f}" for d in deltas]
            rows.append(f"| {DS_LABEL[ds]} | {SHORT[m]} | " + " | ".join(cells) + " |")
    if not any_data:
        return ""
    head = ("| Dataset | Method | " + " | ".join(f"δ = {d:.2f}" for d in deltas) + " |")
    sep = "|---|---|" + "---|" * len(deltas)
    return "\n".join([head, sep] + rows)


def scaling_table():
    recs = load("scaling_banknote.json")
    if not recs:
        return ""
    sizes = sorted({r["n"] for r in recs})
    methods = ["TG", "DE-G", "RL-G", "GIPO"]
    lines = ["| n | " + " | ".join(SHORT[m] for m in methods) + " |",
             "|---|---|---|---|---|"]
    for n in sizes:
        cells = []
        for m in methods:
            rr = [r["acc"] for r in recs if r["n"] == n and r["method"] == m]
            cells.append(f"{np.mean(rr):.4f} ± {np.std(rr, ddof=1):.3f}" if rr else "--")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def win_counts(data, ref="GIPO", key="acc"):
    """Number of paired (dataset, seed) comparisons won by ref against each method."""
    out = {}
    for m in METHODS:
        if m == ref:
            continue
        w = t = l = 0
        for ds in data:
            a = per_method(data[ds], key).get(ref, [])
            b = per_method(data[ds], key).get(m, [])
            for x, y in zip(a, b):
                if x > y + 1e-12:
                    w += 1
                elif x < y - 1e-12:
                    l += 1
                else:
                    t += 1
        out[m] = (w, t, l)
    return out


def inc_dir():
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                     "_work", "ms", "inc")
    os.makedirs(d, exist_ok=True)
    return os.path.abspath(d)


def write_inc(name, text):
    p = os.path.join(inc_dir(), name)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text.strip() + "\n")
    return p


def selective_table(covs=(1.0, 0.9, 0.8, 0.7), methods=("TG", "DE-G", "RL-G", "GIPO")):
    """Single merged selective-prediction table: dataset x method."""
    rows, any_data = [], False
    for ds in DATASETS:
        recs = load(f"selective_{ds}.json")
        if not recs:
            continue
        any_data = True
        for m in methods:
            rr = [r for r in recs if r["method"] == m]
            if not rr:
                continue
            cells = []
            for c in covs:
                accs = []
                for r in rr:
                    conf = np.array(r["conf"]); cor = np.array(r["correct"])
                    k = max(1, int(round(c * len(conf))))
                    idx = np.argsort(-conf)[:k]
                    accs.append(cor[idx].mean())
                cells.append(f"{np.mean(accs):.4f}")
            aucs = []
            for r in rr:
                conf = np.array(r["conf"]); cor = np.array(r["correct"])
                idx = np.argsort(-conf)
                curve = np.cumsum(cor[idx]) / np.arange(1, len(cor) + 1)
                aucs.append(float(np.mean(curve)))
            rows.append(f"| {DS_LABEL[ds]} | {SHORT[m]} | " + " | ".join(cells)
                        + f" | {np.mean(aucs):.4f} |")
    if not any_data:
        return ""
    head = ("| Dataset | Method | " + " | ".join(f"Coverage {int(c * 100)}%"
                                                 for c in covs) + " | RC-AUC |")
    sep = "|---|---|" + "---|" * (len(covs) + 1)
    return "\n".join([head, sep] + rows)


def main():
    out = {}
    for tag, name in [("_d000", "white"), ("_d005", "grey")]:
        data = main_data(tag)
        if not data:
            continue
        print(f"\n===== condition: {name} (delta {tag}) =====")
        tab, mat, rank = summary_table(data, "acc")
        print(tab)
        print("\n-- generalisation gap / seed s.d. --")
        print(gap_table(data))
        print("\n-- Wilcoxon vs GIPO --")
        print(wilcoxon_table(data, "acc"))
        wc = win_counts(data)
        print(wc)
        fr = friedman_summary(data, "acc")
        print("\nFriedman:", fr)
        out[name] = dict(table=tab, gap=gap_table(data),
                         wilcoxon=wilcoxon_table(data, "acc"),
                         win_counts=wc, friedman=fr,
                         mat=mat.tolist(), avg_rank=rank.tolist())
        if name == "white":
            write_inc("tab_main_white.md",
                      "Table: Table 5. Mean test accuracy ($\\pm$ one standard "
                      "deviation over ten seeds) under the white observation condition "
                      "(δ = 0).\n\n" + tab)
            write_inc("tab_gap_white.md",
                      "Table: Table 9. Generalisation gap |CV − test| and seed dispersion "
                      "of the test accuracy.\n\n" + gap_table(data))
            write_inc("tab_wilcox_white.md",
                      "Table: Table 12. Wilcoxon signed-rank comparison against GIPO over "
                      "ten paired seeds ($p$ value and matched-pairs rank-biserial "
                      "correlation).\n\n" + wilcoxon_table(data, "acc"))
        else:
            write_inc("tab_main_grey.md",
                      "Table: Table 6. Mean test accuracy under the grey observation "
                      "condition (δ = 0.05).\n\n" + tab)

    lat = main_data("_d005_n005")
    if lat:
        print("\n===== condition: latent noise =====")
        tab, mat, rank = summary_table(lat, "acc")
        print(tab)
        wc = win_counts(lat)
        print("win/tie/loss:", wc)
        write_inc("tab_main_latent.md",
                  "Table: Table 13. Mean test accuracy under the latent-noise design "
                  "(observation noise 5%, interval width 5%).\n\n" + tab)
        write_inc("tab_wilcox_latent.md",
                  "Table: Table 14. Wilcoxon signed-rank comparison against GIPO over ten "
                  "paired seeds under the latent-noise design.\n\n"
                  + wilcoxon_table(lat, "acc"))
        out["latent"] = dict(table=tab, win_counts=wc,
                             wilcoxon=wilcoxon_table(lat, "acc"),
                             mat=mat.tolist(), avg_rank=rank.tolist())

    abl = ablation_table()
    print("\n===== ablation =====")
    print(abl)
    if abl:
        write_inc("tab_ablation.md",
                  "Table: Table 8. Component ablation of GIPO at δ = 0.05; each row "
                  "removes one grey mechanism in turn.\n\n" + abl)
    nz = noise_table()
    print("\n===== greyness sweep =====")
    print(nz)
    if nz:
        write_inc("tab_noise.md",
                  "Table: Table 10. Test accuracy as the measurement interval widens "
                  "(δ = 0 to 0.15 of the feature range).\n\n" + nz)
    sc = scaling_table()
    print("\n===== scaling =====")
    print(sc)
    sel = selective_table()
    print("\n===== selective prediction =====")
    print(sel)
    if sel:
        write_inc("tab_selective.md",
                  "Table: Table 11. Selective prediction: test accuracy retained as the "
                  "coverage of the most confident observations falls, using each method's "
                  "own confidence.\n\n" + sel)
    with open(os.path.join(RESULTS, "analysis_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
