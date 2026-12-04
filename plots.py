"""plots.py -- figures for the GIPO paper."""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIGDIR, exist_ok=True)

C = dict(ink="#1a1a1a", blue="#2f5d8a", red="#b03a2e", green="#2e6b45",
         orange="#c26a1b", grey="#8a8a8a", light="#eef2f6", pale="#f7f9fb",
         purple="#5b3f7d")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.edgecolor": C["ink"], "axes.linewidth": 0.7,
    "axes.labelcolor": C["ink"], "xtick.color": C["ink"], "ytick.color": C["ink"],
    "axes.grid": False, "savefig.dpi": 400, "figure.dpi": 120,
    "mathtext.fontset": "dejavusans",
})


def _box(ax, x, y, w, h, text, fc, ec, fs=8.0, tc=None, lw=0.8, style="round,pad=0.006"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc or C["ink"], linespacing=1.35)


def _arrow(ax, p0, p1, color=None, lw=0.9, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=9,
                                 color=color or C["ink"], lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2))


# ---------------------------------------------------------------------------
def fig_framework(path=None):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.15),
                             gridspec_kw=dict(width_ratios=[1.05, 1.22]))
    for ax in axes:
        ax.set_xlim(0, 1); ax.set_ylim(-0.02, 1); ax.axis("off")

    # --- panel (a): the four whitening leaks
    ax = axes[0]
    ax.text(0.02, 0.99, "(a) The four whitening leaks", fontsize=8.6,
            fontweight="bold", va="top")
    ax.text(0.02, 0.915, "grey object", fontsize=6.8, color=C["grey"], va="center")
    ax.text(0.625, 0.915, "substitution performed by the classical pipeline",
            fontsize=6.8, color=C["red"], va="center")

    rows = [
        ("grey observation $\\otimes x$",
         "$[x^L,x^U]$: resolution, rounding, calibration", "L1  collapsed to $K(\\otimes x)$"),
        ("grey coefficient $\\otimes\\sigma_k$",
         "interval membership of each class", "L2  midpoints compared"),
        ("grey reward $\\otimes R_t$",
         "dispersion across folds and holdout", "L3  point estimate used"),
        ("grey action $\\otimes a_t$",
         "radius inherited from $g_t$", "L4  fixed clip schedule"),
    ]
    ytop, h, gap = 0.70, 0.135, 0.055
    for i, (head, sub, leak) in enumerate(rows):
        y = ytop - i * (h + gap)
        ax.add_patch(FancyBboxPatch((0.02, y), 0.54, h, boxstyle="round,pad=0.004",
                                    fc=C["light"], ec=C["grey"], lw=0.7))
        ax.text(0.045, y + h * 0.66, head, fontsize=7.3, va="center")
        ax.text(0.045, y + h * 0.26, sub, fontsize=6.0, va="center", color=C["grey"])
        ax.text(0.585, y + h * 0.52, "→", fontsize=10, color=C["red"],
                va="center", ha="left")
        ax.text(0.625, y + h * 0.52, leak, fontsize=6.6, color=C["red"],
                va="center", ha="left")
        if i < len(rows) - 1:
            _arrow(ax, (0.29, y - 0.002), (0.29, y - gap + 0.006), lw=0.8)
    ax.text(0.02, 0.005, "GIPO removes all four substitutions; Proposition 5 shows that\n"
                         "the classical pipeline is exactly their degenerate case.",
            fontsize=6.6, color=C["ink"], style="italic", va="bottom", linespacing=1.4)

    # --- panel (b): the G-MDP loop
    ax = axes[1]
    ax.text(0.02, 0.985, "(b) The grey Markov decision process", fontsize=8.6,
            fontweight="bold", va="top")
    _box(ax, 0.075, 0.70, 0.40, 0.17,
         "grey state\n$(s_t,\\ g_t,\\ g^{\\sigma}_t)$", "#e6eef6", C["blue"], 8.0)
    _box(ax, 0.560, 0.70, 0.41, 0.17,
         "policy $\\pi_\\phi$\ndirection $a_t$", "#eaf1ea", C["green"], 8.0)
    _box(ax, 0.075, 0.40, 0.40, 0.17,
         "grey clustering model\n$f_{kj},\\ \\alpha_j,\\ b_k$", C["pale"], C["grey"], 7.4)
    _box(ax, 0.560, 0.40, 0.41, 0.17,
         "grey reward $[R^-_t,R^+_t]$\nradius $\\rho_t$", "#f6ece9", C["red"], 7.6)
    _box(ax, 0.075, 0.10, 0.40, 0.17,
         "whitening law\n$g_{t+1}\\!=\\!g_{\\min}\\!+\\!(g_t\\!-\\!g_{\\min})e^{-\\eta(\\Delta I_t+\\nu)}$",
         "#efeaf5", C["purple"], 5.9)
    _box(ax, 0.560, 0.10, 0.41, 0.17,
         "interval GAE + gate\n$\\breve A_t=0$ if $0\\in[A^-_t,A^+_t]$",
         "#efeaf5", C["purple"], 6.6)
    _arrow(ax, (0.475, 0.785), (0.560, 0.785))
    ax.text(0.517, 0.822, "$\\kappa g_t$", fontsize=7.2, ha="center", color=C["blue"])
    _arrow(ax, (0.765, 0.70), (0.765, 0.57))
    _arrow(ax, (0.560, 0.485), (0.475, 0.485))
    _arrow(ax, (0.275, 0.40), (0.275, 0.27))
    ax.text(0.295, 0.335, "$\\Delta I_t$", fontsize=7.0, color=C["purple"])
    _arrow(ax, (0.475, 0.185), (0.560, 0.185))
    _arrow(ax, (0.765, 0.27), (0.765, 0.40))
    ax.text(0.782, 0.335, "sign gate", fontsize=6.6, color=C["purple"])
    _arrow(ax, (0.060, 0.185), (0.030, 0.185), style="-|>", lw=0.8, rad=0.0)
    _arrow(ax, (0.030, 0.185), (0.030, 0.785), style="-", lw=0.8)
    _arrow(ax, (0.030, 0.785), (0.075, 0.785), style="-|>", lw=0.8)
    ax.text(0.014, 0.49, "next episode", fontsize=6.4, rotation=90,
            va="center", ha="center", color=C["grey"], clip_on=False)

    plt.tight_layout()
    out = path or os.path.join(FIGDIR, "fig1_framework.png")
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close()
    return out


# ---------------------------------------------------------------------------
def fig_whitening(path=None):
    recs = _load("main_iris_d000.json")
    if not recs:
        return None
    gipo = [r for r in recs if r["method"] == "GIPO" and r.get("g_trace")]
    rlg = [r for r in recs if r["method"] == "RL-G" and r.get("g_trace")]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    a = ax[0]
    for i, r in enumerate(gipo[:5]):
        g = np.array(r["g_trace"])
        a.plot(g, color=C["blue"], alpha=0.75, lw=1.0,
               label="GIPO" if i == 0 else None)
    a.axhline(0.05, color=C["red"], ls=":", lw=0.9, label="$g_{\\min}$")
    a.set_xlabel("iteration"); a.set_ylabel("identification greyness $g_t$")
    a.set_title("(a) Whitening of the identification greyness", loc="left",
                fontsize=8.4, fontweight="bold")
    a.legend(frameon=False, fontsize=7)
    b = ax[1]
    rl = np.array(rlg[0]["g_trace"]) if rlg else None
    b.plot(np.array(gipo[0]["identified_frac"]) if "identified_frac" in gipo[0] else [],)
    a2 = b
    if "identified_frac" in gipo[0]:
        idf = np.array(gipo[0]["identified_frac"])
        a2.plot(idf, color=C["green"], lw=1.1)
        a2.set_ylim(0, 1.02)
    a2.set_xlabel("iteration")
    a2.set_ylabel("identified fraction $\\hat f_t$")
    a2.set_title("(b) Fraction of advantages with identified sign", loc="left",
                 fontsize=8.4, fontweight="bold")
    plt.tight_layout()
    out = path or os.path.join(FIGDIR, "fig2_whitening.png")
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close()
    return out


def _load(name):
    p = os.path.join(RESULTS, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


METHODS = ["TG", "TG+", "PSO-G", "GWO-G", "DE-G", "DE-G+", "RL-G", "RL-G+DE", "GIPO"]
DS = ["iris", "wine", "banknote", "fault"]
DSL = {"iris": "Iris", "wine": "Wine", "banknote": "Banknote", "fault": "AI4I"}
MCOL = {"TG": "#9aa3a8", "TG+": "#7d878d", "PSO-G": "#c9a227", "GWO-G": "#d1893f",
        "DE-G": "#8a6f4e", "DE-G+": "#5f8d6b", "RL-G": "#3f6fa8", "RL-G+DE": "#2f5d8a",
        "GIPO": "#b03a2e"}


def _vals(recs, method, key="acc"):
    return np.array([r[key] for r in recs if r["method"] == method])


def fig_main(path=None):
    A = _load("main_iris_d000.json")
    if not A:
        return None
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.0),
                             gridspec_kw=dict(height_ratios=[1.0, 0.85]))
    for j, ds in enumerate(DS):
        ax = axes[0, j]
        recsA = _load(f"main_{ds}_d000.json")
        recsB = _load(f"main_{ds}_d005.json")
        xs = np.arange(len(METHODS))
        for i, m in enumerate(METHODS):
            vA = _vals(recsA, m)
            vB = _vals(recsB, m) if recsB else np.array([])
            if len(vA):
                ax.bar(i - 0.19, vA.mean(), 0.36, color=MCOL[m], alpha=0.95,
                       edgecolor="none")
                ax.errorbar(i - 0.19, vA.mean(), yerr=vA.std(ddof=1), fmt="none",
                            ecolor=C["ink"], elinewidth=0.6, capsize=1.5)
            if len(vB):
                ax.bar(i + 0.19, vB.mean(), 0.36, color=MCOL[m], alpha=0.45,
                       edgecolor="none", hatch="////")
                ax.errorbar(i + 0.19, vB.mean(), yerr=vB.std(ddof=1), fmt="none",
                            ecolor=C["ink"], elinewidth=0.6, capsize=1.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(["TG", "TG+", "PSO", "GWO", "DE", "DE+", "RL-G",
                            "RL+DE", "GIPO"], rotation=90, fontsize=6.0)
        ax.set_ylim(0.55, 1.02)
        ax.set_title(DSL[ds], fontsize=8.2, fontweight="bold")
        if j == 0:
            ax.set_ylabel("test accuracy")
        ax.tick_params(axis="y", labelsize=6.6)
        ax.spines[["top", "right"]].set_visible(False)
    # legend row
    axl = axes[1, 0]
    axl.axis("off")
    handles = [Rectangle((0, 0), 1, 1, fc=C["grey"], alpha=0.95),
               Rectangle((0, 0), 1, 1, fc=C["grey"], alpha=0.45, hatch="////")]
    axl.legend(handles, ["white observation ($\\delta=0$)",
                         "grey observation ($\\delta=0.05$)"],
               frameon=False, fontsize=6.6, loc="upper left")
    # critical difference panels
    for k, (tag, lab) in enumerate([("_d000", "white"), ("_d005", "grey")]):
        axc = axes[1, k + 1]
        scores = {m: [] for m in METHODS}
        ok = True
        for ds in DS:
            recs = _load(f"main_{ds}{tag}.json")
            if not recs:
                ok = False
                break
            for m in METHODS:
                scores[m].append(_vals(recs, m).mean())
        if not ok:
            axc.axis("off")
            continue
        cd_diagram(axc, scores, title=f"{lab} observation", fontsize=5.6)
    axes[1, 3].axis("off")
    plt.tight_layout()
    out = path or os.path.join(FIGDIR, "fig3_main.png")
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close()
    return out


def cd_diagram(ax, scores, title="", fontsize=6.0):
    """Nemenyi critical-difference diagram."""
    from scipy.stats import rankdata
    methods = list(scores)
    mat = np.array([scores[m] for m in methods])          # methods x datasets
    ranks = np.mean(rankdata(-mat, axis=1), axis=0)
    order = np.argsort(ranks)
    k = len(methods)
    n = mat.shape[1]
    q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
         9: 3.102, 10: 3.164}.get(k, 3.2)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
    lo, hi = 1, k
    ax.set_xlim(lo - 0.35, hi + 0.35)
    ax.set_ylim(-0.5, k * 0.62 + 1.2)
    ax.set_yticks([])
    ax.set_xticks(range(1, k + 1))
    ax.tick_params(axis="x", labelsize=fontsize + 0.4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title(title, fontsize=7.4, fontweight="bold", pad=2)
    ax.axhline(0.55, color=C["ink"], lw=0.8)
    for t in range(1, k + 1):
        ax.plot([t, t], [0.55, 0.72], color=C["ink"], lw=0.6)
        ax.text(t, 0.42, str(t), ha="center", va="top", fontsize=fontsize)
    # cliques of methods whose rank difference is below CD
    used = [False] * k
    level = 0.95
    for i in range(k):
        j = i
        while j + 1 < k and abs(ranks[order[j + 1]] - ranks[order[i]]) <= cd:
            j += 1
        grp = [order[t] for t in range(i, j + 1)]
        if len(grp) > 1:
            pos = [ranks[g] for g in grp]
            ax.plot([min(pos), max(pos)], [level, level], color=C["grey"], lw=2.4,
                    solid_capstyle="butt", alpha=0.85)
            level += 0.20
    for m in methods:
        i = methods.index(m)
        ax.plot([ranks[i], ranks[i]], [0.55, level + 0.05], color=MCOL.get(m, C["ink"]),
                lw=0.6, alpha=0.5, ls=":")
        ax.text(ranks[i], -0.28, f"{ranks[i]:.1f}", ha="center", va="top",
                fontsize=fontsize - 0.4, color=MCOL.get(m, C["ink"]))
    ax.text(hi + 0.2, level + 0.4, f"CD = {cd:.2f}", fontsize=fontsize,
            ha="right", color=C["red"])


def fig_greyness(path=None):
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.3), sharey=False)
    deltas = [0.0, 0.02, 0.05, 0.10, 0.15]
    show = ["TG", "DE-G", "RL-G", "GIPO"]
    for j, ds in enumerate(DS):
        recs = _load(f"noise_{ds}.json")
        ax = axes[j]
        if not recs:
            ax.axis("off")
            continue
        for m in show:
            rr = [r for r in recs if r["method"] == m]
            if not rr:
                continue
            ys = [np.mean([r[f"acc@{d}"] for r in rr]) for d in deltas]
            ax.plot(deltas, ys, marker="o", ms=2.6, lw=1.0, color=MCOL[m],
                    label=m if j == 0 else None)
        ax.set_title(DSL[ds], fontsize=7.8, fontweight="bold")
        ax.set_xlabel("measurement interval $\\delta$", fontsize=7)
        if j == 0:
            ax.set_ylabel("test accuracy")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=6.4)
    axes[0].legend(frameon=False, fontsize=6.2, loc="lower left")
    plt.tight_layout()
    out = path or os.path.join(FIGDIR, "fig5_greyness.png")
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close()
    return out


def fig_ablation(path=None):
    variants = ["GIPO (full)", "w/o grey reward", "w/o grey action",
                "w/o grey gate", "w/o grey decision", "vanilla PPO"]
    M = np.full((len(variants), len(DS)), np.nan)
    for j, ds in enumerate(DS):
        recs = _load(f"ablation_{ds}.json")
        if not recs:
            continue
        for i, v in enumerate(variants):
            a = np.array([r["acc"] for r in recs if r["variant"] == v])
            if len(a):
                M[i, j] = a.mean()
    if np.all(np.isnan(M)):
        return None
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    im = ax.imshow(M, cmap="RdYlBu_r", aspect="auto", vmin=np.nanmin(M) - 0.01,
                   vmax=np.nanmax(M))
    ax.set_xticks(range(len(DS)))
    ax.set_xticklabels([DSL[d] for d in DS], fontsize=7)
    ax.set_yticks(range(len(variants)))
    ax.set_yticklabels(variants, fontsize=7)
    for i in range(len(variants)):
        for j in range(len(DS)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6.8,
                        color="white" if M[i, j] < np.nanmean(M) else C["ink"])
    ax.set_title("Test accuracy by configuration", fontsize=8, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).ax.tick_params(labelsize=6)
    plt.tight_layout()
    out = path or os.path.join(FIGDIR, "fig4_ablation.png")
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close()
    return out


def fig_scaling(path=None):
    recs = _load("scaling_banknote.json")
    if not recs:
        return None
    sizes = sorted({r["n"] for r in recs})
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for m in ["TG", "DE-G", "RL-G", "GIPO"]:
        xs, ys, es = [], [], []
        for n in sizes:
            v = np.array([r["acc"] for r in recs if r["n"] == n and r["method"] == m])
            if len(v):
                xs.append(n); ys.append(v.mean()); es.append(v.std(ddof=1))
        ax.errorbar(xs, ys, yerr=es, marker="o", ms=3, lw=1.0, capsize=2,
                    color=MCOL[m], label=m)
    ax.set_xlabel("training-set size $n$")
    ax.set_ylabel("test accuracy")
    ax.set_xscale("log")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=6.2)
    plt.tight_layout()
    out = path or os.path.join(FIGDIR, "fig6_scaling.png")
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close()
    return out


def fig_wwf(path=None):
    """Learned whitening weight functions on Iris with class-conditional densities."""
    from .data import prepare, inner_split
    payload = _load("interpret_iris.json")
    if not payload:
        return None
    d = prepare("iris", payload["seed"])
    X, y = d["X_tr"], d["y_tr"]
    fn = payload["feature_names"]
    cn = payload["class_names"]
    wf = {int(k): v for k, v in payload["model"]["weight_functions"].items()}
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.05), sharey=True)
    cols = [C["blue"], C["green"], C["red"]]
    grid = np.linspace(0, 1, 300)
    for j, ax in enumerate(axes):
        for k in range(3):
            v = X[y == k, j]
            if len(v) > 2:
                kde = _gauss_kde(v, grid)
                ax.fill_between(grid, kde, color=cols[k], alpha=0.12, lw=0)
            mode = wf[k][j]["mode"]
            params = np.sort(wf[k][j]["params"])
            f = _whiten(grid, params, mode)
            ax.plot(grid, f, color=cols[k], lw=1.2, label=cn[k] if j == 0 else None)
        ax.set_title(fn[j], fontsize=7.4)
        ax.set_ylim(0, 1.35)
        ax.set_xlim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=6)
        ax.set_xlabel("scaled value", fontsize=6.6)
    axes[0].set_ylabel("membership $f_{kj}$", fontsize=7)
    axes[0].legend(frameon=False, fontsize=6.0, loc="upper right")
    plt.tight_layout()
    out = path or os.path.join(FIGDIR, "fig7_wwf.png")
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close()
    return out


def _gauss_kde(x, grid, bw=None):
    x = np.asarray(x, float)
    if bw is None:
        bw = 1.06 * np.std(x) * len(x) ** (-1 / 5) + 1e-6
    z = (grid[:, None] - x[None, :]) / bw
    dens = np.exp(-0.5 * z ** 2).sum(1) / (len(x) * bw * np.sqrt(2 * np.pi))
    return dens / max(dens.max(), 1e-9) * 0.55


def _whiten(x, params, mode):
    if mode == "typical":
        l1, l2, l3, l4 = params
        r = np.zeros_like(x)
        m = (x >= l1) & (x < l2)
        r[m] = (x[m] - l1) / max(l2 - l1, 1e-9)
        r[(x >= l2) & (x <= l3)] = 1
        m = (x > l3) & (x <= l4)
        r[m] = (l4 - x[m]) / max(l4 - l3, 1e-9)
        return r
    if mode == "lower_bound":
        l3, l4 = params
        r = np.zeros_like(x)
        r[x <= l3] = 1
        m = (x > l3) & (x <= l4)
        r[m] = (l4 - x[m]) / max(l4 - l3, 1e-9)
        return r
    l1, l2 = params
    r = np.zeros_like(x)
    m = (x >= l1) & (x < l2)
    r[m] = (x[m] - l1) / max(l2 - l1, 1e-9)
    r[x >= l2] = 1
    return r


def make_all():
    outs = []
    for f in (fig_framework, fig_whitening, fig_main, fig_greyness, fig_ablation,
              fig_scaling, fig_wwf):
        try:
            o = f()
            if o:
                outs.append(o)
                print("wrote", o)
        except Exception as e:      # noqa: BLE001
            print("failed", f.__name__, e)
    return outs


if __name__ == "__main__":
    make_all()

