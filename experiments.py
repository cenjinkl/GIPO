"""
experiments.py -- experiment drivers for the GIPO paper.

Run one dataset per process, e.g.

    python -m greymdp.experiments main --dataset iris --seeds 42-51
    python -m greymdp.experiments ablation --dataset wine --seeds 42-46
    python -m greymdp.experiments noise --dataset banknote
    python -m greymdp.experiments scaling --dataset banknote
    python -m greymdp.experiments interpret --dataset iris
    python -m greymdp.experiments reduction
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from . import grey_numbers as gn
from . import stats as st
from .baselines import GWO, PSO, DifferentialEvolution, traditional_white_u
from .classifier import GreyClusteringClassifier, infer_modes
from .data import prepare, inner_split
from .env import GreyConfig, GreyMDP, class_recalls, macro_f1
from .policy import GreyPPO

torch.set_num_threads(1)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)

CRISP = dict(grey_reward=False, grey_action=False, grey_decision=False, grey_gate=False)

DEFAULT_LAM = 0.20          # pessimism coefficient used by all main experiments
OBS_NOISE = 0.0             # latent observation noise (errors-in-variables design)


def P(dataset, seed, **kw):
    """prepare() with the module-level latent-noise level."""
    return prepare(dataset, seed, obs_noise=OBS_NOISE, **kw)
DEFAULT_ETA = 1.20


def grey_cfg(**over):
    c = GreyConfig(lam_pess=DEFAULT_LAM, eta_whiten=DEFAULT_ETA)
    for k, v in over.items():
        setattr(c, k, v)
    return c


PPO_ITERS = 120
META_POP = 30
META_ITER = 80


# ---------------------------------------------------------------------------
def auc_score(y, s):
    from scipy.stats import rankdata
    y = np.asarray(y)
    s = np.asarray(s, float)
    if len(np.unique(y)) < 2:
        return float("nan")
    r = rankdata(s)
    n1 = int(np.sum(y == y.max()))
    n0 = len(y) - n1
    hi = np.sum(r[y == y.max()])
    return float((hi - n1 * (n1 + 1) / 2) / (n1 * n0))


def evaluate(env, u, d, deltas=(0.0, 0.02, 0.05, 0.10, 0.15)):
    env.clf.decode(np.clip(np.asarray(u, float), 0.01, 0.99))
    pred = env.test_predict(d["X_te"], u=u)          # condition delta of the env
    out = {"acc": float(np.mean(pred == d["y_te"])),
           "f1": macro_f1(d["y_te"], pred, d["n_classes"]),
           "recalls": class_recalls(d["y_te"], pred, d["n_classes"]).tolist()}
    if d["n_classes"] == 2:
        s = env.test_scores(d["X_te"], u=u)[:, 1]
        out["auc"] = auc_score(d["y_te"], s)
    else:
        out["auc"] = float("nan")
    for dl in deltas:
        p = env.test_predict(d["X_te"], measurement_greyness=dl, u=u)
        out[f"acc@{dl}"] = float(np.mean(p == d["y_te"]))
    out["u"] = list(map(float, np.asarray(u, float)))
    return out


def _env_for(d, seed, cfg):
    Xi, yi, Xh, yh = inner_split(d, seed)
    return GreyMDP(Xi, yi, Xh, yh, cfg, seed)


def run_ppo(d, seed, grey=True, delta=0.0, n_restarts=2, **over):
    cfg = grey_cfg(**over) if grey else grey_cfg(**CRISP)
    cfg.measurement_greyness = float(delta)
    env = _env_for(d, seed, cfg)
    best = None
    for k in range(n_restarts):
        agent = GreyPPO(env, cfg, seed=seed + 137 * k,
                        n_iterations=PPO_ITERS, n_trajectories=2)
        h = agent.train()
        if best is None or env.gbest_pess > best["pess"]:
            best = dict(pess=env.gbest_pess, u=None if env.gbest_u is None
                        else env.gbest_u.copy(), info=dict(env.gbest_info), h=h)
    u = best["u"] if best["u"] is not None else env.u
    res = evaluate(env, u, d)
    res.update(dict(grey=bool(grey), best_pess=float(best["pess"]),
                    cv_acc=float(best["info"].get("cv_acc", np.nan)),
                    gen_gap=float(best["info"].get("gen_gap", np.nan)),
                    g_final=float(env.g), g_trace=[float(x) for x in best["h"]["g"]],
                    rho_final=float(best["info"].get("rho", np.nan)),
                    identified_frac=float(np.mean(best["h"]["identified_frac"])),
                    n_restarts=int(n_restarts)))
    return res


def run_ppo_de(d, seed, delta=0.0, n_restarts=2):
    """The submitted two-stage pipeline: crisp PPO followed by DE refinement."""
    cfg = grey_cfg(**CRISP)
    cfg.measurement_greyness = float(delta)
    env = _env_for(d, seed, cfg)
    best_p, best_u = -1e9, None
    for k in range(n_restarts):
        agent = GreyPPO(env, cfg, seed=seed + 137 * k,
                        n_iterations=PPO_ITERS, n_trajectories=2)
        agent.train()
        if env.gbest_pess > best_p:
            best_p, best_u = env.gbest_pess, env.gbest_u.copy()
    u0 = best_u if best_u is not None else env.u
    env.set_params(u0)
    de = DifferentialEvolution(env.action_dim, META_POP, 40, seed + 7)
    best, f = de.optimize(lambda u: env.set_params(u)["R"], x0=u0)
    res = evaluate(env, best, d)
    info = env.set_params(best)
    res.update(dict(cv_acc=info["cv_acc"], best_pess=float(f), g_final=float(env.g),
                    rho_final=0.0, gen_gap=info["gen_gap"], grey=False,
                    n_restarts=int(n_restarts)))
    return res


def run_meta(d, seed, kind="de", grey_decision=False, delta=0.0):
    over = {} if grey_decision else dict(CRISP)
    cfg = grey_cfg(**over)
    cfg.measurement_greyness = float(delta)
    env = _env_for(d, seed, cfg)
    env.reset()
    obj = lambda u: env.set_params(u)["R"]          # noqa: E731
    if kind == "de":
        opt = DifferentialEvolution(env.action_dim, META_POP, META_ITER, seed)
    elif kind == "pso":
        opt = PSO(env.action_dim, META_POP, META_ITER, seed)
    else:
        opt = GWO(env.action_dim, META_POP, META_ITER, seed)
    t0 = time.time()
    best, f = opt.optimize(obj)
    res = evaluate(env, best, d)
    info = env.set_params(best)
    res.update(dict(cv_acc=info["cv_acc"], best_pess=float(f), g_final=0.0,
                    rho_final=0.0, gen_gap=info["gen_gap"], grey=bool(grey_decision),
                    time=float(time.time() - t0)))
    return res


def run_traditional(d, seed, grey_decision=False, delta=0.0):
    over = {} if grey_decision else dict(CRISP)
    cfg = grey_cfg(**over)
    cfg.measurement_greyness = float(delta)
    env = _env_for(d, seed, cfg)
    env.reset()
    u = traditional_white_u(env.clf, env.X_inner, env.y_inner)
    res = evaluate(env, u, d)
    info = env.set_params(u)
    res.update(dict(cv_acc=info["cv_acc"], best_pess=float(info["R_lo"]),
                    g_final=float(cfg.g0), rho_final=float(info["rho"]),
                    gen_gap=info["gen_gap"], grey=bool(grey_decision)))
    return res


METHODS = ["TG", "TG+", "PSO-G", "GWO-G", "DE-G", "DE-G+", "RL-G", "RL-G+DE", "GIPO"]


def run_method(name, d, seed, delta=0.0):
    t0 = time.time()
    if name == "TG":
        r = run_traditional(d, seed, grey_decision=False, delta=delta)
    elif name == "TG+":
        r = run_traditional(d, seed, grey_decision=True, delta=delta)
    elif name in ("PSO-G", "GWO-G", "DE-G"):
        r = run_meta(d, seed, kind=name.split("-")[0].lower(),
                     grey_decision=False, delta=delta)
    elif name == "DE-G+":
        r = run_meta(d, seed, kind="de", grey_decision=True, delta=delta)
    elif name == "RL-G":
        r = run_ppo(d, seed, grey=False, delta=delta)
    elif name == "RL-G+DE":
        r = run_ppo_de(d, seed, delta=delta)
    elif name == "GIPO":
        r = run_ppo(d, seed, grey=True, delta=delta)
    else:
        raise ValueError(name)
    r["method"] = name
    r["seed"] = int(seed)
    r["time"] = float(time.time() - t0)
    return r


# ---------------------------------------------------------------------------
def exp_main(dataset, seeds, delta=0.0):
    recs = []
    for seed in seeds:
        d = P(dataset, seed)
        for m in METHODS:
            r = run_method(m, d, seed, delta=delta)
            recs.append(r)
            print(f"[main d={delta}] {dataset} seed={seed} {m:7s} acc={r['acc']:.4f} "
                  f"f1={r['f1']:.4f} t={r['time']:.1f}s", flush=True)
    tag = f"_d{delta:.2f}".replace(".", "")
    if OBS_NOISE > 0:
        tag += f"_n{OBS_NOISE:.2f}".replace(".", "")
    _save(f"main_{dataset}{tag}.json", recs)
    return recs


ABLATIONS = [
    ("GIPO (full)", {}),
    ("w/o grey reward", dict(grey_reward=False)),
    ("w/o grey action", dict(grey_action=False)),
    ("w/o grey gate", dict(grey_gate=False)),
    ("w/o grey decision", dict(grey_decision=False)),
    ("vanilla PPO", dict(CRISP)),
]


def exp_ablation(dataset, seeds, delta=0.05):
    recs = []
    for seed in seeds:
        d = P(dataset, seed)
        for label, over in ABLATIONS:
            cfg = grey_cfg(**over)
            cfg.measurement_greyness = float(delta)
            env = _env_for(d, seed, cfg)
            agent = GreyPPO(env, cfg, seed=seed, n_iterations=PPO_ITERS, n_trajectories=2)
            agent.train()
            u = agent.best_u if agent.best_u is not None else env.u
            r = evaluate(env, u, d)
            r.update(dict(variant=label, seed=int(seed),
                          cv_acc=float(env.gbest_info.get("cv_acc", np.nan)),
                          best_pess=float(env.gbest_pess),
                          g_final=float(env.g), u=list(map(float, u))))
            recs.append(r)
            print(f"[abl d={delta}] {dataset} seed={seed} {label:18s} acc={r['acc']:.4f}",
                  flush=True)
    _save(f"ablation_{dataset}.json", recs)
    return recs


def exp_noise(dataset, deltas=(0.0, 0.02, 0.05, 0.10, 0.15)):
    tag = f"_d{0.0:.2f}".replace(".", "")
    path = os.path.join(RESULTS, f"main_{dataset}{tag}.json")
    with open(path, encoding="utf-8") as f:
        recs = json.load(f)
    recs = [r for r in recs if "u" in r]
    out = []
    for r in recs:
        d = prepare(dataset, r["seed"])
        cfg = grey_cfg()
        env = _env_for(d, r["seed"], cfg)
        row = {"method": r["method"], "seed": r["seed"]}
        for dl in deltas:
            p = env.test_predict(d["X_te"], measurement_greyness=dl, u=np.array(r["u"]))
            row[f"acc@{dl}"] = float(np.mean(p == d["y_te"]))
        out.append(row)
        print(f"[noise] {dataset} {r['method']:6s} seed={r['seed']} "
              f"{[round(row[f'acc@{dl}'],4) for dl in deltas]}", flush=True)
    _save(f"noise_{dataset}.json", out)
    return out


def exp_scaling(dataset="banknote", sizes=(60, 80, 120, 200, 300, 500), reps=3):
    out = []
    for n in sizes:
        for rep in range(reps):
            seed = 1000 + rep
            d = prepare(dataset, seed, sample_size=n)
            for m in ["TG", "DE-G", "RL-G", "GIPO"]:
                r = run_method(m, d, seed)
                r.update(dict(n=n, rep=rep, n_features=d["n_features"]))
                out.append(r)
                print(f"[scale] n={n} rep={rep} {m:6s} acc={r['acc']:.4f}", flush=True)
    _save(f"scaling_{dataset}.json", out)
    return out


def exp_interpret(dataset="iris", seed=42, delta=0.05):
    d = prepare(dataset, seed)
    cfg = grey_cfg()
    cfg.measurement_greyness = float(delta)
    env = _env_for(d, seed, cfg)
    agent = GreyPPO(env, cfg, seed=seed, n_iterations=PPO_ITERS, n_trajectories=2,
                    )
    h = agent.train()
    u = agent.best_u
    env.clf.decode(u)
    dom, s_lo, s_hi = env.clf.scores(*env._observe(d["X_te"]))
    pred = env.test_predict(d["X_te"], u=u)
    payload = {
        "dataset": dataset, "seed": seed,
        "feature_names": d["feature_names"], "class_names": d["class_names"],
        "model": env.clf.export(),
        "test_acc": float(np.mean(pred == d["y_te"])),
        "f1": macro_f1(d["y_te"], pred, d["n_classes"]),
        "g_trace": [float(x) for x in h["g"]],
        "r_lo_trace": [float(x) for x in h["R_lo"]],
        "r_hi_trace": [float(x) for x in h["R_hi"]],
        "cv_trace": [float(x) for x in h["cv_acc"]],
        "ho_trace": [float(x) for x in h["holdout_acc"]],
        "identified_trace": [float(x) for x in h["identified_frac"]],
        "coef_greyness": float(np.mean(gn.grey_degree(s_lo, s_hi, 0.0, 1.0))),
        "mean_dominance": float(np.mean(np.max(dom, axis=1))),
        "decision_margin": float(np.mean(np.sort(dom, axis=1)[:, -1] - np.sort(dom, axis=1)[:, -2])),
        "test_dominance": dom.tolist(),
        "test_pred": pred.tolist(),
        "test_true": d["y_te"].tolist(),
        "confusion": [[int(np.sum((d["y_te"] == i) & (pred == j)))
                       for j in range(d["n_classes"])] for i in range(d["n_classes"])],
    }
    with open(os.path.join(RESULTS, f"interpret_{dataset}.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print("[interpret] test acc", payload["test_acc"], "coef greyness", payload["coef_greyness"])
    return payload


def exp_reduction(n_cases=3000, seed=0):
    """Numerical verification of Proposition 2 (zero-greyness reduction)."""
    rng = np.random.default_rng(seed)
    n_cls, n_feat = 3, 5
    agree_white, agree_grey = 0, 0
    widths, gaps = [], []
    for _ in range(n_cases):
        modes = [[("lower_bound" if j == 0 else "upper_bound" if j == 2 else "typical")
                  for j in range(n_feat)] for _ in range(n_cls)]
        grey = GreyClusteringClassifier(n_cls, n_feat, modes, decision="grey")
        crisp = GreyClusteringClassifier(n_cls, n_feat, modes, decision="crisp")
        u = rng.uniform(0.05, 0.95, grey.dim)
        grey.decode(u); crisp.decode(u)
        X = rng.uniform(0, 1, (50, n_feat))
        # (i) white observation: the two rules must agree exactly
        pg = grey.predict(X, X)
        pc = crisp.predict(X, X)
        agree_white += int(np.all(pg == pc))
        # (ii) grey observation: they are allowed to differ
        lo = np.clip(X - 0.05, 0, 1)
        hi = np.clip(X + 0.05, 0, 1)
        agree_grey += int(np.all(grey.predict(lo, hi) == crisp.predict(lo, hi)))
        s_lo, s_hi = grey.forward(lo, hi)
        widths.append(float(np.mean(s_hi - s_lo)))
        gaps.append(float(np.mean(np.sort(gn.kernel(s_lo, s_hi), axis=1)[:, -1]
                                 - np.sort(gn.kernel(s_lo, s_hi), axis=1)[:, -2])))
    out = {"n_cases": n_cases,
           "reduction_agreement_white": agree_white / n_cases,
           "divergence_grey_inputs": 1.0 - agree_grey / n_cases,
           "mean_coefficient_width_grey": float(np.mean(widths)),
           "mean_top1_top2_kernel_gap": float(np.mean(gaps))}
    _save("reduction_check.json", out)
    print(out)
    return out


# ---------------------------------------------------------------------------
def exp_selective(dataset, delta=0.05):
    """Risk-coverage analysis: is the grey degree a useful abstention signal?"""
    tag = f"_d{delta:.2f}".replace(".", "")
    recs = load_or_none(f"main_{dataset}{tag}.json")
    if not recs:
        return None
    df = prepare(dataset, recs[0]["seed"])
    rows = []
    for r in recs:
        if "u" not in r:
            continue
        d = prepare(dataset, r["seed"])
        over = {} if r.get("grey") else dict(CRISP)
        cfg = grey_cfg(**over)
        cfg.measurement_greyness = float(delta)
        env = _env_for(d, r["seed"], cfg)
        env.clf.decode(np.clip(np.array(r["u"]), 0.01, 0.99))
        lo, hi = env._observe(d["X_te"])
        s_lo, s_hi = env.clf.forward(lo, hi)
        pred = env.clf.predict(lo, hi)
        correct = (pred == d["y_te"]).astype(float)
        if r.get("grey"):
            conf = -(s_hi - s_lo)[np.arange(len(pred)), pred]
        else:
            z = gn.kernel(s_lo, s_hi) / max(env.clf.tolerance, 0.02)
            z = z - z.max(1, keepdims=True)
            p = np.exp(z)
            p = p / p.sum(1, keepdims=True)
            ps = np.sort(p, axis=1)
            conf = ps[:, -1] - ps[:, -2]
        rows.append({"method": r["method"], "seed": r["seed"],
                     "conf": list(map(float, conf)),
                     "correct": list(map(float, correct))})
        print(f"[sel] {dataset} {r['method']:6s} seed={r['seed']} "
              f"acc={correct.mean():.4f}", flush=True)
    _save(f"selective_{dataset}.json", rows)
    return rows


def exp_refine(dataset, delta=0.0, methods=("RL-G", "GIPO")):
    """Post-hoc DE refinement of the saved parameter vectors.

    Holding the refinement fixed isolates the *formulation*: any difference
    between RL-G+DE and GIPO+DE is due to the grey machinery, not to the
    refinement stage.
    """
    tag = f"_d{delta:.2f}".replace(".", "")
    recs = load_or_none(f"main_{dataset}{tag}.json")
    if not recs:
        return None
    out = []
    for r in recs:
        if r["method"] not in methods or "u" not in r:
            continue
        d = prepare(dataset, r["seed"])
        over = {} if r.get("grey") else dict(CRISP)
        cfg = grey_cfg(**over)
        cfg.measurement_greyness = float(delta)
        env = _env_for(d, r["seed"], cfg)
        u0 = np.clip(np.array(r["u"]), 0.01, 0.99)
        env.set_params(u0)
        de = DifferentialEvolution(env.action_dim, META_POP, 40, r["seed"] + 7)
        best, f = de.optimize(lambda u: env.set_params(u)["R"], x0=u0)
        res = evaluate(env, best, d)
        info = env.set_params(best)
        out.append({"method": r["method"] + "+DE", "base": r["method"],
                    "seed": r["seed"], "acc": res["acc"], "f1": res["f1"],
                    "auc": res["auc"], "cv_acc": info["cv_acc"],
                    "u": list(map(float, best))})
        print(f"[refine] {dataset} {r['method']:6s} seed={r['seed']} "
              f"-> {res['acc']:.4f}", flush=True)
    _save(f"refine_{dataset}{tag}.json", out)
    return out


def load_or_none(name):
    p = os.path.join(RESULTS, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _save(name, payload):
    with open(os.path.join(RESULTS, name), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, default=float)


def _parse_seeds(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["main", "ablation", "noise", "scaling",
                                    "interpret", "reduction", "selective", "refine"])
    ap.add_argument("--dataset", default="iris")
    ap.add_argument("--seeds", default="42-51")
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--obs-noise", type=float, default=0.0)
    args = ap.parse_args()
    global OBS_NOISE
    OBS_NOISE = float(args.obs_noise)
    if args.exp == "main":
        exp_main(args.dataset, _parse_seeds(args.seeds), delta=args.delta)
    elif args.exp == "ablation":
        exp_ablation(args.dataset, _parse_seeds(args.seeds),
                     delta=(args.delta if args.delta > 0 else 0.05))
    elif args.exp == "noise":
        exp_noise(args.dataset)
    elif args.exp == "scaling":
        exp_scaling(args.dataset)
    elif args.exp == "interpret":
        exp_interpret(args.dataset)
    elif args.exp == "selective":
        exp_selective(args.dataset, delta=(args.delta if args.delta > 0 else 0.05))
    elif args.exp == "refine":
        exp_refine(args.dataset, delta=args.delta)
    else:
        exp_reduction()


if __name__ == "__main__":
    main()
