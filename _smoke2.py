import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
torch.set_num_threads(1)
from greymdp.data import prepare, inner_split
from greymdp.env import GreyMDP, GreyConfig
from greymdp.policy import GreyPPO
from greymdp.baselines import DifferentialEvolution, traditional_white_u
from greymdp.env import macro_f1

def ev(env, u, d):
    pred = env.test_predict(d['X_te'], u=u)
    return np.mean(pred == d['y_te']), macro_f1(d['y_te'], pred, d['n_classes'])

def run(ds, seed, iters=60):
    d = prepare(ds, seed)
    Xi, yi, Xh, yh = inner_split(d, seed)
    out = {}
    for name, cfg in [('crisp', GreyConfig(grey_reward=False, grey_action=False,
                                           grey_decision=False, grey_gate=False)),
                      ('gipo', GreyConfig())]:
        env = GreyMDP(Xi, yi, Xh, yh, cfg, seed)
        p = GreyPPO(env, cfg, seed=seed, n_iterations=iters)
        h = p.train()
        u = p.best_u if p.best_u is not None else env.u
        acc, f1 = ev(env, u, d)
        out[name] = (acc, f1, h['g'][-1], np.mean(h['identified_frac']))
    # DE baseline on crisp env
    cfg = GreyConfig(grey_reward=False, grey_action=False, grey_decision=False, grey_gate=False)
    env = GreyMDP(Xi, yi, Xh, yh, cfg, seed)
    env.reset()
    de = DifferentialEvolution(env.action_dim, pop_size=30, max_iter=80, seed=seed)
    best, f = de.optimize(lambda u: env.set_params(u)['R'])
    acc, f1 = ev(env, best, d)
    out['DE'] = (acc, f1, 0, 0)
    return out

t0 = time.time()
for ds in ['iris']:
    for seed in [42, 43]:
        r = run(ds, seed, iters=80)
        print(ds, seed, {k: (round(v[0],4), round(v[1],4), round(float(v[2]),3), round(float(v[3]),2)) for k,v in r.items()})
print('elapsed', round(time.time()-t0,1))
