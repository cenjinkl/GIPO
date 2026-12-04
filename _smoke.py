import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from greymdp.data import prepare, inner_split
from greymdp.env import GreyMDP, GreyConfig
from greymdp.policy import GreyPPO
from greymdp.baselines import DifferentialEvolution, traditional_white_u

t0 = time.time()
d = prepare('iris', seed=42)
print('prepared', d['X_tr'].shape, d['X_te'].shape, d['n_classes'], d['class_names'])
X_in, y_in, X_ho, y_ho = inner_split(d, 42)
print('inner', X_in.shape, X_ho.shape)

cfg = GreyConfig()
env = GreyMDP(X_in, y_in, X_ho, y_ho, cfg, seed=42)
print('state_dim', env.state_dim, 'action_dim', env.action_dim, 'modes', env.modes)
s = env.reset()
print('state', s.shape, 'init g', env.g)
info = env.last_info
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items() if k != 'recalls'})
env.clf.decode(env.u)
pred = env.test_predict(d['X_te'], u=env.u)
print('test acc at init', np.mean(pred == d['y_te']))

a = np.zeros(env.action_dim)
for i in range(3):
    s, r, done, info = env.step(a)
    print('step', i, 'r', round(r,4), 'g', round(env.g,4), 'cv', round(info['cv_acc'],4), 'ho', round(info['holdout_acc'],4))

t1 = time.time()
ppo = GreyPPO(env, cfg, seed=42, n_iterations=5, n_trajectories=2)
h = ppo.train(verbose=True)
print('5 PPO iters in', round(time.time()-t1,2), 's')

# metaheuristic
cfg2 = GreyConfig(grey_reward=False, grey_action=False, grey_decision=False, grey_gate=False)
env2 = GreyMDP(X_in, y_in, X_ho, y_ho, cfg2, seed=42)
env2.reset()
dim = env2.action_dim
def obj(u):
    return env2.set_params(u)['R']
t2 = time.time()
de = DifferentialEvolution(dim, pop_size=20, max_iter=5, seed=0)
best, f = de.optimize(obj)
print('DE 100 evals', round(time.time()-t2,2), 's best', round(f,4))
print('total', round(time.time()-t0,2), 's')
