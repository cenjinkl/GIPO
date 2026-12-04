"""
policy.py -- Grey-Interval Policy Optimization (GIPO).

GIPO is PPO whose advantage, value function and gradient are interval grey
numbers rather than real numbers.

  1. Interval generalised advantage estimation.  Two GAE recursions are run in
     parallel, one on the lower and one on the upper endpoint of the grey
     reward.  Because the recursion is monotone in the reward, A^- <= A^+ holds
     exactly, so the advantage is a genuine interval grey number.

  2. Grey-significance gate.  An advantage whose interval straddles zero has an
     unidentified sign: the policy cannot know whether the action helped.  Such
     samples are given zero weight instead of a noisy sign, i.e.

         A_g = A^-   if A^- > 0
               A^+   if A^+ < 0
               0     otherwise.

     When all greyness vanishes the gate is the identity and GIPO reduces to
     PPO (Proposition 4).

  3. Grey value learning.  The critic learns both the kernel and the grey
     half-width of the discounted return, so the value estimate is itself a
     grey number and the baseline of the advantage is the pessimistic value
     V^- = V_k - V_h.

  4. Greyness-scaled entropy and step size.  The entropy bonus and the learning
     rate are modulated by the current grey degree, so the optimiser becomes
     progressively more deterministic as the greyness is whitened away.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

EPS = 1e-8


class GreyActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=192):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.ReLU(),
        )
        self.actor = nn.Sequential(
            nn.Linear(hidden // 2, hidden // 4), nn.ReLU(),
            nn.Linear(hidden // 4, action_dim), nn.Tanh())
        self.log_std = nn.Parameter(torch.zeros(action_dim) - 0.9)
        self.critic = nn.Sequential(
            nn.Linear(hidden // 2, hidden // 4), nn.ReLU(),
            nn.Linear(hidden // 4, 2))
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.6)
                nn.init.zeros_(m.bias)

    def forward(self, s):
        f = self.shared(s)
        mu = self.actor(f)
        std = self.log_std.clamp(-3.0, 0.0).exp()
        v = self.critic(f)
        v_k = v[:, 0]
        v_h = F.softplus(v[:, 1])
        return mu, std, v_k, v_h

    @staticmethod
    def _atanh(a):
        a = a.clamp(-0.9995, 0.9995)
        return 0.5 * (torch.log1p(a) - torch.log1p(-a))

    def evaluate(self, s, a):
        mu, std, v_k, v_h = self(s)
        x = self._atanh(a)
        d = Normal(mu, std)
        lp = d.log_prob(x) - torch.log(1.0 - a.clamp(-0.9995, 0.9995) ** 2 + 1e-6)
        return lp.sum(-1), d.entropy().sum(-1), v_k, v_h

    def act(self, s):
        mu, std, v_k, v_h = self(s)
        d = Normal(mu, std)
        x = d.sample()
        a = torch.tanh(x)
        lp = d.log_prob(x) - torch.log(1.0 - a ** 2 + 1e-6)
        return a, lp.sum(-1), v_k, v_h


class GreyPPO:
    def __init__(self, env, cfg, seed=42, base_lr=8e-4, gamma=0.97,
                 gae_lambda=0.95, eps_clip=0.2, ppo_epochs=6, value_coef=0.5,
                 entropy_coef=0.02, grad_clip=0.5, batch_size=256,
                 n_iterations=120, n_trajectories=2, lr_decay=0.995):
        self.env = env
        self.cfg = cfg
        self.base_lr = base_lr
        self.lr = base_lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.eps_clip = eps_clip
        self.ppo_epochs = ppo_epochs
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.grad_clip = grad_clip
        self.batch_size = batch_size
        self.n_iterations = n_iterations
        self.n_trajectories = n_trajectories
        self.lr_decay = lr_decay

        torch.manual_seed(seed)
        np.random.seed(seed)
        self.net = GreyActorCritic(env.state_dim, env.action_dim)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=base_lr)
        # rewards are rescaled by the discounted mass of one episode so that
        # returns and the critic live on an O(1) scale without mixing units
        self.ret_norm = max(sum(gamma ** k for k in range(cfg.horizon)), 1e-6)
        self.history = {k: [] for k in
                        ("reward", "cv_acc", "holdout_acc", "f1", "R", "R_lo", "R_hi",
                         "rho", "g", "g_coef", "identified_frac", "loss", "entropy",
                         "best_pess", "lr")}
        self.best_u = None
        self.best_pess = -1e9

    # ------------------------------------------------------------------
    def _collect(self):
        states, actions, logps, r_lo, r_hi, vk_hist, done_flags = [], [], [], [], [], [], []
        s = self.env.reset()
        info = {}
        for _ in range(self.cfg.horizon):
            st = torch.as_tensor(s, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                a, lp, vk, _ = self.net.act(st)
            an = a.squeeze(0).numpy()
            ns, r, done, info = self.env.step(an)
            states.append(np.asarray(s))
            actions.append(an.astype(np.float32))
            logps.append(float(lp.item()))
            lo, hi = info["reward_grey"]
            r_lo.append(float(lo) / self.ret_norm)
            r_hi.append(float(hi) / self.ret_norm)
            vk_hist.append(float(vk.item()))
            done_flags.append(done)
            s = ns
            if done:
                break
        with torch.no_grad():
            _, _, vk_last, vh_last = self.net(
                torch.as_tensor(s, dtype=torch.float32).unsqueeze(0))
            v_last = float(vk_last.item() - vh_last.item())
        return dict(states=states, actions=actions, logps=logps, r_lo=r_lo,
                    r_hi=r_hi, values=vk_hist, v_last=v_last,
                    dones=done_flags, info=info)

    # ------------------------------------------------------------------
    def _gae(self, rewards, values, dones, v_last):
        adv = np.zeros(len(rewards), float)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            mask = 0.0 if dones[t] else 1.0
            v_next = values[t + 1] if t + 1 < len(values) else v_last
            delta = rewards[t] + self.gamma * v_next * mask - values[t]
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            adv[t] = gae
        return adv

    def _prepare_batch(self, traj):
        """Build interval advantages, grey-gate them, and flatten trajectories."""
        S, A, LP = [], [], []
        A_lo_all, A_hi_all = [], []
        ret_lo_all, ret_hi_all = [], []
        for tr in traj:
            rewards_lo = np.asarray(tr["r_lo"], float)
            rewards_hi = np.asarray(tr["r_hi"], float)
            values = np.asarray(tr["values"], float)
            a_lo = self._gae(rewards_lo, values, tr["dones"], tr["v_last"])
            a_hi = self._gae(rewards_hi, values, tr["dones"], tr["v_last"])
            # discounted return bounds
            g_lo = self._gae(rewards_lo, np.zeros_like(values), tr["dones"], 0.0)
            g_hi = self._gae(rewards_hi, np.zeros_like(values), tr["dones"], 0.0)
            A_lo_all.append(a_lo); A_hi_all.append(a_hi)
            ret_lo_all.append(g_lo); ret_hi_all.append(g_hi)
            S.extend(tr["states"]); A.extend(tr["actions"]); LP.extend(tr["logps"])

        A_lo = np.concatenate(A_lo_all)
        A_hi = np.concatenate(A_hi_all)
        R_lo = np.concatenate(ret_lo_all)
        R_hi = np.concatenate(ret_hi_all)

        if self.cfg.grey_gate:
            A_g = np.where(A_lo > 0, A_lo, np.where(A_hi < 0, A_hi, 0.0))
        else:
            A_g = 0.5 * (A_lo + A_hi)

        identified = np.abs(A_g) > 0
        frac = float(identified.mean()) if len(A_g) else 0.0
        scale = A_g[identified].std() if identified.sum() > 1 else 1.0
        A_g = A_g / (scale + 1e-8)

        ret_k = 0.5 * (R_lo + R_hi)
        ret_h = 0.5 * (R_hi - R_lo)

        batch = dict(
            s=torch.as_tensor(np.array(S), dtype=torch.float32),
            a=torch.as_tensor(np.array(A), dtype=torch.float32),
            lp=torch.as_tensor(np.array(LP), dtype=torch.float32),
            adv=torch.as_tensor(A_g, dtype=torch.float32),
            ret_k=torch.as_tensor(ret_k, dtype=torch.float32),
            ret_h=torch.as_tensor(ret_h, dtype=torch.float32),
        )
        return batch, frac

    # ------------------------------------------------------------------
    def update(self, batch):
        n = batch["s"].shape[0]
        idx = np.arange(n)
        total_loss, total_ent = 0.0, 0.0
        for _ in range(self.ppo_epochs):
            np.random.shuffle(idx)
            for start in range(0, n, self.batch_size):
                b = idx[start:start + self.batch_size]
                lp, ent, v_k, v_h = self.net.evaluate(batch["s"][b], batch["a"][b])
                ratio = torch.exp(lp - batch["lp"][b])
                adv = batch["adv"][b]
                s1 = ratio * adv
                s2 = ratio.clamp(1 - self.eps_clip, 1 + self.eps_clip) * adv
                policy_loss = -torch.min(s1, s2).mean()
                value_loss = (F.mse_loss(v_k, batch["ret_k"][b])
                              + 0.5 * F.mse_loss(v_h, batch["ret_h"][b]))
                ent_scale = max(self.env.g, 0.05) if self.cfg.grey_gate else 1.0
                loss = (policy_loss + self.value_coef * value_loss
                        - self.entropy_coef * ent_scale * ent.mean())
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
                self.opt.step()
                total_loss += float(loss.item())
                total_ent += float(ent.mean().item())
        steps = max(1, self.ppo_epochs * int(np.ceil(n / self.batch_size)))
        return total_loss / steps, total_ent / steps

    # ------------------------------------------------------------------
    def train(self, verbose=False):
        h = self.history
        for it in range(self.n_iterations):
            traj = [self._collect() for _ in range(self.n_trajectories)]
            batch, frac = self._prepare_batch(traj)

            if self.cfg.grey_gate:
                self.lr = self.base_lr * (0.3 + 0.7 * frac)
            else:
                self.lr = self.base_lr
            for g in self.opt.param_groups:
                g["lr"] = self.lr

            loss, ent = self.update(batch)

            info = self.env.last_info
            if self.env.gbest_pess > self.best_pess:
                self.best_pess = self.env.gbest_pess
                self.best_u = None if self.env.gbest_u is None else self.env.gbest_u.copy()

            h["reward"].append(float(np.sum(traj[0]["r_lo"])))
            h["cv_acc"].append(info["cv_acc"]); h["holdout_acc"].append(info["holdout_acc"])
            h["f1"].append(info["f1"]); h["R"].append(info["R"])
            h["R_lo"].append(info["R_lo"]); h["R_hi"].append(info["R_hi"])
            h["rho"].append(info["rho"]); h["g"].append(self.env.g)
            h["g_coef"].append(info["g_coef"]); h["identified_frac"].append(frac)
            h["loss"].append(loss); h["entropy"].append(ent)
            h["best_pess"].append(self.best_pess); h["lr"].append(self.lr)

            if verbose and (it + 1) % 20 == 0:
                print(f"  it {it+1:3d} R={info['R']:.4f} Rlo={info['R_lo']:.4f} "
                      f"g={self.env.g:.3f} id={frac:.2f} cv={info['cv_acc']:.3f} "
                      f"ho={info['holdout_acc']:.3f}")
        if self.best_u is None:
            self.best_u = self.env.u.copy()
        return self.history
