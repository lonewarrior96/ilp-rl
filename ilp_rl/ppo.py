"""PPO baseline (Schulman et al., 2017) in pure NumPy.

Clipped surrogate objective, GAE, separate policy and value MLPs
([64, 64], Adam 3e-4), entropy bonus. State encoding matches DQN
(one-hot position + has_key bit). Updates every `rollout` environment
steps with `epochs` passes of minibatch SGD.
"""

import random
import numpy as np
from .envs import ACTIONS, GridMaze
from .dqn import MLP


class Adam:
    def __init__(self, net: MLP, lr: float):
        self.net, self.lr, self.t = net, lr, 0
        self.mW = [np.zeros_like(W) for W in net.W]
        self.vW = [np.zeros_like(W) for W in net.W]
        self.mb = [np.zeros_like(b) for b in net.b]
        self.vb = [np.zeros_like(b) for b in net.b]

    def step(self, gW, gb):
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i in range(len(self.net.W)):
            for g, m, v, p in ((gW[i], self.mW, self.vW, self.net.W),
                               (gb[i], self.mb, self.vb, self.net.b)):
                m[i] = b1 * m[i] + (1 - b1) * g
                v[i] = b2 * v[i] + (1 - b2) * g ** 2
                mhat = m[i] / (1 - b1 ** self.t)
                vhat = v[i] / (1 - b2 ** self.t)
                p[i] -= self.lr * mhat / (np.sqrt(vhat) + eps)


def _backprop(net: MLP, acts, dout):
    """Gradients of a loss whose gradient w.r.t. net output is `dout`."""
    gW, gb = [], []
    delta = dout
    for i in range(len(net.W) - 1, -1, -1):
        gW.insert(0, acts[i].T @ delta)
        gb.insert(0, delta.sum(axis=0))
        if i > 0:
            delta = (delta @ net.W[i].T) * (acts[i] > 0)
    return gW, gb


class PPOAgent:
    def __init__(self, env: GridMaze, lr=3e-4, gamma=0.99, lam=0.95,
                 clip=0.2, epochs=4, minibatch=64, rollout=1024,
                 ent_coef=0.01, seed=0, **_ignored):
        self.env = env
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.epochs, self.minibatch, self.rollout = epochs, minibatch, rollout
        self.ent_coef = ent_coef
        self.rng = random.Random(seed)
        nrng = np.random.default_rng(seed)
        self.dim = env.width * env.height + 1
        self.pi = MLP([self.dim, 64, 64, len(ACTIONS)], nrng)
        self.vf = MLP([self.dim, 64, 64, 1], nrng)
        self.opt_pi = Adam(self.pi, lr)
        self.opt_vf = Adam(self.vf, lr)
        self.buf = []

    def _enc(self, s):
        x = np.zeros(self.dim)
        x[s.y * self.env.width + s.x] = 1.0
        x[-1] = float(s.has_key)
        return x

    def _policy(self, x):
        logits, _ = self.pi.forward(x)
        z = logits - logits.max()
        p = np.exp(z)
        return p / p.sum()

    def _act(self, s):
        p = self._policy(self._enc(s))
        return int(np.searchsorted(np.cumsum(p), self.rng.random())), p

    def _update(self):
        X = np.stack([b[0] for b in self.buf])
        A_idx = np.array([b[1] for b in self.buf])
        logp_old = np.array([b[2] for b in self.buf])
        R = np.array([b[3] for b in self.buf])
        D = np.array([b[4] for b in self.buf], dtype=float)

        V, _ = self.vf.forward(X)
        V = V.ravel()
        # GAE
        adv = np.zeros(len(R))
        last = 0.0
        for t in range(len(R) - 1, -1, -1):
            v_next = 0.0 if (t == len(R) - 1 or D[t] == 1.0) else V[t + 1]
            delta = R[t] + self.gamma * v_next - V[t]
            last = delta + self.gamma * self.lam * (1 - D[t]) * last
            adv[t] = last
        ret = adv + V
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        n = len(self.buf)
        for _ in range(self.epochs):
            idx = np.arange(n)
            np.random.default_rng(self.opt_pi.t).shuffle(idx)
            for start in range(0, n, self.minibatch):
                mb = idx[start:start + self.minibatch]
                xb, ab, advb = X[mb], A_idx[mb], adv[mb]
                # policy
                logits, acts = self.pi.forward(xb)
                z = logits - logits.max(axis=1, keepdims=True)
                p = np.exp(z)
                p /= p.sum(axis=1, keepdims=True)
                rows = np.arange(len(mb))
                logp = np.log(p[rows, ab] + 1e-10)
                ratio = np.exp(logp - logp_old[mb])
                unclipped = ratio * advb
                clipped = np.clip(ratio, 1 - self.clip, 1 + self.clip) * advb
                use = unclipped <= clipped        # active branch has gradient
                # d(-L)/dlogits for the surrogate + entropy bonus
                onehot = np.zeros_like(p)
                onehot[rows, ab] = 1.0
                g = np.zeros_like(p)
                grad_coef = np.where(use, ratio * advb, 0.0)
                g += -grad_coef[:, None] * (onehot - p)
                # entropy grad: d(-H)/dlogits = p*(log p + H)
                H = -(p * np.log(p + 1e-10)).sum(axis=1, keepdims=True)
                g += self.ent_coef * p * (np.log(p + 1e-10) + H)
                g /= len(mb)
                gW, gb = _backprop(self.pi, acts, g)
                self.opt_pi.step(gW, gb)
                # value
                v, vacts = self.vf.forward(xb)
                dv = (v.ravel() - ret[mb])[:, None] / len(mb)
                gW, gb = _backprop(self.vf, vacts, dv)
                self.opt_vf.step(gW, gb)
        self.buf = []

    def run(self, episodes=100):
        import time
        rewards, steps_log, times = [], [], []
        for ep in range(episodes):
            t0 = time.perf_counter()
            s = self.env.reset()
            total, done, truncated = 0.0, False, False
            while not (done or truncated):
                ai, p = self._act(s)
                s2, r, done, truncated = self.env.step(ACTIONS[ai])
                self.buf.append((self._enc(s), ai,
                                 float(np.log(p[ai] + 1e-10)), r,
                                 done or truncated))
                if len(self.buf) >= self.rollout:
                    self._update()
                total += r
                s = s2
            rewards.append(total)
            steps_log.append(self.env.steps)
            times.append(time.perf_counter() - t0)
        self.episode_times = times
        return rewards, steps_log
