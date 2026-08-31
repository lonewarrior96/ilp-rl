"""DQN baseline (Mnih et al., 2015) in pure NumPy.

Small MLP [64, 64] with ReLU, experience replay (10k), target network
updated every 100 steps -- the configuration reported in Section 4.1 of
the paper, without the PyTorch dependency. State encoding: one-hot of
(x, y) plus a has_key bit.
"""

import random
import numpy as np
from .envs import ACTIONS, GridMaze


class MLP:
    def __init__(self, sizes, rng):
        self.W = [rng.standard_normal((a, b)) * np.sqrt(2.0 / a)
                  for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, x):
        acts = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.maximum(x, 0.0)
            acts.append(x)
        return x, acts

    def copy_from(self, other):
        self.W = [W.copy() for W in other.W]
        self.b = [b.copy() for b in other.b]


class DQNAgent:
    def __init__(self, env: GridMaze, lr=1e-3, gamma=0.9, epsilon=0.1,
                 epsilon_final=0.01, decay_episodes=50, buffer_size=10_000,
                 batch_size=32, target_update=100, seed=0):
        self.env = env
        self.gamma, self.lr = gamma, lr
        self.epsilon0, self.epsilon_final = epsilon, epsilon_final
        self.decay_episodes = decay_episodes
        self.batch_size, self.target_update = batch_size, target_update
        self.rng = random.Random(seed)
        nrng = np.random.default_rng(seed)
        self.dim = env.width * env.height + 1
        self.q = MLP([self.dim, 64, 64, len(ACTIONS)], nrng)
        self.target = MLP([self.dim, 64, 64, len(ACTIONS)], nrng)
        self.target.copy_from(self.q)
        self.buffer: list = []
        self.buffer_size = buffer_size
        self.step_count = 0
        # Adam state
        self.mW = [np.zeros_like(W) for W in self.q.W]
        self.vW = [np.zeros_like(W) for W in self.q.W]
        self.mb = [np.zeros_like(b) for b in self.q.b]
        self.vb = [np.zeros_like(b) for b in self.q.b]
        self.t_adam = 0

    def _enc(self, s):
        x = np.zeros(self.dim)
        x[s.y * self.env.width + s.x] = 1.0
        x[-1] = float(s.has_key)
        return x

    def _eps(self, ep):
        f = min(1.0, ep / max(1, self.decay_episodes))
        return self.epsilon0 + f * (self.epsilon_final - self.epsilon0)

    def _act(self, s, ep):
        if self.rng.random() < self._eps(ep):
            return self.rng.randrange(len(ACTIONS))
        qv, _ = self.q.forward(self._enc(s))
        return int(np.argmax(qv))

    def _train_batch(self):
        if len(self.buffer) < self.batch_size:
            return
        batch = self.rng.sample(self.buffer, self.batch_size)
        X = np.stack([self._enc(b[0]) for b in batch])
        A = np.array([b[1] for b in batch])
        R = np.array([b[2] for b in batch])
        X2 = np.stack([self._enc(b[3]) for b in batch])
        D = np.array([b[4] for b in batch], dtype=float)

        q2, _ = self.target.forward(X2)
        y = R + self.gamma * (1 - D) * q2.max(axis=1)
        q, acts = self.q.forward(X)
        # gradient of 0.5*(q[a]-y)^2 wrt outputs
        g = np.zeros_like(q)
        idx = np.arange(len(batch))
        g[idx, A] = (q[idx, A] - y) / len(batch)
        # backprop
        gW, gb = [], []
        delta = g
        for i in range(len(self.q.W) - 1, -1, -1):
            a_in = acts[i]
            gW.insert(0, a_in.T @ delta)
            gb.insert(0, delta.sum(axis=0))
            if i > 0:
                delta = (delta @ self.q.W[i].T) * (acts[i] > 0)
        # Adam update
        self.t_adam += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i in range(len(self.q.W)):
            for g_, m_, v_, p_ in ((gW[i], self.mW, self.vW, self.q.W),
                                   (gb[i], self.mb, self.vb, self.q.b)):
                m_[i] = b1 * m_[i] + (1 - b1) * g_
                v_[i] = b2 * v_[i] + (1 - b2) * g_ ** 2
                mhat = m_[i] / (1 - b1 ** self.t_adam)
                vhat = v_[i] / (1 - b2 ** self.t_adam)
                p_[i] -= self.lr * mhat / (np.sqrt(vhat) + eps)

    def run(self, episodes=100):
        import time
        rewards, steps_log, times = [], [], []
        for ep in range(episodes):
            t0 = time.perf_counter()
            s = self.env.reset()
            total, done, truncated = 0.0, False, False
            while not (done or truncated):
                ai = self._act(s, ep)
                s2, r, done, truncated = self.env.step(ACTIONS[ai])
                self.buffer.append((s, ai, r, s2, done))
                if len(self.buffer) > self.buffer_size:
                    self.buffer.pop(0)
                self._train_batch()
                self.step_count += 1
                if self.step_count % self.target_update == 0:
                    self.target.copy_from(self.q)
                total += r
                s = s2
            rewards.append(total)
            steps_log.append(self.env.steps)
            times.append(time.perf_counter() - t0)
        self.episode_times = times
        return rewards, steps_log
