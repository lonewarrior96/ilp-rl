"""Baselines: tabular Q-learning, Dyna-Q, and an exact tabular model-based
agent (memorises observed transitions, plans by BFS over the memorised
graph). The tabular model-based agent is the strongest non-symbolic
competitor within a single environment: it matches ILP(RL)'s planning once
transitions are observed but cannot predict unvisited transitions and has
nothing to transfer."""

import random
from collections import deque
from .envs import ACTIONS, GridMaze


class QLearningAgent:
    def __init__(self, env: GridMaze, alpha=0.5, gamma=0.9, epsilon=0.1,
                 epsilon_final=0.01, decay_episodes=50, seed=0):
        self.env = env
        self.alpha, self.gamma = alpha, gamma
        self.epsilon0, self.epsilon_final = epsilon, epsilon_final
        self.decay_episodes = decay_episodes
        self.q: dict = {}
        self.rng = random.Random(seed)

    def _eps(self, ep):
        f = min(1.0, ep / max(1, self.decay_episodes))
        return self.epsilon0 + f * (self.epsilon_final - self.epsilon0)

    def _q(self, s, a):
        return self.q.get((s, a), 0.0)

    def _act(self, s, ep):
        if self.rng.random() < self._eps(ep):
            return self.rng.choice(ACTIONS)
        vals = [self._q(s, a) for a in ACTIONS]
        m = max(vals)
        return self.rng.choice([a for a, v in zip(ACTIONS, vals) if v == m])

    def _update(self, s, a, r, s2, done):
        target = r if done else r + self.gamma * max(self._q(s2, b)
                                                     for b in ACTIONS)
        self.q[(s, a)] = self._q(s, a) + self.alpha * (target - self._q(s, a))

    def run(self, episodes=100):
        import time
        rewards, steps_log, times = [], [], []
        for ep in range(episodes):
            t0 = time.perf_counter()
            s = self.env.reset()
            total, done, truncated = 0.0, False, False
            while not (done or truncated):
                a = self._act(s, ep)
                s2, r, done, truncated = self.env.step(a)
                self._update(s, a, r, s2, done)
                total += r
                s = s2
            rewards.append(total)
            steps_log.append(self.env.steps)
            times.append(time.perf_counter() - t0)
        self.episode_times = times
        return rewards, steps_log


class DynaQAgent(QLearningAgent):
    """Dyna-Q with n planning (model replay) steps per real step."""

    def __init__(self, env, planning_steps=5, **kw):
        super().__init__(env, **kw)
        self.planning_steps = planning_steps
        self.model: dict = {}

    def _update(self, s, a, r, s2, done):
        super()._update(s, a, r, s2, done)
        self.model[(s, a)] = (r, s2, done)
        keys = list(self.model.keys())
        for _ in range(self.planning_steps):
            ms, ma = self.rng.choice(keys)
            mr, ms2, mdone = self.model[(ms, ma)]
            QLearningAgent._update(self, ms, ma, mr, ms2, mdone)


class TabularModelBasedAgent:
    """Exact deterministic model learning + BFS planning.

    Memorises every observed transition (s, a) -> s'. While the goal is
    unknown, explores by planning (over the memorised graph) to the nearest
    state with an untried action; afterwards plans the shortest known path
    to the goal. Matches ILP(RL)'s planner but has zero generalisation: a
    transition must be experienced before it can be used."""

    def __init__(self, env: GridMaze, epsilon=0.1, epsilon_final=0.01,
                 decay_episodes=50, seed=0, stochastic_mode=False,
                 min_samples=5, confidence=0.7):
        self.env = env
        self.rng = random.Random(seed)
        self.epsilon0, self.epsilon_final = epsilon, epsilon_final
        self.decay_episodes = decay_episodes
        self.model: dict = {}         # (s, a) -> s'
        self.goal_state = None
        self.plan: list = []
        # majority-vote transition estimate under noise: the same
        # >=min_samples / >=confidence filter ILP(RL)'s learner uses,
        # so the stochastic comparison is like-for-like
        self.stochastic_mode = stochastic_mode
        self.min_samples, self.confidence = min_samples, confidence
        self.outcome_counts: dict = {}   # (s, a) -> {s2: count}

    def _eps(self, ep):
        f = min(1.0, ep / max(1, self.decay_episodes))
        return self.epsilon0 + f * (self.epsilon_final - self.epsilon0)

    def _bfs(self, start, is_target):
        q = deque([(start, [])])
        seen = {start}
        while q:
            s, path = q.popleft()
            if is_target(s):
                return path
            for a in ACTIONS:
                s2 = self.model.get((s, a))
                if s2 is not None and s2 not in seen and s2 != s:
                    seen.add(s2)
                    q.append((s2, path + [a]))
        return None

    def _untried(self, s):
        return [a for a in ACTIONS if (s, a) not in self.model]

    def _act(self, s, ep):
        if self.rng.random() < self._eps(ep):
            self.plan = []
            return self.rng.choice(ACTIONS)
        if self.plan:
            return self.plan.pop(0)
        if self.goal_state is not None:
            plan = self._bfs(s, lambda t: t == self.goal_state)
            if plan:
                self.plan = plan
                return self.plan.pop(0)
        if self._untried(s):
            return self.rng.choice(self._untried(s))
        plan = self._bfs(s, lambda t: bool(self._untried(t)))
        if plan:
            self.plan = plan + [None]     # sentinel: pick untried on arrival
            a = self.plan.pop(0)
            if a is not None:
                return a
        return self.rng.choice(ACTIONS)

    def run(self, episodes=100):
        import time
        rewards, steps_log, times = [], [], []
        for ep in range(episodes):
            t0 = time.perf_counter()
            s = self.env.reset()
            self.plan = []
            total, done, truncated = 0.0, False, False
            while not (done or truncated):
                a = self._act(s, ep)
                if a is None:                       # sentinel reached
                    untried = self._untried(s)
                    a = self.rng.choice(untried or list(ACTIONS))
                s2, r, done, truncated = self.env.step(a)
                if self.stochastic_mode:
                    counts = self.outcome_counts.setdefault((s, a), {})
                    counts[s2] = counts.get(s2, 0) + 1
                    total_n = sum(counts.values())
                    mode_s2, n = max(counts.items(), key=lambda kv: kv[1])
                    if total_n >= self.min_samples \
                            and n / total_n >= self.confidence:
                        if self.model.get((s, a)) != mode_s2:
                            self.model[(s, a)] = mode_s2
                            self.plan = []
                elif (s, a) in self.model and self.model[(s, a)] != s2:
                    self.model[(s, a)] = s2         # deterministic overwrite
                    self.plan = []
                else:
                    self.model[(s, a)] = s2
                total += r
                s = s2
            if done:
                self.goal_state = s
            rewards.append(total)
            steps_log.append(self.env.steps)
            times.append(time.perf_counter() - t0)
        self.episode_times = times
        return rewards, steps_log
