"""ILP(RL) agent -- Algorithm 1 of the paper.

Loop per step:
  1. If hypothesis is accurate and goal known -> execute ASP plan
     (epsilon-greedy: with prob. epsilon take a random action instead).
  2. Else explore randomly.
  3. Observe transition, generate context-dependent example.
  4. If the example is not covered by H -> invoke the learner (ILASP call).

Background knowledge (walls/doors/keys/links) accumulates from the local
observations; the planner only uses what the agent has actually seen.
"""

import random
from .envs import ACTIONS, DELTA, GridMaze, EnvFacts, State
from .hypothesis import ILPLearner, Hypothesis
from .planner import SymbolicPlanner


class ILPRLAgent:
    def __init__(self, env: GridMaze, epsilon: float = 0.1,
                 epsilon_final: float = 0.01, decay_episodes: int = 50,
                 use_asp: bool = True, seed: int = 0,
                 initial_hypothesis: Hypothesis | None = None,
                 initial_examples: list | None = None,
                 known_goal: tuple | None = None,
                 explore: str = "frontier",   # "frontier" | "random"
                 stochastic_mode: bool = False,
                 min_samples: int = 5, confidence: float = 0.7):
        self.env = env
        self.rng = random.Random(seed)
        self.epsilon0, self.epsilon_final = epsilon, epsilon_final
        self.decay_episodes = decay_episodes
        self.learner = ILPLearner()
        self.h = initial_hypothesis          # transferred hypothesis or None
        if initial_examples:
            # transfer retains the source example store (contexts are local
            # and relational, so they remain valid in the new environment);
            # revisions then only add rules for genuinely novel mechanics
            for ex in initial_examples:
                self.learner.examples.append(ex)
                self.learner.seen.add((ex.state, ex.action, ex.next_state,
                                       ex.obs))
        self.planner = SymbolicPlanner(use_asp=use_asp)
        self.facts = EnvFacts(width=env.width, height=env.height)
        self.goal_known = known_goal         # Assumption 3, or discovered
        self.plan: list = []
        self.plan_cache: dict = {}   # (state, goal, h_ver, facts_ver) -> plan
        self.h_version = 0
        self.facts_version = 0
        self._last_asp = (-1, -1)    # (h_version, episode) of last ASP solve
        self._episode = 0
        self._obs_cache: dict = {}   # pos -> belief observation
        self._next_cache: dict = {}  # (state, action) -> belief successor
        self.stochastic_mode = stochastic_mode
        self.min_samples, self.confidence = min_samples, confidence
        self.outcome_counts: dict = {}       # (s,a) -> {s2: count}
        self.visited: set = set()            # cells seen (frontier exploration)
        self.explore = explore

    # ----------------------------------------------------- observations
    def _record_facts(self, obs):
        before = (len(self.facts.walls), len(self.facts.doors),
                  len(self.facts.keys), len(self.facts.links))
        for d in obs.values():
            p = d["pos"]
            if d["wall"]:
                self.facts.walls.add(p)
            if d["door"]:
                self.facts.doors.add(p)
            if d["key"]:
                self.facts.keys.add(p)
            if d["link"]:
                self.facts.links[p] = d["link"]
        after = (len(self.facts.walls), len(self.facts.doors),
                 len(self.facts.keys), len(self.facts.links))
        if after != before:
            self.facts_version += 1
            self._obs_cache.clear()
            self._next_cache.clear()

    def _observe_from_facts(self, s: State) -> dict:
        """Local observation reconstructed from the agent's own background
        knowledge (used during planning, where the true env is not queried).
        Memoised per position; cache cleared whenever the facts change."""
        cached = self._obs_cache.get(s.pos)
        if cached is not None:
            return cached
        obs = {}
        for a in ACTIONS:
            dx, dy = DELTA[a]
            p = (s.x + dx, s.y + dy)
            # out-of-grid counts as wall: grid dimensions are background
            # knowledge, and without this bound the optimistic belief
            # ("unknown = free") makes the belief graph an infinite plane
            in_grid = 0 <= p[0] < self.facts.width \
                and 0 <= p[1] < self.facts.height
            obs[a] = {"pos": p,
                      "wall": (not in_grid) or p in self.facts.walls,
                      "door": p in self.facts.doors,
                      "key": p in self.facts.keys,
                      "link": self.facts.links.get(p)}
        self._obs_cache[s.pos] = obs
        return obs

    def _belief_next(self, s: State, a: str):
        """Memoised successor under (H, facts) -- the belief model."""
        key = (s, a)
        if key in self._next_cache:
            return self._next_cache[key]
        s2 = self.h.predict(s, a, self._observe_from_facts(s))
        self._next_cache[key] = s2
        return s2

    # ----------------------------------------------------------- action
    def _epsilon(self, episode):
        f = min(1.0, episode / max(1, self.decay_episodes))
        return self.epsilon0 + f * (self.epsilon_final - self.epsilon0)

    def _frontier_plan(self, s):
        """Model-based exploration: BFS over the belief model (unknown cells
        assumed free) to the nearest unvisited cell. Replaces the paper's
        uniform random exploration, which fails to discover distant goals
        (see ANALYSIS.md / corrected manuscript, Section 3.7)."""
        from collections import deque
        q = deque([(s, [])])
        seen = {s}
        while q:
            cur, path = q.popleft()
            if cur.pos not in self.visited:
                return path
            for a in ACTIONS:
                s2 = self._belief_next(cur, a)
                if s2 is not None and s2 not in seen and s2 != cur:
                    seen.add(s2)
                    q.append((s2, path + [a]))
        return None

    def _choose_action(self, s, episode):
        eps = self._epsilon(episode)
        if self.h is not None and not self.goal_known \
                and self.explore == "frontier" and self.rng.random() >= eps:
            if not self.plan:
                self.plan = self._frontier_plan(s) or []
            if self.plan:
                return self.plan.pop(0), True
        if self.h is not None and self.goal_known and self.rng.random() >= eps:
            if not self.plan:
                key = (s, self.goal_known, self.h_version, self.facts_version)
                if key in self.plan_cache:
                    self.plan = list(self.plan_cache[key])
                else:
                    # full ASP solve once per (hypothesis, episode) snapshot;
                    # BFS-only replans (identical plans) for intermediate
                    # map-discovery replanning within the episode
                    snapshot = (self.h_version, self._episode)
                    allow_asp = snapshot != self._last_asp
                    self.plan = self.planner.plan(
                        self.h, self.facts, s, self.goal_known,
                        self._observe_from_facts, allow_asp=allow_asp,
                        next_fn=self._belief_next) or []
                    if allow_asp and self.plan:
                        self._last_asp = snapshot
                    self.plan_cache[key] = list(self.plan)
            if self.plan:
                return self.plan.pop(0), True
        self.plan = []
        return self.rng.choice(ACTIONS), False

    # ---------------------------------------------------------- example
    def _maybe_learn(self, s, a, s2, obs):
        if self.stochastic_mode:
            key = (s, a)
            counts = self.outcome_counts.setdefault(key, {})
            counts[s2] = counts.get(s2, 0) + 1
            total = sum(counts.values())
            if total < self.min_samples:
                return
            mode_s2, n = max(counts.items(), key=lambda kv: kv[1])
            if n / total < self.confidence:
                return
            s2 = mode_s2   # accept the majority outcome as the crisp example
        ex = self.learner.add_example(s, a, s2, obs)
        if self.h is None or not self.h.covers(ex):
            new_h = self.learner.learn()
            if new_h is not None:
                self.h = new_h
                self.h_version += 1
                self.plan = []       # hypothesis changed -> replan
                self.plan_cache.clear()
                self._next_cache.clear()

    # ------------------------------------------------------------ train
    def run(self, episodes: int = 100):
        import time
        rewards, steps_log, times = [], [], []
        for ep in range(episodes):
            t0 = time.perf_counter()
            self._episode = ep
            s = self.env.reset()
            total, done, truncated = 0.0, False, False
            while not (done or truncated):
                self.visited.add(s.pos)
                obs = self.env.observe_local(s)
                self._record_facts(obs)
                a, planned = self._choose_action(s, ep)
                s2, r, done, truncated = self.env.step(a)
                total += r
                self._maybe_learn(s, a, s2, obs)
                if planned and self.h is not None:
                    # compare against the agent's *belief* (facts-based obs):
                    # hitting an unobserved wall means the plan's premise was
                    # wrong even though H predicts the true outcome correctly
                    believed = self.h.predict(s, a, self._observe_from_facts(s))
                    if believed != s2:
                        self.plan = []     # belief violated -> replan
                s = s2
            if done:
                self.goal_known = s.pos
            rewards.append(total)
            steps_log.append(self.env.steps)
            times.append(time.perf_counter() - t0)
        self.episode_times = times
        return rewards, steps_log
