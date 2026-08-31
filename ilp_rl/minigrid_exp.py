"""MiniGrid benchmarks (DoorKey-5x5/8x8, MultiRoom-N2-S4, MultiRoom-N4-S5).

Self-contained adapter + learner + agents for the MiniGrid action space
{turn-left, turn-right, forward, pickup, toggle}. Perception is a
hand-coded symbolic abstraction over the fully observed grid (flagged as
such in the paper): it emits wall/door/locked/goal facts and the initial
key positions. What is LEARNED are the action-dynamics rules.

Symbolic state: (x, y, dir, carrying, open_doors, keys) --- key positions
are a *fluent* carried in the state (MiniGrid removes a picked key from
the grid), which is what lets every learned rule be a plain normal-logic
clause with no auxiliary predicates and no disjunction.

Directions: 0=east, 1=south, 2=west, 3=north (MiniGrid convention).
Reward convention: -1 per step, +10 at goal (replaces MiniGrid's native
discounted success bonus; stated in the paper's Table caption).

Planning: the hypothesis is compiled to a time-indexed ASP program
(mg_asp_plan) exactly as in the grid encoding of Section 3.3; BFS over
the same belief model fixes the horizon and serves intermediate replans.
tests/test_minigrid.py asserts ASP and BFS plan lengths agree.
"""

from dataclasses import dataclass
import random

import gymnasium as gym
import minigrid  # noqa: F401  (registers environments)

try:
    import clingo
    HAVE_CLINGO = True
except ImportError:  # pragma: no cover
    HAVE_CLINGO = False

MG_ACTIONS = ("left", "right", "forward", "pickup", "toggle")
MG_ACTION_IDX = {"left": 0, "right": 1, "forward": 2, "pickup": 3,
                 "toggle": 5}
DIR_DELTA = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}


@dataclass(frozen=True)
class MGState:
    x: int
    y: int
    dir: int
    carrying: bool
    open_doors: frozenset
    keys: frozenset          # key positions still on the grid (fluent)


class MiniGridSymbolic:
    """Wraps a MiniGrid env; exposes symbolic state + static facts."""

    def __init__(self, env_id: str, seed: int = 0):
        self.env_id = env_id
        self.env = gym.make(env_id)
        self.seed = seed
        self.max_steps = self.env.unwrapped.max_steps
        self.steps = 0
        self.reset()

    # ------------------------------------------------------- perception
    def _scan(self):
        """Hand-coded symbolic abstraction of the full grid."""
        g = self.env.unwrapped.grid
        walls, keys, doors, locked, goal = set(), set(), set(), set(), None
        open_doors = set()
        for x in range(g.width):
            for y in range(g.height):
                c = g.get(x, y)
                if c is None:
                    continue
                if c.type == "wall":
                    walls.add((x, y))
                elif c.type == "key":
                    keys.add((x, y))
                elif c.type == "door":
                    doors.add((x, y))
                    if c.is_locked:
                        locked.add((x, y))
                    if c.is_open:
                        open_doors.add((x, y))
                elif c.type == "goal":
                    goal = (x, y)
        return walls, keys, doors, locked, goal, open_doors

    def _state(self):
        u = self.env.unwrapped
        walls, keys, doors, locked, goal, open_doors = self._scan()
        self.walls, self.doors = walls, doors
        self.locked, self.goal = locked, goal
        return MGState(int(u.agent_pos[0]), int(u.agent_pos[1]),
                       int(u.agent_dir), u.carrying is not None,
                       frozenset(open_doors), frozenset(keys))

    # -------------------------------------------------------------- api
    def reset(self):
        self.env.reset(seed=self.seed)
        self.steps = 0
        self.state = self._state()
        return self.state

    def step(self, action: str):
        self.env.step(MG_ACTION_IDX[action])
        self.steps += 1
        s2 = self._state()
        done = s2.x == self.goal[0] and s2.y == self.goal[1] \
            if self.goal else False
        reward = 10.0 if done else -1.0
        truncated = self.steps >= self.max_steps
        self.state = s2
        return s2, reward, done, truncated

    def front(self, s: MGState):
        dx, dy = DIR_DELTA[s.dir]
        return (s.x + dx, s.y + dy)

    def observe(self, s: MGState) -> dict:
        """Deictic observation of the cell in front, from state fluents +
        static facts."""
        f = self.front(s)
        return {
            "front": f,
            "front_wall": f in self.walls,
            "front_key": f in s.keys,
            "front_door": f in self.doors,
            "front_locked": f in self.locked,
            "front_open": f in s.open_doors,
            "carrying": s.carrying,
        }


# ------------------------------------------------------- learned rules
# Every rule prints as one or more plain normal-logic clauses over the
# declared MiniGrid bias (Appendix of the paper): head predicates
# at_after/1, dir_after/1, carrying_after/0, open_after/1,
# closed_after/1, unchanged/0; body predicates at/1, dir_before/1,
# action/1, front/3, wall/1, key_at/1, door/1, open/1, locked/1,
# carrying/0, next_cw/2, next_ccw/2 (negatable unless marked positive).
class MGRule:
    name: str

    def fires(self, s, a, obs):
        raise NotImplementedError

    def predict(self, s, a, obs, env):
        raise NotImplementedError

    def clauses(self):
        raise NotImplementedError

    def __repr__(self):
        return self.name


class TurnRule(MGRule):
    def __init__(self, action):
        self.action = action
        self.name = f"turn_{action}"

    def fires(self, s, a, obs):
        return a == self.action

    def predict(self, s, a, obs, env):
        d = (s.dir - 1) % 4 if a == "left" else (s.dir + 1) % 4
        return MGState(s.x, s.y, d, s.carrying, s.open_doors, s.keys)

    def clauses(self):
        fn = "next_ccw" if self.action == "left" else "next_cw"
        return [f"dir_after(D2) :- dir_before(D), action({self.action}), "
                f"{fn}(D,D2)."]


class ForwardFree(MGRule):
    name = "forward_free"

    def fires(self, s, a, obs):
        return a == "forward" and not obs["front_wall"] \
            and not obs["front_key"] \
            and not (obs["front_door"] and not obs["front_open"])

    def predict(self, s, a, obs, env):
        f = obs["front"]
        return MGState(f[0], f[1], s.dir, s.carrying, s.open_doors, s.keys)

    def clauses(self):
        return ["at_after(C2) :- at(C), dir_before(D), action(forward), "
                "front(D,C,C2), not wall(C2), not key_at(C2), "
                "not closed_door(C2)."]


class ForwardBlockWall(MGRule):
    name = "forward_block_wall"

    def fires(self, s, a, obs):
        return a == "forward" and obs["front_wall"]

    def predict(self, s, a, obs, env):
        return s

    def clauses(self):
        return ["at_after(C) :- at(C), dir_before(D), action(forward), "
                "front(D,C,C2), wall(C2)."]


class ForwardBlockKey(MGRule):
    name = "forward_block_key"

    def fires(self, s, a, obs):
        return a == "forward" and obs["front_key"]

    def predict(self, s, a, obs, env):
        return s

    def clauses(self):
        return ["at_after(C) :- at(C), dir_before(D), action(forward), "
                "front(D,C,C2), key_at(C2)."]


class ForwardBlockDoor(MGRule):
    name = "forward_block_door"

    def fires(self, s, a, obs):
        return a == "forward" and obs["front_door"] and not obs["front_open"]

    def predict(self, s, a, obs, env):
        return s

    def clauses(self):
        return ["at_after(C) :- at(C), dir_before(D), action(forward), "
                "front(D,C,C2), closed_door(C2)."]


class PickupKey(MGRule):
    name = "pickup_key"

    def fires(self, s, a, obs):
        return a == "pickup" and obs["front_key"] and not s.carrying

    def predict(self, s, a, obs, env):
        return MGState(s.x, s.y, s.dir, True, s.open_doors,
                       s.keys - {obs["front"]})

    def clauses(self):
        body = ("action(pickup), at(C), dir_before(D), front(D,C,C2), "
                "key_at(C2), not carrying")
        return [f"carrying_after :- {body}.",
                f"picked(C2) :- {body}."]


class PickupNoop(MGRule):
    name = "pickup_noop"

    def fires(self, s, a, obs):
        return a == "pickup" and not (obs["front_key"] and not s.carrying)

    def predict(self, s, a, obs, env):
        return s

    def clauses(self):
        return ["unchanged :- action(pickup), carrying.",
                "unchanged :- action(pickup), at(C), dir_before(D), "
                "front(D,C,C2), not key_at(C2)."]


class ToggleOpenUnlocked(MGRule):
    name = "toggle_open_unlocked"

    def fires(self, s, a, obs):
        return a == "toggle" and obs["front_door"] \
            and not obs["front_open"] and not obs["front_locked"]

    def predict(self, s, a, obs, env):
        return MGState(s.x, s.y, s.dir, s.carrying,
                       s.open_doors | {obs["front"]}, s.keys)

    def clauses(self):
        return ["open_after(C2) :- action(toggle), at(C), dir_before(D), "
                "front(D,C,C2), door(C2), not open(C2), not locked(C2)."]


class ToggleOpenLocked(MGRule):
    name = "toggle_open_locked"

    def fires(self, s, a, obs):
        return a == "toggle" and obs["front_door"] \
            and not obs["front_open"] and obs["front_locked"] and s.carrying

    def predict(self, s, a, obs, env):
        return MGState(s.x, s.y, s.dir, s.carrying,
                       s.open_doors | {obs["front"]}, s.keys)

    def clauses(self):
        return ["open_after(C2) :- action(toggle), at(C), dir_before(D), "
                "front(D,C,C2), door(C2), not open(C2), locked(C2), "
                "carrying."]


class ToggleClose(MGRule):
    """MiniGrid toggle on an open door closes it again."""
    name = "toggle_close"

    def fires(self, s, a, obs):
        return a == "toggle" and obs["front_door"] and obs["front_open"]

    def predict(self, s, a, obs, env):
        return MGState(s.x, s.y, s.dir, s.carrying,
                       s.open_doors - {obs["front"]}, s.keys)

    def clauses(self):
        return ["closed_after(C2) :- action(toggle), at(C), dir_before(D), "
                "front(D,C,C2), door(C2), open(C2)."]


class ToggleNoop(MGRule):
    name = "toggle_noop"

    def fires(self, s, a, obs):
        if a != "toggle":
            return False
        if not obs["front_door"]:
            return True
        return (not obs["front_open"]) and obs["front_locked"] \
            and not s.carrying

    def predict(self, s, a, obs, env):
        return s

    def clauses(self):
        return ["unchanged :- action(toggle), at(C), dir_before(D), "
                "front(D,C,C2), not door(C2).",
                "unchanged :- action(toggle), at(C), dir_before(D), "
                "front(D,C,C2), door(C2), not open(C2), locked(C2), "
                "not carrying."]


def mg_candidates():
    return [TurnRule("left"), TurnRule("right"), ForwardFree(),
            ForwardBlockWall(), ForwardBlockKey(), ForwardBlockDoor(),
            PickupKey(), PickupNoop(), ToggleOpenUnlocked(),
            ToggleOpenLocked(), ToggleClose(), ToggleNoop()]


# canonical print order: as listed in mg_candidates()
_CANON = [r.name for r in mg_candidates()]


class MGHypothesis:
    def __init__(self, rules):
        self.rules = sorted(rules, key=lambda r: _CANON.index(r.name))

    def predict(self, s, a, obs, env):
        for r in self.rules:
            if r.fires(s, a, obs):
                return r.predict(s, a, obs, env)
        return None

    def __repr__(self):
        return "H{" + ", ".join(r.name for r in self.rules) + "}"

    def to_logic(self) -> str:
        out = []
        for r in self.rules:
            out.extend(r.clauses())
        return "\n".join(out)

    def clause_count(self) -> int:
        return sum(len(r.clauses()) for r in self.rules)


MG_MODE_DECLARATIONS = """\
% ---- MiniGrid language bias ----
% head predicates (effects):
#modeh(at_after(var(cell))).
#modeh(dir_after(var(dir))).
#modeh(carrying_after).
#modeh(picked(var(cell))).
#modeh(open_after(var(cell))).
#modeh(closed_after(var(cell))).
#modeh(unchanged).
% body predicates:
#modeb(1, at(var(cell)), (positive)).
#modeb(1, dir_before(var(dir)), (positive)).
#modeb(1, action(const(mg_action)), (positive)).
#modeb(1, front(var(dir), var(cell), var(cell)), (positive)).
#modeb(1, next_cw(var(dir), var(dir)), (positive)).
#modeb(1, next_ccw(var(dir), var(dir)), (positive)).
#modeb(1, wall(var(cell))).
#modeb(1, key_at(var(cell))).
#modeb(1, door(var(cell))).
#modeb(1, open(var(cell))).
#modeb(1, locked(var(cell))).
#modeb(1, carrying).
#constant(mg_action, left). #constant(mg_action, right).
#constant(mg_action, forward). #constant(mg_action, pickup).
#constant(mg_action, toggle).
#maxv(3).
% background definitions (fixed, not learned):
%   closed_door(C) :- door(C), not open(C).
%   frame axioms: every fluent persists unless an effect clause
%   (at_after / dir_after / carrying_after / picked / open_after /
%    closed_after) overrides it; `unchanged` asserts the whole state
%   persists.
"""


class MGLearner:
    """Greedy shortest consistent hypothesis over the MiniGrid rule space
    (same task semantics as ilp_rl.hypothesis.ILPLearner)."""

    def __init__(self):
        self.examples = []       # (s, a, s2, obs)
        self.seen = set()
        self.calls = 0

    def add_example(self, s, a, s2, obs):
        key = (s, a, s2, tuple(sorted(obs.items())))
        if key not in self.seen:
            self.seen.add(key)
            self.examples.append((s, a, s2, obs))
        return (s, a, s2, obs)

    def learn(self, env):
        self.calls += 1
        consistent = []
        for r in mg_candidates():
            if all(not r.fires(s, a, obs) or r.predict(s, a, obs, env) == s2
                   for (s, a, s2, obs) in self.examples):
                consistent.append(r)
        uncovered = list(self.examples)
        chosen = []
        while uncovered:
            best, best_cov = None, []
            for r in consistent:
                if r in chosen:
                    continue
                cov = [e for e in uncovered
                       if r.fires(e[0], e[1], e[3])
                       and r.predict(e[0], e[1], e[3], env) == e[2]]
                if cov and (best is None or len(cov) > len(best_cov)):
                    best, best_cov = r, cov
            if best is None:
                return None
            chosen.append(best)
            ids = {id(e) for e in best_cov}
            uncovered = [e for e in uncovered if id(e) not in ids]
        return MGHypothesis(chosen)


# ------------------------------------------------------- ASP planning
def _c(p):
    return f"c{p[0]}_{p[1]}"


def mg_asp_plan(h: MGHypothesis, env: MiniGridSymbolic, start: MGState,
                horizon: int) -> list | None:
    """Time-indexed ASP compilation of the MiniGrid hypothesis (same
    pattern as Section 3.3's grid encoding), solved at the BFS-determined
    horizon with reach-time minimisation."""
    if not HAVE_CLINGO or horizon < 1:
        return None
    g = env.env.unwrapped.grid
    lines = [f"#const h={horizon}.", "time(0..h).", "step(0..h-1).",
             "act(left;right;forward;pickup;toggle).",
             "1 { do(A,T) : act(A) } 1 :- step(T).",
             "next_cw(0,1). next_cw(1,2). next_cw(2,3). next_cw(3,0).",
             "next_ccw(D,D2) :- next_cw(D2,D)."]
    for x in range(g.width):
        for y in range(g.height):
            for d, (dx, dy) in DIR_DELTA.items():
                nx, ny = x + dx, y + dy
                if 0 <= nx < g.width and 0 <= ny < g.height:
                    lines.append(f"front({d},{_c((x, y))},{_c((nx, ny))}).")
    for w in env.walls:
        lines.append(f"wall({_c(w)}).")
    for d0 in env.doors:
        lines.append(f"door({_c(d0)}).")
    for l0 in env.locked:
        lines.append(f"locked({_c(l0)}).")
    lines.append(f"at({_c((start.x, start.y))},0).")
    lines.append(f"facing({start.dir},0).")
    if start.carrying:
        lines.append("carrying(0).")
    for od in start.open_doors:
        lines.append(f"open({_c(od)},0).")
    for k in start.keys:
        lines.append(f"key_at({_c(k)},0).")
    lines.append("closed_door(C,T) :- door(C), time(T), not open(C,T).")

    names = {r.name for r in h.rules}
    if "turn_left" in names:
        lines.append("facing(D2,T+1) :- facing(D,T), do(left,T), "
                     "next_ccw(D,D2), step(T).")
    if "turn_right" in names:
        lines.append("facing(D2,T+1) :- facing(D,T), do(right,T), "
                     "next_cw(D,D2), step(T).")
    if "forward_free" in names:
        lines.append("at(C2,T+1) :- at(C,T), facing(D,T), do(forward,T), "
                     "front(D,C,C2), not wall(C2), not key_at(C2,T), "
                     "not closed_door(C2,T), step(T).")
    if "forward_block_wall" in names:
        lines.append("at(C,T+1) :- at(C,T), facing(D,T), do(forward,T), "
                     "front(D,C,C2), wall(C2), step(T).")
    if "forward_block_key" in names:
        lines.append("at(C,T+1) :- at(C,T), facing(D,T), do(forward,T), "
                     "front(D,C,C2), key_at(C2,T), step(T).")
    if "forward_block_door" in names:
        lines.append("at(C,T+1) :- at(C,T), facing(D,T), do(forward,T), "
                     "front(D,C,C2), closed_door(C2,T), step(T).")
    if "pickup_key" in names:
        body = ("do(pickup,T), at(C,T), facing(D,T), front(D,C,C2), "
                "key_at(C2,T), not carrying(T), step(T)")
        lines.append(f"carrying(T+1) :- {body}.")
        lines.append(f"picked(C2,T) :- {body}.")
    if "toggle_open_unlocked" in names:
        lines.append("open(C2,T+1) :- do(toggle,T), at(C,T), facing(D,T), "
                     "front(D,C,C2), door(C2), not open(C2,T), "
                     "not locked(C2), step(T).")
    if "toggle_open_locked" in names:
        lines.append("open(C2,T+1) :- do(toggle,T), at(C,T), facing(D,T), "
                     "front(D,C,C2), door(C2), not open(C2,T), locked(C2), "
                     "carrying(T), step(T).")
    if "toggle_close" in names:
        lines.append("closes(C2,T) :- do(toggle,T), at(C,T), facing(D,T), "
                     "front(D,C,C2), door(C2), open(C2,T), step(T).")

    # frame axioms (fixed background, as stated in the printed bias)
    lines.append("at(C,T+1) :- at(C,T), do(left,T), step(T).")
    lines.append("at(C,T+1) :- at(C,T), do(right,T), step(T).")
    lines.append("at(C,T+1) :- at(C,T), do(pickup,T), step(T).")
    lines.append("at(C,T+1) :- at(C,T), do(toggle,T), step(T).")
    lines.append("facing(D,T+1) :- facing(D,T), do(forward,T), step(T).")
    lines.append("facing(D,T+1) :- facing(D,T), do(pickup,T), step(T).")
    lines.append("facing(D,T+1) :- facing(D,T), do(toggle,T), step(T).")
    lines.append("carrying(T+1) :- carrying(T), step(T).")
    lines.append("open(C,T+1) :- open(C,T), not closes(C,T), step(T).")
    lines.append("key_at(C,T+1) :- key_at(C,T), not picked(C,T), step(T).")

    gx, gy = env.goal
    lines.append(f"reached :- at({_c((gx, gy))},T), time(T).")
    lines.append(":- not reached.")
    lines.append(f"reachtime(T) :- at({_c((gx, gy))},T).")
    lines.append("#minimize { T : reachtime(T) }.")
    lines.append("#show do/2.")

    ctl = clingo.Control(["--warn=none"])
    ctl.add("base", [], "\n".join(lines))
    ctl.ground([("base", [])])
    plan = None
    with ctl.solve(yield_=True) as handle:
        for model in handle:
            acts = {}
            for atom in model.symbols(shown=True):
                if atom.name == "do":
                    acts[atom.arguments[1].number] = str(atom.arguments[0])
            plan = [acts[t] for t in sorted(acts)]
    return plan


# ------------------------------------------------------------- agents
class MGILPAgent:
    """ILP(RL) on MiniGrid: perception gives facts; the learner induces
    action-dynamics rules; planning compiles the hypothesis to ASP (once
    per hypothesis/episode snapshot, as in Section 3.3) with BFS over the
    identical belief model fixing the horizon and serving intermediate
    replans."""

    def __init__(self, env: MiniGridSymbolic, epsilon=0.1,
                 epsilon_final=0.01, decay_episodes=50, seed=0,
                 use_asp=True):
        self.env = env
        self.rng = random.Random(seed)
        self.epsilon0, self.epsilon_final = epsilon, epsilon_final
        self.decay_episodes = decay_episodes
        self.learner = MGLearner()
        self.h = None
        self.h_version = 0
        self.plan = []
        self.use_asp = use_asp and HAVE_CLINGO
        self.asp_calls = 0
        self._last_asp = (-1, -1)
        self._episode = 0

    def _eps(self, ep):
        f = min(1.0, ep / max(1, self.decay_episodes))
        return self.epsilon0 + f * (self.epsilon_final - self.epsilon0)

    def _bfs(self, start):
        from collections import deque
        goal = self.env.goal
        q = deque([(start, [])])
        seen = {start}
        while q and len(seen) < 200_000:
            s, path = q.popleft()
            if (s.x, s.y) == goal:
                return path
            for a in MG_ACTIONS:
                s2 = self.h.predict(s, a, self.env.observe(s), self.env)
                if s2 is not None and s2 not in seen:
                    seen.add(s2)
                    q.append((s2, path + [a]))
        return None

    def _plan(self, s):
        bfs = self._bfs(s)
        if bfs is None:
            return []
        snapshot = (self.h_version, self._episode)
        if self.use_asp and snapshot != self._last_asp:
            self.asp_calls += 1
            plan = mg_asp_plan(self.h, self.env, s, horizon=len(bfs))
            if plan is not None:
                self._last_asp = snapshot
                return plan
        return bfs

    def run(self, episodes=100):
        import time
        rewards, steps_log, times = [], [], []
        for ep in range(episodes):
            t0 = time.perf_counter()
            self._episode = ep
            s = self.env.reset()
            self.plan = []
            total, done, truncated = 0.0, False, False
            while not (done or truncated):
                if self.h is not None and self.rng.random() >= self._eps(ep):
                    if not self.plan:
                        self.plan = self._plan(s)
                    a = self.plan.pop(0) if self.plan \
                        else self.rng.choice(MG_ACTIONS)
                else:
                    self.plan = []
                    a = self.rng.choice(MG_ACTIONS)
                obs = self.env.observe(s)
                s2, r, done, truncated = self.env.step(a)
                total += r
                self.learner.add_example(s, a, s2, obs)
                if self.h is None or \
                        self.h.predict(s, a, obs, self.env) != s2:
                    new_h = self.learner.learn(self.env)
                    if new_h is not None:
                        self.h = new_h
                        self.h_version += 1
                    self.plan = []
                s = s2
            rewards.append(total)
            steps_log.append(self.env.steps)
            times.append(time.perf_counter() - t0)
        self.episode_times = times
        return rewards, steps_log


class MGTabularMB:
    """Exact memorised-transition model + BFS (no generalisation)."""

    def __init__(self, env: MiniGridSymbolic, epsilon=0.1,
                 epsilon_final=0.01, decay_episodes=50, seed=0):
        self.env = env
        self.rng = random.Random(seed)
        self.epsilon0, self.epsilon_final = epsilon, epsilon_final
        self.decay_episodes = decay_episodes
        self.model = {}
        self.goal_state = None
        self.plan = []

    def _eps(self, ep):
        f = min(1.0, ep / max(1, self.decay_episodes))
        return self.epsilon0 + f * (self.epsilon_final - self.epsilon0)

    def _bfs(self, start, is_target):
        from collections import deque
        q = deque([(start, [])])
        seen = {start}
        while q:
            s, path = q.popleft()
            if is_target(s):
                return path
            for a in MG_ACTIONS:
                s2 = self.model.get((s, a))
                if s2 is not None and s2 not in seen and s2 != s:
                    seen.add(s2)
                    q.append((s2, path + [a]))
        return None

    def run(self, episodes=100):
        import time
        rewards, steps_log, times = [], [], []
        for ep in range(episodes):
            t0 = time.perf_counter()
            s = self.env.reset()
            self.plan = []
            total, done, truncated = 0.0, False, False
            while not (done or truncated):
                a = None
                if self.rng.random() >= self._eps(ep):
                    if not self.plan and self.goal_state is not None:
                        self.plan = self._bfs(
                            s, lambda t: t == self.goal_state) or []
                    if not self.plan:
                        untried = [b for b in MG_ACTIONS
                                   if (s, b) not in self.model]
                        if untried:
                            a = self.rng.choice(untried)
                        else:
                            self.plan = self._bfs(
                                s, lambda t: any((t, b) not in self.model
                                                 for b in MG_ACTIONS)) or []
                    if a is None and self.plan:
                        a = self.plan.pop(0)
                if a is None:
                    a = self.rng.choice(MG_ACTIONS)
                s2, r, done, truncated = self.env.step(a)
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


class MGQLearning:
    def __init__(self, env: MiniGridSymbolic, alpha=0.5, gamma=0.9,
                 epsilon=0.1, epsilon_final=0.01, decay_episodes=50, seed=0):
        self.env = env
        self.alpha, self.gamma = alpha, gamma
        self.epsilon0, self.epsilon_final = epsilon, epsilon_final
        self.decay_episodes = decay_episodes
        self.q = {}
        self.rng = random.Random(seed)

    def _eps(self, ep):
        f = min(1.0, ep / max(1, self.decay_episodes))
        return self.epsilon0 + f * (self.epsilon_final - self.epsilon0)

    def _q(self, s, a):
        return self.q.get((s, a), 0.0)

    def run(self, episodes=100):
        import time
        rewards, steps_log, times = [], [], []
        for ep in range(episodes):
            t0 = time.perf_counter()
            s = self.env.reset()
            total, done, truncated = 0.0, False, False
            while not (done or truncated):
                if self.rng.random() < self._eps(ep):
                    a = self.rng.choice(MG_ACTIONS)
                else:
                    vals = [self._q(s, b) for b in MG_ACTIONS]
                    m = max(vals)
                    a = self.rng.choice([b for b, v in zip(MG_ACTIONS, vals)
                                         if v == m])
                s2, r, done, truncated = self.env.step(a)
                target = r if done else \
                    r + self.gamma * max(self._q(s2, b) for b in MG_ACTIONS)
                self.q[(s, a)] = self._q(s, a) + \
                    self.alpha * (target - self._q(s, a))
                total += r
                s = s2
            rewards.append(total)
            steps_log.append(self.env.steps)
            times.append(time.perf_counter() - t0)
        self.episode_times = times
        return rewards, steps_log


MG_AGENTS = {"ILP(RL)": MGILPAgent, "TabularMB": MGTabularMB,
             "Q-learning": MGQLearning}
MG_ENVS = ["MiniGrid-DoorKey-5x5-v0", "MiniGrid-DoorKey-8x8-v0",
           "MiniGrid-MultiRoom-N2-S4-v0", "MiniGrid-MultiRoom-N4-S5-v0"]
