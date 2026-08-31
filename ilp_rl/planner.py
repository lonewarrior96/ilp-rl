"""ASP-based planning (Section 3.4).

The learned hypothesis H is translated into a time-indexed ASP program:

    at(C2, T+1) :- at(C, T), do(A, T), <body of rule>.

together with
  * a choice rule selecting exactly one action per step,
  * background facts (walls, doors, keys, links) the agent has observed,
  * the current state and goal,
  * shortest plan found by iterative deepening on the horizon
    (equivalent to the paper's #minimize over plan length).

Falls back to symbolic BFS over the hypothesis-predicted model when clingo
is unavailable -- the plan is identical because the hypothesis is the model.
"""

from .envs import ACTIONS, DELTA, State
from .hypothesis import (Hypothesis, MoveRule, WallBlockRule, DoorBlockRule,
                         DoorPassRule, TeleportRule)

try:
    import clingo
    HAVE_CLINGO = True
except ImportError:  # pragma: no cover
    HAVE_CLINGO = False


def _cell(p):
    return f"c({p[0]},{p[1]})"


def build_asp_program(h: Hypothesis, facts, start: State, goal, horizon: int,
                      cells: set | None = None) -> str:
    """Translate hypothesis + background knowledge into an ASP program.

    `cells` optionally restricts grounding to a belief-reachable subgraph
    (plus its wall boundary); the shortest plan within the horizon lies
    inside this set by construction, so the restriction is lossless."""
    lines = [f"#const h={horizon}.", "time(0..h).", "step(0..h-1)."]
    lines.append("act(up;down;left;right).")
    lines.append("1 { do(A,T) : act(A) } 1 :- step(T).")

    def included(p):
        return cells is None or p in cells

    # adjacency facts (grid geometry background knowledge)
    for x in range(facts.width):
        for y in range(facts.height):
            if not included((x, y)):
                continue
            for a in ACTIONS:
                dx, dy = DELTA[a]
                nx, ny = x + dx, y + dy
                if 0 <= nx < facts.width and 0 <= ny < facts.height \
                        and included((nx, ny)):
                    lines.append(f"adjacent({a},{_cell((x, y))},{_cell((nx, ny))}).")

    for w in facts.walls:
        if included(w):
            lines.append(f"wall({_cell(w)}).")
    for d in facts.doors:
        if included(d):
            lines.append(f"door({_cell(d)}).")
    for k in facts.keys:
        if included(k):
            lines.append(f"key({_cell(k)}).")
    for s0, d0 in facts.links.items():
        if included(s0) and included(d0):
            lines.append(f"link({_cell(s0)},{_cell(d0)}).")
    lines.append("link_start(C) :- link(C,_).")

    # initial state
    lines.append(f"at({_cell(start.pos)},0).")
    if start.has_key:
        lines.append("haskey(0).")

    # hypothesis rules, time-indexed
    for r in h.pos_rules:
        a = r.action
        body = f"at(C,T), do({a},T), adjacent({a},C,C2), step(T)"
        if isinstance(r, MoveRule):
            lines.append(f"at(C2,T+1) :- {body}, not wall(C2), "
                         f"not lockeddoor(C2,T), not link_start(C2).")
        elif isinstance(r, WallBlockRule):
            lines.append(f"at(C,T+1) :- {body}, wall(C2).")
        elif isinstance(r, DoorBlockRule):
            lines.append(f"at(C,T+1) :- {body}, door(C2), not haskey(T).")
        elif isinstance(r, DoorPassRule):
            lines.append(f"at(C2,T+1) :- {body}, door(C2), haskey(T).")
        elif isinstance(r, TeleportRule):
            lines.append(f"at(C3,T+1) :- {body}, link(C2,C3), not wall(C2).")
    lines.append("lockeddoor(C,T) :- door(C), time(T), not haskey(T).")

    # key fluent
    if h.key_rule:
        lines.append("haskey(T+1) :- at(C,T+1), key(C), step(T).")
    lines.append("haskey(T+1) :- haskey(T), step(T).")

    # goal
    lines.append(f"reached :- at({_cell(goal)},T), time(T).")
    lines.append(":- not reached.")
    lines.append(f"reachtime(T) :- at({_cell(goal)},T).")
    lines.append("#minimize { T : reachtime(T) }.")
    lines.append("#show do/2.")
    return "\n".join(lines)


def asp_plan(h: Hypothesis, facts, start: State, goal, horizon: int,
             cells: set | None = None) -> list | None:
    """Single ASP solve at the given horizon; the embedded #minimize yields
    the shortest plan within the horizon."""
    if not HAVE_CLINGO or horizon < 1:
        return None
    prog = build_asp_program(h, facts, start, goal, horizon, cells)
    ctl = clingo.Control(["--warn=none"])
    ctl.add("base", [], prog)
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


class SymbolicPlanner:
    """Wraps ASP planning with a BFS fallback over the hypothesis model."""

    def __init__(self, use_asp: bool = True):
        self.use_asp = use_asp and HAVE_CLINGO
        self.asp_calls = 0

    def plan(self, h: Hypothesis, facts, start: State, goal,
             observe_fn, allow_asp: bool = True,
             next_fn=None) -> list | None:
        """observe_fn(state) -> local observation dict built from `facts`
        (the agent's own background knowledge, not the true environment).

        BFS over the hypothesis model determines the shortest plan length
        (identical semantics to the minimal-plan ASP task); a single ASP
        solve at exactly that horizon then produces the plan, avoiding
        iterative-deepening grounding blowup on larger grids.

        `allow_asp=False` requests a BFS-only replan: the caller uses this
        for intermediate replans during map discovery, where dozens of
        plans per episode would otherwise each pay an ASP grounding for a
        provably identical result (see tests/test_smoke.py)."""
        if next_fn is None:
            def next_fn(s, a):
                return h.predict(s, a, observe_fn(s))
        bfs, reached = self._bfs(next_fn, start, goal, return_visited=True)
        if bfs is None:
            return None
        if self.use_asp and allow_asp:
            self.asp_calls += 1
            # ground only over the belief-reachable subgraph + wall boundary
            cells = set(reached)
            for (x, y) in list(reached):
                for a in ACTIONS:
                    dx, dy = DELTA[a]
                    cells.add((x + dx, y + dy))
            plan = asp_plan(h, facts, start, goal, horizon=len(bfs),
                            cells=cells)
            if plan is not None:
                return self._truncate_at_goal(h, facts, start, goal, plan,
                                              observe_fn)
        return bfs

    @staticmethod
    def _truncate_at_goal(h, facts, start, goal, plan, observe_fn):
        s, out = start, []
        for a in plan:
            s2 = h.predict(s, a, observe_fn(s))
            if s2 is None:
                break
            out.append(a)
            s = s2
            if s.pos == goal:
                break
        return out or None

    @staticmethod
    def _bfs(next_fn, start, goal, return_visited=False,
             max_states: int = 100_000):
        from collections import deque
        q = deque([(start, [])])
        visited = {start}
        result = None
        while q and len(visited) < max_states:
            s, path = q.popleft()
            if s.pos == goal:
                result = path
                break
            for a in ACTIONS:
                s2 = next_fn(s, a)
                if s2 is not None and s2 not in visited:
                    visited.add(s2)
                    q.append((s2, path + [a]))
        positions = {v.pos for v in visited}
        return (result, positions) if return_visited else result
