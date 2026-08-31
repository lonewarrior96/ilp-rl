"""Inductive learning of symbolic transition rules (Section 3.3).

Every interaction (s, a, s') becomes a context-dependent example:

    #pos({state_after(s')}, {state_after(s'') | s'' != s'},
         {state_before(s), action(a), wall(...), door(...), ...})

The learner searches a finite, mode-declaration-defined hypothesis space of
candidate rules and returns the *shortest* hypothesis (fewest total body
literals) that covers every positive example and violates no exclusion --
the same optimality criterion ILASP uses.  A native Python search is used so
the system runs without the ILASP binary; `ilasp_backend.py` emits equivalent
.las task files for verification with real ILASP.

Candidate rule schema (relational -- no absolute coordinates, hence
transferable across environments):

  move(A)       : state_after(C2) :- adjacent(A,C,C2), not wall(C2),
                                     not locked_door(C2), not link_start(C2).
  wall_block(A) : state_after(C)  :- adjacent(A,C,C2), wall(C2).
  door_block(A) : state_after(C)  :- adjacent(A,C,C2), door(C2), not has_key.
  door_pass(A)  : state_after(C2) :- adjacent(A,C,C2), door(C2), has_key.
  teleport(A)   : state_after(C3) :- adjacent(A,C,C2), link(C2,C3), not wall(C2).
  key_pickup    : has_key' :- state_after(C2), key(C2).      (fluent rule)
"""

from dataclasses import dataclass
from .envs import ACTIONS, DELTA, State, EnvFacts


@dataclass(frozen=True)
class Example:
    """Context-dependent positive example with implicit exclusions."""
    state: State          # state_before
    action: str           # action taken
    next_state: State     # the single inclusion; all others are exclusions
    obs: tuple            # frozen local observation (context)


def freeze_obs(obs: dict) -> tuple:
    return tuple(sorted(
        (a, d["pos"], d["wall"], d["door"], d["key"], d["link"])
        for a, d in obs.items()))


def thaw_obs(frozen: tuple) -> dict:
    return {a: {"pos": p, "wall": w, "door": d, "key": k, "link": l}
            for a, p, w, d, k, l in frozen}


# ----------------------------------------------------------------- rules
class Rule:
    """A candidate rule. `fires` checks the body guard against the context;
    `predict_pos` gives the head (next position) when the body holds."""
    name: str
    cost: int  # number of body literals (ILASP hypothesis length)

    def fires(self, s: State, a: str, obs: dict) -> bool:
        raise NotImplementedError

    def predict_pos(self, s: State, a: str, obs: dict) -> tuple:
        raise NotImplementedError

    def __repr__(self):
        return self.name


class MoveRule(Rule):
    def __init__(self, action):
        self.action = action
        self.name = f"move({action})"
        self.cost = 4

    def fires(self, s, a, obs):
        if a != self.action:
            return False
        o = obs[a]
        return not o["wall"] and not (o["door"] and not s.has_key) \
            and o["link"] is None

    def predict_pos(self, s, a, obs):
        return obs[a]["pos"]

    def to_logic(self):
        return (f"state_after(C2) :- state_before(C), action({self.action}), "
                f"adjacent({self.action},C,C2), not wall(C2), "
                f"not locked_door(C2), not link_start(C2).")


class WallBlockRule(Rule):
    def __init__(self, action):
        self.action = action
        self.name = f"wall_block({self.action})"
        self.cost = 3

    def fires(self, s, a, obs):
        return a == self.action and obs[a]["wall"]

    def predict_pos(self, s, a, obs):
        return s.pos

    def to_logic(self):
        return (f"state_after(C) :- state_before(C), action({self.action}), "
                f"adjacent({self.action},C,C2), wall(C2).")


class DoorBlockRule(Rule):
    def __init__(self, action):
        self.action = action
        self.name = f"door_block({self.action})"
        self.cost = 4

    def fires(self, s, a, obs):
        return a == self.action and obs[a]["door"] and not s.has_key

    def predict_pos(self, s, a, obs):
        return s.pos

    def to_logic(self):
        return (f"state_after(C) :- state_before(C), action({self.action}), "
                f"adjacent({self.action},C,C2), door(C2), not has_key.")


class DoorPassRule(Rule):
    def __init__(self, action):
        self.action = action
        self.name = f"door_pass({self.action})"
        self.cost = 4

    def fires(self, s, a, obs):
        return a == self.action and obs[a]["door"] and s.has_key

    def predict_pos(self, s, a, obs):
        return obs[a]["pos"]

    def to_logic(self):
        return (f"state_after(C2) :- state_before(C), action({self.action}), "
                f"adjacent({self.action},C,C2), door(C2), has_key.")


class TeleportRule(Rule):
    def __init__(self, action):
        self.action = action
        self.name = f"teleport({self.action})"
        self.cost = 4

    def fires(self, s, a, obs):
        return a == self.action and obs[a]["link"] is not None \
            and not obs[a]["wall"]

    def predict_pos(self, s, a, obs):
        return obs[a]["link"]

    def to_logic(self):
        return (f"state_after(C3) :- state_before(C), action({self.action}), "
                f"adjacent({self.action},C,C2), link(C2,C3), not wall(C2).")


class KeyPickupRule(Rule):
    """Fluent rule: has_key becomes true when the next position holds a key."""
    def __init__(self):
        self.name = "key_pickup"
        self.cost = 2

    def to_logic(self):
        return "has_key' :- state_after(C2), key(C2)."


def candidate_space():
    rules = []
    for a in ACTIONS:
        rules += [MoveRule(a), WallBlockRule(a), DoorBlockRule(a),
                  DoorPassRule(a), TeleportRule(a)]
    return rules


# ------------------------------------------------------------ hypothesis
class Hypothesis:
    def __init__(self, pos_rules=None, key_rule=False):
        self.pos_rules = list(pos_rules or [])
        self.key_rule = key_rule

    def predict(self, s: State, a: str, obs: dict) -> State | None:
        """Return predicted next state, or None if no rule fires (uncovered)."""
        pos2 = None
        for r in self.pos_rules:
            if r.fires(s, a, obs):
                pos2 = r.predict_pos(s, a, obs)
                break  # guards are mutually exclusive by construction
        if pos2 is None:
            return None
        if self.key_rule:
            key_here = any(d["key"] and d["pos"] == pos2 for d in obs.values())
            has_key2 = s.has_key or key_here
        else:
            has_key2 = s.has_key
        return State(pos2[0], pos2[1], has_key2)

    def covers(self, ex: Example) -> bool:
        pred = self.predict(ex.state, ex.action, thaw_obs(ex.obs))
        return pred is not None and pred == ex.next_state

    def __repr__(self):
        rules = [r.name for r in self.pos_rules] + \
                (["key_pickup"] if self.key_rule else [])
        return "H{" + ", ".join(rules) + "}"

    def to_logic(self) -> str:
        lines = [r.to_logic() for r in self.pos_rules]
        if self.key_rule:
            lines.append(KeyPickupRule().to_logic())
        return "\n".join(lines)


# --------------------------------------------------------------- learner
class ILPLearner:
    """ILASP-style learner: shortest hypothesis consistent with all
    context-dependent examples. Counts invocations and stores examples."""

    def __init__(self, max_examples: int = 10_000):
        self.examples: list[Example] = []
        self.seen = set()
        self.calls = 0
        self.max_examples = max_examples

    def add_example(self, s, a, s2, obs) -> Example:
        ex = Example(s, a, s2, freeze_obs(obs))
        key = (s, a, s2, ex.obs)
        if key not in self.seen:
            self.seen.add(key)
            self.examples.append(ex)
            if len(self.examples) > self.max_examples:
                self.examples.pop(0)
        return ex

    def learn(self) -> Hypothesis | None:
        """Greedy optimal search over the candidate space.
        1. Keep only rules consistent with every example (a firing rule must
           predict the observed next position -- exclusions).
        2. Greedy minimal set cover of the examples by consistent rules,
           preferring cheaper rules (shortest hypothesis, as in ILASP).
        """
        self.calls += 1
        consistent = []
        for r in candidate_space():
            ok = True
            for ex in self.examples:
                obs = thaw_obs(ex.obs)
                if r.fires(ex.state, ex.action, obs) and \
                        r.predict_pos(ex.state, ex.action, obs) != ex.next_state.pos:
                    ok = False
                    break
            if ok:
                consistent.append(r)

        # does any example need the key fluent rule?
        need_key = any(not ex.state.has_key and ex.next_state.has_key
                       for ex in self.examples)
        # is the key rule contradicted? (would set has_key when it stayed false)
        key_rule_ok = True
        for ex in self.examples:
            obs = thaw_obs(ex.obs)
            key_at_next = any(d["key"] and d["pos"] == ex.next_state.pos
                              for d in obs.values())
            if key_at_next and not ex.next_state.has_key:
                key_rule_ok = False

        uncovered = list(self.examples)
        chosen = []
        while uncovered:
            best, best_cov = None, []
            for r in consistent:
                if r in chosen:
                    continue
                cov = [ex for ex in uncovered
                       if r.fires(ex.state, ex.action, thaw_obs(ex.obs))
                       and r.predict_pos(ex.state, ex.action,
                                         thaw_obs(ex.obs)) == ex.next_state.pos]
                if best is None or len(cov) > len(best_cov) or \
                        (len(cov) == len(best_cov) and r.cost < best.cost):
                    if cov:
                        best, best_cov = r, cov
            if best is None:
                return None  # no consistent hypothesis in the language bias
            chosen.append(best)
            covered_ids = {id(e) for e in best_cov}
            uncovered = [e for e in uncovered if id(e) not in covered_ids]

        h = Hypothesis(chosen, key_rule=need_key and key_rule_ok)
        # verify full coverage including the fluent component
        for ex in self.examples:
            if not h.covers(ex):
                return None
        return h
