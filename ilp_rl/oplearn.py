"""Positive-precondition operator learner (STRIPS/ARMS-tradition control;
not a reimplementation of OLAM, GLIB, or any specific system).

Learns deictic operators per action whose preconditions are conjunctions
of POSITIVE local literals only (wall/door/key/link in each direction,
has_key) -- isolating what the absence of negation costs a learner. Lacking negation as failure, "the target
is free" cannot be expressed as a default; the learner is forced into
most-specific preconditions (one operator per observed positive-context
signature), so it generalises only across states whose positive local
context is identical. This isolates exactly what negation buys ILP(RL).

Effects are deictic (relative position delta + key-gain flag); teleport
destinations, being absolute, are outside the class and are memorised
per signature like everything else.
"""

from .envs import State


class OperatorLearner:
    def __init__(self):
        self.ops: dict = {}   # (action, frozenset(positive literals)) -> effect

    @staticmethod
    def signature(s: State, a: str, obs: dict):
        lits = []
        for d, o in obs.items():
            if o["wall"]:
                lits.append(("wall", d))
            if o["door"]:
                lits.append(("door", d))
            if o["key"]:
                lits.append(("key", d))
            if o["link"] is not None:
                lits.append(("link", d))
        if s.has_key:
            lits.append(("has_key",))
        return (a, frozenset(lits))

    def add_example(self, s: State, a: str, s2: State, obs: dict):
        eff = (s2.x - s.x, s2.y - s.y, s2.has_key and not s.has_key)
        self.ops[self.signature(s, a, obs)] = eff

    def predict(self, s: State, a: str, obs: dict) -> State | None:
        eff = self.ops.get(self.signature(s, a, obs))
        if eff is None:
            return None
        return State(s.x + eff[0], s.y + eff[1], s.has_key or eff[2])
