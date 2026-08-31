"""Instrumented probe: Maze10x10 scratch agent with known goal."""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ilp_rl.envs import make_env
from ilp_rl.agent import ILPRLAgent


def main():
    env = make_env("Maze10x10", seed=0)
    a = ILPRLAgent(env, seed=0, known_goal=env.goal)

    orig_learn = a.learner.learn

    def timed_learn():
        t0 = time.perf_counter()
        h = orig_learn()
        dt = (time.perf_counter() - t0) * 1000
        res = "None" if h is None else f"{len(h.pos_rules)} rules"
        print(f"  learn #{a.learner.calls}: {dt:.0f}ms, "
              f"examples={len(a.learner.examples)}, result={res}", flush=True)
        return h

    a.learner.learn = timed_learn

    orig_plan = a.planner.plan
    plan_stats = {"n": 0, "t": 0.0}

    def timed_plan(*args, **kw):
        t0 = time.perf_counter()
        p = orig_plan(*args, **kw)
        plan_stats["n"] += 1
        plan_stats["t"] += time.perf_counter() - t0
        return p

    a.planner.plan = timed_plan

    t0 = time.perf_counter()
    r, st = a.run(3)
    print(f"3 eps: {time.perf_counter() - t0:.1f}s, steps {st}, "
          f"plans {plan_stats['n']} ({plan_stats['t']:.1f}s total)",
          flush=True)


if __name__ == "__main__":
    main()
